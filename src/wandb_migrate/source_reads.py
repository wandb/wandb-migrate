"""Shared tuning for reads against the source instance.

Exporting a large project is thousands of GraphQL reads against one source
instance, and two of them are the difference between a migration that finishes
and one that never lands a single partition:

*The per-request client deadline.* ``run.scan_history`` is served by
wandb-core's Go GraphQL client, whose per-request timeout comes from the
``WANDB_HTTP_TIMEOUT`` environment variable (the SDK maps it onto its
``x_graphql_timeout_seconds`` setting). Left unset, wandb-core applies its own
default, which is well under the 55 seconds a W&B backend allows a GraphQL
request to run: the client hangs up mid-response and the export records
``net/http: request canceled (Client.Timeout or context cancellation while
reading body)``. Setting the deadline explicitly, just under the server's own,
means a slow-but-answering source is waited out instead of abandoned.

*The retry budget.* A source under load fails a read that would succeed
moments later, so a per-run export retries on a bounded exponential schedule
rather than giving up after a couple of seconds. The budget bounds total
waiting per run; the schedule derived from it is finite, so a caller that
stubs out ``time.sleep`` cannot spin.

Both travel as environment variables rather than threaded parameters because
``migrate --concurrency`` runs partition exports in spawned worker processes,
which inherit the environment but not Python call arguments — the same reason
:mod:`wandb_migrate.settle` carries the verify window this way.

The HTTP deadline is applied with ``setdefault`` semantics, so an operator who
has already set ``WANDB_HTTP_TIMEOUT`` always wins.
"""

from __future__ import annotations

import math
import os
import random
import time
from collections.abc import Callable
from typing import Any, TypeVar

from wandb_migrate.pressure import server_pressure_from_exception

T = TypeVar("T")

# -- per-request client deadline ------------------------------------------

#: wandb's own variable, which the SDK maps onto ``x_graphql_timeout_seconds``.
WANDB_HTTP_TIMEOUT_ENV_VAR = "WANDB_HTTP_TIMEOUT"

#: Just under the 55s a W&B backend allows one GraphQL request, so our client
#: waits out everything the server is still willing to answer, and a request
#: the server itself will kill fails on our deadline first (which starts the
#: retry sooner) instead of on a slower server-side one.
#:
#: Whole seconds, because the SDK parses this variable with ``int()`` — see
#: :func:`_http_timeout_value`.
DEFAULT_SOURCE_HTTP_TIMEOUT_SECONDS = 50


def _http_timeout_value(seconds: float) -> str:
    """Render the deadline the way the SDK is able to read it back.

    ``wandb.env.get_http_timeout`` does ``int(os.environ[...])``, so a
    fractional value such as ``"50.0"`` raises ``ValueError`` the moment
    anything imports ``wandb`` — including a freshly spawned partition worker,
    which would take down a concurrent migration rather than one read.
    Truncation floors at one second so a sub-second request never becomes an
    instant-timeout 0.
    """
    return str(max(1, int(seconds)))


def apply_default_source_http_timeout(
    seconds: float | None = None,
) -> None:
    """Publish the per-request GraphQL deadline, without overriding the operator.

    Must run before the first ``wandb.Api()`` construction: the SDK builds its
    settings singleton once and caches it, so a value exported afterwards is
    silently ignored.
    """
    value = DEFAULT_SOURCE_HTTP_TIMEOUT_SECONDS if seconds is None else seconds
    os.environ.setdefault(WANDB_HTTP_TIMEOUT_ENV_VAR, _http_timeout_value(value))


def set_source_http_timeout(seconds: float) -> None:
    """Force the per-request GraphQL deadline (the ``--source-http-timeout`` flag)."""
    os.environ[WANDB_HTTP_TIMEOUT_ENV_VAR] = _http_timeout_value(seconds)


def env_http_timeout_kwargs() -> dict:
    """``wandb.Api`` constructor kwargs honoring the deadline at CALL time.

    The environment variable alone is not enough for the Python public-API
    client: ``wandb.Api`` reads it into a class attribute when the wandb
    module is imported, and the CLI imports wandb before any flag handler
    publishes the deadline — so listing and metadata reads keep the SDK's
    own default unless the value is also passed to the constructor. (The
    wandb-core Go client behind ``scan_history`` reads the environment when
    it spawns, after the handler ran, which is why history reads honored
    the flag while run listing did not.)
    """
    raw = os.environ.get(WANDB_HTTP_TIMEOUT_ENV_VAR)
    if raw is None:
        return {}
    return {"timeout": max(1, int(raw))}


def default_wandb_api():
    """The one way commands build a ``wandb.Api``, deadline included."""
    import wandb

    return wandb.Api(**env_http_timeout_kwargs())


def execute_graphql(
    api: Any,
    query: str,
    variables: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute a GraphQL query or mutation through ``wandb.Api``'s transport."""
    return api._service_api.execute_graphql(query, variables=dict(variables or {}))


# -- per-run export retry budget ------------------------------------------

EXPORT_RETRY_ENV_VAR = "WANDB_MIGRATE_EXPORT_RETRY_SECONDS"

#: Ten minutes of bounded waiting per run. Generous because the alternative is
#: a dropped run, which fails its partition's strict id check and costs a
#: re-export of the whole partition.
DEFAULT_EXPORT_RETRY_SECONDS = 600.0

RETRY_FIRST_DELAY_SECONDS = 2.0
RETRY_MAX_DELAY_SECONDS = 60.0

#: Runaway backstop on the schedule length, not a policy knob. Once delays
#: saturate at the per-delay cap the schedule grows linearly with the budget,
#: so an absurd budget would otherwise build an arbitrarily long list — and an
#: infinite one would never stop building it. At the cap this still allows
#: over sixteen hours of waiting, far past any budget worth setting, and the
#: retry loop's own elapsed check stops it at the real budget regardless.
MAX_RETRY_DELAYS = 1000

#: Substrings that mark a source read as permanently broken rather than slow.
#: Retrying these only burns the budget: a run the API cannot find will never
#: be found, and a samples request over the project's server-side limit is
#: rejected deterministically at every page size.
_NON_RETRYABLE_SUBSTRINGS = (
    "could not find run",
    "exceeds project limit",
)


def export_retry_seconds() -> float:
    """The configured per-run retry budget in seconds (never negative).

    Non-numeric and non-finite values fall back to the default rather than
    propagate. ``inf`` would make the schedule builder loop forever, and
    ``nan`` compares False against every bound — it would slip past a
    ``value < 0`` check and then clamp to zero, silently disabling the
    retrying this budget exists to provide.
    """
    raw = os.environ.get(EXPORT_RETRY_ENV_VAR)
    if raw is None:
        return DEFAULT_EXPORT_RETRY_SECONDS
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_EXPORT_RETRY_SECONDS
    if not math.isfinite(value):
        return DEFAULT_EXPORT_RETRY_SECONDS
    return max(0.0, value)


def export_retry_delays(budget_seconds: float | None = None) -> list[float]:
    """Backoff delays that fit the budget, doubling up to the per-delay cap.

    Finite by construction — the caller retries once per delay, so stubbing
    out ``time.sleep`` in a test must make the loop fast rather than
    unbounded. Two things enforce that: a non-finite budget is rejected here
    as well as in :func:`export_retry_seconds` (this function is also called
    directly, with an explicit budget), and the length is capped at
    :data:`MAX_RETRY_DELAYS`. A budget of 0 yields no delays at all, i.e. a
    single attempt and no retry.
    """
    if budget_seconds is None:
        budget = export_retry_seconds()
    elif not math.isfinite(budget_seconds):
        budget = DEFAULT_EXPORT_RETRY_SECONDS
    else:
        budget = max(0.0, budget_seconds)
    delays: list[float] = []
    spent = 0.0
    delay = RETRY_FIRST_DELAY_SECONDS
    while spent + delay <= budget and len(delays) < MAX_RETRY_DELAYS:
        delays.append(delay)
        spent += delay
        delay = min(delay * 2.0, RETRY_MAX_DELAY_SECONDS)
    return delays


def jittered_delay(delay: float, rng: random.Random | None = None) -> float:
    """Spread a delay over its second half so concurrent workers decorrelate.

    Partition workers fail together when the source is loaded, so retrying on
    an identical schedule would re-synchronize them onto the same instance.
    Half the delay is always waited, so jitter never shortens backoff to zero.
    """
    half = delay / 2.0
    return half + (rng or random).uniform(0.0, half)


def is_retryable_source_error(exc: BaseException) -> bool:
    """Whether re-reading could plausibly succeed.

    Deliberately optimistic: transient source failures arrive under many
    error types and messages (client and server deadlines, resets, throttling),
    so everything is retried except the few shapes known to be permanent.
    """
    message = str(exc).lower()
    return not any(marker in message for marker in _NON_RETRYABLE_SUBSTRINGS)


def retry_wait(retry_after: float | None, backoff: float | None) -> float | None:
    """How long to wait before the next retry, or None to stop retrying.

    ``backoff`` is the next delay from the caller's schedule; None means the
    schedule is spent, and then we stop — never "fall back to whatever the
    server says", which let a ``Retry-After: 0`` reply keep resending at full
    speed after the schedule ran out. The server's Retry-After is honored but
    never shortens our jittered backoff (a 0 or a past date would otherwise
    become a tight resend loop against a server that just said it is
    overloaded). Callers still check the result against their wall-clock
    deadline.
    """
    if backoff is None:
        return None
    floor = jittered_delay(backoff)
    if retry_after is None:
        return floor
    return max(retry_after, floor)


def retry_source_read(read: Callable[[], T]) -> T:
    """Retry one source read on the shared bounded export schedule."""
    budget = export_retry_seconds()
    deadline = time.monotonic() + budget
    delays = iter(export_retry_delays(budget))
    while True:
        try:
            return read()
        except Exception as exc:
            if not is_retryable_source_error(exc):
                raise
            pressure = server_pressure_from_exception(exc)
            wait = retry_wait(
                pressure.retry_after if pressure is not None else None,
                next(delays, None),
            )
            if wait is None or time.monotonic() + wait > deadline:
                raise
            time.sleep(wait)
