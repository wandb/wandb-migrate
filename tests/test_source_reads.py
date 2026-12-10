from __future__ import annotations

import os
import random

import pytest

from wandb_migrate.source_reads import (
    DEFAULT_EXPORT_RETRY_SECONDS,
    DEFAULT_SOURCE_HTTP_TIMEOUT_SECONDS,
    EXPORT_RETRY_ENV_VAR,
    MAX_RETRY_DELAYS,
    RETRY_FIRST_DELAY_SECONDS,
    RETRY_MAX_DELAY_SECONDS,
    WANDB_HTTP_TIMEOUT_ENV_VAR,
    apply_default_source_http_timeout,
    export_retry_delays,
    export_retry_seconds,
    is_retryable_source_error,
    jittered_delay,
    retry_source_read,
    set_source_http_timeout,
)


def _published_deadline() -> str:
    return os.environ[WANDB_HTTP_TIMEOUT_ENV_VAR]


# -- per-request client deadline -------------------------------------------


def test_default_deadline_sits_under_the_backend_request_limit() -> None:
    # A W&B backend kills a GraphQL request at 55s; ours must give up first so
    # the retry starts on our schedule rather than the server's.
    assert DEFAULT_SOURCE_HTTP_TIMEOUT_SECONDS == 50
    assert DEFAULT_SOURCE_HTTP_TIMEOUT_SECONDS < 55


def test_default_deadline_is_published_to_the_sdk_env_var(monkeypatch) -> None:
    monkeypatch.delenv(WANDB_HTTP_TIMEOUT_ENV_VAR, raising=False)

    apply_default_source_http_timeout()

    assert _published_deadline() == "50"


def test_operator_deadline_wins_over_the_default(monkeypatch) -> None:
    # setdefault semantics: an operator who already tuned the SDK keeps it.
    monkeypatch.setenv(WANDB_HTTP_TIMEOUT_ENV_VAR, "7")

    apply_default_source_http_timeout()

    assert _published_deadline() == "7"


def test_explicit_deadline_overrides_an_existing_value(monkeypatch) -> None:
    monkeypatch.setenv(WANDB_HTTP_TIMEOUT_ENV_VAR, "7")

    set_source_http_timeout(30)

    assert _published_deadline() == "30"


def test_deadline_is_always_written_as_a_whole_number(monkeypatch) -> None:
    # wandb.env.get_http_timeout does int(os.environ[...]), so a fractional
    # value raises ValueError the moment anything imports wandb — including a
    # freshly spawned partition worker, which would take down a whole
    # concurrent migration instead of one read.
    monkeypatch.delenv(WANDB_HTTP_TIMEOUT_ENV_VAR, raising=False)

    set_source_http_timeout(50.7)

    assert _published_deadline() == "50"
    assert int(_published_deadline()) == 50


def test_sub_second_deadline_floors_to_one_second(monkeypatch) -> None:
    # int(0.4) is 0, and WANDB_HTTP_TIMEOUT=0 would time out every request
    # instantly rather than "no timeout".
    monkeypatch.delenv(WANDB_HTTP_TIMEOUT_ENV_VAR, raising=False)

    set_source_http_timeout(0.4)

    assert _published_deadline() == "1"


# -- per-run export retry budget -------------------------------------------


def test_default_budget_and_schedule(monkeypatch) -> None:
    monkeypatch.delenv(EXPORT_RETRY_ENV_VAR, raising=False)

    assert export_retry_seconds() == DEFAULT_EXPORT_RETRY_SECONDS == 600.0
    delays = export_retry_delays()
    # Doubles from the first delay up to the cap, and never exceeds the budget.
    assert delays[:6] == [2.0, 4.0, 8.0, 16.0, 32.0, 60.0]
    assert max(delays) == RETRY_MAX_DELAY_SECONDS
    assert sum(delays) <= DEFAULT_EXPORT_RETRY_SECONDS


def test_env_var_scales_the_schedule(monkeypatch) -> None:
    monkeypatch.setenv(EXPORT_RETRY_ENV_VAR, "14")

    assert export_retry_seconds() == 14.0
    # 2 + 4 + 8 = 14 exactly; a fourth delay of 16 would overrun the budget.
    assert export_retry_delays() == [2.0, 4.0, 8.0]


def test_zero_budget_disables_retrying(monkeypatch) -> None:
    monkeypatch.setenv(EXPORT_RETRY_ENV_VAR, "0")

    assert export_retry_seconds() == 0.0
    assert export_retry_delays() == []


def test_budget_below_the_first_delay_disables_retrying(monkeypatch) -> None:
    monkeypatch.setenv(EXPORT_RETRY_ENV_VAR, "1")

    assert export_retry_delays() == []
    assert RETRY_FIRST_DELAY_SECONDS == 2.0


def test_invalid_env_value_falls_back_to_the_default(monkeypatch) -> None:
    monkeypatch.setenv(EXPORT_RETRY_ENV_VAR, "soon")

    assert export_retry_seconds() == DEFAULT_EXPORT_RETRY_SECONDS


def test_negative_env_value_clamps_to_zero(monkeypatch) -> None:
    monkeypatch.setenv(EXPORT_RETRY_ENV_VAR, "-30")

    assert export_retry_seconds() == 0.0
    assert export_retry_delays() == []


def test_schedule_is_finite_for_any_budget(monkeypatch) -> None:
    # The export loop retries once per delay, so an unbounded schedule would
    # spin forever wherever time.sleep is stubbed out — which the test suite
    # does globally. "Any budget" means any: a huge one is capped, and a
    # non-finite one (which would never stop building the list) falls back.
    assert len(export_retry_delays(86_400.0)) <= MAX_RETRY_DELAYS
    assert len(export_retry_delays(1e12)) == MAX_RETRY_DELAYS

    for budget in (float("inf"), float("-inf"), float("nan")):
        delays = export_retry_delays(budget)
        assert delays == export_retry_delays(DEFAULT_EXPORT_RETRY_SECONDS), budget

    for raw in ("inf", "Infinity", "1e400", "nan", "-inf"):
        monkeypatch.setenv(EXPORT_RETRY_ENV_VAR, raw)
        assert export_retry_seconds() == DEFAULT_EXPORT_RETRY_SECONDS, raw
        assert len(export_retry_delays()) <= MAX_RETRY_DELAYS, raw


def test_nan_budget_does_not_silently_disable_retrying(monkeypatch) -> None:
    # nan compares False against every bound, so it slips past a "value < 0"
    # check and then clamps to 0 — which would turn retrying off entirely and
    # reinstate the single-attempt failure mode the budget exists to remove.
    monkeypatch.setenv(EXPORT_RETRY_ENV_VAR, "nan")

    assert export_retry_seconds() == DEFAULT_EXPORT_RETRY_SECONDS
    assert export_retry_delays() != []


def test_jitter_never_shortens_a_delay_below_its_half() -> None:
    rng = random.Random(0)
    for _ in range(50):
        delay = jittered_delay(8.0, rng=rng)
        assert 4.0 <= delay <= 8.0


# -- retryable classification ----------------------------------------------


def test_observed_source_timeouts_are_retryable() -> None:
    # The three message shapes seen in a real 72k-run migration's ledger.
    for message in (
        "net/http: request canceled (Client.Timeout or context cancellation while reading body)",
        "context deadline exceeded (Client.Timeout or context cancellation while reading body)",
        "context deadline exceeded",
    ):
        assert is_retryable_source_error(RuntimeError(message)), message


def test_unknown_run_is_not_retryable() -> None:
    # A run the public API rejects (e.g. still `running`) fails every attempt,
    # so retrying only burns the budget.
    assert not is_retryable_source_error(
        ValueError("Could not find run <Run abc123 (running)>")
    )


def test_samples_over_the_project_limit_is_not_retryable() -> None:
    # Deterministic server-side rejection: the same request fails identically
    # at every attempt, so it must not consume the budget.
    assert not is_retryable_source_error(
        RuntimeError("samples 1000 exceeds project limit of 500. For full history reads ...")
    )


def test_unrecognized_errors_are_retried() -> None:
    # Deliberately optimistic: transient source failures arrive under many
    # types and messages, so only known-permanent shapes fail fast.
    assert is_retryable_source_error(RuntimeError("connection reset by peer"))
    assert is_retryable_source_error(RuntimeError("429 too many requests"))


def test_retry_source_read_does_not_retry_permanent_errors(monkeypatch) -> None:
    attempts = 0

    def read():
        nonlocal attempts
        attempts += 1
        raise ValueError("Could not find run <Run abc123 (running)>")

    monkeypatch.setenv(EXPORT_RETRY_ENV_VAR, "10")
    monkeypatch.setattr(
        "wandb_migrate.source_reads.time.sleep",
        lambda *_args: pytest.fail("permanent source error was retried"),
    )

    with pytest.raises(ValueError, match="Could not find run"):
        retry_source_read(read)

    assert attempts == 1


def test_retry_source_read_honors_retry_after(monkeypatch) -> None:
    from types import SimpleNamespace

    from wandb_migrate import source_reads

    class RateLimited(Exception):
        response = SimpleNamespace(status_code=429, headers={"Retry-After": "3"})

    attempts = 0
    waits = []

    def read():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RateLimited("HTTP 429: too many requests")
        return "read"

    monkeypatch.setenv(EXPORT_RETRY_ENV_VAR, "10")
    monkeypatch.setattr(source_reads, "export_retry_delays", lambda _budget: [2.0])
    monkeypatch.setattr(source_reads.time, "sleep", waits.append)

    assert retry_source_read(read) == "read"

    assert attempts == 2
    assert waits == [3.0]


def test_retry_source_read_stops_when_schedule_is_spent(monkeypatch) -> None:
    from types import SimpleNamespace

    from wandb_migrate import source_reads

    class RateLimited(Exception):
        response = SimpleNamespace(status_code=429, headers={"Retry-After": "3"})

    attempts = 0

    def read():
        nonlocal attempts
        attempts += 1
        raise RateLimited("HTTP 429: too many requests")

    monkeypatch.setenv(EXPORT_RETRY_ENV_VAR, "10")
    monkeypatch.setattr(source_reads, "export_retry_delays", lambda _budget: [])
    monkeypatch.setattr(
        source_reads.time,
        "sleep",
        lambda *_args: pytest.fail("retry schedule was already exhausted"),
    )

    with pytest.raises(RateLimited):
        retry_source_read(read)

    assert attempts == 1


# -- constructing wandb.Api with the deadline honored -----------------------


def test_env_timeout_kwargs_empty_when_unset(monkeypatch) -> None:
    from wandb_migrate.source_reads import env_http_timeout_kwargs

    monkeypatch.delenv(WANDB_HTTP_TIMEOUT_ENV_VAR, raising=False)
    assert env_http_timeout_kwargs() == {}


def test_env_timeout_kwargs_passes_deadline_explicitly(monkeypatch) -> None:
    # The Python public-API client snapshots the env var into a class
    # attribute at `import wandb`, which happens before any flag handler
    # runs — so the constructor kwarg is the only channel that reliably
    # carries the deadline to run listing and metadata reads.
    from wandb_migrate.source_reads import env_http_timeout_kwargs

    monkeypatch.setenv(WANDB_HTTP_TIMEOUT_ENV_VAR, "110")
    assert env_http_timeout_kwargs() == {"timeout": 110}


def test_env_timeout_kwargs_floors_at_one_second(monkeypatch) -> None:
    from wandb_migrate.source_reads import env_http_timeout_kwargs

    monkeypatch.setenv(WANDB_HTTP_TIMEOUT_ENV_VAR, "0")
    assert env_http_timeout_kwargs() == {"timeout": 1}


def test_default_wandb_api_forwards_the_deadline(monkeypatch) -> None:
    import sys
    import types

    from wandb_migrate import source_reads

    captured: dict = {}

    fake_wandb = types.SimpleNamespace(Api=lambda **kwargs: captured.update(kwargs) or "api")
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    monkeypatch.setenv(WANDB_HTTP_TIMEOUT_ENV_VAR, "50")
    assert source_reads.default_wandb_api() == "api"
    assert captured == {"timeout": 50}


def test_execute_graphql_delegates_to_service_api() -> None:
    from wandb_migrate.source_reads import execute_graphql

    calls: list[tuple[str, dict]] = []

    class FakeServiceApi:
        def execute_graphql(self, query: str, variables: dict | None = None) -> dict:
            calls.append((query, dict(variables or {})))
            return {"ok": True}

    api = type("FakeApi", (), {"_service_api": FakeServiceApi()})()

    assert execute_graphql(api, "query { viewer { id } }") == {"ok": True}
    assert execute_graphql(api, "query($x: ID!) { node(id: $x) { id } }", {"x": "1"}) == {
        "ok": True
    }
    assert calls == [
        ("query { viewer { id } }", {}),
        ("query($x: ID!) { node(id: $x) { id } }", {"x": "1"}),
    ]
