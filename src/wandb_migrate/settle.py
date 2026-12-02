"""Shared verify settle window.

Every verifier that waits for the target backend to catch up (history rows,
system events, console-log counts, summary keys including still-None values,
artifact listings, lineage edges, sweep state/membership) sizes its bounded
poll from this one window, so a single knob controls all of them.

The window is carried by the ``WANDB_MIGRATE_VERIFY_SETTLE_SECONDS``
environment variable (set directly, or via ``--verify-settle-seconds`` on the
verify commands and on ``migrate``/``migrate-batch``). An environment variable
rather than threaded parameters because ``migrate --concurrency`` runs
partition verifies in spawned worker processes, which inherit the environment
but not Python call arguments.

The default (60 seconds, polled every 5) matches the historical hardcoded
12 x 5s loops, so behavior without the knob is unchanged. Polls only ever
wait while the target has *less* than the bundle expects — missing rows,
missing or still-None summary values, and the other lagging shapes below.
A genuine mismatch between two present values is never masked by a longer
window.
"""

from __future__ import annotations

import os

VERIFY_SETTLE_ENV_VAR = "WANDB_MIGRATE_VERIFY_SETTLE_SECONDS"
DEFAULT_VERIFY_SETTLE_SECONDS = 60.0
SETTLE_DELAY_SECONDS = 5.0


def verify_settle_seconds() -> float:
    """The configured settle window in seconds (never negative)."""
    raw = os.environ.get(VERIFY_SETTLE_ENV_VAR)
    if raw is None:
        return DEFAULT_VERIFY_SETTLE_SECONDS
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_VERIFY_SETTLE_SECONDS
    return max(0.0, value)


def verify_settle_attempts(delay_seconds: float = SETTLE_DELAY_SECONDS) -> int:
    """Poll attempts that fit the configured window.

    With the defaults this is 12 attempts x 5s — exactly the historical
    hardcoded loops. A window of 0 returns 0: the sleep-then-recheck settle
    loops skip entirely, and the read-until polls (which need at least one
    iteration to return a value) floor this to 1 themselves, which is a
    single immediate re-read with no wait.
    """
    return max(0, round(verify_settle_seconds() / delay_seconds))
