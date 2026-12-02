from __future__ import annotations

from wandb_migrate.settle import (
    DEFAULT_VERIFY_SETTLE_SECONDS,
    SETTLE_DELAY_SECONDS,
    VERIFY_SETTLE_ENV_VAR,
    verify_settle_attempts,
    verify_settle_seconds,
)


def test_default_window_matches_the_historical_hardcoded_loop(monkeypatch) -> None:
    monkeypatch.delenv(VERIFY_SETTLE_ENV_VAR, raising=False)

    assert verify_settle_seconds() == DEFAULT_VERIFY_SETTLE_SECONDS == 60.0
    assert SETTLE_DELAY_SECONDS == 5.0
    assert verify_settle_attempts() == 12


def test_env_var_scales_the_attempt_count(monkeypatch) -> None:
    monkeypatch.setenv(VERIFY_SETTLE_ENV_VAR, "120")

    assert verify_settle_seconds() == 120.0
    assert verify_settle_attempts() == 24


def test_zero_window_disables_rechecks(monkeypatch) -> None:
    monkeypatch.setenv(VERIFY_SETTLE_ENV_VAR, "0")

    assert verify_settle_seconds() == 0.0
    assert verify_settle_attempts() == 0


def test_invalid_env_value_falls_back_to_the_default(monkeypatch) -> None:
    monkeypatch.setenv(VERIFY_SETTLE_ENV_VAR, "soon")

    assert verify_settle_seconds() == DEFAULT_VERIFY_SETTLE_SECONDS
    assert verify_settle_attempts() == 12


def test_negative_env_value_clamps_to_zero(monkeypatch) -> None:
    monkeypatch.setenv(VERIFY_SETTLE_ENV_VAR, "-30")

    assert verify_settle_seconds() == 0.0
    assert verify_settle_attempts() == 0
