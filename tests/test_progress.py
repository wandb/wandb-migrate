from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

import pytest

from wandb_migrate.progress import (
    Stopwatch,
    collection_total,
    current_log_scope,
    emit,
    format_duration,
    format_line,
    format_progress,
    log_scope,
    set_log_scope,
    throughput_suffix,
    timestamp,
)


@pytest.mark.parametrize(
    ("position", "total", "expected"),
    [
        (1, 10, "1/10 (10%)"),
        (3, 7, "3/7 (42%)"),
        (10, 10, "10/10 (100%)"),
        (1, 1, "1/1 (100%)"),
        (1, 143, "1/143 (0%)"),
    ],
)
def test_format_progress_renders_position_total_and_percent(
    position: int, total: int, expected: str
) -> None:
    assert format_progress(position, total) == expected


@pytest.mark.parametrize("total", [None, 0, -1])
def test_unknown_total_renders_honestly_instead_of_guessing(total) -> None:
    # A denominator we cannot establish must not be invented: an operator
    # reading "7/?" knows the total is unknown, where "7/7 (100%)" would be
    # an outright lie about how much work is left.
    assert format_progress(7, total) == "7/?"


def test_percent_is_integer_valued() -> None:
    # Fractional precision costs width in a scrolling log without helping.
    assert format_progress(1, 3) == "1/3 (33%)"
    assert format_progress(2, 3) == "2/3 (66%)"


class _Sized:
    def __init__(self, length: int) -> None:
        self._length = length

    def __len__(self) -> int:
        return self._length


class _Unsized:
    def __len__(self) -> int:
        raise ValueError("Object doesn't provide length")


def test_collection_total_reads_a_reported_length() -> None:
    assert collection_total(_Sized(42)) == 42


def test_collection_total_falls_back_to_none_when_length_is_unavailable() -> None:
    # The SDK paginator raises when a query reports no total count; the caller
    # then renders the unknown-total form rather than failing the export.
    assert collection_total(_Unsized()) is None
    assert collection_total(object()) is None


# ---------------------------------------------------------------------------
# Shared emitter: timestamp, scope, durations.
# ---------------------------------------------------------------------------

_STAMP = r"\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}[^\]]*\]"


def test_emit_prefixes_a_local_second_precision_timestamp(capsys) -> None:
    emit("exporting run 1/3 (33%): abc ...")

    err = capsys.readouterr().err
    # One line, stamped to the second, then the program label and message —
    # so a log read the next day answers "when" as well as "what".
    assert re.fullmatch(
        _STAMP + r" wandb-migrate: exporting run 1/3 \(33%\): abc \.\.\.\n", err
    ), err


def test_timestamp_uses_the_local_zone_not_utc() -> None:
    # A fixed-offset zone renders with that zone's abbreviation/offset rather
    # than being converted to UTC: the stamp must match the operator's clock.
    zone = timezone(timedelta(hours=-7), "PDT")
    now = datetime(2026, 9, 4, 14, 3, 7, 999999, tzinfo=zone)
    assert timestamp(now) == "2026-09-04 14:03:07 PDT"


def test_log_scope_names_the_partition_and_is_restored() -> None:
    assert current_log_scope() is None
    with log_scope("partition_007"):
        assert current_log_scope() == "partition_007"
        line = format_line("importing run 5/100 (5%): r5 ...")
        assert re.fullmatch(
            _STAMP + r" \[partition_007\] wandb-migrate: importing run 5/100 \(5%\): r5 \.\.\.",
            line,
        ), line
        with log_scope(None):
            # Nested None clears the scope for the inner block only.
            assert "[partition_007]" not in format_line("x")
        assert current_log_scope() == "partition_007"
    assert current_log_scope() is None
    assert "[" not in format_line("x").split("] ", 1)[1]


def test_set_log_scope_treats_empty_as_unscoped() -> None:
    set_log_scope("")
    try:
        assert current_log_scope() is None
    finally:
        set_log_scope(None)


def test_emit_can_drop_the_program_label_for_preformatted_text(capsys) -> None:
    emit("raw message", program_label=False)
    err = capsys.readouterr().err
    assert "wandb-migrate:" not in err
    assert err.endswith(" raw message\n")


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0.0, "0.0s"),
        (12.34, "12.3s"),
        (59.96, "60.0s"),
        (61, "1m01s"),
        (3725, "1h02m05s"),
        (-3, "0.0s"),
    ],
)
def test_format_duration_is_compact_and_never_negative(seconds, expected) -> None:
    assert format_duration(seconds) == expected


def test_throughput_suffix_is_silent_when_the_rate_would_mislead() -> None:
    # A single row in a few milliseconds is not "500 rows/s" in any useful
    # sense, and zero items have no rate at all.
    assert throughput_suffix(1, 0.002, "history rows") == ""
    assert throughput_suffix(0, 10.0, "history rows") == ""
    assert throughput_suffix(5000, 10.0, "history rows") == ", 500 history rows/s"
    assert throughput_suffix(15, 10.0, "history rows") == ", 1.5 history rows/s"


def test_stopwatch_timing_record_has_start_finish_and_duration(monkeypatch) -> None:
    ticks = iter([100.0, 107.25])
    monkeypatch.setattr("wandb_migrate.progress.time.monotonic", lambda: next(ticks))
    stopwatch = Stopwatch()

    record = stopwatch.timing()

    assert set(record) == {"started_at", "finished_at", "duration_seconds"}
    assert record["duration_seconds"] == 7.25
    # ISO-8601 with a zone offset, so the side file is unambiguous.
    for key in ("started_at", "finished_at"):
        parsed = datetime.fromisoformat(str(record[key]))
        assert parsed.tzinfo is not None
