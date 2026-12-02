"""Uniform per-item progress labels for long-running passes.

Every stage that walks a collection of runs, artifacts, reports, or sweeps
reports its position the same way, so an operator watching a multi-hour
migration can read completion at a glance from any line::

    wandb-migrate: exporting run 7/143 (5%): 3o8oirv2 ...
    wandb-migrate: importing artifact 12/50 (24%): entity/project/model:v3 ...

The total is the number of items the pass will actually touch (after any
selection filters), not the size of the source project, so the percentage
reaches 100% exactly when the pass finishes.

A total is not always knowable up front: a listing may not report a count.
Those passes render ``7/?`` rather than inventing a denominator — an honest
unknown is more useful than a percentage that turns out to be wrong.
"""

from __future__ import annotations

import sys
import time
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Iterator


def format_progress(position: int, total: int | None) -> str:
    """Render ``position/total (percent%)`` for a one-based position.

    ``total`` of ``None`` renders ``position/?`` with no percentage. The
    percentage is integer-valued: fractional precision costs width without
    helping anyone reading a scrolling log.
    """
    if total is None or total <= 0:
        return f"{position}/?"
    percent = int(position * 100 / total)
    return f"{position}/{total} ({percent}%)"


def collection_total(collection: Any) -> int | None:
    """Best-effort item count for a W&B public-API listing.

    The SDK's paginators report ``totalCount`` from the first page and cache
    that page's objects, so taking the length before iterating costs no extra
    round trip: the export loop was going to fetch that page anyway. A
    listing that cannot report a count raises, and the caller falls back to
    the unknown-total form.
    """
    try:
        total = len(collection)
    except Exception:
        return None
    return total if isinstance(total, int) and total >= 0 else None


# ---------------------------------------------------------------------------
# Shared stderr emitter: every progress line carries a local-time stamp.
# ---------------------------------------------------------------------------
#
# Operators redirect a multi-hour migration to a log file and read it later,
# so a bare ``wandb-migrate: exporting run 57/100`` line answers "how far?"
# but never "how long has this been going?" or "which of the five concurrent
# partitions printed it?". Every line routed through :func:`emit` therefore
# reads::
#
#     [2026-09-04 14:03:07 PDT] [partition_001] wandb-migrate: exporting run ...
#
# The clock is the machine's local zone (``datetime.now().astimezone()``), so
# the stamps line up with whatever else the operator was watching, and the
# precision is one second: sub-second digits cost width in a scrolling log
# without helping anyone spot a 40-minute run.
#
# The optional scope (``[partition_001]``) names the partition a line belongs
# to. It is process-local state set by whichever code path knows the scope:
# ``migrate``'s partition runner (inside each worker process, so concurrent
# workers each carry their own), or the CLI when a standalone pass is given
# ``--run-ids-file``.

PROGRAM_LABEL = "wandb-migrate: "

_scope: str | None = None


def timestamp(now: datetime | None = None) -> str:
    """Local wall-clock time to the second, with the zone abbreviation."""
    current = now if now is not None else datetime.now()
    if current.tzinfo is None:
        current = current.astimezone()
    return current.strftime("%Y-%m-%d %H:%M:%S %Z").rstrip()


def current_log_scope() -> str | None:
    """The scope label prefixed to emitted lines, or None when unscoped."""
    return _scope


def set_log_scope(scope: str | None) -> None:
    """Prefix every following emitted line with ``[scope]`` (None clears it)."""
    global _scope
    _scope = scope or None


@contextmanager
def log_scope(scope: str | None) -> Iterator[None]:
    """Temporarily set the scope, restoring the previous one afterwards."""
    previous = _scope
    set_log_scope(scope)
    try:
        yield
    finally:
        set_log_scope(previous)


def format_line(message: str, *, program_label: bool = True) -> str:
    """Render one stderr line: stamp, optional scope, optional program label."""
    parts = [f"[{timestamp()}]"]
    if _scope:
        parts.append(f"[{_scope}]")
    label = PROGRAM_LABEL if program_label else ""
    parts.append(f"{label}{message}")
    return " ".join(parts)


def emit(message: str, *, program_label: bool = True) -> None:
    """Print one stamped progress line to stderr and flush it.

    ``message`` is everything after ``wandb-migrate: ``; the label, the scope,
    and the timestamp are added here so every module renders identically.
    Only the first line of a multi-line message is stamped — repair commands
    and other continuation lines stay copy-pasteable.
    """
    print(format_line(message, program_label=program_label), file=sys.stderr, flush=True)


def format_duration(seconds: float) -> str:
    """Render elapsed seconds compactly: ``12.3s``, ``4m12s``, ``1h02m03s``.

    Sub-minute durations keep one decimal because per-run timings are often a
    few seconds and the decimal is what distinguishes 2s from 9s at a glance;
    anything longer is whole seconds, where the decimal is noise.
    """
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{seconds:.1f}s"
    whole = int(round(seconds))
    hours, remainder = divmod(whole, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    return f"{minutes}m{secs:02d}s"


def throughput_suffix(count: int, seconds: float, unit: str) -> str:
    """``", 812 history rows/s"`` when the figure means something, else ``""``.

    A rate over a sub-second interval or over zero items is noise (a single
    row in 2 ms reads as "500 rows/s"), so those render as nothing rather
    than as a number an operator might compare against a real one.
    """
    if count <= 0 or seconds < 1.0:
        return ""
    rate = count / seconds
    if rate >= 100:
        return f", {rate:.0f} {unit}/s"
    return f", {rate:.1f} {unit}/s"


class Stopwatch:
    """Monotonic elapsed-time reader for stage and per-item timing.

    ``elapsed`` is monotonic so a wall-clock adjustment mid-migration cannot
    produce a negative or absurd duration; ``started_at`` is the wall-clock
    local-time stamp recorded for JSON side files.
    """

    def __init__(self) -> None:
        self._start = time.monotonic()
        self.started_at = datetime.now().astimezone().replace(microsecond=0).isoformat()

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self._start

    def elapsed_text(self) -> str:
        return format_duration(self.elapsed)

    def timing(self) -> dict[str, object]:
        """The JSON-side-file record: when it started, finished, and how long."""
        return {
            "started_at": self.started_at,
            "finished_at": datetime.now().astimezone().replace(microsecond=0).isoformat(),
            "duration_seconds": round(self.elapsed, 3),
        }
