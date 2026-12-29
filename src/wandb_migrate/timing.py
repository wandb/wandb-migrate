"""Per-run elapsed phase measurements; SDK background work can overlap phases."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
import inspect
import json
import os
from pathlib import Path
import time
from typing import Any

from wandb_migrate.bundle_io import _file_lock
from wandb_migrate.progress import emit

_active: ContextVar[Any] = ContextVar("run_timing", default=None)


@contextmanager
def phase(name: str):
    timer = _active.get()
    if timer is None:
        yield
        return
    started = time.perf_counter()
    try:
        yield
    finally:
        timer["seconds"][name] += time.perf_counter() - started
        timer["calls"][name] += 1


def timed_call(name, function, /, *args, **kwargs):
    with phase(name):
        return function(*args, **kwargs)


def timed_iter(name, iterable):
    iterator = iter(iterable)
    while True:
        try:
            with phase(name):
                item = next(iterator)
        except StopIteration:
            return
        yield item


def profile_run(stage: str):
    def decorate(function):
        signature = inspect.signature(function)

        @wraps(function)
        def wrapped(*args, **kwargs):
            bound = signature.bind(*args, **kwargs).arguments
            root = Path(bound["bundle_root"])
            run_id = bound["run"].id if stage == "export" else bound["record"]["id"]
            timer = {"seconds": Counter(), "calls": Counter()}
            token = _active.set(timer)
            started_at = datetime.now(timezone.utc).isoformat()
            start = time.perf_counter()
            status, error_type = "success", None
            result = None
            try:
                result = function(*args, **kwargs)
                return result
            except BaseException as exc:
                status, error_type = "error", type(exc).__name__
                raise
            finally:
                duration = time.perf_counter() - start
                _active.reset(token)
                seconds = dict(timer["seconds"])
                seconds["other"] = max(0.0, duration - sum(seconds.values()))
                try:
                    history_import = _history_import_info(stage, bound, result)
                except (OSError, KeyError, AttributeError, TypeError, ValueError, RuntimeError):
                    # Diagnostic detail, never a reason to fail the run.
                    history_import = None
                record = {
                    "schema_version": 2, "stage": stage, "run_id": run_id,
                    "target_project": bound["target"].path if stage == "import" else None,
                    "started_at": started_at, "pid": os.getpid(),
                    "status": status, "error_type": error_type,
                    "history_import": history_import,
                    "duration_seconds": duration,
                    "phases_seconds": seconds, "phase_calls": dict(timer["calls"]),
                }
                try:
                    path = root / "timings" / "runs.jsonl"
                    with _file_lock(path):
                        with path.open("a", encoding="utf-8") as handle:
                            handle.write(json.dumps(record, sort_keys=True) + "\n")
                    detail = ", ".join(f"{k}={v:.2f}s" for k, v in sorted(
                        seconds.items(), key=lambda item: -item[1]))
                    emit(
                        f"{stage} phases {run_id} ({status}, {duration:.2f}s"
                        f"{_history_import_note(history_import)}): {detail}"
                    )
                except Exception:
                    # A diagnostic write must not turn an accepted import into a failed run.
                    emit(f"Warning: could not save {stage} phase timings for {run_id}")
        return wrapped
    return decorate


def _history_import_info(stage: str, bound: dict, result: Any) -> dict | None:
    """Which history-import path a run took and why; ledger/record reads only.

    Local imports: native_history_adapter imports this module, so importing it
    here at module scope would be circular. Makes no network requests.
    """
    from wandb_migrate.native_history_adapter import native_submission_info
    from wandb_migrate.native_history_bundle import reason_category

    if stage == "export":
        requested = getattr(bound.get("options"), "history_import", None)
        if not isinstance(result, dict):
            # The export raised; there is no eligibility decision to report.
            return None
        eligibility = result.get("native_history_eligibility") or {}
        reason = eligibility.get("reason")
        # The export-time decision is the planned path; import can still fall
        # back (for example when the target lacks the history import API).
        return {
            "requested": requested,
            "path": "parquet" if eligibility.get("status") == "native_candidate" else "relog",
            "reason": reason,
            "category": eligibility.get("category") or reason_category(reason),
        }
    record = bound["record"]
    requested = bound.get("history_import")
    lookup_id = bound.get("target_run_id") or record["id"]
    info = native_submission_info(
        Path(bound["bundle_root"]), bound["target"].path, lookup_id
    )
    if info.get("history_import_path") == "parquet":
        reason = info.get("history_import_reason")
        return {
            "requested": requested,
            "path": "parquet",
            "reason": reason,
            "category": reason_category(reason),
        }
    if info:
        reason = info.get("history_import_reason")
    else:
        eligibility = record.get("native_history_eligibility") or {}
        reason = eligibility.get("reason")
        if reason is None and requested == "relog":
            reason = "sdk_selected"
    return {
        "requested": requested,
        "path": "relog",
        "reason": reason,
        "category": reason_category(reason),
    }


def _history_import_note(history_import: dict | None) -> str:
    if history_import is None:
        return ""
    path = history_import["path"]
    if path == "relog" and history_import.get("reason"):
        return f", relog: {history_import['reason']}"
    return f", {path}"


def main():
    parser = argparse.ArgumentParser(description="Summarize recorded export/import run phase timings.")
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    groups = {}
    with (args.bundle / "timings" / "runs.jsonl").open() as handle:
        for line in handle:
            row = json.loads(line)
            key = (row["stage"], row.get("target_project"))
            group = groups.setdefault(key, {
                "seconds": Counter(), "statuses": Counter(), "total": 0.0,
                "path_runs": Counter(), "path_seconds": Counter(),
                "fallback_reasons": Counter(),
            })
            group["seconds"].update(row["phases_seconds"])
            group["statuses"][row["status"]] += 1
            group["total"] += row["duration_seconds"]
            # Records written before schema_version 2 carry no field.
            history_import = row.get("history_import") or {}
            path = history_import.get("path")
            path = {"direct_copy": "parquet", "sdk_replay": "relog"}.get(path, path)
            if path == "parquet":
                label = "parquet"
            elif path == "relog" and history_import.get("requested") in {"parquet", "native"}:
                label = "fell back to relog"
                group["fallback_reasons"][history_import.get("reason") or "unknown"] += 1
            elif path == "relog":
                label = "relog by choice"
            else:
                label = "unknown"
            group["path_runs"][label] += 1
            group["path_seconds"][label] += row["duration_seconds"]
    print("Summed run elapsed time, not parallel job wall time or network-only time.")
    print("Includes every recorded invocation, including failures and reruns; export includes retry waits.")
    for (stage, target), group in sorted(groups.items()):
        total = group["total"]
        print(f"\n{stage} {target or ''}: {dict(group['statuses'])}; {total:.2f}s")
        for name, seconds in group["seconds"].most_common():
            print(f"  {name:30s} {seconds:10.2f}s {100 * seconds / total if total else 0:6.1f}%")
        print("  history import paths (export records plan, import records landed):")
        for label in ("parquet", "fell back to relog", "relog by choice", "unknown"):
            if label not in group["path_runs"]:
                continue
            print(f"    {label:28s} {group['path_runs'][label]:3d} run(s) {group['path_seconds'][label]:10.2f}s")
            if label == "fell back to relog":
                for reason, count in sorted(group["fallback_reasons"].items()):
                    print(f"      {reason:26s} {count:3d} run(s)")


if __name__ == "__main__":
    main()
