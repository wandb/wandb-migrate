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
            try:
                return function(*args, **kwargs)
            except BaseException as exc:
                status, error_type = "error", type(exc).__name__
                raise
            finally:
                duration = time.perf_counter() - start
                _active.reset(token)
                seconds = dict(timer["seconds"])
                seconds["other"] = max(0.0, duration - sum(seconds.values()))
                record = {
                    "schema_version": 1, "stage": stage, "run_id": run_id,
                    "target_project": bound["target"].path if stage == "import" else None,
                    "started_at": started_at, "pid": os.getpid(),
                    "status": status, "error_type": error_type,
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
                    emit(f"{stage} phases {run_id} ({status}, {duration:.2f}s): {detail}")
                except Exception:
                    # A diagnostic write must not turn an accepted import into a failed run.
                    emit(f"Warning: could not save {stage} phase timings for {run_id}")
        return wrapped
    return decorate


def main():
    parser = argparse.ArgumentParser(description="Summarize recorded export/import run phase timings.")
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    groups = {}
    with (args.bundle / "timings" / "runs.jsonl").open() as handle:
        for line in handle:
            row = json.loads(line)
            key = (row["stage"], row.get("target_project"))
            group = groups.setdefault(key, {"seconds": Counter(), "statuses": Counter(), "total": 0.0})
            group["seconds"].update(row["phases_seconds"])
            group["statuses"][row["status"]] += 1
            group["total"] += row["duration_seconds"]
    print("Summed run elapsed time, not parallel job wall time or network-only time.")
    print("Includes every recorded invocation, including failures and reruns; export includes retry waits.")
    for (stage, target), group in sorted(groups.items()):
        total = group["total"]
        print(f"\n{stage} {target or ''}: {dict(group['statuses'])}; {total:.2f}s")
        for name, seconds in group["seconds"].most_common():
            print(f"  {name:30s} {seconds:10.2f}s {100 * seconds / total if total else 0:6.1f}%")


if __name__ == "__main__":
    main()
