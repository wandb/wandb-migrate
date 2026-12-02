"""Concurrency-safe reads and writes for shared bundle files.

Partitioned run passes may execute in parallel processes that share one
bundle directory (the operator launches one export/import/verify pipeline per
partition file). The files those passes share — the runs index, the bundle
manifest, and the run mapping — are updated read-modify-write, so two
concurrent passes finishing near-simultaneously would otherwise lose each
other's records (last writer wins).

``locked_update_json`` / ``locked_update_jsonl`` close that window: the
read-merge-write happens under an advisory ``flock`` on a sidecar lock file,
and the replacement write is a same-directory temp file renamed into place,
so readers never observe a torn file. Critical sections are pure local file
rewrites (never network work), so lock hold times are milliseconds. In
single-process use the locks are uncontended and the produced file contents
are identical to a plain write.

Locks are advisory and only reliable on a local filesystem — bundles must
not be shared over NFS while partitioned passes run concurrently.
"""

from __future__ import annotations

import fcntl
import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator


def atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON through a same-directory temp file and atomic rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write JSONL rows through a same-directory temp file and atomic rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True))
            handle.write("\n")
    os.replace(tmp, path)


def locked_update_json(
    path: Path,
    update_fn: Callable[[Any], Any],
    *,
    default: Any,
) -> Any:
    """Read-merge-write a JSON file atomically under an advisory lock.

    ``update_fn`` receives the file's current contents (or ``default`` when
    the file does not exist) and returns the full replacement payload.
    """
    with _file_lock(path):
        current = json.loads(path.read_text()) if path.exists() else default
        updated = update_fn(current)
        atomic_write_json(path, updated)
        return updated


def locked_update_jsonl(
    path: Path,
    update_fn: Callable[[list[dict[str, Any]]], list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Read-merge-write a JSONL file atomically under an advisory lock."""
    with _file_lock(path):
        current: list[dict[str, Any]] = []
        if path.exists():
            with path.open(encoding="utf-8") as handle:
                current = [json.loads(line) for line in handle if line.strip()]
        updated = update_fn(current)
        atomic_write_jsonl(path, updated)
        return updated


@contextmanager
def _file_lock(path: Path) -> Iterator[None]:
    """Hold an exclusive advisory flock on ``<path>.lock``.

    The lock file is separate from the data file because the data file itself
    is replaced by ``os.replace`` — locking an inode that is about to be
    unlinked would let a second process lock the *new* inode concurrently.
    """
    lock_path = path.with_name(f"{path.name}.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
