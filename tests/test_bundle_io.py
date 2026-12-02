from __future__ import annotations

import json
import multiprocessing
from pathlib import Path

from wandb_migrate.bundle_io import (
    atomic_write_json,
    atomic_write_jsonl,
    locked_update_json,
    locked_update_jsonl,
)


def test_atomic_write_json_round_trips_and_leaves_no_temp_files(tmp_path) -> None:
    path = tmp_path / "nested" / "manifest.json"
    atomic_write_json(path, {"b": 2, "a": 1})

    assert json.loads(path.read_text()) == {"a": 1, "b": 2}
    assert [p.name for p in path.parent.iterdir()] == ["manifest.json"]


def test_locked_update_json_uses_default_when_file_is_missing(tmp_path) -> None:
    path = tmp_path / "mapping.json"

    result = locked_update_json(
        path,
        lambda current: {**current, "runs": {"r1": "t1"}},
        default={"runs": {}},
    )

    assert result == {"runs": {"r1": "t1"}}
    assert json.loads(path.read_text()) == {"runs": {"r1": "t1"}}


def test_locked_update_jsonl_upserts_without_touching_other_rows(tmp_path) -> None:
    path = tmp_path / "index.jsonl"
    atomic_write_jsonl(path, [{"id": "r1", "v": 1}, {"id": "r2", "v": 1}])

    def upsert(rows: list[dict]) -> list[dict]:
        kept = [row for row in rows if row["id"] != "r2"]
        return kept + [{"id": "r2", "v": 2}, {"id": "r3", "v": 1}]

    locked_update_jsonl(path, upsert)

    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows == [{"id": "r1", "v": 1}, {"id": "r2", "v": 2}, {"id": "r3", "v": 1}]


def _hammer_json(path_str: str, worker: int, iterations: int) -> None:
    path = Path(path_str)
    for i in range(iterations):
        locked_update_json(
            path,
            lambda current, key=f"w{worker}-{i}": {**current, key: True},
            default={},
        )


def _hammer_jsonl(path_str: str, worker: int, iterations: int) -> None:
    path = Path(path_str)
    for i in range(iterations):
        locked_update_jsonl(
            path,
            lambda rows, rid=f"w{worker}-{i}": rows + [{"id": rid}],
        )


def test_locked_update_json_loses_no_updates_across_processes(tmp_path) -> None:
    # The exact hazard partitioned passes hit: N processes read-merge-write one
    # shared file. Without the lock, concurrent rewrites drop each other's keys.
    path = tmp_path / "shared.json"
    workers, iterations = 4, 25
    ctx = multiprocessing.get_context("spawn")
    procs = [
        ctx.Process(target=_hammer_json, args=(str(path), worker, iterations))
        for worker in range(workers)
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join()
        assert proc.exitcode == 0

    merged = json.loads(path.read_text())
    assert len(merged) == workers * iterations


def test_locked_update_jsonl_loses_no_rows_across_processes(tmp_path) -> None:
    path = tmp_path / "shared.jsonl"
    workers, iterations = 4, 25
    ctx = multiprocessing.get_context("spawn")
    procs = [
        ctx.Process(target=_hammer_jsonl, args=(str(path), worker, iterations))
        for worker in range(workers)
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join()
        assert proc.exitcode == 0

    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    assert len(rows) == workers * iterations
    assert len({row["id"] for row in rows}) == workers * iterations
