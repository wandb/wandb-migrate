from __future__ import annotations

import json
from dataclasses import dataclass

import pytest

from wandb_migrate.models import ProjectRef
from wandb_migrate.partitions import (
    PartitionPlanOptions,
    RunPartitionPlanner,
    read_run_ids_file,
    run_ids_digest,
)


@dataclass
class ListedRun:
    id: str
    created_at: str | None = None


class FakeListingApi:
    def __init__(self, runs: list[ListedRun]) -> None:
        self._runs = runs
        self.calls: list[dict] = []

    def runs(self, path, filters=None, order=None, per_page=100):
        self.calls.append({"path": path, "filters": filters, "order": order})
        return list(self._runs)


def test_planner_chunks_deterministically_by_created_at_then_id(tmp_path) -> None:
    # Listing order is scrambled on purpose: membership must come from the
    # (created_at, id) sort, not from whatever order the server returned.
    api = FakeListingApi(
        [
            ListedRun("r-c", "2026-01-03"),
            ListedRun("r-a", "2026-01-01"),
            ListedRun("r-e", "2026-01-05"),
            ListedRun("r-d", "2026-01-04"),
            ListedRun("r-b", "2026-01-02"),
        ]
    )

    manifest_path = RunPartitionPlanner(api=api).plan(
        source=ProjectRef.parse("source/project"),
        out_dir=tmp_path,
        options=PartitionPlanOptions(partition_size=2),
    )

    manifest = json.loads(manifest_path.read_text())
    assert manifest["partition_count"] == 3
    assert manifest["total_runs"] == 5
    assert manifest["partition_size"] == 2
    assert [p["file"] for p in manifest["partitions"]] == [
        "partition_001.txt",
        "partition_002.txt",
        "partition_003.txt",
    ]
    assert read_run_ids_file(tmp_path / "partition_001.txt") == ("r-a", "r-b")
    assert read_run_ids_file(tmp_path / "partition_002.txt") == ("r-c", "r-d")
    assert read_run_ids_file(tmp_path / "partition_003.txt") == ("r-e",)
    assert manifest["partitions"][0]["run_ids_sha256"] == run_ids_digest(
        ("r-a", "r-b")
    )
    assert api.calls[0]["path"] == "source/project"


def test_planner_passes_filters_and_order_to_listing(tmp_path) -> None:
    api = FakeListingApi([ListedRun("r1", "2026-01-01")])

    RunPartitionPlanner(api=api).plan(
        source=ProjectRef.parse("source/project"),
        out_dir=tmp_path,
        options=PartitionPlanOptions(
            partition_size=10,
            run_filters={"state": "finished"},
            run_order="-created_at",
        ),
    )

    assert api.calls[0]["filters"] == {"state": "finished"}
    assert api.calls[0]["order"] == "-created_at"
    manifest = json.loads((tmp_path / "partitions.json").read_text())
    assert manifest["run_filters"] == {"state": "finished"}


def test_planner_defaults_to_unique_run_id_order(tmp_path) -> None:
    api = FakeListingApi([ListedRun("r1", "2026-01-01")])

    RunPartitionPlanner(api=api).plan(
        source=ProjectRef.parse("source/project"),
        out_dir=tmp_path,
        options=PartitionPlanOptions(partition_size=10),
    )

    assert api.calls[0]["order"] == "+name"


def test_planner_refuses_duplicate_pagination(tmp_path) -> None:
    api = FakeListingApi(
        [ListedRun("r1", "2026-01-01"), ListedRun("r1", "2026-01-01")]
    )

    with pytest.raises(RuntimeError, match="duplicate run ids"):
        RunPartitionPlanner(api=api).plan(
            source=ProjectRef.parse("source/project"),
            out_dir=tmp_path,
            options=PartitionPlanOptions(partition_size=10),
        )

    assert not (tmp_path / "partitions.json").exists()


def test_planner_refuses_listing_shorter_than_advertised_total(tmp_path) -> None:
    class ShortListing:
        def __len__(self) -> int:
            return 3

        def __iter__(self):
            return iter(
                [ListedRun("r1", "2026-01-01"), ListedRun("r2", "2026-01-02")]
            )

    class ShortListingApi:
        def runs(self, path, filters=None, order=None, per_page=100):
            return ShortListing()

    with pytest.raises(RuntimeError, match="advertised 3 run"):
        RunPartitionPlanner(api=ShortListingApi()).plan(
            source=ProjectRef.parse("source/project"),
            out_dir=tmp_path,
            options=PartitionPlanOptions(partition_size=10),
        )

    assert not (tmp_path / "partitions.json").exists()


def test_planner_rejects_partition_size_below_one(tmp_path) -> None:
    with pytest.raises(ValueError, match="partition-size"):
        RunPartitionPlanner(api=FakeListingApi([])).plan(
            source=ProjectRef.parse("source/project"),
            out_dir=tmp_path,
            options=PartitionPlanOptions(partition_size=0),
        )


def test_read_run_ids_file_skips_comments_blanks_and_duplicates(tmp_path) -> None:
    path = tmp_path / "partition_001.txt"
    path.write_text("# partition 1\n\nr1\n  r2  \nr1\n# trailing\n")

    assert read_run_ids_file(path) == ("r1", "r2")
    with pytest.raises(ValueError, match="r1.*more than once"):
        read_run_ids_file(path, reject_duplicates=True)


def test_read_run_ids_file_rejects_empty_file(tmp_path) -> None:
    path = tmp_path / "partition_001.txt"
    path.write_text("# only comments\n\n")

    with pytest.raises(ValueError, match="no run ids"):
        read_run_ids_file(path)
