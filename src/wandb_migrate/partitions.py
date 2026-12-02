"""Partition planning for runs-surface cloning.

A partition is a frozen, ordered list of source run ids stored one per line
in a text file. ``plan-run-partitions`` enumerates the source project once
(a listing query only — no history, media, or file downloads), orders runs
deterministically by ``(created_at, id)``, and chunks them into fixed-size
partition files plus a ``partitions.json`` manifest. ``export-runs``,
``import-runs``, and ``verify-runs`` then accept ``--run-ids-file`` so every
stage operates on exactly the same frozen set, which is what makes
"partition N exported/imported/verified" a meaningful, auditable statement.

A plan is written once per migration: regenerating it after source runs were
added or deleted silently changes partition membership. To re-plan, write to
a fresh ``--out`` directory.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wandb_migrate import __version__
from wandb_migrate.bundle_io import atomic_write_json
from wandb_migrate.models import ProjectRef, utc_now_iso
from wandb_migrate.progress import collection_total, emit

PARTITIONS_MANIFEST = "partitions.json"


def run_ids_digest(run_ids: tuple[str, ...] | list[str]) -> str:
    """Hash an ordered run-id sequence without delimiter ambiguity."""
    digest = hashlib.sha256()
    for run_id in run_ids:
        encoded = run_id.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def read_run_ids_file(
    path: Path, *, reject_duplicates: bool = False
) -> tuple[str, ...]:
    """Read one run id per line; blank lines and ``#`` comments are ignored."""
    ids: list[str] = []
    seen: set[str] = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line in seen:
            if reject_duplicates:
                raise ValueError(f"run id {line!r} appears more than once in {path}")
            continue
        seen.add(line)
        ids.append(line)
    if not ids:
        raise ValueError(f"run ids file {path} contains no run ids")
    return tuple(ids)


@dataclass(frozen=True)
class PartitionPlanOptions:
    partition_size: int
    run_filters: dict[str, Any] | None = None
    # Partition membership is sorted locally by (created_at, id), so use the
    # unique run id for safe cursor traversal on the server.
    run_order: str = "+name"


class RunPartitionPlanner:
    def __init__(self, api: Any | None = None) -> None:
        self._api = api

    def plan(
        self,
        *,
        source: ProjectRef,
        out_dir: Path,
        options: PartitionPlanOptions,
    ) -> Path:
        if options.partition_size < 1:
            raise ValueError("--partition-size must be >= 1")
        api = self._api or _default_wandb_api()
        emit(
            f"listing runs from {source.path} for partition planning ..."
        )
        runs = api.runs(
            source.path,
            filters=options.run_filters,
            order=options.run_order,
            per_page=100,
        )
        source_total = collection_total(runs)
        entries = [(_created_at_text(run), run.id) for run in runs]
        id_counts: dict[str, int] = {}
        for _, run_id in entries:
            id_counts[run_id] = id_counts.get(run_id, 0) + 1
        duplicate_ids = sorted(
            run_id for run_id, count in id_counts.items() if count > 1
        )
        if duplicate_ids:
            preview = ", ".join(duplicate_ids[:20])
            suffix = " ..." if len(duplicate_ids) > 20 else ""
            raise RuntimeError(
                "source run pagination returned duplicate run ids while "
                f"planning partitions: {preview}{suffix}. Retry with "
                "--run-order +name; no partition files were written."
            )
        if source_total is not None and len(entries) != source_total:
            raise RuntimeError(
                f"source run pagination advertised {source_total} run(s), but "
                f"returned {len(entries)} unique run id(s). Retry with "
                "--run-order +name; no partition files were written."
            )
        # Deterministic membership regardless of the listing order the server
        # happened to return.
        entries.sort()

        size = options.partition_size
        chunks = [entries[i : i + size] for i in range(0, len(entries), size)]
        width = max(3, len(str(len(chunks))))
        out_dir.mkdir(parents=True, exist_ok=True)

        partitions: list[dict[str, Any]] = []
        for number, chunk in enumerate(chunks, start=1):
            name = f"partition_{number:0{width}d}.txt"
            (out_dir / name).write_text(
                "".join(f"{run_id}\n" for _, run_id in chunk), encoding="utf-8"
            )
            partitions.append(
                {
                    "file": name,
                    "runs": len(chunk),
                    "run_ids_sha256": run_ids_digest(
                        [run_id for _, run_id in chunk]
                    ),
                    "first_run_id": chunk[0][1],
                    "last_run_id": chunk[-1][1],
                    "first_created_at": chunk[0][0] or None,
                    "last_created_at": chunk[-1][0] or None,
                }
            )

        manifest = {
            "wandb_migrate_version": __version__,
            "generated_at": utc_now_iso(),
            "source": source.model_dump(mode="json"),
            "run_order": options.run_order,
            "run_filters": options.run_filters,
            "partition_size": size,
            "partition_count": len(chunks),
            "total_runs": len(entries),
            "partitions": partitions,
        }
        manifest_path = out_dir / PARTITIONS_MANIFEST
        atomic_write_json(manifest_path, manifest)
        emit(
            f"planned {len(chunks)} partition(s) covering "
            f"{len(entries)} run(s) in {out_dir}"
        )
        return manifest_path


def _created_at_text(run: Any) -> str:
    value = getattr(run, "created_at", None)
    return "" if value is None else str(value)


def _default_wandb_api() -> Any:
    from wandb_migrate.source_reads import default_wandb_api

    return default_wandb_api()
