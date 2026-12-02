"""Verification and audit orchestration for migrated project bundles.

``verify-project`` runs all surface verifiers for a bundle (runs, artifacts,
lineage, reports, sweeps) and finishes with ``audit`` to produce a single
exact-parity verdict. When a bundle was partitioned during migration,
``verify-project --concurrency N`` verifies the partitions concurrently
across N worker processes, then still runs one unscoped ``verify-runs``
because ``audit`` rejects scoped reports.
"""

from __future__ import annotations

import json
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Callable

from wandb_migrate.audit import EXIT_SERVER_ENFORCED_ONLY
from wandb_migrate.progress import Stopwatch, emit, format_duration, log_scope
from wandb_migrate.artifacts import (
    ArtifactLineageVerifier,
    ArtifactParityVerifier,
)
from wandb_migrate.audit import audit_exact_parity_files
from wandb_migrate.migrate import read_bundle_surfaces
from wandb_migrate.models import CloneSpec, ProjectRef
from wandb_migrate.partitions import read_run_ids_file
from wandb_migrate.redaction import scrub_secrets
from wandb_migrate.reports import ReportParityVerifier
from wandb_migrate.runs import (
    RunParityVerifier,
    run_verification_inputs,
)
from wandb_migrate.sweeps import SweepParityVerifier

RUN_PARTITIONS_DIR = "run_partitions"
PARTITIONS_MANIFEST = "partitions.json"


def _note(message: str) -> None:
    emit(message)


def _print_summary(summary: dict[str, Any]) -> None:
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


def _is_plain_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _partition_report_path(bundle: Path, partition_file: Path) -> Path:
    stem = partition_file.stem
    suffix = stem.removeprefix("partition_") or stem
    return bundle / "target" / f"verification_p{suffix}.json"


def _partition_is_already_verified(
    bundle_root: Path,
    source: ProjectRef,
    target: ProjectRef,
    partition_file: Path,
    report_path: Path,
    *,
    run_ids: tuple[str, ...] | None = None,
) -> bool:
    """Whether a matching scoped report proves every partition run ok."""
    if not report_path.exists():
        return False
    try:
        expected_ids = run_ids or read_run_ids_file(partition_file)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if not isinstance(report, dict):
            return False
        if report.get("surface") != "runs":
            return False
        if report.get("source") != source.model_dump(mode="json"):
            return False
        if report.get("target") != target.model_dump(mode="json"):
            return False
        summary = report.get("summary")
        if not isinstance(summary, dict):
            return False
        expected_count = len(expected_ids)
        expected_counts = {
            "runs_checked": expected_count,
            "runs_selected": expected_count,
            "runs_ok": expected_count,
            "runs_failed": 0,
        }
        if (
            summary.get("ok") is not True
            or summary.get("scoped") is not True
            or summary.get("failed_run_ids") != []
            or any(
                not _is_plain_int(summary.get(key))
                or summary.get(key) != expected
                for key, expected in expected_counts.items()
            )
        ):
            return False
        rows = report.get("runs")
        if not isinstance(rows, list) or len(rows) != expected_count:
            return False
        observed_ids: list[str] = []
        expected_inputs = run_verification_inputs(bundle_root, target, expected_ids)
        if set(expected_inputs) != set(expected_ids):
            return False
        for entry in rows:
            expected = (
                expected_inputs.get(entry.get("id"))
                if isinstance(entry, dict)
                else None
            )
            if (
                not isinstance(entry, dict)
                or not isinstance(entry.get("id"), str)
                or entry.get("ok") is not True
                or entry.get("mismatches") != []
                or expected is None
                or entry.get("target_id") != expected["target_id"]
                or entry.get("verification_input_sha256")
                != expected["verification_input_sha256"]
            ):
                return False
            observed_ids.append(entry["id"])
    except Exception:
        return False
    return len(set(observed_ids)) == expected_count and set(observed_ids) == set(
        expected_ids
    )


def _verify_partition_worker(
    bundle_root_str: str,
    target_path: str,
    partition_file_str: str,
    run_ids: tuple[str, ...],
    report_path_str: str,
    include_internal_keys: bool,
    deep_media: bool,
    history_page_size: int | None = None,
) -> dict[str, Any]:
    """Verify a single partition; module-level for spawn worker execution."""
    bundle_root = Path(bundle_root_str)
    target = ProjectRef.parse(target_path)
    partition_file = Path(partition_file_str)
    report_path = Path(report_path_str)
    stopwatch = Stopwatch()
    # Scoped so every line this partition's verifier emits names it; workers
    # share one stderr and would otherwise interleave anonymously.
    with log_scope(partition_file.stem):
        try:
            report = RunParityVerifier().verify(
                bundle_root=bundle_root,
                target=target,
                strict_run_ids=run_ids,
                out=report_path,
                include_internal_keys=include_internal_keys,
                deep_media=deep_media,
                history_page_size=history_page_size,
            )
            ok = bool(report.get("summary", {}).get("ok"))
            failed_ids = [
                str(item)
                for item in (report.get("summary", {}).get("failed_run_ids") or [])
            ]
            return {
                "partition": partition_file.name,
                "completed": True,
                "ok": ok,
                "failed_run_ids": failed_ids,
                "error": None,
                "seconds": stopwatch.elapsed,
            }
        except Exception as exc:
            return {
                "partition": partition_file.name,
                "completed": False,
                "ok": False,
                "failed_run_ids": [],
                "error": scrub_secrets(str(exc)),
                "seconds": stopwatch.elapsed,
            }


class _CurrentProcessExecutor:
    def __enter__(self) -> _CurrentProcessExecutor:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def submit(self, fn: Callable[..., Any], *args: Any) -> Future[Any]:
        future: Future[Any] = Future()
        try:
            future.set_result(fn(*args))
        except BaseException as exc:
            future.set_exception(exc)
        return future


@dataclass(frozen=True)
class PartitionInfo:
    path: Path
    run_ids: tuple[str, ...]


def _load_partition_plan(bundle: Path, source: ProjectRef) -> list[PartitionInfo] | None:
    plan_dir = bundle / RUN_PARTITIONS_DIR
    manifest_path = plan_dir / PARTITIONS_MANIFEST
    if not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            return None
        planned = manifest.get("source")
        if not isinstance(planned, dict):
            return None
        planned_path = f"{planned.get('entity')}/{planned.get('project')}"
        if planned_path != source.path:
            return None
        entries = manifest.get("partitions", [])
        if not isinstance(entries, list):
            return None
        partitions: list[PartitionInfo] = []
        for entry in entries:
            name = entry.get("file") if isinstance(entry, dict) else None
            if not isinstance(name, str):
                return None
            p_file = plan_dir / name
            if not p_file.exists():
                return None
            run_ids = read_run_ids_file(p_file, reject_duplicates=True)
            partitions.append(PartitionInfo(path=p_file, run_ids=run_ids))
        return partitions
    except Exception:
        return None


@dataclass(frozen=True)
class VerifyProjectOptions:
    """Parsed ``verify-project`` arguments."""

    bundle: Path
    target: str | None = None
    concurrency: int = 1
    include_comments: bool = False
    deep_media: bool = False
    include_internal_keys: bool = False
    include_internal_artifact_types: bool = False
    history_page_size: int | None = None
    out: Path | None = None


class ProjectVerifier:
    """Verifies all present surfaces in a bundle against the target project and audits."""

    def __init__(self, options: VerifyProjectOptions) -> None:
        self._options = options

    def verify(self) -> int:
        options = self._options
        bundle = options.bundle
        if not bundle.exists() or not bundle.is_dir():
            _note(f"bundle directory {bundle} does not exist")
            return 2

        spec_path = bundle / "clone_spec.json"
        if not spec_path.exists():
            _note(
                f"bundle {bundle} has no clone_spec.json; "
                "is it a valid wandb-migrate bundle?"
            )
            return 2

        try:
            spec = CloneSpec.model_validate_json(spec_path.read_text(encoding="utf-8"))
        except Exception as exc:
            _note(f"bundle {bundle} clone_spec.json is invalid: {exc}")
            return 2

        target = (
            ProjectRef.parse(options.target) if options.target else spec.target
        )

        surfaces = read_bundle_surfaces(bundle)
        _note(f"verifying bundle {bundle} against target {target.path}")
        stopwatch = Stopwatch()

        if surfaces.runs:
            partitions = _load_partition_plan(bundle, spec.source)
            if partitions:
                self._verify_partitions(partitions, spec.source, target)
            elif options.concurrency > 1:
                _note("note: bundle is unpartitioned; verifying runs in the current process")

            report = RunParityVerifier().verify(
                bundle_root=bundle,
                target=target,
                include_internal_keys=options.include_internal_keys,
                deep_media=options.deep_media,
                history_page_size=options.history_page_size,
            )
            _print_summary(report["summary"])

        if surfaces.artifacts:
            report = ArtifactParityVerifier().verify(
                bundle_root=bundle,
                target=target,
                include_internal_types=options.include_internal_artifact_types,
            )
            _print_summary(report["summary"])

        if surfaces.lineage:
            report = ArtifactLineageVerifier().verify(
                bundle_root=bundle,
                target=target,
            )
            _print_summary(report["summary"])

        if surfaces.reports:
            report = ReportParityVerifier().verify(
                bundle_root=bundle,
                target=target,
                include_comments=options.include_comments,
            )
            _print_summary(report["summary"])

        if surfaces.sweeps:
            report = SweepParityVerifier().verify(
                bundle_root=bundle,
                target=target,
            )
            _print_summary(report["summary"])

        audit = audit_exact_parity_files(bundle_root=bundle, out=options.out)
        _print_summary(audit["summary"])
        _note(f"all verifiers and audit finished in {stopwatch.elapsed_text()}")

        if audit.get("exact"):
            _note("verification complete: audit proves exact parity")
            return 0

        blockers = audit.get("blockers") or []
        actionable = [
            blocker
            for blocker in blockers
            if (blocker.get("remediation") or {}).get("status")
            == "pipeline_actionable"
        ]
        server_enforced = [
            blocker
            for blocker in blockers
            if (blocker.get("remediation") or {}).get("status")
            == "server_enforced"
        ]
        _note(
            f"audit found {len(blockers)} blocker(s): "
            f"{len(actionable)} pipeline-actionable, "
            f"{len(server_enforced)} server-enforced"
        )
        if actionable:
            _note(
                "pipeline-actionable blockers: apply the repair workflows "
                "(docs/troubleshooting.md), then re-run verify-project to re-verify "
                "and re-audit"
            )
        if server_enforced:
            _note(
                "server-enforced blockers (e.g. crashed-state runs, "
                "pre-existing system wandb-history sequences) cannot be fixed "
                "by the pipeline — see docs/limitations.md"
            )
        if server_enforced and not actionable:
            _note(
                "verification complete: every migratable surface landed and "
                "verified; only server-enforced platform limitations remain, "
                "so there is nothing further to repair (exit code 3: "
                "complete with platform limitations, distinct from 1 = "
                "actionable failure)"
            )
            return EXIT_SERVER_ENFORCED_ONLY
        return 1

    def _verify_partitions(
        self,
        partitions: list[PartitionInfo],
        source: ProjectRef,
        target: ProjectRef,
    ) -> None:
        options = self._options
        bundle = options.bundle
        workers = min(options.concurrency, len(partitions))
        if workers < options.concurrency:
            _note(
                f"capping --concurrency {options.concurrency} at "
                f"{workers} active partition(s)"
            )
        execution = "the current process" if workers == 1 else f"{workers} worker processes"
        _note(
            f"verifying {len(partitions)} partition(s) using {execution} ..."
        )

        to_verify: list[PartitionInfo] = []
        for partition in partitions:
            report_path = _partition_report_path(bundle, partition.path)
            if _partition_is_already_verified(
                bundle, source, target, partition.path, report_path, run_ids=partition.run_ids
            ):
                _note(
                    f"[{partition.path.name}] already verified ok in {report_path.name}; skipping "
                    "(delete the report to force re-verification)"
                )
            else:
                to_verify.append(partition)

        if not to_verify:
            return

        executor = (
            _CurrentProcessExecutor()
            if workers == 1
            else ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"))
        )
        with executor as pool:
            futures = [
                pool.submit(
                    _verify_partition_worker,
                    str(bundle),
                    target.path,
                    str(part.path),
                    part.run_ids,
                    str(_partition_report_path(bundle, part.path)),
                    options.include_internal_keys,
                    options.deep_media,
                    options.history_page_size,
                )
                for part in to_verify
            ]
            for index, future in enumerate(futures, start=1):
                result = future.result()
                _note(
                    f"[{result['partition']}] partition verified in "
                    f"{format_duration(float(result.get('seconds') or 0.0))}; "
                    f"{index}/{len(futures)} partition(s) done"
                )
                if not result["ok"]:
                    error_detail = result["error"] or f"failed run ids: {', '.join(result['failed_run_ids'][:5])}"
                    _note(f"partition {result['partition']} failed verification: {error_detail}")
