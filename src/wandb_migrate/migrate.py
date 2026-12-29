"""One-step project migration: the ``migrate`` command.

``migrate`` chains the canonical pipeline — export every supported surface
from the source project into the bundle, import the target project from the
bundle, then (when ``--verify`` is passed) verify the target against the
bundle and audit for the exact-parity verdict — as native calls into the
same stage classes the individual commands dispatch to. Verification and
audit are off by default; a completing import prints the ``verify-project``
command to run afterwards. Surfaces absent from the source (a project with
no artifacts, no reports, no sweeps) are detected after export and their
import/verify stages are skipped; lineage replay runs only when both runs
and artifacts are present.

Credentials: one process must talk to two instances, so ``migrate`` reads
four dedicated environment variables — ``WANDB_SRC_BASE_URL`` /
``WANDB_SRC_API_KEY`` for source-facing stages and ``WANDB_DST_BASE_URL`` /
``WANDB_DST_API_KEY`` for target-facing stages — and points the standard
``WANDB_BASE_URL`` / ``WANDB_API_KEY`` pair at the right instance around
each stage. Every stage class constructs its API client at call time from
the environment, and ``wandb.init`` (which starts the SDK service process)
is only ever reached by target-facing stages, so the swap is safe. Keys stay
out of argv for the usual reason: the SDK captures argv into
wandb-metadata.json and uploads it to the target server.

Partitioned mode (``--partition-size``) freezes the run set once with the
partition planner, then moves runs partition by partition — export, import,
and (when ``--verify``) scoped verify per partition — optionally pruning each
partition's heavy bundle payloads once verified (``--prune-verified``,
which requires ``--verify``). ``--concurrency N`` feeds partitions dynamically
to at most N worker processes (processes, not threads: credentials live in
process-global ``os.environ``). A fatal failure stops new assignments while
in-flight partitions finish; migrate then reports failed and unattempted
partitions before exiting ahead of the shared stages.

``migrate`` never uses the destructive repair flags. Every underlying stage
is rerun-safe, so the repair story for a halted migrate is: apply the
printed per-stage repair, then re-run the same migrate command. Partitions
already imported (an ``imported_pNNN.json`` marker written after a successful
export/import) are skipped on re-runs without ``--verify``; partitions whose
scoped verify report already proves every selected run ok are skipped on
re-runs with ``--verify``.
"""

from __future__ import annotations

import json
import os
import shlex
import signal
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

from wandb_migrate.audit import EXIT_SERVER_ENFORCED_ONLY
from wandb_migrate.progress import (
    Stopwatch,
    current_log_scope,
    emit,
    format_duration,
    log_scope,
)
from wandb_migrate.artifacts import (
    ArtifactBundleExporter,
    ArtifactBundleImporter,
    ArtifactExportOptions,
    ArtifactImportOptions,
    ArtifactLineageImporter,
    ArtifactLineageVerifier,
    ArtifactParityVerifier,
)
from wandb_migrate import target_precheck
from wandb_migrate.audit import audit_exact_parity_files
from wandb_migrate.bundle_io import atomic_write_json
from wandb_migrate.ledger import JsonlLedger
from wandb_migrate.run_provenance import SOURCE_CREATED_AT, SOURCE_CREATED_AT_MISSING
from wandb_migrate.models import (
    CloneSpec,
    LedgerEvent,
    utc_now_iso,
    LedgerStatus,
    ProductArea,
    ProjectRef,
    Resolution,
)
from wandb_migrate.partitions import (
    PARTITIONS_MANIFEST,
    PartitionPlanOptions,
    RunPartitionPlanner,
    read_run_ids_file,
    run_ids_digest,
)
from wandb_migrate.pressure import (
    RETRYABLE_HTTP_STATUSES,
    ServerPressure,
    server_pressure_from_exception,
)
from wandb_migrate.redaction import scrub_secrets
from wandb_migrate.reports import (
    ReportBundleExporter,
    ReportBundleImporter,
    ReportExportOptions,
    ReportParityVerifier,
)
from wandb_migrate.runs import (
    RunBundleExporter,
    RunBundleImporter,
    RunExportOptions,
    RunParityVerifier,
    RunStateRepairer,
    _replace_runs_command,
    prune_run_payloads,
    run_verification_inputs,
)
from wandb_migrate.sweeps import (
    SweepBundleExporter,
    SweepBundleImporter,
    SweepExportOptions,
    SweepParityVerifier,
)

SOURCE_ENV_VARS = ("WANDB_SRC_BASE_URL", "WANDB_SRC_API_KEY")
TARGET_ENV_VARS = ("WANDB_DST_BASE_URL", "WANDB_DST_API_KEY")
MIGRATE_ENV_VARS = SOURCE_ENV_VARS + TARGET_ENV_VARS

# Bundle subdirectory holding partitions.json and partition_NNN.txt files,
# matching the documented plan-run-partitions --out convention.
RUN_PARTITIONS_DIR = "run_partitions"

PARTITION_PRESSURE_MAX_RETRIES = 3
PARTITION_PRESSURE_MAX_DELAY_SECONDS = 300.0
PARTITION_RECOVERY_SUCCESSES = 2
_RATE_LIMIT_OPERATOR_HINT = (
    "Rate limit detected: if you control the affected W&B instance, raising its "
    "rate limit may restore throughput faster; automatic backoff and safe-stop "
    "handling remain active."
)


def _with_rate_limit_operator_hint(message: str, http_status: int | None) -> str:
    """Add actionable operator guidance only for an actual rate-limit response."""
    if http_status != 429 or _RATE_LIMIT_OPERATOR_HINT in message:
        return message
    return f"{message}; {_RATE_LIMIT_OPERATOR_HINT}"


@dataclass(frozen=True)
class MigrateOptions:
    """Parsed ``migrate`` arguments; picklable so partition workers can carry it."""

    source: str
    target: str
    bundle: Path
    resolution: str = Resolution.FORENSIC.value
    partition_size: int | None = None
    concurrency: int = 1
    prune_verified: bool = False
    include_comments: bool = False
    clear_time_filters: bool = False
    skip_errors: bool = False
    allow_ephemeral_import_run: bool = False
    run_filters: dict[str, Any] | None = None
    verify: bool = False
    # None means "leave the exporter's own default alone". Carried as a field
    # rather than an environment variable because it is an export option like
    # `resolution`, not a knob the SDK reads.
    history_page_size: int | None = None
    run_files: str = "code"
    # SDK replay unless the operator opts into native Parquet history import.
    history_import: str = "relog"
    dry_run: bool = False


@dataclass(frozen=True)
class BundleSurfaces:
    """Record counts per exported surface, read back out of the bundle."""

    runs: int
    artifacts: int
    reports: int
    sweeps: int

    @property
    def lineage(self) -> bool:
        # Lineage edges are per-run used/logged artifact refs; replaying them
        # needs both surfaces on the target.
        return self.runs > 0 and self.artifacts > 0


@dataclass(frozen=True)
class FrozenPartition:
    """Validated partition membership carried unchanged through every stage."""

    path: Path
    run_ids: tuple[str, ...]


class StageFailure(RuntimeError):
    """A pipeline stage failed; carries the stage name and its repair."""

    def __init__(
        self,
        *,
        stage: str,
        detail: str,
        repair: str,
        partition: str | None = None,
        http_status: int | None = None,
        retry_after: float | None = None,
        automatic_retry_safe: bool = False,
    ) -> None:
        detail = _with_rate_limit_operator_hint(detail, http_status)
        self.stage = stage
        self.detail = detail
        self.repair = repair
        self.partition = partition
        self.http_status = http_status
        self.retry_after = retry_after
        self.automatic_retry_safe = automatic_retry_safe
        scope = f" [{partition}]" if partition else ""
        super().__init__(f"stage {stage}{scope} failed: {detail}")


def missing_migrate_env_vars() -> list[str]:
    return [name for name in MIGRATE_ENV_VARS if not os.environ.get(name)]


def read_bundle_surfaces(
    bundle: Path, *, runs_override: int | None = None
) -> BundleSurfaces:
    """Count exported records per surface.

    ``runs_override`` carries the partition plan's total in partitioned mode,
    where surfaces are detected before any partition has been exported.
    """
    runs = (
        runs_override
        if runs_override is not None
        else _count_jsonl_records(bundle / "runs" / "index.jsonl")
    )
    return BundleSurfaces(
        runs=runs,
        artifacts=_count_jsonl_records(bundle / "artifacts" / "index.jsonl"),
        reports=_count_jsonl_records(bundle / "reports" / "reports.jsonl"),
        sweeps=_count_jsonl_records(bundle / "sweeps" / "index.jsonl"),
    )


def _count_jsonl_records(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(
        1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    )


def _note(message: str) -> None:
    emit(message)


def _print_summary(summary: dict[str, Any]) -> None:
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


def _credential_pair(role: str) -> tuple[str, str]:
    names = SOURCE_ENV_VARS if role == "source" else TARGET_ENV_VARS
    return os.environ[names[0]], os.environ[names[1]]


@contextmanager
def _stage_credentials(role: str | None) -> Iterator[None]:
    """Point WANDB_BASE_URL / WANDB_API_KEY at the stage's instance.

    The stage classes construct their W&B clients from the environment at
    call time, so setting the pair around the call is exactly the documented
    credential-switch pattern, applied per stage. The previous values are
    restored afterwards so a failure mid-pipeline never leaves the shell's
    own pair silently repointed.
    """
    if role is None:
        yield
        return
    base_url, api_key = _credential_pair(role)
    saved = {name: os.environ.get(name) for name in ("WANDB_BASE_URL", "WANDB_API_KEY")}
    os.environ["WANDB_BASE_URL"] = base_url
    os.environ["WANDB_API_KEY"] = api_key
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


_ROLE_LABELS = {
    "source": "source credentials",
    "target": "target credentials",
    None: "local only",
}


#: Every completed or failed stage of this process, in order: (stage name,
#: partition or None, seconds). The orchestrator folds it into the end-of-run
#: timing summary. Partition workers are separate processes, so their stage
#: timings travel back inside the worker result instead.
_STAGE_TIMINGS: list[tuple[str, str | None, float]] = []


def _record_stage_timing(name: str, partition: str | None, seconds: float) -> None:
    _STAGE_TIMINGS.append((name, partition, seconds))


def _record_unpartitioned_stage_timing(
    name: str, partition: str | None, seconds: float
) -> None:
    """Record a stage run outside any partition.

    Partition stages are recorded by the partition queue from each worker's
    result instead — that is the only place that sees them when workers are
    separate processes, and recording here as well would double count them
    when the queue runs in the current process.
    """
    if partition is None:
        _record_stage_timing(name, None, seconds)


def stage_timing_summary(
    timings: Iterable[tuple[str, str | None, float]] | None = None,
) -> list[dict[str, Any]]:
    """Aggregate stage timings by stage name, preserving first-seen order."""
    rows: dict[str, dict[str, Any]] = {}
    for name, partition, seconds in (_STAGE_TIMINGS if timings is None else timings):
        row = rows.setdefault(
            name, {"stage": name, "runs": 0, "partitions": 0, "seconds": 0.0}
        )
        row["runs"] += 1
        if partition:
            row["partitions"] += 1
        row["seconds"] += seconds
    return list(rows.values())


def _run_stage(
    *,
    name: str,
    role: str | None,
    repair: str,
    fn: Callable[[], Any],
    partition: str | None = None,
    automatic_retry_safe: bool = False,
) -> Any:
    """Run one stage under its credentials; wrap any error as StageFailure."""
    # The partition is already the line's scope prefix when this stage runs
    # inside a partition worker, so the banner names it only when it is not.
    already_scoped = bool(partition) and current_log_scope() == Path(partition).stem
    scope = f" [{partition}]" if partition and not already_scoped else ""
    _note(f"=== {name}{scope} ({_ROLE_LABELS[role]})")
    stopwatch = Stopwatch()
    try:
        with _stage_credentials(role):
            result = fn()
    except StageFailure:
        _record_unpartitioned_stage_timing(name, partition, stopwatch.elapsed)
        _note(f"=== {name}{scope} failed after {stopwatch.elapsed_text()}")
        raise
    except Exception as exc:
        _record_unpartitioned_stage_timing(name, partition, stopwatch.elapsed)
        _note(f"=== {name}{scope} failed after {stopwatch.elapsed_text()}")
        pressure = server_pressure_from_exception(exc)
        raise StageFailure(
            stage=name,
            detail=scrub_secrets(str(exc)),
            repair=repair,
            partition=partition,
            http_status=pressure.status_code if pressure else None,
            retry_after=pressure.retry_after if pressure else None,
            automatic_retry_safe=automatic_retry_safe,
        ) from exc
    _record_unpartitioned_stage_timing(name, partition, stopwatch.elapsed)
    _note(f"=== {name}{scope} done in {stopwatch.elapsed_text()}")
    return result


def _source_ref(options: MigrateOptions) -> ProjectRef:
    return ProjectRef.parse(options.source)


def _target_ref(options: MigrateOptions) -> ProjectRef:
    return ProjectRef.parse(options.target)


_RERUN_MIGRATE = (
    "then re-run the same migrate command: every stage is rerun-safe, "
    "already-landed work converges or is skipped, and imported or verified "
    "partitions are not re-exported"
)


def _repair_check_source(what: str) -> str:
    return (
        f"check {what} and the source credentials "
        f"(WANDB_SRC_BASE_URL / WANDB_SRC_API_KEY), {_RERUN_MIGRATE}"
    )


def _repair_import_runs(
    options: MigrateOptions,
    failed_ids: tuple[str, ...] = (),
    *,
    nondestructive_ids: tuple[str, ...] = (),
) -> str:
    failed_ids = tuple(dict.fromkeys(failed_ids))
    nondestructive_ids = tuple(dict.fromkeys(nondestructive_ids))
    nondestructive_preview = ", ".join(nondestructive_ids[:20])
    if len(nondestructive_ids) > 20:
        nondestructive_preview += " ..."
    if not failed_ids:
        if nondestructive_ids:
            return (
                f"run ids {nondestructive_preview} failed before a target write was "
                "attempted, so do not delete target runs; follow the per-run "
                "error above (including re-exporting pruned or invalid bundle "
                f"payloads), {_RERUN_MIGRATE}"
            )
        return (
            "no concrete per-run failure ids were produced, so do not delete "
            f"target runs; fix the import setup or stage error above, {_RERUN_MIGRATE}"
        )
    command = _replace_runs_command(
        options.bundle,
        failed_ids,
        prefix=("uv", "run", "wandb-migrate"),
    )
    repair = (
        "failed run ids are on stderr and in the bundle ledger "
        f"({options.bundle}/ledgers/runs/error.jsonl). Repair them with "
        f"`{command}` (deletes those target runs "
        f"and re-creates them under repair ids), {_RERUN_MIGRATE}"
    )
    if nondestructive_ids:
        repair += (
            f". Do not delete {nondestructive_preview}: those failures happened "
            "before a target write was attempted; follow their per-run errors instead"
        )
    return repair


def _repair_export_runs(options: MigrateOptions, partition: str | None) -> str:
    scope = (
        f"--run-ids-file {options.bundle / RUN_PARTITIONS_DIR / partition}"
        if partition
        else "--run-id <failed-id> [--run-id ...]"
    )
    return (
        "these runs are absent from the bundle, so importing them would fail "
        "the same way — the repair is a re-export, never "
        "--replace-existing-runs, which deletes target runs and cannot "
        "recover a source read. Failed run ids are on stderr and in the "
        f"bundle ledger ({options.bundle}/ledgers/runs/error.jsonl). Re-export "
        f"them with `uv run wandb-migrate export-runs {options.source} "
        f"{options.target} --out {options.bundle} {scope}` (a scoped export "
        "merges into the existing index and leaves already-exported runs "
        "alone). If the errors are source-read timeouts, raise "
        "--source-http-timeout and --export-retry-seconds first, "
        f"{_RERUN_MIGRATE}"
    )


def _repair_verify_runs(
    options: MigrateOptions,
    partition: str | None,
    failed_ids: tuple[str, ...] = (),
    *,
    run_ids_file: Path | None = None,
    out: Path | None = None,
    run_results: list[dict[str, Any]] | None = None,
) -> str:
    if partition:
        partition_file = run_ids_file or (options.bundle / "run_partitions" / partition)
        report_path = out or _partition_report_path(options.bundle, partition_file)
        verify_cmd = shlex.join([
            "uv",
            "run",
            "wandb-migrate",
            "verify-runs",
            f"--run-ids-file={partition_file}",
            f"--out={report_path}",
            "--",
            str(options.bundle),
        ])
    else:
        verify_cmd = shlex.join([
            "uv",
            "run",
            "wandb-migrate",
            "verify-runs",
            "--",
            str(options.bundle),
        ])

    provenance_only = {
        str(row["id"])
        for row in (run_results or [])
        if row.get("ok") is False
        and row.get("mismatches") == [SOURCE_CREATED_AT_MISSING]
    }
    provenance_ids = tuple(run_id for run_id in failed_ids if run_id in provenance_only)
    provenance_hint = ""
    if provenance_ids:
        preview = ", ".join(provenance_ids[:20])
        if len(provenance_ids) > 20:
            preview += " ..."
        provenance_hint = (
            f"run(s) {preview} are missing only config.{SOURCE_CREATED_AT}; "
            "older imports may lack this field. Keep these runs: do not delete "
            "and recreate them to add metadata. No automatic backfill is performed. "
            "If needed, update that config field in place using each report row's "
            "expected_source_created_at value and target_id. "
        )
        failed_ids = tuple(run_id for run_id in failed_ids if run_id not in provenance_only)
        if not failed_ids:
            return provenance_hint + (
                f"Re-verify with `{verify_cmd}`; verification remains failed "
                "until the missing metadata is supplied."
            )

    reverify_hint = provenance_hint + (
        "target backend materialization may still be in flight: re-verify with "
        f"`{verify_cmd}` (or raise --verify-settle-seconds). "
        "If verification persistently fails, "
    )

    if not failed_ids:
        return (
            reverify_hint
            + "inspect the verification report for the failed run ids and "
            f"repair only those runs with import-runs --replace-existing-runs --yes, {_RERUN_MIGRATE}"
        )
    # Keep the command bounded as it was with the summary's 100-ID preview,
    # but apply the limit after excluding metadata-only failures.
    repair_ids = failed_ids[:100]
    if len(failed_ids) > len(repair_ids):
        reverify_hint += (
            "the command below targets the first 100 runs with other mismatches; "
            "use the full report for remaining failures. "
        )
    command = _replace_runs_command(
        options.bundle,
        repair_ids,
        prefix=("uv", "run", "wandb-migrate"),
    )
    return (
        reverify_hint
        + f"re-import the flagged run(s) with `{command}` (deletes those target "
        "runs and re-creates them "
        f"under repair ids), {_RERUN_MIGRATE}"
    ) + (
        ""
        if partition is None
        else " — the repaired partition re-verifies on the next pass"
    )


def _pressure_from_error_rows(rows: list[dict[str, Any]]) -> ServerPressure | None:
    """Collapse per-run errors into one partition pressure signal."""
    retryable = [
        row for row in rows if row.get("http_status") in RETRYABLE_HTTP_STATUSES
    ]
    if not retryable:
        return None
    retry_after_values: list[float] = []
    for row in retryable:
        if row.get("retry_after") is None:
            continue
        try:
            retry_after_values.append(float(row["retry_after"]))
        except (TypeError, ValueError):
            continue
    return ServerPressure(
        status_code=int(retryable[0]["http_status"]),
        retry_after=max(retry_after_values) if retry_after_values else None,
    )


# ---------------------------------------------------------------------------
# Export stages (source credentials).
# ---------------------------------------------------------------------------


def _selected_run_ids(
    run_ids_file: Path | None, run_ids: tuple[str, ...] | None
) -> tuple[str, ...]:
    if run_ids is not None:
        return run_ids
    return read_run_ids_file(run_ids_file) if run_ids_file else ()


def _export_runs_stage(
    options: MigrateOptions,
    *,
    run_ids_file: Path | None = None,
    run_ids: tuple[str, ...] | None = None,
) -> None:
    partition = run_ids_file.name if run_ids_file else None
    spec = CloneSpec.default(
        source=_source_ref(options),
        target=_target_ref(options),
        resolution=Resolution(options.resolution),
        areas=[ProductArea.RUNS],
    )

    def _do() -> Any:
        selected_run_ids = _selected_run_ids(run_ids_file, run_ids)
        export_options: dict[str, Any] = {
            "run_ids": selected_run_ids,
            "stop_on_server_pressure": True,
        }
        if options.history_page_size is not None:
            export_options["page_size"] = options.history_page_size
        export_options["run_files"] = options.run_files
        export_options["history_import"] = options.history_import
        exporter = RunBundleExporter()
        result = exporter.export(
            spec=spec,
            bundle_root=options.bundle,
            options=RunExportOptions(**export_options),
        )
        errors = list(getattr(exporter, "errors", ()))
        pressure = _pressure_from_error_rows(errors)
        if pressure is not None:
            affected = [
                str(row.get("id"))
                for row in errors
                if row.get("http_status") in RETRYABLE_HTTP_STATUSES
            ]
            raise StageFailure(
                stage="export-runs",
                detail=(
                    f"HTTP {pressure.status_code} server pressure affected "
                    f"{len(affected)} run(s): {', '.join(affected[:10])}"
                ),
                repair=_repair_check_source("the export error above"),
                partition=partition,
                http_status=pressure.status_code,
                retry_after=pressure.retry_after,
                automatic_retry_safe=True,
            )
        # A partial export must fail here, not silently hand an incomplete
        # bundle to import-runs: the exporter drops each failed run's index
        # record, so the gap would resurface one stage later as a strict
        # --run-ids-file mismatch carrying the wrong (and destructive) repair.
        if errors:
            failed_ids = [str(row.get("id")) for row in errors]
            preview = ", ".join(failed_ids[:10]) + (
                " ..." if len(failed_ids) > 10 else ""
            )
            raise StageFailure(
                stage="export-runs",
                detail=f"{len(failed_ids)} run(s) failed to export: {preview}",
                repair=_repair_export_runs(options, partition),
                partition=partition,
            )
        return result

    _run_stage(
        name="export-runs",
        role="source",
        partition=partition,
        # Stage-level repair covers a *raised* export error (listing failure,
        # credentials); the partial-export StageFailure above carries its own.
        repair=_repair_check_source("the export error above"),
        fn=_do,
        automatic_retry_safe=True,
    )


def _export_artifacts_stage(options: MigrateOptions) -> None:
    spec = CloneSpec.default(
        source=_source_ref(options),
        target=_target_ref(options),
        resolution=Resolution.FORENSIC,
        areas=[ProductArea.ARTIFACTS],
    )
    _run_stage(
        name="export-artifacts",
        role="source",
        repair=_repair_check_source(
            "the export error above (re-runs reuse already-staged bytes)"
        ),
        fn=lambda: ArtifactBundleExporter().export(
            spec=spec,
            bundle_root=options.bundle,
            options=ArtifactExportOptions(skip_errors=options.skip_errors),
        ),
        automatic_retry_safe=True,
    )


def _export_reports_stage(options: MigrateOptions) -> None:
    spec = CloneSpec.default(
        source=_source_ref(options),
        target=_target_ref(options),
        resolution=Resolution.FORENSIC,
        areas=[ProductArea.REPORTS],
    )
    _run_stage(
        name="export-reports",
        role="source",
        repair=_repair_check_source("the export error above"),
        fn=lambda: ReportBundleExporter().export(
            spec=spec, bundle_root=options.bundle, options=ReportExportOptions()
        ),
        automatic_retry_safe=True,
    )


def _export_sweeps_stage(options: MigrateOptions) -> None:
    spec = CloneSpec.default(
        source=_source_ref(options),
        target=_target_ref(options),
        resolution=Resolution.FORENSIC,
        areas=[ProductArea.SWEEPS],
    )
    _run_stage(
        name="export-sweeps",
        role="source",
        repair=_repair_check_source("the export error above"),
        fn=lambda: SweepBundleExporter().export(
            spec=spec, bundle_root=options.bundle, options=SweepExportOptions()
        ),
        automatic_retry_safe=True,
    )


# ---------------------------------------------------------------------------
# Import stages (target credentials). ``apply`` follows --dry-run.
# ---------------------------------------------------------------------------


def _import_sweeps_stage(options: MigrateOptions, *, pass_label: str) -> None:
    _run_stage(
        name=f"import-sweeps ({pass_label})",
        role="target",
        repair=f"import-sweeps is idempotent (mapped sweeps are not recreated), so fix the error above, {_RERUN_MIGRATE}",
        fn=lambda: print(
            SweepBundleImporter().import_bundle(
                bundle_root=options.bundle,
                target=_target_ref(options),
                apply=not options.dry_run,
            ),
            flush=True,
        ),
    )


def _precheck_partition_target_stage(options: MigrateOptions) -> None:
    """Create or check the target once before concurrent imports start."""

    _run_stage(
        name="precheck-target-project",
        role="target",
        repair=(
            "ensure the target entity exists and these credentials can create "
            f"or access {_target_ref(options).path}, then {_RERUN_MIGRATE}"
        ),
        fn=lambda: target_precheck.ensure_target_project(_target_ref(options)),
    )


def _import_runs_stage(
    options: MigrateOptions,
    *,
    run_ids_file: Path | None = None,
    run_ids: tuple[str, ...] | None = None,
) -> None:
    partition = run_ids_file.name if run_ids_file else None
    repair = _repair_import_runs(options)

    def _do() -> None:
        importer = RunBundleImporter()
        mapping = importer.import_bundle(
            bundle_root=options.bundle,
            target=_target_ref(options),
            apply=not options.dry_run,
            strict_run_ids=_selected_run_ids(run_ids_file, run_ids),
            stop_on_server_pressure=run_ids_file is not None,
            history_import=options.history_import,
        )
        print(mapping, flush=True)
        if importer.errors:
            failed_ids = [str(error.get("id")) for error in importer.errors]
            destructive_ids = [
                str(error.get("id"))
                for error in importer.errors
                if error.get("destructive_repair_required") is True
            ]
            nondestructive_ids = [
                str(error.get("id"))
                for error in importer.errors
                if error.get("destructive_repair_required") is not True
            ]
            pressure = _pressure_from_error_rows(importer.errors)
            ambiguous = any(
                error.get("ambiguous_server_pressure") is True
                for error in importer.errors
            )
            preview = ", ".join(failed_ids[:10]) + (
                " ..." if len(failed_ids) > 10 else ""
            )
            detail = f"{len(failed_ids)} run(s) failed to import: {preview}"
            if ambiguous:
                detail += (
                    "; the target may have partially accepted the affected run "
                    "write(s), so inspect the target before repairing them"
                )
            raise StageFailure(
                stage="import-runs",
                detail=detail,
                repair=_repair_import_runs(
                    options,
                    tuple(destructive_ids),
                    nondestructive_ids=tuple(nondestructive_ids),
                ),
                partition=partition,
                http_status=pressure.status_code if pressure else None,
                retry_after=pressure.retry_after if pressure else None,
                # A real import can fail after the target accepted some
                # writes, so only the write-free dry-run preview is safe to
                # replay automatically.
                automatic_retry_safe=options.dry_run,
            )

    _run_stage(
        name="import-runs", role="target", partition=partition, repair=repair, fn=_do
    )


def _import_artifacts_stage(options: MigrateOptions) -> None:
    repair = (
        "import-artifacts is idempotent (already-imported refs are "
        "skipped, staged bytes are reused), so fix the error above, "
        f"{_RERUN_MIGRATE}"
    )

    def _do() -> None:
        importer = ArtifactBundleImporter()
        mapping = importer.import_bundle(
            bundle_root=options.bundle,
            target=_target_ref(options),
            apply=not options.dry_run,
            options=ArtifactImportOptions(
                allow_ephemeral_import_run=options.allow_ephemeral_import_run
            ),
        )
        print(mapping, flush=True)
        if importer.errors:
            refs = [str(error.get("source_ref")) for error in importer.errors]
            preview = ", ".join(refs[:10]) + (" ..." if len(refs) > 10 else "")
            raise StageFailure(
                stage="import-artifacts",
                detail=f"{len(refs)} artifact version(s) failed to import: {preview}",
                repair=repair,
                automatic_retry_safe=False,
            )

    _run_stage(
        name="import-artifacts",
        role="target",
        repair=repair,
        fn=_do,
    )


def _import_lineage_stage(options: MigrateOptions) -> None:
    repair = (
        f"preview the gap with `uv run wandb-migrate import-lineage "
        f"{options.bundle} --dry-run` (it names refs missing local bytes; "
        f"re-run export-artifacts scoped to those refs to stage them), "
        f"{_RERUN_MIGRATE}"
    )

    def _do() -> None:
        report = ArtifactLineageImporter().import_bundle(
            bundle_root=options.bundle,
            target=_target_ref(options),
            apply=not options.dry_run,
        )
        summary = report["summary"]
        _print_summary(summary)
        # A preview against a not-yet-written target is expected to find
        # gaps; only an applying pass gates the pipeline on its outcome.
        if not options.dry_run and not summary.get("ok"):
            raise StageFailure(
                stage="import-lineage",
                detail="some lineage edges failed to replay (see the summary above)",
                repair=repair,
            )

    _run_stage(name="import-lineage", role="target", repair=repair, fn=_do)


def _import_reports_stage(options: MigrateOptions) -> None:
    _run_stage(
        name="import-reports",
        role="target",
        repair=(
            "import-reports is idempotent (a mapped report updates the same "
            f"target view), so fix the error above, {_RERUN_MIGRATE}"
        ),
        fn=lambda: print(
            ReportBundleImporter().import_bundle(
                bundle_root=options.bundle,
                target=_target_ref(options),
                apply=not options.dry_run,
                include_comments=options.include_comments,
                clear_time_filters=options.clear_time_filters,
            ),
            flush=True,
        ),
    )


def _repair_run_states_stage(options: MigrateOptions) -> None:
    repair = (
        f"repair-run-states retries unsettled repairs on re-run, so "
        f"{_RERUN_MIGRATE}"
    )

    def _do() -> None:
        report = RunStateRepairer().repair(
            bundle_root=options.bundle,
            target=_target_ref(options),
            apply=True,
        )
        summary = report["summary"]
        _print_summary(summary)
        if not summary.get("ok"):
            raise StageFailure(
                stage="repair-run-states",
                detail="some run-state repairs did not settle (see the summary above)",
                repair=repair,
            )

    _run_stage(name="repair-run-states", role="target", repair=repair, fn=_do)


# ---------------------------------------------------------------------------
# Verify stages (target credentials, read-only) and audit (local).
# ---------------------------------------------------------------------------


def _require_ok(
    *,
    name: str,
    summary: dict[str, Any],
    repair: str,
    failed_key: str | None = None,
    partition: str | None = None,
) -> None:
    _print_summary(summary)
    if summary.get("ok"):
        return
    failed_ids = [str(item) for item in (summary.get(failed_key) or [])] if failed_key else []
    detail = (
        "verification failed for: "
        + ", ".join(failed_ids[:10])
        + (" ..." if len(failed_ids) > 10 else "")
        if failed_ids
        else "verification failed (see the summary above and the report file)"
    )
    raise StageFailure(stage=name, detail=detail, repair=repair, partition=partition)


def _verify_runs_stage(
    options: MigrateOptions,
    *,
    run_ids_file: Path | None = None,
    run_ids: tuple[str, ...] | None = None,
    out: Path | None = None,
) -> None:
    partition = run_ids_file.name if run_ids_file else None
    repair = _repair_verify_runs(
        options,
        partition,
        run_ids_file=run_ids_file,
        out=out,
    )

    def _do() -> None:
        report = RunParityVerifier().verify(
            bundle_root=options.bundle,
            target=_target_ref(options),
            out=out,
            strict_run_ids=_selected_run_ids(run_ids_file, run_ids),
            history_page_size=options.history_page_size,
        )
        # The summary lists at most 100 IDs. Classify all failed rows so a
        # later history/config failure cannot hide behind missing provenance.
        failed_ids = tuple(dict.fromkeys([
            str(row["id"]) for row in report.get("runs", []) if row.get("ok") is False
        ] + [str(item) for item in (report["summary"].get("failed_run_ids") or [])]))
        _require_ok(
            name="verify-runs",
            summary=report["summary"],
            repair=_repair_verify_runs(
                options,
                partition,
                failed_ids,
                run_ids_file=run_ids_file,
                out=out,
                run_results=report.get("runs"),
            ),
            failed_key="failed_run_ids",
            partition=partition,
        )

    _run_stage(
        name="verify-runs",
        role="target",
        partition=partition,
        repair=repair,
        fn=_do,
        automatic_retry_safe=True,
    )


def _verify_artifacts_stage(options: MigrateOptions) -> None:
    repair = (
        f"inspect {options.bundle}/target/artifact_verification.json; a "
        f"migrate re-run re-imports missing refs idempotently. For a "
        "tombstoned or wrong-version target sequence see import-artifacts "
        "--replace-target-sequence in docs/commands.md (destructive; not "
        "emitted by migrate)"
    )
    _run_stage(
        name="verify-artifacts",
        role="target",
        repair=repair,
        fn=lambda: _require_ok(
            name="verify-artifacts",
            summary=ArtifactParityVerifier().verify(
                bundle_root=options.bundle, target=_target_ref(options)
            )["summary"],
            repair=repair,
        ),
        automatic_retry_safe=True,
    )


def _verify_lineage_stage(options: MigrateOptions) -> None:
    repair = (
        "re-run import-lineage after confirming runs and artifacts imported "
        f"(a migrate re-run does both in order), {_RERUN_MIGRATE}"
    )
    _run_stage(
        name="verify-lineage",
        role="target",
        repair=repair,
        fn=lambda: _require_ok(
            name="verify-lineage",
            summary=ArtifactLineageVerifier().verify(
                bundle_root=options.bundle, target=_target_ref(options)
            )["summary"],
            repair=repair,
        ),
        automatic_retry_safe=True,
    )


def _verify_reports_stage(options: MigrateOptions) -> None:
    repair = (
        f"inspect {options.bundle}/target/report_verification.json; "
        "import-reports re-imports a mapped report into the same target "
        f"view, so fix the cause (see docs/troubleshooting.md), {_RERUN_MIGRATE}"
    )
    _run_stage(
        name="verify-reports",
        role="target",
        repair=repair,
        fn=lambda: _require_ok(
            name="verify-reports",
            summary=ReportParityVerifier().verify(
                bundle_root=options.bundle,
                target=_target_ref(options),
                include_comments=options.include_comments,
            )["summary"],
            repair=repair,
            failed_key="failed_report_ids",
        ),
        automatic_retry_safe=True,
    )


def _verify_sweeps_stage(options: MigrateOptions) -> None:
    repair = (
        "members not imported yet only need a migrate re-run. Members "
        "attached as prior runs need the destructive recreate cycle: "
        f"`uv run wandb-migrate import-sweeps {options.bundle} --recreate "
        f"--yes --sweep-id <id>` (deletes that target sweep AND its member "
        f"runs), then `uv run wandb-migrate import-runs {options.bundle} "
        f"--sweep <id>`, then `uv run wandb-migrate import-sweeps "
        f"{options.bundle}` — workflow d in AGENTS.md"
    )
    _run_stage(
        name="verify-sweeps",
        role="target",
        repair=repair,
        fn=lambda: _require_ok(
            name="verify-sweeps",
            summary=SweepParityVerifier().verify(
                bundle_root=options.bundle, target=_target_ref(options)
            )["summary"],
            repair=repair,
            failed_key="failed_sweep_ids",
        ),
        automatic_retry_safe=True,
    )


def _audit_stage(options: MigrateOptions) -> dict[str, Any]:
    def _do() -> dict[str, Any]:
        audit = audit_exact_parity_files(bundle_root=options.bundle)
        _print_summary(audit["summary"])
        return audit

    return _run_stage(
        name="audit",
        role=None,
        repair=f"audit only reads the verifier reports; fix the error above, {_RERUN_MIGRATE}",
        fn=_do,
    )


# ---------------------------------------------------------------------------
# Partitioned run phase. Module-level so spawn workers can import it.
# ---------------------------------------------------------------------------

_PARTITION_PLAN_REPAIR = "use a fresh --out bundle directory and create a new plan"


def _invalid_partition_plan(detail: str) -> StageFailure:
    return StageFailure(
        stage="plan-run-partitions",
        detail=detail,
        repair=_PARTITION_PLAN_REPAIR,
    )


def _require_valid_partition_plan(condition: bool, detail: str) -> None:
    if not condition:
        raise _invalid_partition_plan(detail)


def _is_plain_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _partition_report_path(bundle: Path, partition_file: Path) -> Path:
    stem = partition_file.stem
    suffix = stem.removeprefix("partition_") or stem
    return bundle / "target" / f"verification_p{suffix}.json"


def _partition_imported_path(bundle: Path, partition_file: Path) -> Path:
    stem = partition_file.stem
    suffix = stem.removeprefix("partition_") or stem
    return bundle / "target" / f"imported_p{suffix}.json"


def _verify_project_followup(options: MigrateOptions) -> str:
    """Suggested standalone verify command matching this migrate invocation."""
    flags: list[str] = []
    if options.concurrency > 1:
        flags.append(f"--concurrency {options.concurrency}")
    if options.include_comments:
        flags.append("--include-comments")
    extra = f" {' '.join(flags)}" if flags else ""
    return f"uv run wandb-migrate verify-project {options.bundle}{extra}"


def _note_verification_skipped(options: MigrateOptions) -> None:
    _note(
        "migration complete: data exported and imported (verification skipped). "
        f"To verify this project, run: {_verify_project_followup(options)}"
    )


def _partition_already_verified(
    options: MigrateOptions,
    partition_file: Path,
    report_path: Path,
    *,
    run_ids: tuple[str, ...] | None = None,
) -> bool:
    """Whether a matching scoped report proves every partition run ok."""
    if not report_path.exists():
        return False
    try:
        expected_ids = _selected_run_ids(partition_file, run_ids)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if not isinstance(report, dict):
            return False
        if report.get("surface") != "runs":
            return False
        if report.get("source") != _source_ref(options).model_dump(mode="json"):
            return False
        if report.get("target") != _target_ref(options).model_dump(mode="json"):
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
        expected_inputs = run_verification_inputs(
            options.bundle, _target_ref(options), expected_ids
        )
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


def _write_partition_imported_marker(
    options: MigrateOptions,
    partition_file: Path,
    *,
    run_ids: tuple[str, ...] | None = None,
    timings: dict[str, float] | None = None,
) -> None:
    """Record that this partition's export/import completed (no verify proof).

    ``timings`` (stage name -> seconds) is recorded alongside so the per
    partition export/import durations survive the terminal; the resume check
    ignores it.
    """
    expected_ids = _selected_run_ids(partition_file, run_ids)
    payload: dict[str, Any] = {
        "source": _source_ref(options).model_dump(mode="json"),
        "target": _target_ref(options).model_dump(mode="json"),
        "run_ids": list(expected_ids),
        "run_ids_sha256": run_ids_digest(expected_ids),
        "completed_at": utc_now_iso(),
    }
    if timings:
        payload["stage_seconds"] = {
            name: round(seconds, 3) for name, seconds in timings.items()
        }
    path = _partition_imported_path(options.bundle, partition_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, payload)


def _partition_already_imported(
    options: MigrateOptions,
    partition_file: Path,
    *,
    run_ids: tuple[str, ...] | None = None,
) -> bool:
    """Whether a matching imported marker covers this partition's run ids."""
    path = _partition_imported_path(options.bundle, partition_file)
    if not path.exists():
        return False
    try:
        expected_ids = _selected_run_ids(partition_file, run_ids)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            return False
        if payload.get("source") != _source_ref(options).model_dump(mode="json"):
            return False
        if payload.get("target") != _target_ref(options).model_dump(mode="json"):
            return False
        observed = payload.get("run_ids")
        if not isinstance(observed, list):
            return False
        if set(observed) != set(expected_ids) or len(observed) != len(expected_ids):
            return False
        if payload.get("run_ids_sha256") != run_ids_digest(expected_ids):
            return False
    except Exception:
        return False
    return True


def _run_one_partition(
    options: MigrateOptions,
    partition_file: Path,
    resume_from: str | None = None,
    run_ids: tuple[str, ...] | None = None,
    timings: dict[str, float] | None = None,
) -> bool:
    """Run one partition; return whether this attempt contacted a server.

    Every line emitted while the partition runs is prefixed with its name so
    concurrent workers' output stays attributable. ``timings`` (when given) is
    filled with each stage's seconds, keyed by stage name.
    """
    with log_scope(partition_file.stem):
        return _run_one_partition_scoped(
            options,
            partition_file,
            resume_from=resume_from,
            run_ids=run_ids,
            timings={} if timings is None else timings,
        )


def _timed_partition_stage(
    timings: dict[str, float], name: str, fn: Callable[[], Any]
) -> Any:
    stopwatch = Stopwatch()
    try:
        return fn()
    finally:
        timings[name] = timings.get(name, 0.0) + stopwatch.elapsed


def _run_one_partition_scoped(
    options: MigrateOptions,
    partition_file: Path,
    *,
    resume_from: str | None,
    run_ids: tuple[str, ...] | None,
    timings: dict[str, float],
) -> bool:
    name = partition_file.name
    report_path = _partition_report_path(options.bundle, partition_file)
    if not options.dry_run and _partition_already_verified(
        options, partition_file, report_path, run_ids=run_ids
    ):
        if options.prune_verified:
            _prune_partition_stage(
                options, partition_file, report_path, run_ids=run_ids
            )
        _note(
            f"[{name}] already verified ok in {report_path.name}; skipping "
            "(delete the report to force a re-migration of this partition)"
        )
        return False
    if (
        not options.dry_run
        and not options.verify
        and _partition_already_imported(options, partition_file, run_ids=run_ids)
    ):
        marker = _partition_imported_path(options.bundle, partition_file)
        _note(
            f"[{name}] already imported in {marker.name}; skipping "
            "(delete the imported marker to force a re-migration of this partition)"
        )
        return False
    if resume_from not in {None, "export-runs", "verify-runs"}:
        raise ValueError(f"unsupported partition retry stage: {resume_from}")
    if resume_from != "verify-runs":
        _timed_partition_stage(
            timings,
            "export-runs",
            lambda: _export_runs_stage(
                options, run_ids_file=partition_file, run_ids=run_ids
            ),
        )
        _timed_partition_stage(
            timings,
            "import-runs",
            lambda: _import_runs_stage(
                options, run_ids_file=partition_file, run_ids=run_ids
            ),
        )
        if options.dry_run:
            return True
        if not options.verify:
            _write_partition_imported_marker(
                options, partition_file, run_ids=run_ids, timings=timings
            )
            return True
    if not options.verify:
        return True
    # Verify is read-only. If it sees pressure, retry from verification so an
    # uncertain import is never repeated.
    _timed_partition_stage(
        timings,
        "verify-runs",
        lambda: _verify_runs_stage(
            options,
            run_ids_file=partition_file,
            run_ids=run_ids,
            out=report_path,
        ),
    )
    if options.prune_verified:
        _timed_partition_stage(
            timings,
            "prune-runs",
            lambda: _prune_partition_stage(
                options, partition_file, report_path, run_ids=run_ids
            ),
        )
    return True


def _prune_partition_stage(
    options: MigrateOptions,
    partition_file: Path,
    report_path: Path,
    *,
    run_ids: tuple[str, ...] | None = None,
) -> None:
    def _do() -> None:
        summary = prune_run_payloads(
            options.bundle,
            strict_run_ids=_selected_run_ids(partition_file, run_ids),
            verification_reports=(report_path,),
        )
        _print_summary(summary)

    _run_stage(
        name="prune-runs",
        role=None,
        partition=partition_file.name,
        repair=(
            "pruning is gated on the partition's own verify report, so this "
            f"should only fail on local filesystem problems; fix the error above, {_RERUN_MIGRATE}"
        ),
        fn=_do,
    )


def _partition_worker(
    options: MigrateOptions,
    partition_file_value: str,
    attempt: int,
    resume_from: str | None = None,
    run_ids: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Run one partition and return a pickle-safe result."""
    partition_file = Path(partition_file_value)
    timings: dict[str, float] = {}
    stopwatch = Stopwatch()
    try:
        recovery_eligible = _run_one_partition(
            options,
            partition_file,
            resume_from=resume_from,
            run_ids=run_ids,
            timings=timings,
        )
    except StageFailure as failure:
        failed: dict[str, Any] | None = {
            "partition": failure.partition or partition_file.name,
            "stage": failure.stage,
            "detail": failure.detail,
            "repair": failure.repair,
            "http_status": failure.http_status,
            "retry_after": failure.retry_after,
            "automatic_retry_safe": failure.automatic_retry_safe,
        }
    else:
        failed = None
    return {
        "partition": partition_file.name,
        "attempt": attempt,
        "completed": failed is None,
        "pressure_recovery_eligible": failed is None and recovery_eligible,
        "failed": failed,
        "seconds": stopwatch.elapsed,
        "stage_seconds": timings,
    }


class _CurrentProcessPartitionExecutor:
    """Executor-shaped one-worker path that preserves the current-process default."""

    def __enter__(self) -> _CurrentProcessPartitionExecutor:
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


def _new_partition_executor(
    workers: int,
) -> ProcessPoolExecutor | _CurrentProcessPartitionExecutor:
    """Create the current-process default or isolated spawned workers."""
    if workers == 1:
        return _CurrentProcessPartitionExecutor()
    return ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"))


def _partition_worker_failure_detail(exc: BaseException, pool: Any) -> str:
    """Keep the original error and add best-effort child exit information."""
    detail = scrub_secrets(str(exc)).strip() or type(exc).__name__
    exit_codes = sorted(
        {
            process.exitcode
            for process in (getattr(pool, "_processes", None) or {}).values()
            if getattr(process, "exitcode", None) not in (None, 0)
        }
    )
    if -signal.SIGKILL in exit_codes or 128 + signal.SIGKILL in exit_codes:
        return (
            f"{detail}; a worker exited with SIGKILL (possible out-of-memory "
            "kill or external termination). Retry with lower --concurrency"
        )
    if exit_codes:
        return f"{detail}; worker exit code(s): {', '.join(map(str, exit_codes))}"
    if isinstance(exc, BrokenProcessPool):
        return f"{detail}; check worker exit status and host memory"
    return detail


_KILL_REAP_SECONDS = 1.0


def _abort_partition_executor(
    pool: ProcessPoolExecutor | _CurrentProcessPartitionExecutor,
    futures: Iterable[Future[Any]],
) -> None:
    """Cancel queued work and promptly stop spawned partition workers."""
    for future in futures:
        future.cancel()

    processes = tuple((getattr(pool, "_processes", None) or {}).values())
    manager_thread = getattr(pool, "_executor_manager_thread", None)
    terminate_workers = getattr(pool, "terminate_workers", None)
    if callable(terminate_workers):  # Python 3.14+
        # ProcessPoolExecutor.terminate_workers() clears _processes and sends
        # SIGTERM without joining or escalating to SIGKILL; wait and reap below.
        terminate_workers()
    else:
        shutdown = getattr(pool, "shutdown", None)
        if callable(shutdown):
            shutdown(wait=False, cancel_futures=True)
        else:
            pool.__exit__(None, None, None)
        for process in processes:
            try:
                if process.is_alive():
                    process.terminate()
            except Exception:
                continue
    deadline = time.monotonic() + 1.0
    for process in processes:
        try:
            process.join(max(0.0, deadline - time.monotonic()))
            if process.is_alive() and hasattr(process, "kill"):
                process.kill()
                # SIGKILL is not instantaneous: wait for the process to be
                # reaped, so abort never returns while a worker can still be
                # writing to the target (seen on a loaded CI runner).
                process.join(_KILL_REAP_SECONDS)
        except Exception:
            continue
    # ProcessPoolExecutor's manager thread calls p.join() concurrently on the
    # same SpawnProcess; if it wins os.waitpid() first, Popen.poll() raises
    # ECHILD and returns None (is_alive() == True) until the manager thread
    # writes Popen.returncode. Joining the manager thread closes that race.
    if (
        manager_thread is not None
        and callable(getattr(manager_thread, "is_alive", None))
        and manager_thread.is_alive()
    ):
        manager_thread.join(_KILL_REAP_SECONDS)


def _partition_pressure_delay(failure: dict[str, Any], pressure_count: int) -> float:
    retry_after = failure.get("retry_after")
    if retry_after is not None:
        try:
            return min(
                PARTITION_PRESSURE_MAX_DELAY_SECONDS,
                max(0.0, float(retry_after)),
            )
        except (TypeError, ValueError):
            pass
    return min(PARTITION_PRESSURE_MAX_DELAY_SECONDS, 2.0 ** max(0, pressure_count - 1))


def _record_pressure_retry(
    *,
    options: MigrateOptions,
    failure: dict[str, Any],
    attempt: int,
    delay: float,
    workers_before: int | None = None,
    workers_after: int | None = None,
) -> None:
    partition = failure.get("partition")
    scope = str(partition or "full project")
    stage = str(failure["stage"])
    area = (
        ProductArea.ARTIFACTS
        if stage.endswith(("artifacts", "lineage"))
        else ProductArea.REPORTS
        if stage.endswith("reports")
        else ProductArea.SWEEPS
        if stage.endswith("sweeps")
        else ProductArea.RUNS
    )
    payload = {
        "partition": partition,
        "partition_stage": failure["stage"],
        "attempt": attempt,
        "http_status": failure["http_status"],
        "retry_after": failure.get("retry_after"),
        "delay_seconds": delay,
    }
    if workers_before is not None and workers_after is not None:
        payload.update(
            {"workers_before": workers_before, "workers_after": workers_after}
        )
    try:
        JsonlLedger(options.bundle).append(
            LedgerEvent(
                stage="migrate-partition" if partition else "migrate",
                area=area,
                status=LedgerStatus.RETRY,
                source_id=str(partition or "full-project"),
                error_type="ServerPressure",
                message=(
                    f"HTTP {failure['http_status']} during {failure['stage']}; "
                    f"retry {attempt}/{PARTITION_PRESSURE_MAX_RETRIES}"
                ),
                payload=payload,
            )
        )
    except OSError as exc:
        # Losing diagnostics must not kill unrelated imports that are already
        # in flight. The retry itself remains safe and still proceeds.
        _note(
            f"warning: could not record retry for {scope}: "
            f"{scrub_secrets(str(exc)) or type(exc).__name__}"
        )
    message = (
        f"[{scope}] server pressure at {failure['stage']} "
        f"(HTTP {failure['http_status']}); retry "
        f"{attempt}/{PARTITION_PRESSURE_MAX_RETRIES} after {delay:.1f}s"
    )
    if workers_before is not None and workers_after is not None:
        message += f", reducing active concurrency {workers_before}->{workers_after}"
    _note(_with_rate_limit_operator_hint(message, failure["http_status"]))


def _run_safe_stage_with_pressure_retry(
    options: MigrateOptions, fn: Callable[[], Any]
) -> Any:
    """Retry an unpartitioned export/verify without replaying target writes."""
    retries = 0
    while True:
        try:
            return fn()
        except StageFailure as failure:
            if (
                failure.http_status not in RETRYABLE_HTTP_STATUSES
                or not failure.automatic_retry_safe
            ):
                raise
            if retries >= PARTITION_PRESSURE_MAX_RETRIES:
                raise StageFailure(
                    stage=failure.stage,
                    detail=(
                        f"{failure.detail}; server pressure persisted after "
                        f"{PARTITION_PRESSURE_MAX_RETRIES} automatic retries"
                    ),
                    repair=failure.repair,
                    partition=failure.partition,
                    http_status=failure.http_status,
                    retry_after=failure.retry_after,
                    automatic_retry_safe=True,
                ) from failure
            retries += 1
            failed = {
                "partition": failure.partition,
                "stage": failure.stage,
                "http_status": failure.http_status,
                "retry_after": failure.retry_after,
            }
            delay = _partition_pressure_delay(failed, retries)
            _record_pressure_retry(
                options=options,
                failure=failed,
                attempt=retries,
                delay=delay,
            )
            time.sleep(delay)


def _note_partition_completed(
    result: dict[str, Any],
    completed: int,
    total: int,
    queue_stopwatch: Stopwatch,
) -> None:
    """One line per finished partition: its stage durations and queue progress."""
    stage_seconds = result.get("stage_seconds") or {}
    for name, seconds in stage_seconds.items():
        _record_stage_timing(str(name), str(result.get("partition")), float(seconds))
    breakdown = ", ".join(
        f"{name} {format_duration(float(seconds))}"
        for name, seconds in stage_seconds.items()
    )
    total_text = format_duration(float(result.get("seconds") or 0.0))
    detail = f" ({breakdown})" if breakdown else ""
    _note(
        f"[{result.get('partition')}] partition complete in {total_text}{detail}; "
        f"{completed}/{total} partition(s) done, "
        f"{queue_stopwatch.elapsed_text()} elapsed"
    )


def _run_partition_queue(
    options: MigrateOptions,
    partition_files: list[FrozenPartition | Path],
    workers: int,
) -> dict[str, Any]:
    """Schedule partitions with bounded, pressure-aware concurrency."""
    requested_workers = max(1, min(workers, len(partition_files)))
    pending = deque(
        (
            str(item.path if isinstance(item, FrozenPartition) else item),
            item.run_ids if isinstance(item, FrozenPartition) else None,
            0,
            None,
            None,
        )
        for item in partition_files
    )
    active: dict[Future[Any], tuple[str, tuple[str, ...] | None, int]] = {}
    completed: list[str] = []
    failures: list[dict[str, Any]] = []
    current_workers = requested_workers
    healthy_count = 0
    pressure_count = 0
    blocked_until = 0.0
    halt_submissions = False
    total_partitions = len(partition_files)
    queue_stopwatch = Stopwatch()

    executor = _new_partition_executor(requested_workers)
    pool = executor.__enter__()
    try:
        while pending or active:
            now = time.monotonic()
            while (
                pending
                and not halt_submissions
                and len(active) < current_workers
                and now >= blocked_until
            ):
                item, run_ids, attempt, resume_from, _retry_failure = pending.popleft()
                attempt += 1
                args: tuple[Any, ...] = (
                    _partition_worker,
                    options,
                    item,
                    attempt,
                    resume_from,
                )
                if run_ids is not None:
                    args += (run_ids,)
                active[pool.submit(*args)] = (item, run_ids, attempt)
                now = time.monotonic()

            if not active:
                if halt_submissions:
                    break
                delay = max(0.0, blocked_until - time.monotonic())
                if delay:
                    time.sleep(delay)
                continue

            timeout = max(0.0, blocked_until - time.monotonic()) or None
            done, _ = wait(
                tuple(active), timeout=timeout, return_when=FIRST_COMPLETED
            )
            if not done:
                continue

            batch_had_pressure = False
            healthy_in_batch = 0
            for future in done:
                item, run_ids, attempt = active.pop(future)
                try:
                    result = future.result()
                except Exception as exc:
                    pressure = server_pressure_from_exception(exc)
                    failure: dict[str, Any] = {
                        "partition": Path(item).name,
                        "stage": "partition worker",
                        "detail": _partition_worker_failure_detail(exc, pool),
                        "repair": _RERUN_MIGRATE,
                        "http_status": pressure.status_code if pressure else None,
                        "retry_after": pressure.retry_after if pressure else None,
                        "automatic_retry_safe": False,
                    }
                else:
                    failure = result["failed"]

                if failure is None:
                    completed.append(Path(item).name)
                    _note_partition_completed(
                        result, len(completed), total_partitions, queue_stopwatch
                    )
                    if result.get("pressure_recovery_eligible", True):
                        healthy_in_batch += 1
                    continue

                status = failure.get("http_status")
                can_retry = (
                    not halt_submissions
                    and status in RETRYABLE_HTTP_STATUSES
                    and failure.get("automatic_retry_safe") is True
                    and attempt <= PARTITION_PRESSURE_MAX_RETRIES
                )
                if can_retry:
                    before = current_workers
                    current_workers = max(1, (current_workers + 1) // 2)
                    pressure_count += 1
                    healthy_count = 0
                    delay = _partition_pressure_delay(failure, pressure_count)
                    blocked_until = max(blocked_until, time.monotonic() + delay)
                    retry_from = (
                        "verify-runs"
                        if failure.get("stage") == "verify-runs"
                        else "export-runs"
                    )
                    pending.appendleft(
                        (item, run_ids, attempt, retry_from, failure)
                    )
                    batch_had_pressure = True
                    _record_pressure_retry(
                        options=options,
                        failure=failure,
                        attempt=attempt,
                        delay=delay,
                        workers_before=before,
                        workers_after=current_workers,
                    )
                    continue

                terminal = dict(failure)
                if status in RETRYABLE_HTTP_STATUSES:
                    if failure.get("automatic_retry_safe") is not True:
                        terminal["detail"] += (
                            "; automatic retry skipped because "
                            f"{terminal['stage']} may have partially written target state"
                        )
                    elif attempt > PARTITION_PRESSURE_MAX_RETRIES:
                        terminal["detail"] += (
                            "; server pressure persisted after "
                            f"{PARTITION_PRESSURE_MAX_RETRIES} automatic retries"
                        )
                failures.append(terminal)
                # A scoped verify mismatch cannot poison other partitions:
                # keep dispatching so one migrate invocation surfaces every
                # failing partition instead of one per rerun. Export/import
                # failures and exhausted pressure retries still halt.
                if failure.get("stage") == "verify-runs":
                    continue
                halt_submissions = True

            if batch_had_pressure or halt_submissions:
                healthy_count = 0
                continue

            healthy_count += healthy_in_batch
            if (
                current_workers < requested_workers
                and healthy_count >= PARTITION_RECOVERY_SUCCESSES
            ):
                current_workers += 1
                healthy_count = 0
                pressure_count = max(0, pressure_count - 1)
                if current_workers == requested_workers:
                    pressure_count = 0
                _note(
                    "server healthy across completed partitions; increasing "
                    f"active concurrency to {current_workers}"
                )
        executor.__exit__(None, None, None)
    except BaseException:
        _abort_partition_executor(executor, active)
        raise

    not_attempted: list[str] = []
    for item, _run_ids, _attempt, _resume_from, retry_failure in pending:
        if retry_failure is not None:
            stopped = dict(retry_failure)
            stopped["detail"] += (
                "; automatic retry stopped after another partition failed"
            )
            failures.append(stopped)
        else:
            not_attempted.append(Path(item).name)
    return {
        "completed": completed,
        "failures": failures,
        "not_attempted": not_attempted,
    }


# ---------------------------------------------------------------------------
# Orchestrator.
# ---------------------------------------------------------------------------


class MigrateOrchestrator:
    def __init__(self, options: MigrateOptions) -> None:
        self._options = options

    def run(self) -> int:
        missing = missing_migrate_env_vars()
        if missing:
            # The CLI checks this before dispatching; kept for library callers.
            _note(f"missing environment variables: {', '.join(missing)}")
            return 2
        _note(f"bundle directory: {self._options.bundle}")
        stopwatch = Stopwatch()
        first_timing = len(_STAGE_TIMINGS)
        try:
            if self._options.partition_size is not None:
                return self._migrate_partitioned()
            return self._migrate_unpartitioned()
        except StageFailure as failure:
            self._report_failure(failure)
            return 1
        finally:
            self._report_timings(stopwatch, _STAGE_TIMINGS[first_timing:])


    def _report_timings(
        self,
        stopwatch: Stopwatch,
        timings: list[tuple[str, str | None, float]],
    ) -> None:
        """Print where the wall-clock went, stage by stage, then the total."""
        for row in stage_timing_summary(timings):
            scope = (
                f" across {row['partitions']} partition(s)"
                if row["partitions"]
                else (f" ({row['runs']} passes)" if row["runs"] > 1 else "")
            )
            _note(f"stage time: {row['stage']} {format_duration(row['seconds'])}{scope}")
        _note(f"migrate finished in {stopwatch.elapsed_text()}")

    # -- flows --------------------------------------------------------------

    def _migrate_unpartitioned(self) -> int:
        options = self._options
        _run_safe_stage_with_pressure_retry(
            options, lambda: _export_runs_stage(options)
        )
        _run_safe_stage_with_pressure_retry(
            options, lambda: _export_artifacts_stage(options)
        )
        _run_safe_stage_with_pressure_retry(
            options, lambda: _export_reports_stage(options)
        )
        _run_safe_stage_with_pressure_retry(
            options, lambda: _export_sweeps_stage(options)
        )

        surfaces = read_bundle_surfaces(options.bundle)
        self._announce_surfaces(surfaces)

        if surfaces.sweeps:
            _import_sweeps_stage(options, pass_label="create sweeps")
        if surfaces.runs:
            _import_runs_stage(options)
        if surfaces.artifacts:
            _import_artifacts_stage(options)
        if surfaces.lineage:
            _import_lineage_stage(options)
        if surfaces.reports:
            _import_reports_stage(options)

        if options.dry_run:
            return self._finish_dry_run()

        if surfaces.sweeps:
            _import_sweeps_stage(options, pass_label="finalize sweep states")
        if surfaces.runs:
            _repair_run_states_stage(options)

        if not options.verify:
            _note_verification_skipped(options)
            return 0

        self._verify_surfaces(surfaces)
        return self._finish_with_audit()

    def _migrate_partitioned(self) -> int:
        options = self._options
        _run_safe_stage_with_pressure_retry(
            options, lambda: _export_artifacts_stage(options)
        )
        _run_safe_stage_with_pressure_retry(
            options, lambda: _export_reports_stage(options)
        )
        _run_safe_stage_with_pressure_retry(
            options, lambda: _export_sweeps_stage(options)
        )

        partition_files, total_runs = self._ensure_partition_plan()
        surfaces = read_bundle_surfaces(options.bundle, runs_override=total_runs)
        self._announce_surfaces(surfaces, partitions=len(partition_files))

        if surfaces.sweeps:
            _import_sweeps_stage(options, pass_label="create sweeps")
        if surfaces.runs:
            worker_count = min(options.concurrency, len(partition_files))
            if not options.dry_run and worker_count > 1:
                # Create/check the project once in the parent so workers do
                # not race to create a fresh target project.
                _precheck_partition_target_stage(options)
            self._run_partitions(partition_files)
        if surfaces.artifacts:
            _import_artifacts_stage(options)
        if surfaces.lineage:
            _import_lineage_stage(options)
        if surfaces.reports:
            _import_reports_stage(options)

        if options.dry_run:
            return self._finish_dry_run()

        if surfaces.sweeps:
            _import_sweeps_stage(options, pass_label="finalize sweep states")
        if surfaces.runs:
            _repair_run_states_stage(options)

        if not options.verify:
            _note_verification_skipped(options)
            return 0

        # The scoped partition reports cannot stand in for the project-wide
        # gate (audit rejects scoped reports), so the run surface gets one
        # final unscoped verify writing target/verification.json. Pruned
        # partitions degrade to the documented row-count check.
        self._verify_surfaces(surfaces)
        return self._finish_with_audit()

    def _verify_surfaces(self, surfaces: BundleSurfaces) -> None:
        options = self._options
        if surfaces.runs:
            _run_safe_stage_with_pressure_retry(
                options, lambda: _verify_runs_stage(options)
            )
        if surfaces.artifacts:
            _run_safe_stage_with_pressure_retry(
                options, lambda: _verify_artifacts_stage(options)
            )
        if surfaces.lineage:
            _run_safe_stage_with_pressure_retry(
                options, lambda: _verify_lineage_stage(options)
            )
        if surfaces.reports:
            _run_safe_stage_with_pressure_retry(
                options, lambda: _verify_reports_stage(options)
            )
        if surfaces.sweeps:
            _run_safe_stage_with_pressure_retry(
                options, lambda: _verify_sweeps_stage(options)
            )

    # -- partition phase ------------------------------------------------------

    def _ensure_partition_plan(self) -> tuple[list[FrozenPartition], int]:
        """Create the partition plan once; reuse it forever after.

        The plan is a contract (see docs/partitioned-migration.md):
        regenerating it mid-migration would silently change partition
        membership, so an existing plan is always reused — even when
        --partition-size differs — and a plan for a different source project
        is a hard error.
        """
        options = self._options
        plan_dir = options.bundle / RUN_PARTITIONS_DIR
        manifest_path = plan_dir / PARTITIONS_MANIFEST

        def _load_manifest() -> dict[str, Any]:
            try:
                payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                raise _invalid_partition_plan(
                    f"the partition manifest is unreadable: {exc}"
                ) from exc
            if not isinstance(payload, dict):
                raise _invalid_partition_plan(
                    "the partition manifest is not a JSON object"
                )
            return payload

        reuse_existing = manifest_path.exists()
        if reuse_existing:
            manifest = _load_manifest()
            planned = manifest.get("source")
            _require_valid_partition_plan(
                isinstance(planned, dict),
                "the existing partition manifest has a malformed source",
            )
            planned_path = f"{planned.get('entity')}/{planned.get('project')}"
            if planned_path != options.source:
                raise _invalid_partition_plan(
                    (
                        f"the existing partition plan in {plan_dir} was planned "
                        f"for {planned_path}, not {options.source}"
                    )
                )
            planned_filters = manifest.get("run_filters")
            _require_valid_partition_plan(
                planned_filters is None or isinstance(planned_filters, dict),
                "the existing partition manifest has malformed run_filters",
            )
            if planned_filters != options.run_filters:
                raise _invalid_partition_plan(
                    "the existing partition plan was created with run filters "
                    f"{planned_filters!r}, not the requested "
                    f"{options.run_filters!r}"
                )
        else:
            _run_stage(
                name="plan-run-partitions",
                role="source",
                repair=_repair_check_source("the planning error above"),
                fn=lambda: RunPartitionPlanner().plan(
                    source=_source_ref(options),
                    out_dir=plan_dir,
                    options=PartitionPlanOptions(
                        partition_size=options.partition_size or 1,
                        run_filters=options.run_filters,
                    ),
                ),
            )
            manifest = _load_manifest()
        planned_size = manifest.get("partition_size")
        _require_valid_partition_plan(
            _is_plain_int(planned_size) and planned_size >= 1,
            f"the partition manifest declares invalid partition_size {planned_size!r}",
        )
        if reuse_existing:
            note = "reusing the existing partition plan (a plan is never regenerated mid-migration)"
            if planned_size != options.partition_size:
                note += f"; its partition size {planned_size} overrides --partition-size {options.partition_size}"
            _note(note)
        entries = manifest.get("partitions", [])
        _require_valid_partition_plan(
            isinstance(entries, list),
            "the existing partition manifest has a malformed partitions list",
        )
        partitions: list[FrozenPartition] = []
        upgraded_legacy_digests = False
        seen_files: set[str] = set()
        report_locations: dict[str, str] = {}
        run_locations: dict[str, str] = {}
        for entry in entries:
            name = entry.get("file") if isinstance(entry, dict) else None
            candidate = Path(name) if isinstance(name, str) else None
            _require_valid_partition_plan(
                candidate is not None
                and bool(name)
                and not candidate.is_absolute()
                and candidate.name == name
                and name not in {".", ".."},
                f"the existing partition manifest has an unsafe file entry: {name!r}",
            )
            _require_valid_partition_plan(
                name not in seen_files,
                f"the existing partition manifest lists {name!r} more than once",
            )
            seen_files.add(name)
            path = plan_dir / name
            try:
                path_is_unsafe = path.is_symlink() or not path.is_file()
            except (OSError, ValueError) as exc:
                raise _invalid_partition_plan(
                    f"the planned partition file is unsafe: {path} ({exc})"
                ) from exc
            _require_valid_partition_plan(
                not path_is_unsafe,
                f"the planned partition file is missing or unsafe: {path}",
            )
            report_name = _partition_report_path(options.bundle, path).name
            prior_report_source = report_locations.get(report_name)
            _require_valid_partition_plan(
                prior_report_source is None,
                (
                    f"partition files {prior_report_source!r} and {name!r} "
                    f"both map to verification report {report_name!r}"
                ),
            )
            report_locations[report_name] = name
            try:
                run_ids = read_run_ids_file(path, reject_duplicates=True)
            except (OSError, UnicodeError, ValueError) as exc:
                raise _invalid_partition_plan(
                    f"the planned partition file is unreadable: {path} ({exc})"
                ) from exc
            declared_runs = entry.get("runs")
            _require_valid_partition_plan(
                _is_plain_int(declared_runs) and declared_runs == len(run_ids),
                f"partition {name!r} declares {declared_runs!r} run(s) "
                f"but contains {len(run_ids)} unique run id(s)",
            )
            _require_valid_partition_plan(
                len(run_ids) <= planned_size,
                f"partition {name!r} contains {len(run_ids)} run(s), exceeding "
                f"the declared partition_size {planned_size}",
            )
            if "first_run_id" in entry:
                _require_valid_partition_plan(
                    entry.get("first_run_id") == run_ids[0],
                    f"partition {name!r} first run id does not match its manifest",
                )
            if "last_run_id" in entry:
                _require_valid_partition_plan(
                    entry.get("last_run_id") == run_ids[-1],
                    f"partition {name!r} last run id does not match its manifest",
                )
            actual_digest = run_ids_digest(run_ids)
            declared_digest = entry.get("run_ids_sha256")
            if "run_ids_sha256" not in entry:
                # Old plans cannot prove original membership, but sealing the
                # validated current contents makes every later reuse tamper-evident.
                entry["run_ids_sha256"] = actual_digest
                upgraded_legacy_digests = True
            else:
                _require_valid_partition_plan(
                    declared_digest == actual_digest,
                    f"partition {name!r} run-id digest does not match its manifest",
                )
            for run_id in run_ids:
                prior = run_locations.get(run_id)
                _require_valid_partition_plan(
                    prior is None,
                    f"run id {run_id!r} appears in both {prior!r} and {name!r}",
                )
                run_locations[run_id] = name
            partitions.append(FrozenPartition(path=path, run_ids=run_ids))
        partition_count = manifest.get("partition_count")
        _require_valid_partition_plan(
            _is_plain_int(partition_count) and partition_count == len(partitions),
            f"the partition manifest declares {partition_count!r} "
            f"partition(s) but lists {len(partitions)}",
        )
        total_runs = manifest.get("total_runs")
        _require_valid_partition_plan(
            _is_plain_int(total_runs) and total_runs == len(run_locations),
            f"the partition manifest declares {total_runs!r} total run(s) "
            f"but its files contain {len(run_locations)} unique run id(s)",
        )
        if upgraded_legacy_digests:
            try:
                atomic_write_json(manifest_path, manifest)
            except OSError as exc:
                _note(
                    "warning: the legacy partition plan was validated for this "
                    f"run but could not be sealed with digests: {exc}. Future "
                    "reruns will validate its current contents again."
                )
            else:
                _note("sealed the legacy partition plan with run-id digests")
        return partitions, total_runs

    def _run_partitions(self, partition_files: list[FrozenPartition]) -> None:
        options = self._options
        workers = min(options.concurrency, len(partition_files))
        if workers < options.concurrency:
            _note(
                f"capping --concurrency {options.concurrency} at "
                f"{workers} active partition(s)"
            )
        execution = "the current process" if workers == 1 else f"{workers} worker processes"
        _note(
            f"running {len(partition_files)} partition(s) using {execution}; "
            "partitions are assigned "
            "dynamically as workers become available"
        )
        try:
            result = _run_partition_queue(options, partition_files, workers)
        except Exception as exc:
            raise StageFailure(
                stage="run partitions",
                detail=scrub_secrets(str(exc)).strip() or type(exc).__name__,
                repair=_RERUN_MIGRATE,
            ) from exc
        failures = result["failures"]
        if not failures:
            return
        for failed in failures:
            _note(
                f"partition {failed['partition']} "
                f"failed at {failed['stage']}: {failed['detail']}"
            )
            _note(f"partition {failed['partition']}: repair: {failed['repair']}")
        if result["not_attempted"]:
            _note("not attempted: " + ", ".join(result["not_attempted"]))
        completed = len(result["completed"])
        raise StageFailure(
            stage="run partitions",
            detail=(
                f"{len(failures)} partition(s) failed "
                f"({completed} partition(s) completed; see the partition "
                "failures above)"
            ),
            repair=(
                f"apply the per-partition repairs above, {_RERUN_MIGRATE}"
            ),
        )

    # -- reporting ------------------------------------------------------------

    def _announce_surfaces(
        self, surfaces: BundleSurfaces, *, partitions: int | None = None
    ) -> None:
        counts = (
            f"runs={surfaces.runs}, artifacts={surfaces.artifacts}, "
            f"reports={surfaces.reports}, sweeps={surfaces.sweeps}"
        )
        _note(f"source surfaces: {counts}")
        skipped = [
            name
            for name, count in (
                ("runs", surfaces.runs),
                ("artifacts", surfaces.artifacts),
                ("reports", surfaces.reports),
                ("sweeps", surfaces.sweeps),
            )
            if not count
        ]
        if skipped:
            _note(
                "absent on the source, skipping their import/verify stages: "
                + ", ".join(skipped)
            )
        if surfaces.lineage:
            _note("runs and artifacts both present: lineage will be replayed")
        if partitions is not None:
            _note(f"run partitions: {partitions}")

    def _finish_dry_run(self) -> int:
        _note(
            "dry run complete: exports were written locally, every import "
            "was previewed, nothing was written to the target. Verification, "
            "sweep finalization, run-state repair, and audit need a written "
            "target and were skipped. Re-run without --dry-run to migrate."
        )
        return 0

    def _finish_with_audit(self) -> int:
        audit = _audit_stage(self._options)
        if audit.get("exact"):
            _note("migration complete: audit proves exact parity")
            return 0
        blockers = audit.get("blockers") or []
        actionable = [
            blocker
            for blocker in blockers
            if (blocker.get("remediation") or {}).get("status") == "pipeline_actionable"
        ]
        server_enforced = [
            blocker
            for blocker in blockers
            if (blocker.get("remediation") or {}).get("status") == "server_enforced"
        ]
        _note(
            f"audit found {len(blockers)} blocker(s): "
            f"{len(actionable)} pipeline-actionable, "
            f"{len(server_enforced)} server-enforced"
        )
        if actionable:
            _note(
                "pipeline-actionable blockers: apply the repair workflows "
                "(docs/troubleshooting.md), then re-run migrate to re-verify "
                "and re-audit"
            )
        if server_enforced:
            _note(
                "server-enforced blockers (e.g. crashed-state runs, "
                "pre-existing system wandb-history sequences) cannot be fixed "
                "by the pipeline — see docs/limitations.md"
            )
        if server_enforced and not actionable:
            # Without this, exit 1 over (say) a crashed-state run reads like
            # a failed migration; every migratable surface actually landed.
            _note(
                "migration complete: every migratable surface landed and "
                "verified; only server-enforced platform limitations remain, "
                "so there is nothing further to repair (exit code 3: "
                "complete with platform limitations, distinct from 1 = "
                "actionable failure)"
            )
            return EXIT_SERVER_ENFORCED_ONLY
        return 1

    def _report_failure(self, failure: StageFailure) -> None:
        _note(str(failure))
        _note(f"repair: {failure.repair}")
        _note(
            "migrate halted; completed stages are safe to leave as-is. "
            "After the repair, re-running the same migrate command resumes "
            "the pipeline (every stage is rerun-safe)."
        )
