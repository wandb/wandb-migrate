from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Sequence

import wandb
from pydantic import ValidationError

from wandb_migrate.progress import Stopwatch, emit, log_scope
from wandb_migrate.artifacts import (
    ArtifactBundleExporter,
    ArtifactBundleImporter,
    ArtifactExportOptions,
    ArtifactLineageImporter,
    ArtifactLineageVerifier,
    ArtifactParityVerifier,
    ArtifactImportOptions,
)
from wandb_migrate.console_logs import (
    ConsoleLogsReplayOptions,
    ConsoleLogsReplayer,
    read_log_rows_jsonl,
)
from wandb_migrate.audit import audit_exact_parity_files
from wandb_migrate.batch import (
    BatchMigrateOptions,
    BatchMigrateOrchestrator,
    BatchVerifyOptions,
    BatchVerifyOrchestrator,
    default_report_path,
)
from wandb_migrate.verify import (
    ProjectVerifier,
    VerifyProjectOptions,
)
from wandb_migrate.inventory import InventoryOptions, WandbInventoryCollector
from wandb_migrate.migrate import (
    MIGRATE_ENV_VARS,
    MigrateOptions,
    MigrateOrchestrator,
)
from wandb_migrate.models import CloneSpec, ProductArea, ProjectRef, Resolution
from wandb_migrate.partitions import (
    PartitionPlanOptions,
    RunPartitionPlanner,
    read_run_ids_file,
)
from wandb_migrate.paths import safe_component
from wandb_migrate.redaction import scrub_secrets
from wandb_migrate.registry import (
    RegistryBundleExporter,
    RegistryBundleImporter,
    RegistryExportOptions,
    RegistryImportOptions,
    RegistryLinkVerifier,
)
from wandb_migrate.media import DEFAULT_MEDIA_WORKERS
from wandb_migrate.reports import (
    ReportBundleExporter,
    ReportBundleImporter,
    ReportExportOptions,
    ReportParityVerifier,
)
from wandb_migrate.runs import (
    HISTORY_IMPORT_MODES,
    RunBundleExporter,
    RunBundleImporter,
    RunExportOptions,
    RunParityVerifier,
    RunStateRepairer,
    prune_run_payloads,
)
from wandb_migrate.sdk_settings import apply_default_wandb_application
from wandb_migrate.settle import VERIFY_SETTLE_ENV_VAR
from wandb_migrate.source_reads import (
    DEFAULT_EXPORT_RETRY_SECONDS,
    DEFAULT_SOURCE_HTTP_TIMEOUT_SECONDS,
    EXPORT_RETRY_ENV_VAR,
    WANDB_HTTP_TIMEOUT_ENV_VAR,
    apply_default_source_http_timeout,
    set_source_http_timeout,
)
from wandb_migrate.sweeps import (
    SweepBundleExporter,
    SweepBundleImporter,
    SweepExportOptions,
    SweepParityVerifier,
)
from wandb_migrate.system_events import (
    RunRef,
    SystemEventsReplayOptions,
    SystemEventsReplayer,
    read_events_jsonl,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if not hasattr(args, "handler"):
        parser.print_help(sys.stderr)
        return 2

    env_error = _missing_wandb_env_error(args)
    if env_error:
        emit(env_error)
        return 2

    apply_default_wandb_application()

    # A standalone partition pass (export-runs / import-runs / verify-runs /
    # prune-runs --run-ids-file partition_007.txt) tags every line it emits
    # with the partition name, so concurrent passes stay attributable in a
    # shared log the same way migrate's own workers do.
    run_ids_file = getattr(args, "run_ids_file", None)
    scope = Path(run_ids_file).stem if run_ids_file else None

    command = getattr(args, "command", None) or "wandb-migrate"
    stopwatch = Stopwatch()
    with log_scope(scope):
        try:
            code = args.handler(args)
        except ValidationError as exc:
            emit(str(exc), program_label=False)
            code = 2
        except Exception as exc:  # pragma: no cover - defensive CLI boundary
            # Scrubbed like every persisted render: operators redirect this
            # output to a run log (the repo's own .gitignore excludes *.log for
            # exactly that reason), so a presigned URL surfacing here outlives
            # the terminal.
            emit(f"{scrub_secrets(str(exc))}")
            code = 1
        emit(f"{command} finished in {stopwatch.elapsed_text()} (exit {code})")
    return code


def _add_verify_settle_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--verify-settle-seconds",
        type=float,
        default=None,
        help=(
            "How long verification keeps re-checking target data that is "
            "still missing (history rows, system events, console logs, "
            "summary keys including values still None, artifact listings, "
            "lineage edges, sweep state and "
            "membership) before reporting it, in seconds. Verification only "
            "ever waits while the target has less than the bundle expects, "
            "so a longer window never masks a real mismatch. Default: 60; "
            "raise it on slow or rate-limited target instances. Also "
            f"settable via the {VERIFY_SETTLE_ENV_VAR} environment variable "
            "(the flag wins)."
        ),
    )


def _apply_verify_settle_seconds(args: argparse.Namespace) -> str | None:
    """Validate --verify-settle-seconds and export it to the environment.

    The window travels as an environment variable because migrate's
    partitioned concurrency runs verifies in spawned worker processes, which
    inherit the environment but not parsed arguments. Returns an error
    message (caller exits 2) or None.
    """
    value = getattr(args, "verify_settle_seconds", None)
    if value is None:
        return None
    if value < 0:
        return "--verify-settle-seconds must be >= 0"
    os.environ[VERIFY_SETTLE_ENV_VAR] = str(value)
    return None


def _add_source_read_flags(parser: argparse.ArgumentParser) -> None:
    """Source-read tuning shared by ``export-runs`` and the migrate commands.

    One definition so the run-surface export behaves identically however it is
    driven.
    """
    parser.add_argument(
        "--source-http-timeout",
        type=int,
        default=None,
        help=(
            "Per-request deadline for GraphQL reads against the source, in "
            "whole seconds. Run history is read page by page, and each page "
            "makes the source rebuild the run's history dataset, so a slow "
            "source can outrun the SDK's own default deadline and the read is "
            "abandoned mid-response. A W&B backend allows one request 55s, so "
            f"the default is {DEFAULT_SOURCE_HTTP_TIMEOUT_SECONDS}: just "
            "under it. Travels as the "
            f"{WANDB_HTTP_TIMEOUT_ENV_VAR} environment variable; this flag "
            "wins over a value already in the environment, and the default "
            "is applied only when the variable is unset."
        ),
    )
    parser.add_argument(
        "--export-retry-seconds",
        type=float,
        default=None,
        help=(
            "How long a single run's export keeps retrying transient source "
            "failures (timed-out or throttled reads) on an exponential "
            "backoff, in seconds. Errors that can never succeed — an unknown "
            "run, a samples request over the project's server-side limit — "
            "fail immediately regardless. Default: "
            f"{DEFAULT_EXPORT_RETRY_SECONDS:.0f}; 0 disables retrying. Also "
            f"settable via the {EXPORT_RETRY_ENV_VAR} environment variable "
            "(the flag wins)."
        ),
    )
    parser.add_argument(
        "--history-page-size",
        type=int,
        default=None,
        help=(
            "History rows requested per source read. Each page costs the "
            "source a full rebuild of the run's history dataset regardless of "
            "how many rows it returns, so fewer, larger pages mean less total "
            "source work — bounded by what one request can finish inside the "
            "source's own 55s limit. Default: leave the exporter's value "
            "unchanged."
        ),
    )


def _apply_source_read_flags(args: argparse.Namespace) -> str | None:
    """Validate the source-read flags and export the two env-carried ones.

    Both travel as environment variables because migrate's partitioned
    concurrency exports in spawned worker processes, which inherit the
    environment but not parsed arguments. The HTTP deadline must be published
    before the first ``wandb.Api()``: the SDK builds its settings singleton
    once and caches it, so a later value is silently ignored. Returns an error
    message (caller exits 2) or None.
    """
    timeout = getattr(args, "source_http_timeout", None)
    if timeout is not None:
        if timeout <= 0:
            return "--source-http-timeout must be > 0"
        set_source_http_timeout(timeout)
    else:
        apply_default_source_http_timeout()

    retry = getattr(args, "export_retry_seconds", None)
    if retry is not None:
        # isfinite before the bound: `nan < 0` is False, so nan would pass the
        # bound and then clamp to zero, silently disabling retrying, and inf
        # would make the backoff schedule unbounded.
        if not math.isfinite(retry):
            return "--export-retry-seconds must be a finite number of seconds"
        if retry < 0:
            return "--export-retry-seconds must be >= 0"
        os.environ[EXPORT_RETRY_ENV_VAR] = str(retry)

    page_size = getattr(args, "history_page_size", None)
    if page_size is not None and page_size < 1:
        return "--history-page-size must be >= 1"
    return None


def _add_history_import_flag(parser: argparse.ArgumentParser, *, stage: str) -> None:
    """--history-import, shared so every command defaults to SDK replay."""
    parser.add_argument(
        "--history-import",
        choices=list(HISTORY_IMPORT_MODES),
        default="sdk",
        help=(
            f"How run history is imported ({stage}). 'sdk' (default): replay "
            "history through the W&B SDK. 'native': stage native Parquet "
            "snapshots at export and submit eligible runs to the target's "
            "history import API, using SDK replay for the rest. A run whose "
            "native submission is pending must keep 'native' to resume."
        ),
    )


def _add_migrate_pipeline_flags(parser: argparse.ArgumentParser) -> None:
    """Pipeline flags shared by ``migrate`` and ``migrate-batch``.

    One definition so the two commands can never drift; ``migrate-batch``
    applies the same values to every project pair in its file.
    """
    _add_verify_settle_flag(parser)
    _add_source_read_flags(parser)
    _add_history_import_flag(parser, stage="forwarded to run export and import")
    parser.add_argument(
        "--run-files",
        choices=["none", "code", "all"],
        default="code",
        help=(
            "Forwarded to every run export: copy loose run files. 'code' "
            "(default): the run's source snapshot (code/ plus diff.patch); "
            "'all': every user-uploaded run file including wandb.save() "
            "outputs; 'none': skip."
        ),
    )
    parser.add_argument(
        "--resolution",
        choices=[item.value for item in Resolution],
        default=Resolution.FORENSIC.value,
        help="Run-surface export resolution. Default: forensic.",
    )
    parser.add_argument(
        "--partition-size",
        type=int,
        default=None,
        help=(
            "Migrate the run surface partition by partition, N runs per "
            "partition. The first pass freezes a partition plan under the "
            "bundle (run_partitions/); later passes always reuse it, because "
            "a plan is a contract that is never regenerated mid-migration. "
            "Default: no partitioning."
        ),
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help=(
            "Worker processes for the partition phase; requires "
            "--partition-size. Workers pull the next available partition "
            "from a shared queue so work is balanced as they finish. "
            "Default: 1 (no extra processes)."
        ),
    )
    parser.add_argument(
        "--prune-verified",
        action="store_true",
        help=(
            "After each partition verifies clean, prune its heavy bundle "
            "payloads to reclaim local disk, gated on that partition's "
            "verify report. Requires --partition-size."
        ),
    )
    parser.add_argument(
        "--include-comments",
        action="store_true",
        help=(
            "Also replay report comments (discussion threads) on import "
            "and compare them on verify. Off by default."
        ),
    )
    parser.add_argument(
        "--clear-time-filters",
        action="store_true",
        help=(
            "Recursively clear time-anchored runset filter clauses (createdAt, "
            "heartbeatAt, updatedAt) on report import so the migrated report "
            "renders with runs instead of being empty on the target. "
            "Off by default."
        ),
    )
    parser.add_argument(
        "--skip-errors",
        action="store_true",
        help=(
            "During the artifact export stage, record per-artifact failures "
            "in the manifest and ledger and continue instead of halting the "
            "migration on the first failing artifact. The missing artifacts "
            "still fail verify-artifacts later, so the final audit stays "
            "honest. Off by default."
        ),
    )
    parser.add_argument(
        "--allow-ephemeral-import-run",
        action="store_true",
        help=(
            "During the artifact import stage, log artifacts that no imported "
            "run produced from a temporary target run that is deleted "
            "afterward (artifacts are retained). Without this, a bundle "
            "containing no-lineage artifacts halts at import-artifacts. "
            "Off by default."
        ),
    )
    parser.add_argument(
        "--run-filter-json",
        default=None,
        help=(
            "W&B Public API run filters (JSON object) applied when planning "
            "run partitions; requires --partition-size."
        ),
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help=(
            "Run verification and audit as part of the migration pipeline. "
            "Off by default (run 'verify-project' or 'verify-batch' afterwards)."
        ),
    )
    parser.add_argument(
        "-n",
        "--dry-run",
        action="store_true",
        help=(
            "Export for real (local-only), then preview every import without "
            "writing to the target. Verification and audit need a written "
            "target and are skipped."
        ),
    )


def version_string() -> str:
    """``wandb-migrate X.Y.Z (wandb A.B.C, python M.N)`` — what to quote in a bug report."""
    from importlib.metadata import PackageNotFoundError, version

    from wandb_migrate import __version__

    try:
        sdk = version("wandb")
    except PackageNotFoundError:
        sdk = "not installed"
    python = ".".join(map(str, sys.version_info[:2]))
    return f"wandb-migrate {__version__} (wandb {sdk}, python {python})"


def subcommand_parsers() -> dict[str, argparse.ArgumentParser]:
    """Every subcommand's parser, by name — the one introspection point the
    docs-drift test and the coverage gate share."""
    parser = _build_parser()
    action = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    return dict(action.choices)


def long_flags(parser: argparse.ArgumentParser) -> list[str]:
    """A parser's ``--long`` options, one canonical spelling per option."""
    return [
        next(option for option in action.option_strings if option.startswith("--"))
        for action in parser._actions
        if any(option.startswith("--") for option in action.option_strings)
        and "--help" not in action.option_strings
    ]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wandb-migrate",
        description="Clone W&B projects across instances through local export bundles.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=version_string(),
        help="Print the wandb-migrate release (and the pinned W&B SDK it runs on) and exit.",
    )
    subcommands = parser.add_subparsers(dest="command")

    migrate = subcommands.add_parser(
        "migrate",
        help=(
            "One-step project migration: export and import every supported "
            "surface (runs, artifacts, lineage, reports, sweeps), skipping "
            "surfaces absent from the source. Verification and audit are off "
            "by default; pass --verify to include them. Reads source "
            "credentials from WANDB_SRC_BASE_URL/WANDB_SRC_API_KEY and target "
            "credentials from WANDB_DST_BASE_URL/WANDB_DST_API_KEY."
        ),
    )
    migrate.add_argument("source", help="Source project ref, usually entity/project.")
    migrate.add_argument("target", help="Target project ref, usually entity/project.")
    migrate.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "Bundle directory for the migration "
            "(default: .wandb-migrate/bundles/<source-entity>_<source-project>_to_<target-entity>_<target-project>)."
        ),
    )
    _add_migrate_pipeline_flags(migrate)
    migrate.set_defaults(handler=_handle_migrate)

    migrate_batch = subcommands.add_parser(
        "migrate-batch",
        help=(
            "Run the one-step migrate pipeline for every source/target "
            "project pair listed in a local pairs file, strictly one project "
            "at a time. Reads the same four WANDB_SRC_*/WANDB_DST_* "
            "variables as migrate; continues past a failing project and "
            "exits 1 when any project failed."
        ),
    )
    migrate_batch.add_argument(
        "pairs_file",
        type=Path,
        help=(
            "File of project pairs, one per line: "
            "'src-entity/src-project tgt-entity/tgt-project' "
            "(blank lines and # comments are ignored)."
        ),
    )
    migrate_batch.add_argument(
        "--report",
        type=Path,
        default=None,
        help=(
            "Batch report JSON recording each pair's outcome "
            "(default: <pairs-file-name>.report.json next to the pairs "
            "file). Pairs recorded imported or ok are skipped on re-runs; "
            "to force one through again, run migrate for it directly or "
            "remove its report entry."
        ),
    )
    _add_migrate_pipeline_flags(migrate_batch)
    migrate_batch.set_defaults(handler=_handle_migrate_batch)

    verify_project = subcommands.add_parser(
        "verify-project",
        help="Verify all present surfaces in a migrated bundle against target and audit.",
    )
    verify_project.add_argument("bundle", type=Path, help="Bundle directory to verify.")
    verify_project.add_argument(
        "--target", help="Override target project ref, usually entity/project."
    )
    verify_project.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help=(
            "Worker processes for the partition verification phase; "
            "requires a partitioned bundle. Default: 1 (no extra processes)."
        ),
    )
    _add_verify_settle_flag(verify_project)
    verify_project.add_argument(
        "--include-comments",
        action="store_true",
        help="Also verify report discussion threads.",
    )
    verify_project.add_argument(
        "--deep-media",
        action="store_true",
        help="Download and deep-compare media file content.",
    )
    verify_project.add_argument(
        "--include-internal-keys",
        action="store_true",
        help="Include internal wandb summary keys in run verification.",
    )
    verify_project.add_argument(
        "--include-internal-artifact-types",
        action="store_true",
        help="Include internal wandb artifact types in artifact verification.",
    )
    verify_project.add_argument(
        "--out", type=Path, help="Optional output path for audit report JSON."
    )
    verify_project.add_argument(
        "--history-page-size",
        type=int,
        default=None,
        help=(
            "History rows requested per TARGET read while verifying. Reading a "
            "deep run's history back costs the target a dataset rebuild per "
            "page, exactly like the export-side reads, so fewer, larger pages "
            "verify deep runs dramatically faster. Default: 1000."
        ),
    )
    verify_project.set_defaults(handler=_handle_verify_project)

    verify_batch = subcommands.add_parser(
        "verify-batch",
        help="Run verify-project sequentially for every source/target pair in a pairs file.",
    )
    verify_batch.add_argument(
        "pairs_file",
        type=Path,
        help="Local file of project pairs (src-entity/src-proj tgt-entity/tgt-proj).",
    )
    verify_batch.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Path to batch report JSON (default: <pairs_file>.report.json).",
    )
    verify_batch.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help=(
            "Worker processes for the partition verification phase within "
            "each project. Default: 1 (no extra processes)."
        ),
    )
    _add_verify_settle_flag(verify_batch)
    verify_batch.add_argument(
        "--include-comments",
        action="store_true",
        help="Also verify report discussion threads.",
    )
    verify_batch.add_argument(
        "--deep-media",
        action="store_true",
        help="Download and deep-compare media file content.",
    )
    verify_batch.add_argument(
        "--include-internal-keys",
        action="store_true",
        help="Include internal wandb summary keys in run verification.",
    )
    verify_batch.add_argument(
        "--include-internal-artifact-types",
        action="store_true",
        help="Include internal wandb artifact types in artifact verification.",
    )
    verify_batch.add_argument(
        "--history-page-size",
        type=int,
        default=None,
        help=(
            "History rows requested per TARGET read while verifying. Reading a "
            "deep run's history back costs the target a dataset rebuild per "
            "page, exactly like the export-side reads, so fewer, larger pages "
            "verify deep runs dramatically faster. Default: 1000."
        ),
    )
    verify_batch.set_defaults(handler=_handle_verify_batch)

    inventory = subcommands.add_parser(
        "inventory",
        help="Build a read-only inventory for a source W&B project.",
    )
    inventory.add_argument("source", help="Source project ref, usually entity/project.")
    inventory.add_argument("--out", type=Path, help="Write inventory JSON to this path.")
    inventory.add_argument("--runs-limit", type=int, default=20)
    inventory.add_argument("--artifact-types-limit", type=int, default=50)
    inventory.add_argument("--sweeps-limit", type=int, default=20)
    inventory.add_argument(
        "--run-filter-json",
        default=None,
        help="Optional W&B Public API run filters as a JSON object.",
    )
    inventory.add_argument("--run-order", default="-created_at")
    inventory.add_argument(
        "--sizes-only", action="store_true",
        help="Run only the size scan (32 concurrent metadata readers) and skip the runs/artifact-types/sweeps inventory samples.",
    )
    inventory.set_defaults(handler=_handle_inventory)

    plan = subcommands.add_parser(
        "plan",
        help="Write a CloneSpec JSON file for source-to-target cloning.",
    )
    plan.add_argument("source", help="Source project ref, usually entity/project.")
    plan.add_argument("target", help="Target project ref, usually entity/project.")
    plan.add_argument(
        "--resolution",
        choices=[item.value for item in Resolution],
        default=Resolution.BALANCED.value,
    )
    plan.add_argument(
        "--area",
        action="append",
        choices=[item.value for item in ProductArea],
        help="Product area to include. Repeat to include multiple areas.",
    )
    plan.add_argument("--out", type=Path, default=Path("clone_spec.json"))
    plan.set_defaults(handler=_handle_plan)

    plan_run_partitions = subcommands.add_parser(
        "plan-run-partitions",
        help=(
            "Freeze the source project's runs into fixed-size partition files "
            "for partition-by-partition export/import/verify."
        ),
    )
    plan_run_partitions.add_argument(
        "source", help="Source project ref, usually entity/project."
    )
    plan_run_partitions.add_argument(
        "--partition-size",
        type=int,
        required=True,
        help="Number of runs per partition file.",
    )
    plan_run_partitions.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Directory for partitions.json and partition_NNN.txt files.",
    )
    plan_run_partitions.add_argument(
        "--run-filter-json",
        default=None,
        help="Optional W&B Public API run filters as a JSON object.",
    )
    plan_run_partitions.add_argument("--run-order", default="+name")
    plan_run_partitions.set_defaults(handler=_handle_plan_run_partitions)

    export = subcommands.add_parser(
        "export-runs",
        help="Export a source project run surface into a local bundle.",
    )
    export.add_argument("source", help="Source project ref, usually entity/project.")
    export.add_argument("target", help="Target project ref, usually entity/project.")
    export.add_argument("--out", type=Path, required=True, help="Bundle output directory.")
    _add_source_read_flags(export)
    export.add_argument(
        "--resolution",
        choices=[item.value for item in Resolution],
        default=Resolution.FORENSIC.value,
    )
    export.add_argument("--run-limit", type=int, default=None)
    export.add_argument(
        "--run-id",
        action="append",
        default=None,
        help=(
            "Export only this source run id (pushed server-side). Repeatable; "
            "omit for all runs. A scoped export merges its records into an "
            "existing bundle index instead of rebuilding it."
        ),
    )
    export.add_argument(
        "--run-ids-file",
        type=Path,
        default=None,
        help=(
            "Export only the run ids listed in this file (one per line; "
            "blank lines and # comments ignored), e.g. a partition file "
            "written by plan-run-partitions. Combines with --run-id."
        ),
    )
    export.add_argument("--include-internal-keys", action="store_true")
    export.add_argument(
        "--run-files",
        choices=["none", "code", "all"],
        default="code",
        help=(
            "Copy loose run files (the Files tab beyond media/artifacts). "
            "'code' (default): the run's source snapshot — code/ plus "
            "diff.patch. 'all': every user-uploaded run file, including "
            "wandb.save() outputs (can be large). 'none': skip. Media and "
            "import-regenerated bookkeeping files are never copied by this "
            "surface."
        ),
    )
    export.add_argument(
        "--media",
        choices=["none", "all"],
        default="all",
        help=(
            "Download run-file bytes for history/summary media (images, tables, "
            "HTML, audio, video, ...) into the bundle so import-runs can re-log them. "
            "Default: all."
        ),
    )
    export.add_argument(
        "--media-workers",
        type=int,
        default=DEFAULT_MEDIA_WORKERS,
        help=(
            "Number of media files and table artifacts downloaded in parallel "
            "per run. Each in-flight download uses disk in a temp cache, so "
            "keep roughly N times the largest media file free. Default: 32."
        ),
    )
    _add_history_import_flag(export, stage="native snapshots are staged only with 'native'")
    export.add_argument(
        "--history-source",
        choices=["auto", "artifact", "scan"],
        default="auto",
        help=(
            "Where history rows come from: the run's wandb-history internal "
            "artifact (one bulk parquet download, much faster than the "
            "paginated scan under concurrency), or scan_history. "
            "auto = artifact when available, scan otherwise. Default: auto."
        ),
    )
    export.add_argument(
        "--system-events",
        choices=["none", "all"],
        default="all",
        help=(
            "Download exact system-metrics rows into wandb-events.jsonl so "
            "import-runs can replay them via filestream. Default: all."
        ),
    )
    export.add_argument(
        "--console-logs",
        choices=["none", "all"],
        default="all",
        help=(
            "Download exact console-log rows into console_logs.jsonl so "
            "import-runs can replay them via filestream. Default: all."
        ),
    )
    export.set_defaults(handler=_handle_export)

    import_runs = subcommands.add_parser(
        "import-runs",
        help="Import a target project from a local run-surface bundle.",
    )
    import_runs.add_argument("bundle", type=Path)
    import_runs.add_argument("--target", help="Override target project ref, usually entity/project.")
    import_runs.add_argument(
        "-n",
        "--dry-run",
        action="store_true",
        help="Preview only; do not write to W&B.",
    )
    import_runs.add_argument(
        "--yes",
        action="store_true",
        help=(
            "Confirm destructive deletion. Required with --replace-existing-runs "
            "unless --dry-run."
        ),
    )
    import_runs.add_argument(
        "--run-id",
        action="append",
        default=None,
        help="Import only this source run id. Repeatable; omit for all runs.",
    )
    import_runs.add_argument(
        "--run-ids-file",
        type=Path,
        default=None,
        help=(
            "Import only the run ids listed in this file (one per line; blank "
            "lines and # comments ignored), e.g. a partition file written by "
            "plan-run-partitions. Unlike --run-id, an id missing from the "
            "bundle index is a hard error (export that partition first). "
            "Combines with --run-id and --sweep."
        ),
    )
    import_runs.add_argument(
        "--replace-existing-runs",
        action="store_true",
        help=(
            "Before importing each selected run, delete it from the target if "
            "it already exists (artifacts are retained), then import fresh "
            "under a repair id (<source-id>-rN): the server reserves deleted "
            "run ids, so the repair can never recreate the id it deletes. "
            "The rename is recorded in target/mapping.json and followed by "
            "verify-runs and repair-run-states. The deterministic repair for "
            "runs verify-runs flagged after a failed or interrupted import. "
            "Re-run import-lineage afterward if lineage was already replayed. "
            "Requires --yes unless --dry-run."
        ),
    )
    import_runs.add_argument(
        "--sweep",
        action="append",
        default=None,
        help=(
            "Import only member runs of this source sweep id. Repeatable; "
            "combines with --run-id. Useful after `import-sweeps --recreate` to "
            "re-import one sweep's runs without replaying the whole project."
        ),
    )
    _add_history_import_flag(import_runs, stage="'native' needs a bundle exported with 'native'")
    import_runs.add_argument(
        "--allow-unmapped-sweeps",
        action="store_true",
        help=(
            "Import sweep-member runs even when their target sweep has not been "
            "created by `import-sweeps` yet. Such runs are created "
            "without sweep membership and can only be attached later via the "
            "destructive `import-sweeps --recreate` cycle, so by default the "
            "import refuses and asks for import-sweeps to run first."
        ),
    )
    import_runs.add_argument(
        "--incremental-tables",
        choices=["replay", "materialize"],
        default="replay",
        help=(
            "How to replay incremental tables. 'replay' (default) re-logs each "
            "series as a native INCREMENTAL table so the target mirrors the "
            "source's log mode and increment-per-step structure; 'materialize' "
            "flattens each series into one regular immutable table. A series "
            "whose increment numbering restarts falls back to materialization; "
            "a series whose increment bytes are missing from the bundle cannot "
            "be rebuilt at all and is replayed as a raw placeholder."
        ),
    )
    import_runs.set_defaults(handler=_handle_import_runs)

    verify = subcommands.add_parser(
        "verify-runs",
        help="Verify target run-surface parity against a local bundle.",
    )
    verify.add_argument("bundle", type=Path)
    verify.add_argument("--target", help="Override target project ref, usually entity/project.")
    verify.add_argument("--out", type=Path)
    verify.add_argument(
        "--run-id",
        action="append",
        default=None,
        help=(
            "Verify only this source run id. Repeatable; omit for all runs. "
            "A scoped verify requires --out so the project-wide "
            "target/verification.json is not overwritten."
        ),
    )
    verify.add_argument(
        "--run-ids-file",
        type=Path,
        default=None,
        help=(
            "Verify only the run ids listed in this file (one per line; blank "
            "lines and # comments ignored), e.g. a partition file written by "
            "plan-run-partitions. An id missing from the bundle index is a "
            "hard error. Requires --out; combines with --run-id."
        ),
    )
    verify.add_argument("--include-internal-keys", action="store_true")
    _add_verify_settle_flag(verify)
    verify.add_argument(
        "--deep-media",
        action="store_true",
        help=(
            "Download target media files and deep-compare content the "
            "placeholder check cannot cover: table cells (float-rounded), "
            "Plotly figure JSON, and batched image bytes. Requires a bundle "
            "exported with --media all."
        ),
    )
    verify.add_argument(
        "--history-page-size",
        type=int,
        default=None,
        help=(
            "History rows requested per TARGET read while verifying. Reading a "
            "deep run's history back costs the target a dataset rebuild per "
            "page, exactly like the export-side reads, so fewer, larger pages "
            "verify deep runs dramatically faster. Default: 1000."
        ),
    )
    verify.set_defaults(handler=_handle_verify)

    repair_run_states = subcommands.add_parser(
        "repair-run-states",
        help="Repair replayable terminal run states in an existing target project.",
    )
    repair_run_states.add_argument("bundle", type=Path)
    repair_run_states.add_argument(
        "--target",
        help="Override target project ref, usually entity/project.",
    )
    repair_run_states.add_argument("--out", type=Path)
    repair_run_states.add_argument(
        "-n",
        "--dry-run",
        action="store_true",
        help="Preview only; do not write to W&B.",
    )
    repair_run_states.set_defaults(handler=_handle_repair_run_states)

    prune_runs = subcommands.add_parser(
        "prune-runs",
        help=(
            "Reclaim disk space by deleting the exported history/events/logs/"
            "media payloads of verified runs, keeping run metadata so "
            "import-lineage, verify-lineage, and repair-run-states keep working."
        ),
    )
    prune_runs.add_argument("bundle", type=Path)
    prune_runs.add_argument(
        "-n",
        "--dry-run",
        action="store_true",
        help="Preview only; do not delete bundle payloads.",
    )
    prune_runs.add_argument(
        "--run-id",
        action="append",
        default=None,
        help="Prune only this run id. Repeatable; combines with --run-ids-file.",
    )
    prune_runs.add_argument(
        "--run-ids-file",
        type=Path,
        default=None,
        help=(
            "Prune the run ids listed in this file (one per line; blank lines "
            "and # comments ignored), e.g. a finished partition file. An id "
            "missing from the bundle index is a hard error."
        ),
    )
    prune_runs.add_argument(
        "--verification-report",
        action="append",
        type=Path,
        default=None,
        help=(
            "A run-verification report (the verify-runs --out JSON) proving the "
            "selected runs landed; every selected id must be ok in one of "
            "the given reports. Repeatable. Required unless --force, "
            "including under --dry-run."
        ),
    )
    prune_runs.add_argument(
        "--force",
        action="store_true",
        help="Prune without proof of a passing verify. The payloads are only "
        "recoverable by re-exporting the partition from the source.",
    )
    prune_runs.set_defaults(handler=_handle_prune_runs)

    export_artifacts = subcommands.add_parser(
        "export-artifacts",
        help="Export source project artifacts into a local bundle.",
    )
    export_artifacts.add_argument("source", help="Source project ref, usually entity/project.")
    export_artifacts.add_argument("target", help="Target project ref, usually entity/project.")
    export_artifacts.add_argument("--out", type=Path, required=True, help="Bundle output directory.")
    export_artifacts.add_argument(
        "--artifact-type",
        action="append",
        default=[],
        help="Artifact type to export. Repeat to include multiple types; omit for all.",
    )
    export_artifacts.add_argument(
        "--exclude-artifact-type",
        action="append",
        default=[],
        help="Artifact type to exclude from export. Repeatable.",
    )
    export_artifacts.add_argument(
        "--artifact-ref",
        action="append",
        default=[],
        help=(
            "Exact source artifact ref to export, such as entity/project/name:v0. "
            "Repeatable. A ref- or type-scoped export merges into an existing "
            "bundle index instead of rebuilding it, and an exact ref also opts "
            "reserved/internal artifact types in."
        ),
    )
    export_artifacts.add_argument(
        "--include-internal-artifact-types",
        action="store_true",
        help=(
            "Also export the reserved/internal artifact types (run_table, "
            "wandb-events, wandb-history, wandb-run-incremental-table) that "
            "the target server regenerates during run replay. Excluded by "
            "default; selecting one of these types with --artifact-type also "
            "opts it in."
        ),
    )
    export_artifacts.add_argument("--artifact-limit", type=int, default=None)
    export_artifacts.add_argument(
        "--artifact-workers",
        type=int,
        default=24,
        help=(
            "Number of artifacts exported in parallel. The paginated project "
            "walk feeds a bounded pool; records are still written in "
            "enumeration order. Each in-flight download uses disk in a temp "
            "cache, so keep roughly N times the largest artifact size free. "
            "Default: 24."
        ),
    )
    export_artifacts.add_argument(
        "--artifact-download",
        choices=["none", "all"],
        default="all",
        help=(
            "Download artifact file bytes into the local bundle. Default: all. "
            "Pass none for a descriptor-only export and stage bytes later by "
            "re-running export-artifacts (already-staged bytes are reused, not "
            "re-downloaded)."
        ),
    )
    export_artifacts.add_argument(
        "--skip-errors",
        action="store_true",
        help=(
            "Record per-artifact export errors in the manifest and ledger and "
            "continue, instead of aborting the export on the first failure."
        ),
    )
    export_artifacts.set_defaults(handler=_handle_export_artifacts)

    import_artifacts = subcommands.add_parser(
        "import-artifacts",
        help="Import target artifacts from a local artifact bundle.",
    )
    import_artifacts.add_argument("bundle", type=Path)
    import_artifacts.add_argument("--target", help="Override target project ref, usually entity/project.")
    import_artifacts.add_argument(
        "--artifact-type",
        action="append",
        default=[],
        help="Artifact type to import. Repeat to include multiple types; omit for all.",
    )
    import_artifacts.add_argument(
        "--artifact-ref",
        action="append",
        default=[],
        help="Exact source artifact ref to import, such as entity/project/name:v0. Repeatable.",
    )
    import_artifacts.add_argument(
        "--allow-existing",
        action="store_true",
        help=(
            "Re-upload even when the target artifact ref already exists "
            "(dedupes server-side). By default an existing target version is "
            "verified against the bundle and adopted into the mapping without "
            "re-uploading; only a content mismatch fails."
        ),
    )
    import_artifacts.add_argument(
        "--allow-synthetic-run",
        action="store_true",
        help="Allow creating a synthetic target run when source artifact logged_by is unavailable.",
    )
    import_artifacts.add_argument(
        "--allow-ephemeral-import-run",
        action="store_true",
        help="Allow a temporary target run for no-lineage artifacts, then delete it while retaining artifacts.",
    )
    import_artifacts.add_argument(
        "--allow-internal-artifact-types",
        action="store_true",
        help=(
            "Select reserved/internal artifact types (run_table, wandb-events, "
            "wandb-history, wandb-run-incremental-table) — skipped by default "
            "because the target server regenerates them during run replay — "
            "and replay them through W&B's private InternalArtifact path. An "
            "explicit --artifact-type or --artifact-ref selection also puts "
            "them in scope."
        ),
    )
    import_artifacts.add_argument(
        "--replace-target-sequence",
        action="store_true",
        help=(
            "Before importing, delete the matching target artifact collection once and replay from selected v0. "
            "Use only to repair tombstoned or wrong-version target sequences. "
            "Requires --yes unless --dry-run."
        ),
    )
    import_artifacts.add_argument(
        "-n",
        "--dry-run",
        action="store_true",
        help="Preview only; do not write to W&B.",
    )
    import_artifacts.add_argument(
        "--yes",
        action="store_true",
        help=(
            "Confirm destructive deletion. Required with --replace-target-sequence "
            "unless --dry-run."
        ),
    )
    import_artifacts.set_defaults(handler=_handle_import_artifacts)

    verify_artifacts = subcommands.add_parser(
        "verify-artifacts",
        help="Verify target artifact parity against a local artifact bundle.",
    )
    verify_artifacts.add_argument("bundle", type=Path)
    verify_artifacts.add_argument("--target", help="Override target project ref, usually entity/project.")
    verify_artifacts.add_argument("--out", type=Path)
    verify_artifacts.add_argument(
        "--artifact-type",
        action="append",
        default=[],
        help="Artifact type to verify. Repeat to include multiple types; omit for all.",
    )
    verify_artifacts.add_argument(
        "--exclude-artifact-type",
        action="append",
        default=[],
        help="Artifact type to exclude from verification. Repeatable.",
    )
    verify_artifacts.add_argument(
        "--artifact-ref",
        action="append",
        default=[],
        help="Exact source artifact ref to verify, such as entity/project/name:v0. Repeatable.",
    )
    verify_artifacts.add_argument(
        "--include-internal-artifact-types",
        action="store_true",
        help=(
            "Also verify reserved/internal artifact types (run_table, "
            "wandb-events, wandb-history, wandb-run-incremental-table). "
            "Excluded by default; an explicit --artifact-type or "
            "--artifact-ref selection also opts them in."
        ),
    )
    _add_verify_settle_flag(verify_artifacts)
    verify_artifacts.set_defaults(handler=_handle_verify_artifacts)

    import_lineage = subcommands.add_parser(
        "import-lineage",
        help=(
            "Replay per-run artifact lineage edges (used/logged artifacts) onto "
            "target runs after `import-runs` and `import-artifacts`."
        ),
    )
    import_lineage.add_argument("bundle", type=Path)
    import_lineage.add_argument("--target", help="Override target project ref, usually entity/project.")
    import_lineage.add_argument(
        "-n",
        "--dry-run",
        action="store_true",
        help="Preview only; do not write to W&B.",
    )
    import_lineage.set_defaults(handler=_handle_import_lineage)

    verify_lineage = subcommands.add_parser(
        "verify-lineage",
        help="Verify replayed artifact lineage edges against the target project.",
    )
    verify_lineage.add_argument("bundle", type=Path)
    verify_lineage.add_argument("--target", help="Override target project ref, usually entity/project.")
    verify_lineage.add_argument("--out", type=Path)
    _add_verify_settle_flag(verify_lineage)
    verify_lineage.set_defaults(handler=_handle_verify_lineage)

    export_registry = subcommands.add_parser(
        "export-registry",
        help=(
            "Export org-registry link memberships (registry collections and the "
            "artifact versions linked into them) into a local bundle."
        ),
    )
    export_registry.add_argument(
        "--out", type=Path, required=True, help="Bundle output directory."
    )
    export_registry.add_argument(
        "--source-project",
        help=(
            "Only export memberships whose linked artifact lives in this "
            "entity/project (the project being migrated). Omit to export every "
            "registry link visible to the credential's organizations."
        ),
    )
    export_registry.set_defaults(handler=_handle_export_registry)

    import_registry = subcommands.add_parser(
        "import-registry",
        help=(
            "Replay registry links onto the target from a registry bundle. Run "
            "after import-artifacts: links resolve through the applied entries "
            "in target/artifact_mapping.json."
        ),
    )
    import_registry.add_argument("bundle", type=Path)
    import_registry.add_argument(
        "--organization",
        help=(
            "Target organization name. Defaults to the credential's sole "
            "organization; required when the target has more than one."
        ),
    )
    import_registry.add_argument(
        "--no-create-registries",
        action="store_true",
        help=(
            "Fail memberships whose registry does not exist on the target "
            "instead of creating it (replicating the source's visibility and "
            "artifact-type allowlist) automatically."
        ),
    )
    import_registry.add_argument(
        "--extra-bundle",
        action="append",
        default=[],
        type=Path,
        help=(
            "Bundle directory of another migrated project whose applied target/artifact_mapping.json this registry's links resolve through. Repeatable — artifact migration is per project, so a registry linking several projects' artifacts needs each project's bundle."
        ),
    )
    import_registry.add_argument(
        "--skip-acls",
        action="store_true",
        help=(
            "Do not replicate registry access control (member/team role grants "
            "and protected aliases). Use when the target org manages access "
            "separately; the settings still verify as failures unless the "
            "bundle carries none."
        ),
    )
    import_registry.add_argument(
        "--prune-extra-memberships",
        action="store_true",
        help=(
            "DESTRUCTIVE: unlink target registry memberships (in collections "
            "the bundle knows) that no bundle record expects — a source unlink "
            "since the last import, or a target-native link. Requires --yes "
            "unless --dry-run."
        ),
    )
    import_registry.add_argument(
        "-n",
        "--dry-run",
        action="store_true",
        help="Preview only; do not write to W&B.",
    )
    import_registry.add_argument(
        "--yes",
        action="store_true",
        help="Confirm destructive pruning. Required with --prune-extra-memberships unless --dry-run.",
    )
    import_registry.set_defaults(handler=_handle_import_registry)

    verify_registry = subcommands.add_parser(
        "verify-registry",
        help=(
            "Verify target registry links against a registry bundle; writes "
            "target/registry_verification.json by default. Membership presence "
            "and aliases must match; version-index drift is informational "
            "(link order assigns indexes and source unlink holes cannot be "
            "replayed)."
        ),
    )
    verify_registry.add_argument("bundle", type=Path)
    verify_registry.add_argument("--out", type=Path)
    verify_registry.add_argument(
        "--extra-bundle",
        action="append",
        default=[],
        type=Path,
        help=(
            "Bundle directory of another migrated project whose applied target/artifact_mapping.json this registry's links resolve through. Repeatable — artifact migration is per project, so a registry linking several projects' artifacts needs each project's bundle."
        ),
    )
    verify_registry.set_defaults(handler=_handle_verify_registry)

    export_reports = subcommands.add_parser(
        "export-reports",
        help="Export source project W&B Reports (raw viewspecs) into a local bundle.",
    )
    export_reports.add_argument("source", help="Source project ref, usually entity/project.")
    export_reports.add_argument("target", help="Target project ref, usually entity/project.")
    export_reports.add_argument("--out", type=Path, required=True, help="Bundle output directory.")
    export_reports.add_argument(
        "--report-id",
        action="append",
        default=[],
        help="Limit export to this report view id. Repeatable; omit for all reports.",
    )
    export_reports.add_argument("--report-limit", type=int, default=None)
    export_reports.set_defaults(handler=_handle_export_reports)

    import_reports = subcommands.add_parser(
        "import-reports",
        help=(
            "Import target W&B Reports from a local report bundle, rewriting source "
            "project refs. Run after import-runs (and import-artifacts when "
            "reports link artifacts) so referenced run/artifact ids resolve."
        ),
    )
    import_reports.add_argument("bundle", type=Path)
    import_reports.add_argument("--target", help="Override target project ref, usually entity/project.")
    import_reports.add_argument(
        "-n",
        "--dry-run",
        action="store_true",
        help="Preview only; do not write to W&B.",
    )
    import_reports.add_argument(
        "--include-comments",
        action="store_true",
        help=(
            "Also replay report comments (discussion threads) onto the target "
            "reports, re-posted by the importing identity with the original "
            "commenter's plain name and timestamp prefixed to each body. "
            "Off by default."
        ),
    )
    import_reports.add_argument(
        "--clear-time-filters",
        action="store_true",
        help=(
            "Recursively clear time-anchored runset filter clauses (createdAt, "
            "heartbeatAt, updatedAt) on import so the migrated report renders "
            "with runs instead of being empty on the target. Off by default."
        ),
    )
    import_reports.set_defaults(handler=_handle_import_reports)

    verify_reports = subcommands.add_parser(
        "verify-reports",
        help="Verify target W&B Report parity against a local report bundle.",
    )
    verify_reports.add_argument("bundle", type=Path)
    verify_reports.add_argument("--target", help="Override target project ref, usually entity/project.")
    verify_reports.add_argument("--out", type=Path)
    verify_reports.add_argument(
        "--include-comments",
        action="store_true",
        help=(
            "Also compare replayed report comments against the bundle. Use "
            "when the bundle was imported with import-reports --include-comments. "
            "Off by default."
        ),
    )
    verify_reports.add_argument(
        "--no-strict",
        action="store_false",
        dest="strict",
        help=(
            "Disable strict verification checks. When strict is active (the default), "
            "every view ref in the target spec must point at the target view itself "
            "(no dangling source refs) and internal ids on project refs pointing "
            "at the target project must resolve against the target instance."
        ),
    )
    verify_reports.set_defaults(handler=_handle_verify_reports)

    export_sweeps = subcommands.add_parser(
        "export-sweeps",
        help="Export source project sweeps (config, state, run membership) into a local bundle.",
    )
    export_sweeps.add_argument("source", help="Source project ref, usually entity/project.")
    export_sweeps.add_argument("target", help="Target project ref, usually entity/project.")
    export_sweeps.add_argument("--out", type=Path, required=True, help="Bundle output directory.")
    export_sweeps.add_argument(
        "--sweep-id",
        action="append",
        default=[],
        help="Limit export to this sweep id. Repeatable; omit for all sweeps.",
    )
    export_sweeps.add_argument("--sweep-limit", type=int, default=None)
    export_sweeps.set_defaults(handler=_handle_export_sweeps)

    import_sweeps = subcommands.add_parser(
        "import-sweeps",
        help=(
            "Import target sweeps from a local sweep bundle. Run before import-runs "
            "so member runs are created as native sweep members, then again after "
            "it to finalize sweep states."
        ),
    )
    import_sweeps.add_argument("bundle", type=Path)
    import_sweeps.add_argument("--target", help="Override target project ref, usually entity/project.")
    import_sweeps.add_argument(
        "-n",
        "--dry-run",
        action="store_true",
        help="Preview only; do not write to W&B.",
    )
    import_sweeps.add_argument(
        "--yes",
        action="store_true",
        help=(
            "Confirm destructive deletion. Required with --recreate "
            "unless --dry-run."
        ),
    )
    import_sweeps.add_argument(
        "--sweep-id",
        action="append",
        default=None,
        help=(
            "Import only this source sweep id. Repeatable; omit for all sweeps. "
            "Combined with --recreate, scopes the destructive repair to one "
            "sweep instead of every mapped sweep."
        ),
    )
    import_sweeps.add_argument(
        "--recreate",
        action="store_true",
        help=(
            "Delete each mapped target sweep AND its member runs before importing, "
            "so a following import-runs recreates the runs as native sweep "
            "members. Repairs sweeps whose runs were attached as prior runs "
            "(hidden by default in the sweep workspace). "
            "Requires --yes unless --dry-run."
        ),
    )
    import_sweeps.set_defaults(handler=_handle_import_sweeps)

    verify_sweeps = subcommands.add_parser(
        "verify-sweeps",
        help="Verify target sweep parity against a local sweep bundle.",
    )
    verify_sweeps.add_argument("bundle", type=Path)
    verify_sweeps.add_argument("--target", help="Override target project ref, usually entity/project.")
    verify_sweeps.add_argument("--out", type=Path)
    _add_verify_settle_flag(verify_sweeps)
    verify_sweeps.set_defaults(handler=_handle_verify_sweeps)

    audit_parser = subcommands.add_parser(
        "audit",
        help=(
            "Combine run, artifact, artifact-lineage, report, and sweep verifier "
            "reports into a single exact-parity verdict."
        ),
    )
    audit_parser.add_argument("bundle", type=Path)
    audit_parser.add_argument(
        "--run-report",
        type=Path,
        help="Run verifier report. Defaults to bundle/target/verification.json when present.",
    )
    audit_parser.add_argument(
        "--artifact-report",
        type=Path,
        help="Artifact verifier report. Defaults to bundle/target/artifact_verification.json when present.",
    )
    audit_parser.add_argument(
        "--lineage-report",
        type=Path,
        help=(
            "Artifact lineage verifier report. Defaults to "
            "bundle/target/artifact_lineage_verification.json when present."
        ),
    )
    audit_parser.add_argument(
        "--reports-report",
        type=Path,
        help="Report verifier report. Defaults to bundle/target/report_verification.json when present.",
    )
    audit_parser.add_argument(
        "--sweeps-report",
        type=Path,
        help="Sweep verifier report. Defaults to bundle/target/sweep_verification.json when present.",
    )
    audit_parser.add_argument("--out", type=Path)
    audit_parser.set_defaults(handler=_handle_audit)

    replay_events = subcommands.add_parser(
        "replay-system-events",
        help="Replay exact source system metrics onto a destination run via filestream.",
    )
    replay_events.add_argument(
        "--source",
        help="Source run as entity/project/run_id (downloads live events store).",
    )
    replay_events.add_argument(
        "--events-file",
        type=Path,
        help="Local wandb-events.jsonl (byte-exact lines; skips API download).",
    )
    replay_events.add_argument(
        "--dest",
        required=True,
        help="Destination project as entity/project.",
    )
    replay_events.add_argument("--dest-run-id", help="Destination run id (resume if exists).")
    replay_events.add_argument("--dest-run-name", help="Display name for a new destination run.")
    replay_events.add_argument("--batch-size", type=int, default=200)
    replay_events.add_argument("--no-verify", action="store_true", help="Skip post-upload count check.")
    replay_events.add_argument(
        "--live",
        action="store_true",
        help="Upload while the destination run session is still open.",
    )
    replay_events.add_argument(
        "--skip-create-dest",
        action="store_true",
        help="Assume the destination run already exists; requires --dest-run-id.",
    )
    replay_events.add_argument(
        "--exitcode",
        type=int,
        default=None,
        help=(
            "Exit code for the closing completion, which sets the run's state "
            "(1 failed, 255 killed, 0 finished). Default: with --skip-create-dest, "
            "keep the destination run's current state; otherwise 0."
        ),
    )
    replay_events.set_defaults(handler=_handle_replay_system_events)

    replay_logs = subcommands.add_parser(
        "replay-console-logs",
        help="Replay exact source console logs onto a destination run via filestream.",
    )
    replay_logs.add_argument(
        "--source",
        help="Source run as entity/project/run_id (downloads via logLines GraphQL).",
    )
    replay_logs.add_argument(
        "--logs-file",
        type=Path,
        help="Local console_logs.jsonl exported by wandb-migrate (skips API download).",
    )
    replay_logs.add_argument(
        "--dest",
        required=True,
        help="Destination project as entity/project.",
    )
    replay_logs.add_argument("--dest-run-id", help="Destination run id (resume if exists).")
    replay_logs.add_argument("--dest-run-name", help="Display name for a new destination run.")
    replay_logs.add_argument("--batch-size", type=int, default=1000)
    replay_logs.add_argument("--no-verify", action="store_true", help="Skip post-upload count check.")
    replay_logs.add_argument(
        "--live",
        action="store_true",
        help="Upload while the destination run session is still open.",
    )
    replay_logs.add_argument(
        "--skip-create-dest",
        action="store_true",
        help="Assume the destination run already exists; requires --dest-run-id.",
    )
    replay_logs.add_argument(
        "--exitcode",
        type=int,
        default=None,
        help=(
            "Exit code for the closing completion, which sets the run's state "
            "(1 failed, 255 killed, 0 finished). Default: with --skip-create-dest, "
            "keep the destination run's current state; otherwise 0."
        ),
    )
    replay_logs.set_defaults(handler=_handle_replay_console_logs)

    return parser


# Commands that never contact a W&B server; they work on local files only and
# therefore do not need credentials.
_LOCAL_ONLY_COMMANDS = {"plan", "audit", "prune-runs"}


def _missing_wandb_env_error(args: argparse.Namespace) -> str | None:
    """Fail fast when WANDB_BASE_URL / WANDB_API_KEY are not set.

    Credentials are accepted only through the environment, never as command
    arguments: argv is captured into wandb-metadata.json and uploaded to the
    target server, so an --api-key flag would leak the key in plain text.
    Checking here, before the handler runs, means a misconfigured shell fails
    with a clear message instead of a network error mid-command.
    """
    if getattr(args, "command", None) in _LOCAL_ONLY_COMMANDS:
        return None
    command = getattr(args, "command", None)
    if command in ("verify-project", "verify-batch"):
        # verify-project and verify-batch query the target instance only.
        # If WANDB_BASE_URL/WANDB_API_KEY are unset, fall back to WANDB_DST_BASE_URL/WANDB_DST_API_KEY.
        if not os.environ.get("WANDB_BASE_URL") and os.environ.get("WANDB_DST_BASE_URL"):
            os.environ["WANDB_BASE_URL"] = os.environ["WANDB_DST_BASE_URL"]
        if not os.environ.get("WANDB_API_KEY") and os.environ.get("WANDB_DST_API_KEY"):
            os.environ["WANDB_API_KEY"] = os.environ["WANDB_DST_API_KEY"]
    if command in ("migrate", "migrate-batch"):
        # migrate and migrate-batch talk to both instances in one invocation,
        # so they read a dedicated four-variable set and never consult the
        # plain pair.
        missing = [name for name in MIGRATE_ENV_VARS if not os.environ.get(name)]
        if not missing:
            return None
        return (
            f"{command} needs {', '.join(missing)} set in the "
            "environment. It talks to both instances in one command, so it "
            "reads a dedicated variable set, for example:\n"
            "  export WANDB_SRC_BASE_URL=https://api.wandb.ai        # source instance\n"
            "  export WANDB_SRC_API_KEY=<source-api-key>\n"
            "  export WANDB_DST_BASE_URL=https://target.example.com  # target instance\n"
            "  export WANDB_DST_API_KEY=<target-api-key>\n"
            "(the plain WANDB_BASE_URL / WANDB_API_KEY pair is not consulted "
            f"by {command})"
        )
    missing = [
        name for name in ("WANDB_BASE_URL", "WANDB_API_KEY") if not os.environ.get(name)
    ]
    if not missing:
        return None
    return (
        f"{' and '.join(missing)} must be set in the environment "
        "before running this command, for example:\n"
        "  export WANDB_BASE_URL=https://api.wandb.ai\n"
        "  export WANDB_API_KEY=<your-api-key>"
    )


def _require_destructive_confirmation(
    args: argparse.Namespace, dest: str, flag: str, consequence: str
) -> None:
    """Refuse an unconfirmed destructive run before any work happens.

    The three destructive repair flags (--replace-existing-runs,
    --replace-target-sequence, --recreate) delete target state that only a
    re-import can rebuild, and the commands that own them now write by
    default. Each therefore needs an explicit --yes for a real run. A dry run
    deletes nothing, so it never needs confirmation.

    Exits 2 (the same status argparse uses for a rejected invocation) after
    printing to stderr; callers must invoke this before any module work.
    """
    if args.dry_run or not getattr(args, dest) or args.yes:
        return
    emit(
        f"{flag} {consequence}. "
        "Re-run with --dry-run to preview, or add --yes to proceed."
    )
    raise SystemExit(2)


def _invalid_migrate_pipeline_flags(args: argparse.Namespace) -> str | None:
    """Validate the pipeline flags shared by migrate and migrate-batch."""
    # Also exports the settle window to the environment when valid, which is
    # how it reaches the verify stages (including spawned partition workers).
    settle_error = _apply_verify_settle_seconds(args)
    if settle_error:
        return settle_error
    # Also publishes the source-read deadline and retry budget, which is how
    # they reach the export stages (including spawned partition workers).
    source_read_error = _apply_source_read_flags(args)
    if source_read_error:
        return source_read_error
    if args.partition_size is not None and args.partition_size < 1:
        return "--partition-size must be >= 1"
    if args.concurrency < 1:
        return "--concurrency must be >= 1"
    if args.concurrency > 1 and args.partition_size is None:
        return (
            "--concurrency parallelizes the run-partition phase, so it "
            "requires --partition-size"
        )
    if args.prune_verified and args.partition_size is None:
        return (
            "--prune-verified prunes each partition after its verify, so it "
            "requires --partition-size"
        )
    if args.prune_verified and not getattr(args, "verify", False):
        return (
            "--prune-verified requires --verify (pruning bundle payloads requires "
            "verification proof)"
        )
    if args.run_filter_json is not None:
        if args.partition_size is None:
            return (
                "--run-filter-json scopes the run-partition plan, so it "
                "requires --partition-size"
            )
        try:
            decoded = json.loads(args.run_filter_json)
        except json.JSONDecodeError:
            return "--run-filter-json must decode to a JSON object"
        if not isinstance(decoded, dict):
            return "--run-filter-json must decode to a JSON object"
    return None


def _invalid_migrate_arguments(args: argparse.Namespace) -> str | None:
    """Reject an invalid migrate invocation before any stage work happens."""
    for label, value in (("source", args.source), ("target", args.target)):
        try:
            ProjectRef.parse(value)
        except (ValueError, ValidationError):
            return f"{label} must be an entity/project ref, got {value!r}"
    return _invalid_migrate_pipeline_flags(args)


def _handle_migrate(args: argparse.Namespace) -> int:
    error = _invalid_migrate_arguments(args)
    if error:
        emit(f"{error}")
        return 2
    source = ProjectRef.parse(args.source)
    target = ProjectRef.parse(args.target)
    bundle_name = f"{source.entity}_{source.project}_to_{target.entity}_{target.project}"
    bundle = args.out or Path(".wandb-migrate") / "bundles" / safe_component(
        bundle_name, kind="bundle directory name"
    )
    options = MigrateOptions(
        source=source.path,
        target=target.path,
        bundle=bundle,
        resolution=args.resolution,
        run_files=args.run_files,
        partition_size=args.partition_size,
        concurrency=args.concurrency,
        prune_verified=args.prune_verified,
        include_comments=args.include_comments,
        clear_time_filters=args.clear_time_filters,
        skip_errors=args.skip_errors,
        allow_ephemeral_import_run=args.allow_ephemeral_import_run,
        run_filters=json.loads(args.run_filter_json) if args.run_filter_json else None,
        verify=args.verify,
        history_page_size=args.history_page_size,
        history_import=args.history_import,
        dry_run=args.dry_run,
    )
    return MigrateOrchestrator(options).run()


def _handle_migrate_batch(args: argparse.Namespace) -> int:
    error = _invalid_migrate_pipeline_flags(args)
    if error:
        emit(f"{error}")
        return 2
    options = BatchMigrateOptions(
        pairs_file=args.pairs_file,
        report=args.report or default_report_path(args.pairs_file),
        resolution=args.resolution,
        run_files=args.run_files,
        partition_size=args.partition_size,
        concurrency=args.concurrency,
        prune_verified=args.prune_verified,
        include_comments=args.include_comments,
        clear_time_filters=args.clear_time_filters,
        skip_errors=args.skip_errors,
        allow_ephemeral_import_run=args.allow_ephemeral_import_run,
        run_filters=json.loads(args.run_filter_json) if args.run_filter_json else None,
        verify=args.verify,
        history_page_size=args.history_page_size,
        history_import=args.history_import,
        dry_run=args.dry_run,
    )
    return BatchMigrateOrchestrator(options).run()


def _handle_verify_project(args: argparse.Namespace) -> int:
    error = _apply_verify_settle_seconds(args)
    if error:
        emit(f"{error}")
        return 2
    if args.concurrency < 1:
        emit("--concurrency must be >= 1")
        return 2
    if args.history_page_size is not None and args.history_page_size < 1:
        emit("--history-page-size must be >= 1")
        return 2
    options = VerifyProjectOptions(
        bundle=args.bundle,
        target=args.target,
        concurrency=args.concurrency,
        include_comments=args.include_comments,
        deep_media=args.deep_media,
        include_internal_keys=args.include_internal_keys,
        include_internal_artifact_types=args.include_internal_artifact_types,
        history_page_size=args.history_page_size,
        out=args.out,
    )
    return ProjectVerifier(options).verify()


def _handle_verify_batch(args: argparse.Namespace) -> int:
    error = _apply_verify_settle_seconds(args)
    if error:
        emit(f"{error}")
        return 2
    if args.concurrency < 1:
        emit("--concurrency must be >= 1")
        return 2
    report = args.report or default_report_path(args.pairs_file)
    if args.history_page_size is not None and args.history_page_size < 1:
        emit("--history-page-size must be >= 1")
        return 2
    options = BatchVerifyOptions(
        pairs_file=args.pairs_file,
        report=report,
        concurrency=args.concurrency,
        include_comments=args.include_comments,
        deep_media=args.deep_media,
        include_internal_keys=args.include_internal_keys,
        include_internal_artifact_types=args.include_internal_artifact_types,
        history_page_size=args.history_page_size,
    )
    return BatchVerifyOrchestrator(options).run()


def _handle_inventory(args: argparse.Namespace) -> int:
    run_filters = None
    if args.run_filter_json:
        run_filters = json.loads(args.run_filter_json)
        if not isinstance(run_filters, dict):
            raise ValueError("--run-filter-json must decode to a JSON object")

    options = InventoryOptions(
        runs_limit=args.runs_limit,
        artifact_types_limit=args.artifact_types_limit,
        sweeps_limit=args.sweeps_limit,
        run_filters=run_filters,
        run_order=args.run_order,
        sizes_only=args.sizes_only,
    )
    inventory = WandbInventoryCollector().collect(ProjectRef.parse(args.source), options)
    _write_json(inventory.model_dump(mode="json"), args.out)
    if inventory.sizes is not None:
        from wandb_migrate.sizing import format_sizes

        emit(format_sizes(inventory.sizes), program_label=False)
        if inventory.sizes.errors:
            return 1
    return 0


def _handle_plan(args: argparse.Namespace) -> int:
    areas = [ProductArea(area) for area in args.area] if args.area else None
    spec = CloneSpec.default(
        source=ProjectRef.parse(args.source),
        target=ProjectRef.parse(args.target),
        resolution=Resolution(args.resolution),
        areas=areas,
    )
    _write_json(spec.model_dump(mode="json"), args.out)
    return 0


def _handle_plan_run_partitions(args: argparse.Namespace) -> int:
    run_filters = None
    if args.run_filter_json:
        run_filters = json.loads(args.run_filter_json)
        if not isinstance(run_filters, dict):
            raise ValueError("--run-filter-json must decode to a JSON object")

    manifest_path = RunPartitionPlanner().plan(
        source=ProjectRef.parse(args.source),
        out_dir=args.out,
        options=PartitionPlanOptions(
            partition_size=args.partition_size,
            run_filters=run_filters,
            run_order=args.run_order,
        ),
    )
    print(manifest_path)
    return 0


def _handle_export(args: argparse.Namespace) -> int:
    error = _apply_source_read_flags(args)
    if error:
        emit(f"{error}")
        return 2
    spec = CloneSpec.default(
        source=ProjectRef.parse(args.source),
        target=ProjectRef.parse(args.target),
        resolution=Resolution(args.resolution),
        areas=[ProductArea.RUNS],
    )
    run_ids = tuple(args.run_id or ())
    if args.run_ids_file:
        run_ids += read_run_ids_file(args.run_ids_file)
    export_options: dict[str, Any] = {
        "run_limit": args.run_limit,
        "include_internal_keys": args.include_internal_keys,
        "download_media": args.media == "all",
        "media_workers": args.media_workers,
        "run_files": args.run_files,
        "history_source": args.history_source,
        "history_import": args.history_import,
        "download_system_events": args.system_events == "all",
        "download_console_logs": args.console_logs == "all",
        "run_ids": run_ids,
    }
    if args.history_page_size is not None:
        export_options["page_size"] = args.history_page_size
    bundle = RunBundleExporter().export(
        spec=spec,
        bundle_root=args.out,
        options=RunExportOptions(**export_options),
    )
    print(bundle)
    return 0


def _handle_import_runs(args: argparse.Namespace) -> int:
    _require_destructive_confirmation(
        args,
        "replace_existing_runs",
        "--replace-existing-runs",
        "deletes the selected target runs and re-creates them under repair ids",
    )
    target = ProjectRef.parse(args.target) if args.target else None
    strict_run_ids = (
        read_run_ids_file(args.run_ids_file) if args.run_ids_file else ()
    )
    importer = RunBundleImporter()
    mapping = importer.import_bundle(
        bundle_root=args.bundle,
        target=target,
        apply=not args.dry_run,
        incremental_tables=args.incremental_tables,
        run_ids=tuple(args.run_id or ()),
        sweeps=tuple(args.sweep or ()),
        strict_run_ids=strict_run_ids,
        allow_unmapped_sweeps=args.allow_unmapped_sweeps,
        replace_existing=args.replace_existing_runs,
        history_import=args.history_import,
    )
    print(mapping)
    # Every selected run is attempted before this point (a failing run never
    # aborts the pass), so a nonzero exit means "complete, but some runs did
    # not land" — the failed ids are on stderr and in the ledger.
    return 1 if importer.errors else 0


def _handle_verify(args: argparse.Namespace) -> int:
    error = _apply_verify_settle_seconds(args)
    if error:
        emit(f"{error}")
        return 2
    if args.history_page_size is not None and args.history_page_size < 1:
        emit("--history-page-size must be >= 1")
        return 2
    target = ProjectRef.parse(args.target) if args.target else None
    strict_run_ids = (
        read_run_ids_file(args.run_ids_file) if args.run_ids_file else ()
    )
    report = RunParityVerifier().verify(
        bundle_root=args.bundle,
        target=target,
        include_internal_keys=args.include_internal_keys,
        deep_media=args.deep_media,
        out=args.out,
        run_ids=tuple(args.run_id or ()),
        strict_run_ids=strict_run_ids,
        history_page_size=args.history_page_size,
    )
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    return 0 if report["summary"]["ok"] else 1


def _handle_repair_run_states(args: argparse.Namespace) -> int:
    target = ProjectRef.parse(args.target) if args.target else None
    report = RunStateRepairer().repair(
        bundle_root=args.bundle,
        target=target,
        apply=not args.dry_run,
        out=args.out,
    )
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    return 0 if report["summary"]["ok"] else 1


def _handle_prune_runs(args: argparse.Namespace) -> int:
    strict_run_ids = (
        read_run_ids_file(args.run_ids_file) if args.run_ids_file else ()
    )
    summary = prune_run_payloads(
        args.bundle,
        run_ids=tuple(args.run_id or ()),
        strict_run_ids=strict_run_ids,
        verification_reports=tuple(args.verification_report or ()),
        force=args.force,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _handle_export_artifacts(args: argparse.Namespace) -> int:
    spec = CloneSpec.default(
        source=ProjectRef.parse(args.source),
        target=ProjectRef.parse(args.target),
        resolution=Resolution.FORENSIC,
        areas=[ProductArea.ARTIFACTS],
    )
    bundle = ArtifactBundleExporter().export(
        spec=spec,
        bundle_root=args.out,
        options=ArtifactExportOptions(
            artifact_types=tuple(args.artifact_type or ()),
            exclude_types=tuple(args.exclude_artifact_type or ()),
            artifact_refs=tuple(args.artifact_ref or ()),
            artifact_limit=args.artifact_limit,
            download=args.artifact_download,
            skip_errors=args.skip_errors,
            include_internal_types=args.include_internal_artifact_types,
            workers=args.artifact_workers,
        ),
    )
    print(bundle)
    return 0


def _handle_import_artifacts(args: argparse.Namespace) -> int:
    _require_destructive_confirmation(
        args,
        "replace_target_sequence",
        "--replace-target-sequence",
        "deletes the target artifact collection and replays it from the selected v0",
    )
    target = ProjectRef.parse(args.target) if args.target else None
    importer = ArtifactBundleImporter()
    mapping = importer.import_bundle(
        bundle_root=args.bundle,
        target=target,
        apply=not args.dry_run,
        options=ArtifactImportOptions(
            artifact_types=tuple(args.artifact_type or ()),
            artifact_refs=tuple(args.artifact_ref or ()),
            allow_existing=args.allow_existing,
            allow_synthetic_run=args.allow_synthetic_run,
            allow_ephemeral_import_run=args.allow_ephemeral_import_run,
            allow_internal_artifact_types=args.allow_internal_artifact_types,
            replace_target_sequence=args.replace_target_sequence,
        ),
    )
    print(mapping)
    # Every selected version was attempted; nonzero when any failed, so a
    # chained workflow stops (same contract as import-runs).
    return 1 if importer.errors else 0


def _handle_verify_artifacts(args: argparse.Namespace) -> int:
    error = _apply_verify_settle_seconds(args)
    if error:
        emit(f"{error}")
        return 2
    target = ProjectRef.parse(args.target) if args.target else None
    report = ArtifactParityVerifier().verify(
        bundle_root=args.bundle,
        target=target,
        out=args.out,
        artifact_types=tuple(args.artifact_type or ()),
        exclude_types=tuple(args.exclude_artifact_type or ()),
        artifact_refs=tuple(args.artifact_ref or ()),
        include_internal_types=args.include_internal_artifact_types,
    )
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    return 0 if report["summary"]["ok"] else 1


def _handle_import_lineage(args: argparse.Namespace) -> int:
    target = ProjectRef.parse(args.target) if args.target else None
    report = ArtifactLineageImporter().import_bundle(
        bundle_root=args.bundle,
        target=target,
        apply=not args.dry_run,
    )
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    return 0 if report["summary"]["ok"] else 1


def _handle_verify_lineage(args: argparse.Namespace) -> int:
    error = _apply_verify_settle_seconds(args)
    if error:
        emit(f"{error}")
        return 2
    target = ProjectRef.parse(args.target) if args.target else None
    report = ArtifactLineageVerifier().verify(
        bundle_root=args.bundle,
        target=target,
        out=args.out,
    )
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    return 0 if report["summary"]["ok"] else 1


def _handle_export_registry(args: argparse.Namespace) -> int:
    index = RegistryBundleExporter().export(
        bundle_root=args.out,
        options=RegistryExportOptions(source_project=args.source_project),
    )
    print(index)
    return 0


def _handle_import_registry(args: argparse.Namespace) -> int:
    _require_destructive_confirmation(
        args,
        "prune_extra_memberships",
        "--prune-extra-memberships",
        "unlinks target registry memberships that are absent from the bundle",
    )
    mapping, import_failures = RegistryBundleImporter().import_bundle(
        bundle_root=args.bundle,
        options=RegistryImportOptions(
            dry_run=args.dry_run,
            create_registries=not args.no_create_registries,
            organization=args.organization,
            extra_bundles=tuple(args.extra_bundle or ()),
            skip_acls=args.skip_acls,
            prune_extra_memberships=args.prune_extra_memberships,
        ),
    )
    print(mapping)
    # Same contract as import-runs: every record is attempted, then a
    # nonzero exit stops chained workflows from verifying a knowingly
    # incomplete import (e.g. links unresolved because a contributing
    # project has not been migrated yet).
    return 1 if import_failures else 0


def _handle_verify_registry(args: argparse.Namespace) -> int:
    report = RegistryLinkVerifier().verify(
        bundle_root=args.bundle,
        out=args.out,
        extra_bundles=tuple(args.extra_bundle or ()),
    )
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    return 0 if report["summary"]["ok"] else 1


def _handle_export_reports(args: argparse.Namespace) -> int:
    spec = CloneSpec.default(
        source=ProjectRef.parse(args.source),
        target=ProjectRef.parse(args.target),
        resolution=Resolution.FORENSIC,
        areas=[ProductArea.REPORTS],
    )
    bundle = ReportBundleExporter().export(
        spec=spec,
        bundle_root=args.out,
        options=ReportExportOptions(
            report_ids=tuple(args.report_id or ()),
            report_limit=args.report_limit,
        ),
    )
    print(bundle)
    return 0


def _handle_import_reports(args: argparse.Namespace) -> int:
    target = ProjectRef.parse(args.target) if args.target else None
    mapping = ReportBundleImporter().import_bundle(
        bundle_root=args.bundle,
        target=target,
        apply=not args.dry_run,
        include_comments=args.include_comments,
        clear_time_filters=args.clear_time_filters,
    )
    print(mapping)
    return 0


def _handle_verify_reports(args: argparse.Namespace) -> int:
    target = ProjectRef.parse(args.target) if args.target else None
    report = ReportParityVerifier().verify(
        bundle_root=args.bundle,
        target=target,
        out=args.out,
        include_comments=args.include_comments,
        strict=args.strict,
    )
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    return 0 if report["summary"]["ok"] else 1


def _handle_export_sweeps(args: argparse.Namespace) -> int:
    spec = CloneSpec.default(
        source=ProjectRef.parse(args.source),
        target=ProjectRef.parse(args.target),
        resolution=Resolution.FORENSIC,
        areas=[ProductArea.SWEEPS],
    )
    bundle = SweepBundleExporter().export(
        spec=spec,
        bundle_root=args.out,
        options=SweepExportOptions(
            sweep_ids=tuple(args.sweep_id or ()),
            sweep_limit=args.sweep_limit,
        ),
    )
    print(bundle)
    return 0


def _handle_import_sweeps(args: argparse.Namespace) -> int:
    _require_destructive_confirmation(
        args,
        "recreate",
        "--recreate",
        "deletes the mapped target sweeps and their member runs",
    )
    target = ProjectRef.parse(args.target) if args.target else None
    mapping = SweepBundleImporter().import_bundle(
        bundle_root=args.bundle,
        target=target,
        apply=not args.dry_run,
        recreate=args.recreate,
        sweep_ids=tuple(args.sweep_id or ()),
    )
    print(mapping)
    return 0


def _handle_verify_sweeps(args: argparse.Namespace) -> int:
    error = _apply_verify_settle_seconds(args)
    if error:
        emit(f"{error}")
        return 2
    target = ProjectRef.parse(args.target) if args.target else None
    report = SweepParityVerifier().verify(
        bundle_root=args.bundle,
        target=target,
        out=args.out,
    )
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    return 0 if report["summary"]["ok"] else 1


def _handle_audit(args: argparse.Namespace) -> int:
    audit = audit_exact_parity_files(
        bundle_root=args.bundle,
        run_report_path=args.run_report,
        artifact_report_path=args.artifact_report,
        lineage_report_path=args.lineage_report,
        reports_report_path=args.reports_report,
        sweeps_report_path=args.sweeps_report,
        out=args.out,
    )
    print(json.dumps(audit["summary"], indent=2, sort_keys=True))
    from wandb_migrate.audit import audit_exit_code

    return audit_exit_code(audit)


def _handle_replay_system_events(args: argparse.Namespace) -> int:
    if bool(args.source) == bool(args.events_file):
        raise ValueError("specify exactly one of --source or --events-file")

    dest = ProjectRef.parse(args.dest)
    # Presence is guaranteed by the env check in main().
    dest_base_url = os.environ["WANDB_BASE_URL"]
    dest_api_key = os.environ["WANDB_API_KEY"]

    if args.events_file:
        lines = read_events_jsonl(args.events_file)
    else:
        # --source downloads with the same env credentials as the destination.
        # For a source on a different instance, export the events there and
        # replay from the local file with --events-file.
        source = RunRef.parse(args.source)
        source_api = wandb.Api(
            api_key=dest_api_key,
            overrides={"base_url": dest_base_url},
        )
        lines = SystemEventsReplayer(source_api=source_api).download_lines(source)

    options = SystemEventsReplayOptions(
        batch_size=args.batch_size,
        verify=not args.no_verify,
        live=args.live,
        skip_create_dest=args.skip_create_dest,
        exitcode=args.exitcode,
    )
    result = SystemEventsReplayer().replay(
        lines=lines,
        dest=dest,
        dest_base_url=dest_base_url,
        dest_api_key=dest_api_key,
        dest_run_id=args.dest_run_id,
        dest_run_name=args.dest_run_name,
        options=options,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _handle_replay_console_logs(args: argparse.Namespace) -> int:
    if bool(args.source) == bool(args.logs_file):
        raise ValueError("specify exactly one of --source or --logs-file")

    dest = ProjectRef.parse(args.dest)
    # Presence is guaranteed by the env check in main().
    dest_base_url = os.environ["WANDB_BASE_URL"]
    dest_api_key = os.environ["WANDB_API_KEY"]

    if args.logs_file:
        rows = read_log_rows_jsonl(args.logs_file)
    else:
        # --source downloads with the same env credentials as the destination.
        # For a source on a different instance, export the logs there and
        # replay from the local file with --logs-file.
        source = RunRef.parse(args.source)
        source_api = wandb.Api(
            api_key=dest_api_key,
            overrides={"base_url": dest_base_url},
        )
        rows = ConsoleLogsReplayer(source_api=source_api).download_rows(source)

    options = ConsoleLogsReplayOptions(
        batch_size=args.batch_size,
        verify=not args.no_verify,
        live=args.live,
        skip_create_dest=args.skip_create_dest,
        exitcode=args.exitcode,
    )
    result = ConsoleLogsReplayer().replay(
        rows=rows,
        dest=dest,
        dest_base_url=dest_base_url,
        dest_api_key=dest_api_key,
        dest_run_id=args.dest_run_id,
        dest_run_name=args.dest_run_name,
        options=options,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _write_json(payload: dict, out: Path | None) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if out is None:
        print(text, end="")
        return

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
