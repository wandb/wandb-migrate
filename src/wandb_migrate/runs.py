from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shlex
import shutil
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

from wandb_migrate import __version__
from wandb_migrate import target_precheck
from wandb_migrate.native_history_references import verify_native_run_files
from wandb_migrate.native_history_adapter import (
    native_source_is_pinned,
    native_submission_info,
    read_ledger_entries,
    try_native_import,
)
from wandb_migrate.run_bookkeeping import (
    BOOKKEEPING_FILES,
    BOOKKEEPING_FILES_DIR,
    BOOKKEEPING_FILES_MANIFEST,
    verify_native_bookkeeping_files,
)
from wandb_migrate.native_history_bundle import (
    KEYS_INFO_FILE as NATIVE_KEYS_INFO_FILE,
    PARTITION_DIR as NATIVE_PARTITION_DIR,
    SPEC_FILE as NATIVE_SPEC_FILE,
    finalize_native_snapshot,
    native_source_probe,
    stage_native_snapshot,
    summarize_history_import_paths,
    summarize_native_eligibility,
    unavailable_eligibility,
)
from wandb_migrate.bundle_io import (
    atomic_write_json,
    locked_update_json,
    locked_update_jsonl,
)
from wandb_migrate.ledger import JsonlLedger
from wandb_migrate.paths import UnsafePathError, safe_component, safe_join
from wandb_migrate.pressure import (
    is_ambiguous_import_pressure_exception,
    server_pressure_from_exception,
)
from wandb_migrate.redaction import describe_exception, scrub_secrets
from wandb_migrate.progress import (
    Stopwatch,
    collection_total,
    emit,
    format_duration,
    format_progress,
    throughput_suffix,
)
from wandb_migrate.timing import phase, profile_run, timed_call, timed_iter
from wandb_migrate.sdk_logs import failed_file_uploads
from wandb_migrate.sdk_settings import sdk_settings
from wandb_migrate.run_provenance import (
    SOURCE_CREATED_AT,
    SOURCE_CREATED_AT_MISSING,
    imported_run_config,
)
from wandb_migrate.settle import SETTLE_DELAY_SECONDS, verify_settle_attempts
from wandb_migrate.source_reads import (
    export_retry_delays,
    export_retry_seconds,
    is_retryable_source_error,
    jittered_delay,
    retry_source_read,
)
from wandb_migrate.stderr_filter import SuppressStepGuardWarnings
from wandb_migrate.media import (
    MEDIA_FILES_DIR,
    MEDIA_MANIFEST,
    DEFAULT_MEDIA_WORKERS,
    _artifact_version_index,
    IncrementalTableReplay,
    _MEDIA_PATH_PREFIX,
    apply_source_stored_rows,
    collect_media_paths,
    collect_unsupported_media,
    download_run_media_files,
    is_media_placeholder,
    normalize_media_for_compare,
    rebuild_media_values,
    round_floats as _round_floats,
    source_stored_table_rows,
    stage_table_artifact_media,
    strip_media_placeholders,
    verify_media_content,
)
from wandb_migrate.console_logs import (
    CONSOLE_LOGS_FNAME,
    CONSOLE_LOGS_MANIFEST,
    expected_log_line_count,
    gql_download_log_rows_for_run,
    gql_log_line_count,
    read_log_rows_jsonl,
    import_run_console_logs,
    write_log_rows_jsonl,
)
from wandb_migrate.system_events import (
    EVENTS_FNAME,
    EVENTS_MANIFEST,
    RunRef,
    _gql_events_line_count_for_exec,
    gql_download_event_lines_exact,
    PartialEventLines,
    TERMINAL_EXIT_CODES,
    gql_download_event_lines_for_run,
    terminal_exit_code,
    normalize_event_rows_for_compare,
    read_events_jsonl,
    import_run_system_events,
    write_events_jsonl,
)
from wandb_migrate.models import (
    CloneSpec,
    LedgerEvent,
    LedgerStatus,
    ProductArea,
    ProjectRef,
    utc_now_iso,
)


RUNS_INDEX = "runs/index.jsonl"
# Bump when checks become stricter: older proofs must not authorize skip/prune.
# Version 1 requires source creation-time provenance when available.
# Bump when the set of checks a passing report authorizes changes, so reports
# produced before the new check cannot authorize pruning. 2 added the
# bookkeeping-files check to native direct-copy verification.
RUN_VERIFICATION_CONTRACT_VERSION = 2
UNREPLAYABLE_RUN_STATES = {"crashed"}
_DESTRUCTIVE_REPAIR_ATTR = "_wandb_migrate_destructive_repair"


def _mark_destructive_repair(exc: BaseException) -> None:
    try:
        setattr(exc, _DESTRUCTIVE_REPAIR_ATTR, True)
    except Exception:
        pass


def _replace_runs_command(
    bundle_root: Path,
    source_ids: Iterable[str],
    *,
    target: str | None = None,
    prefix: tuple[str, ...] = ("wandb-migrate",),
) -> str:
    """Build a copyable repair command even for option-like ids and paths."""
    args = [*prefix, "import-runs"]
    if target:
        args.append(f"--target={target}")
    args.extend(f"--run-id={source_id}" for source_id in source_ids)
    args.extend(("--replace-existing-runs", "--yes"))
    return shlex.join([*args, "--", str(bundle_root)])


# Internal W&B config singletons for image/media overlays (masks, bounding boxes).
# These hold class label mappings that the UI needs to render overlay toggles and legends.
OVERLAY_SINGLETON_TYPES = {
    "mask/class_labels",
    "bounding_box/class_labels",
    "3d_bounding_box/class_labels",
}


def _extract_overlay_singletons(run: Any, raw_config: dict[str, Any]) -> dict[str, Any]:
    """Extract overlay class-label singletons from a source run's raw configuration.

    In the W&B Public API client, ``run.config`` strips internal keys like ``_wandb``.
    Those internal singletons are kept in ``run.rawconfig`` (or ``run._attrs['rawconfig']``).
    This inspects all locations so ``mask/class_labels`` and ``bounding_box/class_labels``
    are saved to the bundle's metadata.json.
    """
    raw_wandb = None
    rawconfig = getattr(run, "rawconfig", None)
    if isinstance(rawconfig, dict) and "_wandb" in rawconfig:
        raw_wandb = rawconfig.get("_wandb")
    if not isinstance(raw_wandb, dict):
        attrs = getattr(run, "_attrs", None)
        if isinstance(attrs, dict):
            attrs_raw = attrs.get("rawconfig")
            if isinstance(attrs_raw, dict) and "_wandb" in attrs_raw:
                raw_wandb = attrs_raw.get("_wandb")
            elif isinstance(attrs.get("config"), dict) and "_wandb" in attrs["config"]:
                raw_wandb = attrs["config"].get("_wandb")
    if not isinstance(raw_wandb, dict) and isinstance(raw_config, dict):
        raw_wandb = raw_config.get("_wandb")

    overlay_singletons: dict[str, Any] = {}
    if isinstance(raw_wandb, dict):
        if "value" in raw_wandb and isinstance(raw_wandb["value"], dict):
            raw_wandb = raw_wandb["value"]
        for stype in OVERLAY_SINGLETON_TYPES:
            if stype in raw_wandb and isinstance(raw_wandb[stype], dict):
                overlay_singletons[stype] = _json_safe(raw_wandb[stype])
    return overlay_singletons


def _restore_overlay_singletons(run: Any, overlay_singletons: dict[str, Any]) -> None:
    """Restore overlay class label singletons onto the live target run."""
    for stype, entries in overlay_singletons.items():
        if not isinstance(entries, dict):
            continue
        for key, entry in entries.items():
            val = (
                entry.get("value")
                if isinstance(entry, dict) and "value" in entry
                else entry
            )
            if isinstance(val, dict):
                if hasattr(run, "_add_singleton"):
                    try:
                        run._add_singleton(stype, key, val)
                    except Exception:
                        pass
                elif hasattr(run, "config") and isinstance(getattr(run, "config", None), dict):
                    run.config.setdefault("_wandb", {}).setdefault(stype, {})[key] = {
                        "type": stype,
                        "key": key,
                        "value": val,
                    }


# Import-time filestream pacing: how often the SDK transmits buffered
# filestream data (history rows) to the target while a run replay is in
# flight. The SDK default batches a short-lived import run's entire history
# into the single final request that also carries the run-completion marker;
# see the settings comment in _import_run for why that request shape loses
# history on servers that snapshot history the moment a run terminates.
FILE_STREAM_TRANSMIT_INTERVAL_SECONDS = 2.0


def _pressure_payload(pressure: Any) -> dict[str, Any]:
    if pressure is None:
        return {}
    return {
        "http_status": pressure.status_code,
        "retry_after": pressure.retry_after,
    }


def _warn_crashed_state_runs(run_ids: list[str], verb: str) -> None:
    """Set expectations for crashed-state runs at export/import time.

    Without this, the first mention of the limitation the user sees is the
    server_enforced audit blocker at the very end of the pipeline.
    """
    preview = ", ".join(run_ids[:20])
    suffix = f" ... ({len(run_ids) - 20} more)" if len(run_ids) > 20 else ""
    emit(
        f"note: {len(run_ids)} {verb} run(s) ended in the "
        "terminal state 'crashed', which is server-derived and cannot be "
        f"replayed: {preview}{suffix}. All of their data (history, media, "
        "logs, artifacts) migrates normally, but each will land on the "
        "target as finished/failed; verify-runs reports them under "
        "unsupported_state_run_ids without failing, and audit classifies "
        "the state divergence as a server_enforced blocker "
        "(see docs/limitations.md)."
    )


@dataclass(frozen=True)
class RunExportOptions:
    run_limit: int | None = None
    include_internal_keys: bool = False
    page_size: int = 1000
    download_media: bool = True
    download_system_events: bool = True
    download_console_logs: bool = True
    # Loose run files (the Files tab beyond media/artifacts): "none", "code"
    # (code/ + diff.patch — the run's source snapshot), or "all" (every
    # user-uploaded run file, e.g. wandb.save() outputs). Media and
    # import-regenerated bookkeeping files are never in scope.
    run_files: str = "code"
    # Scoped (partitioned) export: only these source run ids, pushed to the
    # server as a filter. A scoped pass merges into the existing bundle index
    # instead of rebuilding it.
    run_ids: tuple[str, ...] = ()
    # A partition scheduler owns the backoff. Stop this scoped pass as soon as
    # server pressure appears instead of adding more requests from the worker.
    stop_on_server_pressure: bool = False
    # Parallelism for media file downloads and run_table artifact staging.
    media_workers: int = DEFAULT_MEDIA_WORKERS
    # Where history rows come from: "artifact" reads the run's wandb-history
    # internal artifact (one bulk parquet download instead of the server-
    # throttled paginated scan), "scan" always uses run.scan_history, and
    # "auto" uses the artifact when its raw max _step matches the run's
    # lastHistoryStep, and the scan otherwise
    # (running runs, stale snapshots, and older backends have no proven
    # complete history artifact).
    history_source: str = "auto"
    # How import-runs will write history: "sdk" (default) replays it through
    # the SDK, so no native snapshot is staged; "native" also stages a native
    # Parquet snapshot per eligible run for the history import API.
    history_import: str = "sdk"
    # Set when a once-per-migration check already ruled direct copy out (for
    # example the target does not serve version two): no run is staged and
    # each records this reason.
    native_unavailable_reason: str | None = None


# History import paths for --history-import. SDK replay stays the default so a
# native-import defect can never affect a migration that did not opt in.
HISTORY_IMPORT_MODES = ("sdk", "native")


class RunBundleExporter:
    def __init__(self, api: Any | None = None) -> None:
        self._api = api
        # Per-run failures from the last export call, in run order
        # ({"id": ..., "state": ..., "error_type": ..., "message": ...}).
        # The export never aborts on a single run, so this is how callers
        # (migrate's export stage) learn that the bundle is incomplete —
        # otherwise a partial export reads as success and the gap only
        # surfaces one stage later, as an import-time strict-id failure.
        self.errors: list[dict[str, Any]] = []

    def export(
        self,
        *,
        spec: CloneSpec,
        bundle_root: Path,
        options: RunExportOptions | None = None,
    ) -> Path:
        options = options or RunExportOptions()
        stopwatch = Stopwatch()
        # Cleared before anything that can raise, so a caller never reads a
        # previous call's failures off an export that died during listing.
        self.errors = []
        api = self._api or _default_wandb_api()
        bundle_root.mkdir(parents=True, exist_ok=True)
        ledger = JsonlLedger(bundle_root)
        run_ids = _union_run_ids(tuple(options.run_ids or ()), ())
        scoped = bool(run_ids)

        manifest = {
            "schema_version": spec.schema_version,
            "wandb_migrate_version": __version__,
            "created_at": utc_now_iso(),
            "source": spec.source.model_dump(mode="json"),
            "target": spec.target.model_dump(mode="json"),
            "surface": "runs",
            "include_internal_keys": options.include_internal_keys,
            "download_system_events": options.download_system_events,
            "download_console_logs": options.download_console_logs,
        }
        runs_selector = spec.selectors.get("runs", {})
        filters = runs_selector.get("filters") or None
        order = runs_selector.get("order", "+created_at")
        if scoped:
            # Server-side selection: never list the whole project for one
            # partition.
            id_filter = {"name": {"$in": list(run_ids)}}
            filters = {"$and": [filters, id_filter]} if filters else id_filter
        selector_limit = runs_selector.get("limit")
        limit = options.run_limit if options.run_limit is not None else selector_limit
        if limit is not None:
            limit = int(limit)

        # Explicit run ids name an exact set, so their server-side traversal
        # does not need a timestamp ordering to choose membership. Use the
        # unique run id itself and avoid the overlapping cursor pages that
        # partitioned exports are specifically intended to survive.
        listing_order = "+name" if scoped else order

        limit_label = "all" if limit is None else str(limit)
        emit(
            f"listing runs from {spec.source.path} "
            f"(resolution={spec.resolution.value}, run_limit={limit_label}) ..."
        )

        runs = api.runs(
            spec.source.path, filters=filters, order=listing_order, per_page=100
        )
        index_path = bundle_root / RUNS_INDEX
        index_path.parent.mkdir(parents=True, exist_ok=True)
        # Left over from an aborted unscoped pass; rebuilt passes own it.
        index_path.with_name("index.previous.jsonl").unlink(missing_ok=True)

        # len() on the paginator reads totalCount off the first page and
        # caches that page, so the export loop reuses it: no extra round trip.
        source_total = collection_total(runs)
        if limit is None:
            run_total = source_total
        elif source_total is None:
            run_total = limit
        else:
            run_total = min(limit, source_total)

        source_runs = _collect_unique_source_runs(
            api=api,
            source=spec.source,
            filters=filters,
            order=listing_order,
            initial_runs=runs,
            limit=limit,
            expected=run_total,
        )
        if scoped:
            listed_ids = {
                run_id
                for run in source_runs
                if isinstance((run_id := getattr(run, "id", None)), str)
            }
            missing_requested = sorted(set(run_ids) - listed_ids)
            if missing_requested:
                preview = ", ".join(missing_requested[:20])
                suffix = " ..." if len(missing_requested) > 20 else ""
                raise RuntimeError(
                    "source did not return "
                    f"{len(missing_requested)} requested run id(s): {preview}{suffix}. "
                    "No run payloads were exported; retry the scoped export, or "
                    "create a fresh partition plan and bundle if the source set "
                    "intentionally changed."
                )
        # Do not leave a fresh bundle looking complete, or overwrite a prior
        # bundle's metadata, when source pagination fails above. The spec uses
        # atomic replacement because concurrent scoped exports of sibling
        # partitions rewrite it simultaneously.
        atomic_write_json(bundle_root / "clone_spec.json", spec.model_dump(mode="json"))
        if not scoped:
            _write_json(bundle_root / "manifest.json", manifest)
        # A scoped pass touches the shared manifest only once, at the end,
        # merging under a lock so it neither clobbers keys written by other
        # surfaces or passes nor races sibling partition exports.
        if not scoped and index_path.exists():
            # Unscoped exports rebuild the whole bundle. Delay removal until
            # the complete unique source set is known: an unstable paginator
            # must not destroy an earlier usable index before failing closed.
            # The old index moves aside rather than deleting outright: a
            # pending native submission pins its run's original index record
            # (sidecar digest included), which the per-run pin check below
            # still needs while the new index is only half written.
            index_path.rename(index_path.with_name("index.previous.jsonl"))

        count = 0
        exported = 0
        failed: list[dict[str, Any]] = []
        # Same list object, so callers see failures accumulate and a fresh
        # export call resets what the previous one reported.
        self.errors = failed
        scoped_records: list[dict[str, Any]] = []
        crashed_ids: list[str] = []
        attempted_ids: list[str] = []
        for run in source_runs:
            count += 1
            run_id = getattr(run, "id", "unknown")
            attempted_ids.append(run_id)
            emit(
                f"exporting run "
                f"{format_progress(count, run_total)}: {run_id} ..."
            )
            run_stopwatch = Stopwatch()
            try:
                if scoped:
                    # Deterministic refresh: a re-exported run starts from a
                    # clean dir so no stale files from a prior pass survive.
                    _discard_partial_run_dir(bundle_root, run_id)
                record = _export_run_with_retry(run, bundle_root, options)
            except Exception as exc:
                # A single unreadable run (e.g. one still `running`, whose history
                # the public API rejects with "Could not find run") must not abort
                # the whole export. Record it, drop any partial bytes, and continue.
                _discard_partial_run_dir(bundle_root, run_id)
                pressure = server_pressure_from_exception(exc)
                pressure_payload = _pressure_payload(pressure)
                # The reason a run was dropped must be readable from the log
                # itself; the end-of-pass summary only has room for ids.
                emit(
                    f"  run {run_id} export failed after "
                    f"{run_stopwatch.elapsed_text()}: {describe_exception(exc)}"
                )
                ledger.append(
                    LedgerEvent(
                        stage="export",
                        area=ProductArea.RUNS,
                        status=LedgerStatus.ERROR,
                        source_id=run_id,
                        error_type=type(exc).__name__,
                        message=str(exc),
                        payload=pressure_payload,
                    )
                )
                failed.append(
                    {
                        "id": run_id,
                        "state": getattr(run, "state", None),
                        "error_type": type(exc).__name__,
                        "message": scrub_secrets(str(exc)),
                        **pressure_payload,
                    }
                )
                if pressure is not None and options.stop_on_server_pressure:
                    break
                continue
            if scoped:
                scoped_records.append(record)
            else:
                _append_jsonl(index_path, record)
            if record.get("state") in UNREPLAYABLE_RUN_STATES:
                crashed_ids.append(run_id)
            exported += 1
            run_seconds = run_stopwatch.elapsed
            emit(
                f"exported {run_id} "
                f"({record['history_rows']} history rows, "
                f"{record.get('events_rows', 0)} system-event rows, "
                f"{record.get('logs_rows', 0)} console-log rows, "
                f"{record.get('media_files', 0)} media files) "
                f"in {format_duration(run_seconds)}"
                f"{throughput_suffix(record['history_rows'], run_seconds, 'history rows')}"
            )
            ledger.append(
                LedgerEvent(
                    stage="export",
                    area=ProductArea.RUNS,
                    status=LedgerStatus.SUCCESS,
                    source_id=run.id,
                    target_id=record["bundle_path"],
                    payload={
                        "history_rows": record["history_rows"],
                        "history_digest": record["history_digest"],
                        "events_rows": record.get("events_rows", 0),
                        "events_digest": record.get("events_digest"),
                        "logs_rows": record.get("logs_rows", 0),
                        "logs_digest": record.get("logs_digest"),
                        "duration_seconds": round(run_seconds, 3),
                    },
                )
            )

        if scoped:
            # A failed re-export has already discarded the run's local dir, so
            # its index record (possibly from an earlier successful pass) must
            # go too: keeping it would point import and verify at files that no
            # longer exist. With the record gone, the strict --run-ids-file
            # check fails with "export that partition first" — the correct
            # repair.
            failed_ids = {item["id"] for item in failed}
            locked_update_jsonl(
                index_path,
                lambda rows: _upsert_index_records(
                    [row for row in rows if row["id"] not in failed_ids],
                    scoped_records,
                ),
            )
            # Exact membership was validated before the loop. A
            # pressure-shortened pass can leave listed runs unattempted; they
            # are not missing from the source.
            missing_source = list(missing_requested)
            attempted_id_set = set(attempted_ids)
            not_attempted_ids = [
                run_id for run_id in run_ids if run_id not in attempted_id_set
            ]
            if missing_source:
                emit(
                    "warning: requested run ids not returned by the "
                    "source project (deleted or inaccessible?): "
                    f"{', '.join(missing_source)}"
                )
            _merge_scoped_export_manifest(
                bundle_root,
                base=manifest,
                exported_ids=[record["id"] for record in scoped_records],
                failed=failed,
                pass_stats={
                    "scoped": True,
                    "requested_run_ids": len(run_ids),
                    "runs_seen": count,
                    "runs_exported": exported,
                    "runs_failed": len(failed),
                    "missing_source_runs": missing_source,
                    "runs_not_attempted": len(not_attempted_ids),
                    "not_attempted_run_ids": not_attempted_ids,
                    "completed_at": utc_now_iso(),
                    "timing": stopwatch.timing(),
                },
            )
        else:
            manifest["runs_seen"] = count
            manifest["runs_exported"] = exported
            manifest["runs_failed"] = len(failed)
            manifest["failed_runs"] = failed
            # `last_export` stays a scoped-pass marker (readers key off its
            # presence), so the unscoped pass records its clock separately.
            manifest["export_timing"] = stopwatch.timing()
            manifest["native_history_eligibility"] = summarize_native_eligibility(_read_jsonl(index_path))
            _write_json(bundle_root / "manifest.json", manifest)
        index_path.with_name("index.previous.jsonl").unlink(missing_ok=True)
        emit(
            f"export complete ({exported}/{count} runs exported"
            f"{f', {len(failed)} failed' if failed else ''}) "
            f"in {stopwatch.elapsed_text()}"
        )
        if crashed_ids:
            _warn_crashed_state_runs(crashed_ids, "exported")
        if failed:
            preview = ", ".join(f"{item['id']}({item['state']})" for item in failed[:20])
            suffix = " ..." if len(failed) > 20 else ""
            emit(
                f"exported {exported}/{count} runs; "
                f"skipped {len(failed)} unreadable run(s): {preview}{suffix}"
            )
        return bundle_root


class RunBundleImporter:
    def __init__(self, api: Any | None = None) -> None:
        # Only used by --replace-existing-runs; plain importing never needs a
        # public API client (wandb.init carries its own).
        self._api = api
        # Per-run failures from the last import_bundle call, in run order
        # ({"id": ..., "error": ...}). The import never aborts on a single
        # run, so this is how callers (the CLI exit code) learn that some
        # runs did not land.
        self.errors: list[dict[str, Any]] = []

    def import_bundle(
        self,
        *,
        bundle_root: Path,
        target: ProjectRef | None = None,
        apply: bool = False,
        incremental_tables: str = "replay",
        run_ids: tuple[str, ...] = (),
        sweeps: tuple[str, ...] = (),
        strict_run_ids: tuple[str, ...] = (),
        allow_unmapped_sweeps: bool = False,
        replace_existing: bool = False,
        stop_on_server_pressure: bool = False,
        history_import: str = "sdk",
    ) -> Path:
        errors: list[dict[str, Any]] = []
        self.errors = errors
        spec = CloneSpec.model_validate_json((bundle_root / "clone_spec.json").read_text())
        target = target or spec.target
        records = _read_unique_run_records(bundle_root / RUNS_INDEX)
        selected_ids = _union_run_ids(run_ids, strict_run_ids)
        scoped = bool(selected_ids or sweeps)
        if scoped:
            records = _select_run_records(bundle_root, records, selected_ids, sweeps)
            # Ids from --run-ids-file are a frozen partition contract: importing
            # a silent subset would make "partition imported" a lie, so any id
            # missing from the bundle index is a hard error (ad-hoc --run-id
            # ids keep the softer warning printed by _select_run_records).
            _require_strict_run_ids(records, strict_run_ids)
        # Applied source-sweep-id -> target-sweep-id entries from a prior
        # `import-sweeps`. Runs created with the mapped sweep id become
        # native sweep members (the server only honors membership at run
        # creation), which is why the recommended order runs import-sweeps first.
        sweep_map = _target_sweep_ids(bundle_root)
        if apply and not allow_unmapped_sweeps:
            _ensure_sweeps_are_mapped(bundle_root, records, sweep_map)
        # All local bundle validation must finish before a writing import can
        # create the target project.
        if apply:
            target_precheck.ensure_target_project(target)
        ledger = JsonlLedger(bundle_root)
        mapping: dict[str, Any] = {"runs": {}}
        mapping_path = bundle_root / "target" / "mapping.json"
        total = len(records)
        stopwatch = Stopwatch()
        emit(
            f"importing {total} run(s) into {target.path} "
            f"({'writing' if apply else 'dry-run'}) ..."
        )
        crashed_ids = [
            record["id"]
            for record in records
            if record.get("state") in UNREPLAYABLE_RUN_STATES
        ]
        if crashed_ids:
            _warn_crashed_state_runs(crashed_ids, "selected")
        # Runs deleted by `import-sweeps --recreate` are marked in the mapping
        # because their ids are tombstoned; a plain import lands each one
        # under a fresh repair id (no flag needed — the deletion already
        # happened, and retrying the source id would hang wandb.init).
        recreate_deleted: dict[str, str] = {}
        if apply:
            recreate_deleted = _recreate_deleted_ids(bundle_root, target)
        pending_replacements = (
            _pending_replacements(bundle_root, target) if apply else {}
        )
        replace_api = None
        prior_target_ids = _target_run_ids(bundle_root, target) if apply else {}
        if replace_existing and apply:
            replace_api = self._api or _default_wandb_api()
            # Renames from earlier replace passes: the previous repair run is
            # what must be deleted, and its -rN counter is where the next
            # repair id starts (deleted ids probe as missing but stay
            # reserved, so re-probing them would collide).
            prior_target_ids = _target_run_ids(bundle_root, target)
            # A recreate may have deleted a member that was already under a
            # repair id; its mark carries that id, so the counter starts
            # after it instead of re-probing the tombstoned repair id.
            for marked_id, deleted_id in recreate_deleted.items():
                prior_target_ids.setdefault(marked_id, deleted_id)
        guard_api: Any = None

        def _guard_api() -> Any:
            nonlocal guard_api
            if guard_api is None:
                guard_api = self._api or _default_wandb_api()
            return guard_api

        attempted = 0
        for position, record in enumerate(records, start=1):
            attempted = position
            source_id = record["id"]
            target_run_id: str | None = None
            replacement_prior_target_id: str | None = None
            replacement_delete_confirmed = False
            target_mutation_attempted = False

            def _reserve_repair_id(
                target_id: str,
                *,
                prior_target_id: str | None = None,
                delete_confirmed: bool = False,
            ) -> None:
                reservation = {
                    "target_id": target_id,
                    "source_name": record.get("name"),
                    "target_project": target.path,
                    "status": (
                        "replacement pending"
                        if prior_target_id is not None
                        else "repair import pending"
                    ),
                }
                if prior_target_id is not None:
                    reservation["prior_target_id"] = prior_target_id
                if delete_confirmed:
                    reservation["replacement_delete_confirmed"] = True
                mapping["runs"][source_id] = reservation

                def _reserve(current: dict[str, Any]) -> dict[str, Any]:
                    current.setdefault("runs", {})[source_id] = reservation
                    return current

                locked_update_json(mapping_path, _reserve, default={"runs": {}})

            def _mark_replacement_write_started() -> None:
                if replacement_prior_target_id is None:
                    return

                def _mark(current: dict[str, Any]) -> dict[str, Any]:
                    entry = current.setdefault("runs", {}).setdefault(source_id, {})
                    entry["status"] = "replacement repair required: target write started"
                    return current

                _mark(mapping)
                locked_update_json(mapping_path, _mark, default={"runs": {}})

            run_stopwatch = Stopwatch()
            try:
                if apply:
                    emit(
                        f"importing run "
                        f"{format_progress(position, total)}: {source_id} "
                        f"({record.get('history_rows', 0)} history rows) ..."
                    )
                    if record.get("payload_pruned"):
                        # prune-runs deleted this run's history/events/logs/
                        # media payloads; replaying now would create an empty
                        # target run and look like a successful import.
                        raise ValueError(
                            "run payload was pruned from the bundle "
                            "(prune-runs); re-export this run's partition "
                            "before re-importing it"
                        )
                    pending = pending_replacements.get(source_id)
                    if pending is not None:
                        (
                            target_run_id,
                            replacement_prior_target_id,
                            repair_required,
                            replacement_delete_confirmed,
                        ) = pending
                        if replace_api is None and not replacement_delete_confirmed:
                            refusal = ValueError(
                                "a previous replacement still requires destructive "
                                "confirmation and cannot be resumed by a plain import. "
                                "Continue it with:\n  "
                                + _replace_runs_command(
                                    bundle_root,
                                    (source_id,),
                                    target=(
                                        target.path if target != spec.target else None
                                    ),
                                )
                            )
                            if repair_required:
                                _mark_destructive_repair(refusal)
                            raise refusal
                        if repair_required and replace_api is None:
                            refusal = ValueError(
                                "a previous replacement may have partially written "
                                "this target run and cannot be resumed safely. Repair "
                                "it deterministically with:\n  "
                                + _replace_runs_command(
                                    bundle_root,
                                    (source_id,),
                                    target=(
                                        target.path if target != spec.target else None
                                    ),
                                )
                            )
                            _mark_destructive_repair(refusal)
                            raise refusal
                        if not replacement_delete_confirmed:
                            target_mutation_attempted = _delete_existing_target_run(
                                _guard_api(), target, replacement_prior_target_id
                            )
                        if replace_api is None:
                            _refuse_partial_incremental_reimport(
                                _guard_api,
                                bundle_root,
                                record,
                                target,
                                target_overridden=target != spec.target,
                                target_run_id=target_run_id,
                            )
                    if replace_api is not None and (pending is None or repair_required):
                        prior_target_id = target_run_id or prior_target_ids.get(
                            source_id, source_id
                        )
                        # The server reserves deleted run ids (undelete
                        # window), so choose and persist a fresh id before
                        # deleting anything. An interrupted replacement can
                        # then resume the exact transaction.
                        target_run_id = _next_repair_id(
                            replace_api,
                            target,
                            source_id,
                            prior_target_id,
                        )
                        replacement_prior_target_id = prior_target_id
                        _reserve_repair_id(
                            target_run_id, prior_target_id=prior_target_id
                        )
                        target_mutation_attempted = (
                            _delete_existing_target_run(
                                replace_api, target, prior_target_id
                            )
                            or target_mutation_attempted
                        )
                        emit(
                            f"  re-importing {source_id} as "
                            f"{target_run_id} (deleted run ids are reserved "
                            "server-side and cannot be recreated)"
                        )
                    elif pending is not None:
                        emit(
                            f"  continuing replacement of "
                            f"{source_id} as {target_run_id}"
                        )
                    elif source_id in recreate_deleted:
                        # This run's target counterpart was deleted by
                        # import-sweeps --recreate and its id is reserved
                        # server-side, so mint a fresh repair id exactly like
                        # --replace-existing-runs does (minus the delete —
                        # that already happened). The rename lands in the
                        # mapping, and verify/repair follow it automatically.
                        target_run_id = _next_repair_id(
                            _guard_api(),
                            target,
                            source_id,
                            recreate_deleted[source_id],
                        )
                        replacement_prior_target_id = recreate_deleted[source_id]
                        replacement_delete_confirmed = True
                        _reserve_repair_id(
                            target_run_id,
                            prior_target_id=replacement_prior_target_id,
                            delete_confirmed=True,
                        )
                        emit(
                            f"  run {source_id} was deleted by "
                            f"import-sweeps --recreate; importing as "
                            f"{target_run_id} (deleted run ids are reserved "
                            "server-side and cannot be recreated)"
                        )
                    else:
                        target_run_id = prior_target_ids.get(source_id)
                        if target_run_id is not None:
                            emit(
                                f"  continuing {source_id} as "
                                f"recorded target run {target_run_id}"
                            )
                        # --replace-existing-runs always imports a brand-new
                        # target run (fresh repair id), which is exactly the
                        # state this guard exists to require, so the check
                        # only runs without the flag.
                        _refuse_partial_incremental_reimport(
                            _guard_api,
                            bundle_root,
                            record,
                            target,
                            target_overridden=target != spec.target,
                            target_run_id=target_run_id,
                        )
                    # The SDK's step guard warns once per history row it
                    # refuses, which is expected whenever a re-import lands
                    # on rows the target already holds. Swallow those lines
                    # and report a single count per run instead of letting
                    # thousands of them bury the progress output.
                    _mark_replacement_write_started()
                    with SuppressStepGuardWarnings() as step_guard:
                        target_id = _import_run(
                            bundle_root,
                            record,
                            target,
                            sweep_map,
                            incremental_tables=incremental_tables,
                            target_run_id=target_run_id,
                            target_overridden=target != spec.target,
                            history_import=history_import,
                        )
                    if step_guard.dropped_rows:
                        emit(
                            f"  run {source_id}: "
                            f"{step_guard.dropped_rows} history row(s) already "
                            "present on the target, dropped by the SDK step "
                            "guard (expected on re-import)"
                        )
                    run_seconds = run_stopwatch.elapsed
                    history_rows = int(record.get("history_rows", 0) or 0)
                    renamed = f" -> {target_id}" if target_id != source_id else ""
                    path_info = native_submission_info(bundle_root, target.path, target_id)
                    path_note = ""
                    if path_info.get("history_import_path") == "direct_copy":
                        path_note = ", direct copy"
                    elif history_import == "native" and path_info:
                        path_note = (
                            f", sdk replay ({path_info.get('history_import_reason')})"
                        )
                    emit(
                        f"  imported {source_id}{renamed} in "
                        f"{format_duration(run_seconds)} ({history_rows} history rows"
                        f"{throughput_suffix(history_rows, run_seconds, 'history rows')}"
                        f"{path_note})"
                    )
                    status = LedgerStatus.SUCCESS
                    message = "imported"
                else:
                    target_id = source_id
                    status = LedgerStatus.SKIP
                    message = "dry-run"
                mapping["runs"][source_id] = {
                    "target_id": target_id,
                    "source_name": record.get("name"),
                    "target_project": target.path,
                    **native_submission_info(bundle_root, target.path, target_id),
                }
                ledger.append(
                    LedgerEvent(
                        stage="import",
                        area=ProductArea.RUNS,
                        status=status,
                        source_id=source_id,
                        target_id=target_id,
                        message=message,
                        payload={"duration_seconds": round(run_stopwatch.elapsed, 3)},
                    )
                )
            except Exception as exc:
                # A single run that fails to replay must not abort the rest of
                # the import. Record it and continue; verify is the gate. The
                # full message goes to stderr as well as the ledger/mapping —
                # guard refusals carry a copy-pasteable repair command the
                # operator should see without opening the ledger.
                pressure = server_pressure_from_exception(exc)
                ambiguous_pressure = is_ambiguous_import_pressure_exception(exc)
                destructive_repair_required = (
                    target_mutation_attempted
                    or bool(getattr(exc, _DESTRUCTIVE_REPAIR_ATTR, False))
                )
                native_resume = bool(getattr(exc, "native_history_resume_required", False))
                if native_resume:
                    ambiguous_pressure = False
                    # A permanent commit failure keeps its destructive repair:
                    # delete the destination run and migrate it again.
                    destructive_repair_required = bool(
                        getattr(exc, "native_history_permanent_failure", False)
                    )
                pressure_payload = _pressure_payload(pressure)
                if native_resume:
                    pressure_payload["native_history_resume_required"] = True
                if ambiguous_pressure:
                    pressure_payload["ambiguous_server_pressure"] = True
                error_detail = describe_exception(exc)
                if ambiguous_pressure:
                    error_detail += (
                        "; the target may have partially accepted this run write, "
                        "so do not retry it without checking the target first"
                    )
                emit(
                    f"  run {source_id} failed to import: "
                    f"{error_detail}"
                )
                ledger.append(
                    LedgerEvent(
                        stage="import",
                        area=ProductArea.RUNS,
                        status=LedgerStatus.ERROR,
                        source_id=source_id,
                        error_type=type(exc).__name__,
                        message=str(exc),
                        payload=pressure_payload,
                    )
                )
                error_entry: dict[str, Any] = {
                    # Keep the only durable pointer to a chosen repair id so
                    # an explicit repair can replace a possibly-partial run.
                    "target_id": target_run_id
                    or prior_target_ids.get(source_id),
                    "source_name": record.get("name"),
                    "target_project": target.path,
                    "status": f"error: {error_detail}",
                }
                if native_resume:
                    error_entry["target_id"] = exc.target_run_id
                    error_entry["native_history_job_id"] = exc.native_history_job_id
                    error_entry["native_history_resume_required"] = True
                if source_id in recreate_deleted and target_run_id is None:
                    # Id selection failed before a repair id was reserved.
                    error_entry["target_id"] = None
                    error_entry["prior_target_id"] = recreate_deleted[source_id]
                elif replacement_prior_target_id is not None:
                    error_entry["prior_target_id"] = replacement_prior_target_id
                    if replacement_delete_confirmed:
                        error_entry["replacement_delete_confirmed"] = True
                    replacement_status = (
                        "replacement repair required"
                        if destructive_repair_required or ambiguous_pressure
                        else "replacement pending"
                    )
                    error_entry["status"] = (
                        f"{replacement_status}: {error_detail}"
                    )
                mapping["runs"][source_id] = error_entry
                errors.append(
                    {
                        "id": source_id,
                        "error": error_detail,
                        "destructive_repair_required": destructive_repair_required,
                        **pressure_payload,
                    }
                )
                if (pressure is not None or ambiguous_pressure) and stop_on_server_pressure:
                    break
                continue

        not_attempted = total - attempted
        emit(
            f"run import complete ({attempted - len(errors)}/{total} "
            f"{'imported' if apply else 'planned'}"
            f"{f', {len(errors)} failed' if errors else ''}"
            f"{f', {not_attempted} not attempted' if not_attempted else ''}) "
            f"in {stopwatch.elapsed_text()}"
        )
        last_import = {
            "scoped": scoped,
            "dry_run": not apply,
            "runs_selected": total,
            "runs_imported": attempted - len(errors) if apply else 0,
            "runs_failed": len(errors),
            "runs_not_attempted": not_attempted,
            "timing": stopwatch.timing(),
        }
        if errors and apply:
            preview = ", ".join(f"{item['id']}" for item in errors[:20])
            suffix = " ..." if len(errors) > 20 else ""
            emit(
                f"imported with {len(errors)} run error(s): {preview}{suffix}"
            )

        if not apply or scoped:
            # Merge this pass's entries into the file's *current* contents at
            # write time (not into a copy read before the pass started), under
            # an advisory lock: concurrent partition imports must not lose each
            # other's mapping entries, and a scoped pass must not clobber the
            # full mapping written by a previous pass.
            def _merge_mapping(current: dict[str, Any]) -> dict[str, Any]:
                current.setdefault("runs", {})
                if apply:
                    current["runs"].update(mapping["runs"])
                    current["last_import"] = last_import
                else:
                    for source_id, entry in mapping["runs"].items():
                        current["runs"].setdefault(source_id, entry)
                return current

            locked_update_json(mapping_path, _merge_mapping, default={"runs": {}})
        else:
            mapping["last_import"] = last_import
            atomic_write_json(mapping_path, mapping)
        if apply:
            record_history_import_paths(bundle_root, target.path)
        return mapping_path


class RunParityVerifier:
    def __init__(self, api: Any | None = None) -> None:
        self._api = api

    def verify(
        self,
        *,
        bundle_root: Path,
        target: ProjectRef | None = None,
        include_internal_keys: bool = False,
        deep_media: bool = False,
        out: Path | None = None,
        run_ids: tuple[str, ...] = (),
        strict_run_ids: tuple[str, ...] = (),
        history_page_size: int | None = None,
    ) -> dict[str, Any]:
        selected_ids = _union_run_ids(run_ids, strict_run_ids)
        scoped = bool(selected_ids)
        if scoped and out is None:
            # The default report path is the project-wide gate audit
            # reads; a partition pass must never overwrite it.
            raise ValueError(
                "scoped verify requires --out (an explicit report path such as "
                "verification_p001.json) so the project-wide "
                "target/verification.json is not overwritten"
            )
        spec = CloneSpec.model_validate_json((bundle_root / "clone_spec.json").read_text())
        target = target or spec.target
        api = self._api or _default_wandb_api()
        stopwatch = Stopwatch()
        report: dict[str, Any] = {
            "generated_at": utc_now_iso(),
            "source": spec.source.model_dump(mode="json"),
            "target": target.model_dump(mode="json"),
            "surface": "runs",
            "include_internal_keys": include_internal_keys,
            "deep_media": deep_media,
            "runs": [],
            "summary": {},
            "caveats": [
                "created_at, backend runtime metadata, custom charts, and artifacts are not part of this run-surface parity check",
                "history-row null placeholders are normalized away because W&B does not preserve them through run.log replay",
                "crashed terminal states are not directly replayable through the W&B SDK finish path; runs whose only divergence is such a state are reported under unsupported_state_run_ids and do not fail verification",
                "history, summary, and system-event floats are rounded to 6 decimal places before comparison to tolerate backend re-serialization precision drift",
            "system events are compared by content with the importing-added _wandb marker normalized away; transient target-side download failures are retried for up to the verify settle window (default one minute, --verify-settle-seconds) and then fail the run (re-run verify-runs to retry)",
                "incremental tables are replayed natively by default and materialized as regular tables with --incremental-tables materialize (or when a series cannot be replayed); placeholders are compared on canonical shape and content parity requires --deep-media",
                "partitioned-table, joined-table, and eval-table media cannot be rebuilt in the target; occurrences are listed per run under unsupported_media and their content is not verified",
            ],
        }
        if deep_media:
            report["caveats"].append(
                "deep media verification downloads target table/plotly/graph/batched-image "
                "files and compares table cells, chart and graph JSON, and image bytes; "
                "placeholders without bundled bytes are recorded as skipped, not failed"
            )

        ok_count = 0
        failed = []
        unsupported_state_ids: list[str] = []
        unsupported_state_count = 0
        unsupported_media_count = 0
        payload_pruned_ids: list[str] = []
        tables_capped_ids: list[str] = []
        records = _read_unique_run_records(bundle_root / RUNS_INDEX)
        if scoped:
            records = _select_run_records(bundle_root, records, selected_ids, ())
            _require_strict_run_ids(records, strict_run_ids)
        # Runs re-imported by --replace-existing-runs land under a repair id;
        # the mapping is the contract that lets verify find them.
        target_run_ids = _target_run_ids(bundle_root, target)
        verification_inputs = run_verification_inputs(
            bundle_root, target, (record["id"] for record in records)
        )
        emit(
            f"verifying {len(records)} run(s) against {target.path} "
            "(lagging history/events polls can add up to a minute per run) ..."
        )
        for position, record in enumerate(records, start=1):
            source_id = record["id"]
            emit(
                f"verifying run {format_progress(position, len(records))}: "
                f"{source_id} ..."
            )
            result = _verify_run(
                api,
                bundle_root,
                record,
                target,
                include_internal_keys,
                deep_media,
                target_run_id=target_run_ids.get(source_id),
                history_page_size=history_page_size or 1000,
            )
            result.update(verification_inputs[source_id])
            report["runs"].append(result)
            unsupported_state_count += len(result.get("unsupported", []))
            unsupported_media_count += result.get("unsupported_media_count", 0)
            if result.get("payload_pruned"):
                payload_pruned_ids.append(source_id)
                emit(
                    f"  run {source_id} payload was pruned from the "
                    "bundle: history compared by row count only (re-export "
                    "the partition for full content verification)"
                )
            if result.get("tables_capped_on_source"):
                tables_capped_ids.append(source_id)
            if result.get("unsupported"):
                unsupported_state_ids.append(source_id)
                emit(
                    f"  run {source_id} source state is unreplayable "
                    f"({', '.join(result['unsupported'])}, replayed as "
                    f"{result.get('state_replayed_as')!r}); reported as "
                    "unsupported, not failed"
                )
            if result["ok"]:
                ok_count += 1
            else:
                failed.append(source_id)
                emit(
                    f"  run {source_id} failed verification: "
                    f"{'; '.join(result['mismatches'][:3])}"
                )

        total = len(report["runs"])
        report["summary"] = {
            "ok": len(failed) == 0,
            "runs_checked": total,
            "runs_ok": ok_count,
            "runs_failed": len(failed),
            "failed_run_ids": failed[:100],
            "unsupported_state_mismatches": unsupported_state_count,
            "unsupported_state_run_ids": unsupported_state_ids[:100],
            "unsupported_media_placeholders": unsupported_media_count,
        }
        if scoped:
            # Only added on scoped passes so unscoped reports stay byte-identical.
            report["summary"]["scoped"] = True
            report["summary"]["runs_selected"] = len(records)
        if payload_pruned_ids:
            # Only added when pruned runs exist so unpruned reports keep
            # their exact previous shape.
            report["summary"]["payload_pruned_runs"] = len(payload_pruned_ids)
            report["summary"]["payload_pruned_run_ids"] = payload_pruned_ids[:100]
        if tables_capped_ids:
            report["summary"]["tables_capped_on_source_runs"] = len(tables_capped_ids)
            report["summary"]["tables_capped_on_source_run_ids"] = (
                tables_capped_ids[:100]
            )
        report["timing"] = stopwatch.timing()
        emit(
            f"run verification complete ({ok_count}/{total} ok"
            f"{f', {len(failed)} failed' if failed else ''}) "
            f"in {stopwatch.elapsed_text()}"
        )
        if out:
            _write_json(out, report)
        else:
            _write_json(bundle_root / "target" / "verification.json", report)
        return report


class RunStateRepairer:
    def __init__(
        self,
        api: Any | None = None,
        repair_killed_run_state: Callable[[ProjectRef, str], None] | None = None,
        repair_failed_run_state: Callable[[ProjectRef, str], None] | None = None,
    ) -> None:
        self._api = api
        # One resume-and-finish per replayable terminal state; the injectable
        # hooks keep tests off the network.
        self._repairers: dict[str, Callable[[ProjectRef, str], None]] = {
            "killed": repair_killed_run_state or _repair_killed_run_state,
            "failed": repair_failed_run_state or _repair_failed_run_state,
        }

    def repair(
        self,
        *,
        bundle_root: Path,
        target: ProjectRef | None = None,
        apply: bool = False,
        out: Path | None = None,
    ) -> dict[str, Any]:
        spec = CloneSpec.model_validate_json((bundle_root / "clone_spec.json").read_text())
        target = target or spec.target
        api = self._api or _default_wandb_api()
        ledger = JsonlLedger(bundle_root)
        stopwatch = Stopwatch()
        report: dict[str, Any] = {
            "generated_at": utc_now_iso(),
            "source": spec.source.model_dump(mode="json"),
            "target": target.model_dump(mode="json"),
            "surface": "run_states",
            "apply": apply,
            "repairs": [],
            "summary": {},
        }

        emit(
            f"scanning bundle for failed/killed source runs to repair in {target.path} "
            f"({'writing' if apply else 'dry-run'}) ..."
        )
        # Runs re-imported by --replace-existing-runs live under a repair id;
        # repairing the (deleted) source id would silently do nothing.
        target_run_ids = _target_run_ids(bundle_root, target)
        for record in _read_unique_run_records(bundle_root / RUNS_INDEX):
            try:
                metadata = json.loads(
                    (_record_dir(bundle_root, record["bundle_path"]) / "metadata.json").read_text()
                )
            except OSError as exc:
                # A record whose run dir is gone (manually deleted bundle
                # files) must be reported per-run, not abort the whole scan.
                # Without its metadata the source state is unknown, so the
                # run cannot be proven repair-free.
                report["repairs"].append(
                    {
                        "id": record["id"],
                        "target_id": target_run_ids.get(record["id"], record["id"]),
                        "source_state": None,
                        "target_state_before": None,
                        "target_state_after": None,
                        "status": "unreadable-bundle-record",
                        "ok": False,
                        "error_type": type(exc).__name__,
                        "message": (
                            f"bundle metadata unreadable ({exc}); re-export "
                            "this run's partition and re-run repair-run-states"
                        ),
                    }
                )
                ledger.append(
                    LedgerEvent(
                        stage="repair-run-state",
                        area=ProductArea.RUNS,
                        status=LedgerStatus.ERROR,
                        source_id=record["id"],
                        error_type=type(exc).__name__,
                        message=str(exc),
                    )
                )
                emit(
                    f"  run {record['id']}: bundle metadata unreadable, "
                    "state repair skipped (re-export its partition and re-run)"
                )
                continue
            source_state = metadata.get("state")
            if source_state not in self._repairers:
                continue

            source_id = metadata["id"]
            target_run_id = target_run_ids.get(source_id, source_id)
            emit(
                f"repairing run state: {source_id} "
                "(state poll can take up to a minute) ..."
            )
            result: dict[str, Any] = {
                "id": source_id,
                "target_id": target_run_id,
                "source_state": source_state,
                "target_state_before": None,
                "target_state_after": None,
                "status": "pending",
                "ok": False,
            }
            try:
                target_state_before = _target_run_state(api, target, target_run_id)
                result["target_state_before"] = target_state_before
                if target_state_before == source_state:
                    result["target_state_after"] = target_state_before
                    result["status"] = f"already-{source_state}"
                    result["ok"] = True
                    ledger_status = LedgerStatus.SKIP
                    message = f"already {source_state}"
                elif not apply:
                    result["target_state_after"] = target_state_before
                    result["status"] = "would-repair"
                    result["ok"] = True
                    ledger_status = LedgerStatus.SKIP
                    message = "dry-run"
                else:
                    self._repairers[source_state](target, target_run_id)
                    target_state_after = _poll_target_run_state(
                        target=target,
                        run_id=target_run_id,
                        desired_state=source_state,
                        api_factory=self._api_factory,
                    )
                    result["target_state_after"] = target_state_after
                    result["status"] = "repaired" if target_state_after == source_state else "failed"
                    result["ok"] = target_state_after == source_state
                    ledger_status = LedgerStatus.SUCCESS if result["ok"] else LedgerStatus.ERROR
                    message = result["status"]

                ledger.append(
                    LedgerEvent(
                        stage="repair-run-state",
                        area=ProductArea.RUNS,
                        status=ledger_status,
                        source_id=source_id,
                        target_id=target_run_id,
                        message=message,
                        payload={
                            "source_state": source_state,
                            "target_state_before": result["target_state_before"],
                            "target_state_after": result["target_state_after"],
                        },
                    )
                )
            except Exception as exc:
                result["status"] = "failed"
                result["error_type"] = type(exc).__name__
                result["message"] = scrub_secrets(str(exc))
                ledger.append(
                    LedgerEvent(
                        stage="repair-run-state",
                        area=ProductArea.RUNS,
                        status=LedgerStatus.ERROR,
                        source_id=source_id,
                        error_type=type(exc).__name__,
                        message=str(exc),
                    )
                )
            report["repairs"].append(result)

        repairs = report["repairs"]
        report["summary"] = {
            "ok": all(item["ok"] for item in repairs),
            "runs_checked": len(repairs),
            "already_killed": sum(item["status"] == "already-killed" for item in repairs),
            "already_failed": sum(item["status"] == "already-failed" for item in repairs),
            "would_repair": sum(item["status"] == "would-repair" for item in repairs),
            "repaired": sum(item["status"] == "repaired" for item in repairs),
            "failed": sum(not item["ok"] for item in repairs),
            "failed_run_ids": [item["id"] for item in repairs if not item["ok"]][:100],
        }
        report["timing"] = stopwatch.timing()
        emit(
            f"run-state repair complete ({len(repairs)} failed/killed run(s) checked, "
            f"{report['summary']['repaired']} repaired, "
            f"{report['summary']['already_killed'] + report['summary']['already_failed']} already correct, "
            f"{report['summary']['failed']} failed) in {stopwatch.elapsed_text()}"
        )
        if out:
            _write_json(out, report)
        else:
            _write_json(bundle_root / "target" / "run_state_repair.json", report)
        return report

    def _api_factory(self) -> Any:
        if self._api is not None:
            return self._api
        return _default_wandb_api()


def _export_run(run: Any, bundle_root: Path, options: RunExportOptions) -> dict[str, Any]:
    export_started = time.monotonic()
    if native_source_is_pinned(bundle_root, run.id):
        index_path = bundle_root / RUNS_INDEX
        previous_path = index_path.with_name("index.previous.jsonl")
        # During an unscoped re-export the original records live in the
        # renamed previous index; outside it the live index is authoritative.
        previous = next(
            (item for item in _read_unique_run_records(previous_path) if item["id"] == run.id),
            None,
        ) if previous_path.exists() else None
        if previous is None:
            previous = next(
                (item for item in _read_unique_run_records(index_path) if item["id"] == run.id),
                None,
            )
        if previous is None:
            raise ValueError("A native submission pins this source snapshot; restore its original bundle index")
        pinned_dir = _record_dir(bundle_root, previous["bundle_path"])
        spec_path = pinned_dir / NATIVE_SPEC_FILE
        if spec_path.is_symlink() or not spec_path.exists() or _file_sha256(spec_path) != previous.get("native_history_spec_digest"):
            raise ValueError("A native submission pins this source snapshot; restore its original sidecar")
        from wandb_migrate.native_history_client import NativeHistoryClient
        pinned_spec = json.loads(spec_path.read_text())
        NativeHistoryClient.validate_object(
            pinned_dir / NATIVE_PARTITION_DIR / NATIVE_KEYS_INFO_FILE,
            pinned_spec["keys_info"]["size"],
            pinned_spec["keys_info"]["sha256"],
        )
        for partition in pinned_spec["snapshot"]["partitions"]:
            NativeHistoryClient.validate_partition(partition, pinned_dir / NATIVE_PARTITION_DIR)
        return previous
    with phase("metadata_and_lineage"):
        run_dir = _run_dir(bundle_root, run.id)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / NATIVE_SPEC_FILE).unlink(missing_ok=True)

        raw_config = _json_safe(getattr(run, "config", {}) or {})
        config = _filter_keys(raw_config, options.include_internal_keys)
        overlay_singletons = _extract_overlay_singletons(run, raw_config)
        summary = _filter_keys(
            _json_safe(getattr(run, "summary_metrics", {}) or {}),
            options.include_internal_keys,
        )
        metadata = {
            "id": run.id,
            "name": getattr(run, "name", None),
            "display_name": getattr(run, "display_name", None),
            "state": getattr(run, "state", None),
            "created_at": _json_safe(getattr(run, "created_at", None)),
            "tags": list(getattr(run, "tags", None) or []),
            "notes": getattr(run, "notes", None),
            "group": getattr(run, "group", None),
            "job_type": getattr(run, "job_type", None),
            # Sweep membership (the sweep's short id). Not replayed by _import_run —
            # import-sweeps attaches imported runs to recreated sweeps afterwards —
            # but recorded so the bundle knows which runs belong to which sweep.
            "sweep": getattr(run, "sweep_name", None),
            "url": getattr(run, "url", None),
            "config": config,
            "overlay_singletons": overlay_singletons,
            "summary": summary,
            "used_artifacts": _artifact_edge_refs(
                run,
                "used_artifacts",
                stop_on_server_pressure=options.stop_on_server_pressure,
            ),
            "logged_artifacts": _artifact_edge_refs(
                run,
                "logged_artifacts",
                stop_on_server_pressure=options.stop_on_server_pressure,
            ),
        }
        _write_json(run_dir / "metadata.json", metadata)

    history_started = time.monotonic()
    history_path = run_dir / "history.jsonl"
    if history_path.exists():
        history_path.unlink()
    history_rows = 0
    media_paths: set[str] = set()
    table_placeholders: dict[str, list[str]] = {}
    table_refs: dict[str, str] = {}

    native_staging = None
    native_snapshot_seconds = 0.0
    if options.history_import == "native":
        # Direct copy is decided before history.jsonl exists: the artifact is
        # downloaded once, and history.jsonl is built only for SDK replay.
        snapshot_started = time.monotonic()
        if options.native_unavailable_reason is not None:
            from wandb_migrate.native_history_bundle import NativeStaging

            native_staging = NativeStaging(
                unavailable_eligibility(options.native_unavailable_reason)
            )
        elif options.history_source == "scan":
            # The operator asked for the scan path explicitly; staging the
            # artifact would silently route around it.
            from wandb_migrate.native_history_bundle import NativeStaging

            native_staging = NativeStaging(
                unavailable_eligibility("history_source_scan")
            )
        else:
            entity = getattr(run, "entity", None)
            project = getattr(run, "project", None)
            native_staging = timed_call(
                "native_history_snapshot",
                stage_native_snapshot,
                run,
                run_dir,
                metadata,
                probe=native_source_probe(f"{entity}/{project}")
                if entity and project
                else None,
                include_internal=options.include_internal_keys,
            )
        native_snapshot_seconds = time.monotonic() - snapshot_started
    try:
        if native_staging is not None and native_staging.eligible:
            history_rows = native_staging.inspection.visible_rows
            digest = None
            # Direct copy uploads the source's media files and table artifacts
            # unchanged, so the table overlay (which rewrites table files for
            # SDK replay) is skipped; a later rejection stages it then.
            media_paths = set(native_staging.media_paths)
        else:
            history_rows, media_paths, table_placeholders = _export_history_rows(
                run, run_dir, history_path, options,
                predownloaded=native_staging,
                table_refs=table_refs,
            )
            digest = timed_call("history_checksum", _file_sha256, history_path)
    finally:
        if native_staging is not None:
            native_staging.cleanup()

    history_export_seconds = time.monotonic() - history_started
    media_paths |= collect_media_paths(summary)
    if native_staging is None or not native_staging.eligible:
        _collect_table_placeholders(summary, table_placeholders, table_refs)
    media_manifest = timed_call("media_download_and_tables", _export_run_media,
        run, run_dir, sorted(media_paths), table_placeholders, options,
        table_refs=table_refs,
    )
    events_manifest = timed_call("system_events", _export_run_system_events, run, run_dir, options)
    logs_manifest = timed_call("console_logs", _export_run_console_logs, run, run_dir, options)
    run_files_manifest = timed_call("run_files_download", _export_run_files, run, run_dir, options)
    timed_call(
        "bookkeeping_files_download",
        _export_bookkeeping_files,
        run,
        run_dir,
        options,
    )

    record = {
        "id": run.id,
        "name": metadata["name"],
        "state": metadata["state"],
        "bundle_path": f"runs/{run.id}",
        "history_rows": history_rows,
        "history_digest": digest,
        "metadata_digest": _file_sha256(run_dir / "metadata.json"),
        "media_files": media_manifest["downloaded"],
        "media_errors": media_manifest["errors"],
        "run_files": run_files_manifest["downloaded"],
        "run_files_errors": run_files_manifest["errors"],
        "events_rows": events_manifest["rows"],
        "events_errors": events_manifest["errors"],
        "events_digest": events_manifest["digest"],
        "logs_rows": logs_manifest["rows"],
        "logs_errors": logs_manifest["errors"],
        "logs_digest": logs_manifest["digest"],
    }
    if native_staging is None:
        record["native_history_eligibility"] = {
            "status": "sdk_required",
            "reason": "sdk_selected",
            "category": "native_unavailable",
        }
    else:
        if native_staging.eligible:
            finalize_started = time.monotonic()
            staged = finalize_native_snapshot(
                run, run_dir, metadata, record, native_staging,
                include_internal=options.include_internal_keys,
            )
            if staged:
                record["native_history_snapshot_id"] = native_staging.artifact.id
                record["native_history_spec_digest"] = _file_sha256(
                    run_dir / NATIVE_SPEC_FILE
                )
                # history.jsonl is materialized from the staged Parquet only if
                # import or verify needs it.
                record["history_materialization"] = {
                    "source": "native_history",
                    "include_internal_keys": options.include_internal_keys,
                }
            elif native_staging.eligibility.get("reason") == "source_changed":
                # The staged artifact is stale — the source logged a newer
                # history artifact mid-export — so converting it would lose
                # rows. Fail the run; the next pass re-exports it fresh.
                shutil.rmtree(run_dir / NATIVE_PARTITION_DIR, ignore_errors=True)
                raise RuntimeError(
                    f"run {run.id}: source history changed during export; "
                    "re-run export to capture the current snapshot"
                )
            else:
                if native_staging.table_placeholders and options.download_media:
                    stage_table_artifact_media(
                        run,
                        native_staging.table_placeholders,
                        run_dir / MEDIA_FILES_DIR,
                        stop_on_server_pressure=options.stop_on_server_pressure,
                        workers=options.media_workers,
                    )
                # Rejected after staging: SDK replay converts the copy already
                # downloaded instead of reading the source again.
                record["history_rows"], record["history_digest"] = (
                    _materialize_staged_history(
                        run_dir, history_path, options.include_internal_keys
                    )
                )
                shutil.rmtree(run_dir / NATIVE_PARTITION_DIR, ignore_errors=True)
            native_snapshot_seconds += time.monotonic() - finalize_started
        record["native_history_eligibility"] = native_staging.eligibility
        if native_staging.eligibility.get("source_lineage") == "branch_point_reported":
            emit(
                f"  warning: {run.id} reports a fork/rewind branch point; native Parquet "
                "import does not support fork/rewind yet, so this run uses SDK replay, "
                "which may not reproduce inherited parent history — check its charts "
                "after import"
            )
    record["native_history_preparation"] = {
        "source_export_seconds": time.monotonic() - export_started,
        "history_export_seconds": history_export_seconds,
        "native_snapshot_seconds": native_snapshot_seconds,
    }
    return record


def _export_history_rows(
    run: Any,
    run_dir: Path,
    history_path: Path,
    options: RunExportOptions,
    *,
    predownloaded: Any = None,
    table_refs: dict[str, str] | None = None,
) -> tuple[int, set[str], dict[str, list[str]]]:
    """Write ``history.jsonl`` for SDK replay from the artifact or a scan.

    ``predownloaded`` is the native staging result: when it already fetched
    this run's history artifact, its files are converted instead of
    downloading the artifact again.
    """
    history_rows = 0
    media_paths: set[str] = set()
    table_placeholders: dict[str, list[str]] = {}
    history_artifact = None
    if options.history_source != "scan":
        history_artifact = _history_artifact(
            run, require=options.history_source == "artifact"
        )
        if history_artifact is None and options.history_source == "artifact":
            raise RuntimeError(
                "--history-source artifact requested but run "
                f"{run.id} has no wandb-history artifact"
            )

    if history_artifact is not None:
        # The wandb-history artifact holds the same rows as scan_history but
        # downloads as one bulk file on the uncapped egress path, bypassing
        # the per-project read throttle.
        emit(
            f"  {run.id}: history via wandb-history artifact "
            f"({getattr(history_artifact, 'qualified_name', 'unknown ref')})"
        )
        reuse = (
            predownloaded is not None
            and predownloaded.artifact is not None
            and getattr(predownloaded.artifact, "id", None)
            == getattr(history_artifact, "id", object())
            and predownloaded.downloaded
            and all(path.suffix == ".parquet" for path in predownloaded.downloaded)
        )
        history_tmp = Path(tempfile.mkdtemp(prefix=".history-", dir=run_dir))
        try:
            if reuse:
                parquet_files = list(predownloaded.downloaded)
            else:
                parquet_files = timed_call(
                    "history_fetch",
                    _download_history_parquet,
                    history_artifact,
                    history_tmp,
                )
            conversion = timed_call(
                "history_process_and_write",
                _convert_history_parquet,
                [str(path) for path in parquet_files],
                str(history_path),
                options.include_internal_keys,
                table_refs,
            )
            incomplete_reason = _history_artifact_incompleteness(
                run, conversion
            )
            if incomplete_reason is not None:
                history_path.unlink(missing_ok=True)
                artifact_name = getattr(
                    history_artifact, "qualified_name", "unknown ref"
                )
                detail = (
                    f"wandb-history artifact {artifact_name} for run "
                    f"{run.id} is not complete ({incomplete_reason})"
                )
                if options.history_source == "artifact":
                    raise RuntimeError(
                        f"{detail}; re-export with --history-source scan"
                    )
                emit(f"  {detail}; falling back to scan_history")
                history_artifact = None
            else:
                history_rows = conversion.rows
                media_paths = conversion.media_paths
                table_placeholders = conversion.table_placeholders
        finally:
            shutil.rmtree(history_tmp, ignore_errors=True)
    if history_artifact is None:
        for row in timed_iter("history_fetch", run.scan_history(page_size=options.page_size)):
            with phase("history_process_and_write"):
                clean = _normalize_history_row(row, options.include_internal_keys)
                if not clean:
                    continue
                _append_jsonl(history_path, clean)
                history_rows += 1
                media_paths |= collect_media_paths(clean)
                _collect_table_placeholders(clean, table_placeholders, table_refs)
    return history_rows, media_paths, table_placeholders


def _materialize_staged_history(
    run_dir: Path, history_path: Path, include_internal_keys: bool
) -> tuple[int, str]:
    """Convert a run's staged native Parquet to ``history.jsonl`` for SDK replay.

    Staged runs are scalar-only (media and table cells keep SDK replay at
    export), so there are no media paths to collect.
    """
    files = sorted((run_dir / NATIVE_PARTITION_DIR).glob("*.parquet"))
    if not files:
        raise ValueError(
            f"{run_dir.name}: no staged native history to replay; re-export this run"
        )
    tmp = history_path.with_name(history_path.name + ".tmp")
    conversion = timed_call(
        "history_process_and_write",
        _convert_history_parquet,
        [str(path) for path in files],
        str(tmp),
        include_internal_keys,
    )
    os.replace(tmp, history_path)
    return conversion.rows, _file_sha256(history_path)


def record_history_import_paths(bundle_root: Path, target_path: str) -> dict[str, Any]:
    """Write this target's per-run path counts (direct copy vs SDK replay) to the manifest.

    The import ledger is the source of truth; the summary is rebuilt from it
    after every pass, so partition passes and reruns never double count.
    """
    entries = [
        entry
        for entry in read_ledger_entries(bundle_root)
        if entry.get("target_project") == target_path
    ]
    summary = summarize_history_import_paths(entries)
    manifest_path = bundle_root / "manifest.json"
    if manifest_path.exists():

        def _merge(current: dict[str, Any]) -> dict[str, Any]:
            current["native_history_import"] = {"target": target_path, **summary}
            return current

        locked_update_json(manifest_path, _merge, default={})
    return summary


def ensure_history_jsonl(bundle_root: Path, record: dict[str, Any]) -> Path:
    """The run's ``history.jsonl``, built from staged native Parquet if absent.

    Direct-copy candidates are exported without ``history.jsonl``; SDK replay
    (target unavailable or over its limits) and verification build it locally,
    without another source read.
    """
    run_dir = _record_dir(bundle_root, record["bundle_path"])
    history_path = run_dir / "history.jsonl"
    materialization = record.get("history_materialization")
    if history_path.exists() or not isinstance(materialization, dict):
        return history_path
    _materialize_staged_history(
        run_dir, history_path, bool(materialization.get("include_internal_keys"))
    )
    return history_path


def _artifact_edge_refs(
    run: Any,
    edge_method: str,
    *,
    stop_on_server_pressure: bool = False,
) -> list[dict[str, Any]]:
    """Record the run's artifact lineage edges.

    ``used_artifacts`` captures inputs (`run.use_artifact(...)`); ``logged_artifacts``
    captures outputs, including edges to versions deduplicated onto another run's
    upload (W&B content-dedupes identical files, so several runs can share one
    physical artifact version).
    """
    edges = getattr(run, edge_method, None)
    if edges is None:
        return []
    try:
        return [
            {
                "ref": getattr(artifact, "qualified_name", None) or getattr(artifact, "name", None),
                "type": getattr(artifact, "type", None),
            }
            for artifact in edges()
        ]
    except Exception as exc:
        if stop_on_server_pressure and server_pressure_from_exception(exc) is not None:
            raise
        emit(
            f"  could not list {edge_method} for {getattr(run, 'id', 'unknown')}: "
            f"{describe_exception(exc)}"
        )
        return []


def _history_artifact(run: Any, *, require: bool) -> Any | None:
    """The run's newest ``wandb-history`` internal artifact, if one exists.

    Finished/crashed runs materialize their full history as a parquet table
    artifact; running runs and older self-hosted backends may not, so a
    ``None`` result routes the caller back to ``scan_history``. In ``auto``
    mode a listing error falls back to the scan (the retry machinery only
    protects the request itself, not a run that could have been read via
    the paginator); in ``require`` mode it propagates so the retry schedule
    still applies.
    """
    edges = getattr(run, "logged_artifacts", None)
    if edges is None:
        return None
    try:
        candidates = [
            artifact
            for artifact in edges()
            if getattr(artifact, "type", None) == "wandb-history"
        ]
    except Exception as exc:
        if require:
            raise
        emit(
            f"  could not list logged_artifacts for "
            f"{getattr(run, 'id', 'unknown')} ({describe_exception(exc)}); "
            "falling back to scan_history"
        )
        return None
    if not candidates:
        return None
    # Public API artifacts expose the version as ``.version``/``:vN`` — the
    # same helper the media table staging uses — not a ``version_index``
    # attribute. Picking the newest matters: an older snapshot can be an
    # incomplete history prefix.
    return max(
        candidates,
        key=lambda artifact: _artifact_version_index(artifact) or 0,
    )


@dataclass(frozen=True)
class _HistoryArtifactConversion:
    """Converted artifact output plus completeness facts from the raw rows."""

    rows: int
    max_step: int | None
    media_paths: set[str]
    table_placeholders: dict[str, list[str]]


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return int(value)
    return None


def _history_artifact_incompleteness(
    run: Any, conversion: _HistoryArtifactConversion
) -> str | None:
    """Why a converted ``wandb-history`` artifact cannot be trusted, if any.

    The newest artifact version is still only a snapshot of the run's history.
    ``lastHistoryStep`` is the source server's own extent marker: comparing
    the raw parquet maximum ``_step`` catches a snapshot missing its tail
    without paying for a scan-history read. ``historyLineCount`` is not a
    usable row count: on sparsely logged runs it exceeds the rows
    ``scan_history`` returns (e.g. 4999 vs 4007 for steps 0..4998), so
    comparing against it rejected complete artifacts. When the source does
    not expose ``lastHistoryStep``, auto mode fails closed and uses the
    paginated history instead.
    """
    expected_last_step = _int_or_none(getattr(run, "lastHistoryStep", None))
    if expected_last_step is None:
        return "source did not expose lastHistoryStep"
    expected_max_step = expected_last_step if expected_last_step >= 0 else None
    if conversion.max_step != expected_max_step:
        return (
            f"artifact max _step is {conversion.max_step}, source reports "
            f"lastHistoryStep {expected_last_step}"
        )
    return None


def _is_multi_type_field(name: str) -> bool:
    """Mirrors the backend's ``metrics.IsMultiTypeKey``: ``_type_<one word>``."""
    parts = name.split("_")
    return len(parts) == 3 and parts[0] == "" and parts[1] == "type"


_GO_INT_FLOAT_LIMIT = float(1 << 53)


def _adapt_parquet_value(value: Any) -> Any:
    """Normalize a parquet cell to what ``scan_history`` would have returned.

    The paginated history endpoint is served by a Go backend whose JSON
    encoder emits integral ``float64`` values as ``1``; the artifact's
    parquet columns carry the same values as ``1.0``. Coercing integral
    floats keeps artifact-sourced rows byte-identical to scan-sourced ones.
    The same encoder emits non-finite values as the strings ``"NaN"``,
    ``"Infinity"`` and ``"-Infinity"`` (verified against a live server), but
    the floats stay floats here: history.jsonl feeds SDK replay, which must
    re-log the numeric value, and the verification digest canonicalizes both
    spellings to the same token. Other non-numeric Python types
    ``to_pylist`` can yield pass through untouched.

    A key logged with more than one value type is exported as a struct whose
    fields are all named ``_type_<arrow type>``, with only the arm for that
    row's type populated. The backend's own history reader unwraps these
    (``metrics.CoalesceMultiTypeValue``), so this does the same: the populated
    arm's value, or ``None`` when every arm is null.
    """
    if value is None or isinstance(value, str | int | bool):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return value
        # Go's encoder writes an integral float64 as an int only below 2^53;
        # from 2^53 up it keeps the ``.0`` (verified: 9007199254740992.0).
        if value.is_integer() and abs(value) < _GO_INT_FLOAT_LIMIT:
            return int(value)
        return value
    if isinstance(value, dict):
        if value and all(_is_multi_type_field(str(key)) for key in value):
            populated = next((val for val in value.values() if val is not None), None)
            return _adapt_parquet_value(populated)
        return {str(key): _adapt_parquet_value(val) for key, val in value.items()}
    if isinstance(value, list | tuple):
        return [_adapt_parquet_value(item) for item in value]
    if isinstance(value, datetime):
        return value.timestamp()
    if isinstance(value, Decimal):
        return float(value)
    return value


def _download_history_parquet(artifact: Any, tmp_dir: Path) -> list[Path]:
    """Download a ``wandb-history`` artifact and return its parquet files."""
    root = Path(artifact.download(root=str(tmp_dir)))
    files = sorted(root.glob("*.parquet"))
    if not files:
        raise RuntimeError(
            f"wandb-history artifact "
            f"{getattr(artifact, 'qualified_name', '?')} downloaded without "
            "a parquet file"
        )
    return files


def _convert_history_parquet(
    parquet_files: list[str],
    history_path: str,
    include_internal_keys: bool,
    table_refs: dict[str, str] | None = None,
) -> _HistoryArtifactConversion:
    """Artifact rows -> ``history.jsonl``; returns count and collected refs.

    The max-step field is the raw parquet extent, before internal-key filtering,
    so the caller can check the snapshot's tail without a paginated history
    read.
    """
    import pyarrow.parquet as pq

    media_paths: set[str] = set()
    table_placeholders: dict[str, list[str]] = {}
    rows = 0
    max_step: int | None = None
    with Path(history_path).open("w", encoding="utf-8") as history_file:
        for parquet_path in parquet_files:
            parquet_file = pq.ParquetFile(parquet_path)
            for batch in parquet_file.iter_batches(batch_size=256):
                for raw in batch.to_pylist():
                    step = _int_or_none(raw.get("_step"))
                    if step is not None and (max_step is None or step > max_step):
                        max_step = step
                    # Wide runs log sparse metrics into thousands of columns;
                    # None cells are dropped by _process_history_row anyway,
                    # so skipping them here keeps the per-row walk
                    # proportional to the columns actually logged.
                    row = {
                        str(key): _adapt_parquet_value(val)
                        for key, val in raw.items()
                        if val is not None
                    }
                    clean, found_media, table_paths = _process_history_row(
                        row, include_internal_keys, table_refs
                    )
                    if not clean:
                        continue
                    history_file.write(json.dumps(clean, sort_keys=True))
                    history_file.write("\n")
                    rows += 1
                    media_paths |= found_media
                    for key, paths in table_paths.items():
                        existing = table_placeholders.setdefault(key, [])
                        existing.extend(
                            path for path in paths if path not in existing
                        )
    return _HistoryArtifactConversion(
        rows=rows,
        max_step=max_step,
        media_paths=media_paths,
        table_placeholders=table_placeholders,
    )


def _collect_table_placeholders(
    row: dict[str, Any],
    out: dict[str, list[str]],
    refs: dict[str, str] | None = None,
) -> None:
    """Record the run-file paths of top-level ``table-file`` placeholders.

    Keyed by the history/summary key the table was logged under. When a run logs
    tables across multiple steps, each step produces a distinct run-file path
    corresponding to a sequential version of the backing ``run_table`` artifact
    (v0, v1, v2, ...).

    ``refs``, when given, maps each run-file path to the placeholder's
    ``artifact_path`` reference, which names the exact artifact version that
    produced that file — version-index matching cannot recover it once
    versions outnumber the recorded paths (deduped repeated logs, repeated
    summary overwrites).
    """
    for key, val in row.items():
        if isinstance(val, dict) and val.get("_type") == "table-file":
            path = val.get("path")
            if isinstance(path, str):
                paths = out.setdefault(key, [])
                if path not in paths:
                    paths.append(path)
                if refs is not None:
                    ref = val.get("artifact_path")
                    if isinstance(ref, str):
                        refs.setdefault(path, ref)


RUN_FILES_DIR = "run_files"
RUN_FILES_MANIFEST = "run_files_manifest.json"
# Files the import replayer regenerates itself; copying the source versions
# would collide with (or be clobbered by) the replayer's own uploads.
_IMPORT_REGENERATED_RUN_FILES = frozenset(
    {"config.yaml", "requirements.txt", "wandb-metadata.json", "wandb-summary.json", "output.log"}
)


def _run_file_in_scope(name: str, mode: str) -> bool:
    """Decide whether a source run file is copied by the run-files surface.

    ``name`` is the file's run-relative path (e.g. ``code/train.py``,
    ``custom-notes.txt``, ``media/images/x.png``); ``mode`` is the
    ``--run-files`` value: ``none``, ``code``, or ``all``. Files that must
    NEVER be copied regardless of mode: everything under ``media/`` (the
    media surface owns those) and ``artifact/`` (artifact-manifest
    pointers), plus the bookkeeping files the import process regenerates —
    copying those would clash with the replayer's own uploads.

    """
    if mode == "none":
        return False
    if name.startswith(("media/", "artifact/")):
        return False
    if name in _IMPORT_REGENERATED_RUN_FILES:
        return False
    if mode == "code":
        return name.startswith("code/") or name == "diff.patch"
    return True  # mode == "all"


def _scrub_url_text(text: str) -> str:
    """Remove URLs (which may carry signed-URL credentials) from error text."""
    return re.sub(r"https?://\S+", "[redacted-url]", text)


def _export_run_files(
    run: Any,
    run_dir: Path,
    options: RunExportOptions,
    *,
    bookkeeping: bool = False,
) -> dict[str, Any]:
    """Download a run-file surface into its separate bundle directory.

    Normal mode covers loose code and user uploads. Bookkeeping mode stages
    only the four regenerated run files. One failing file never aborts the
    run's export; failures land in the corresponding manifest.
    """
    if bookkeeping:
        manifest: dict[str, Any] = {"downloaded": 0, "errors": 0, "files": []}
        dest_root = run_dir / BOOKKEEPING_FILES_DIR
    else:
        manifest = {
            "mode": options.run_files,
            "downloaded": 0,
            "skipped": 0,
            "errors": 0,
            "files": [],
        }
        dest_root = run_dir / RUN_FILES_DIR
    files_method = getattr(run, "files", None)
    source_files = []
    if (bookkeeping or options.run_files != "none") and callable(files_method):
        try:
            source_files = (
                retry_source_read(lambda: list(files_method()))
                if bookkeeping
                else files_method()
            )
        except Exception as exc:
            if not bookkeeping:
                raise
            manifest["errors"] += 1
            manifest.setdefault("error_details", []).append(
                {"name": "<file listing>", "error": str(exc)[:200]}
            )
    for f in source_files:
        name = getattr(f, "name", "") or ""
        if bookkeeping:
            if name not in BOOKKEEPING_FILES:
                continue
        elif not _run_file_in_scope(name, options.run_files):
            manifest["skipped"] += 1
            continue
        try:
            # Names come from the source server: refuse any that would
            # write outside the bundle (``code/../../x``, absolute paths).
            local = safe_join(
                dest_root,
                name,
                kind="bookkeeping file name" if bookkeeping else "run file name",
            )
        except UnsafePathError as exc:
            manifest["errors"] += 1
            manifest.setdefault("error_details", []).append({"name": name, "error": str(exc)[:200]})
            continue
        try:
            if bookkeeping:
                retry_source_read(
                    lambda: f.download(root=str(dest_root), replace=True)
                )
            else:
                f.download(root=str(dest_root), replace=True)
            size = local.stat().st_size
            if bookkeeping:
                source_size = getattr(f, "size", None)
                if source_size is not None and source_size != size:
                    raise ValueError(
                        f"downloaded size {size} does not match source size {source_size}"
                    )
                source_md5 = getattr(f, "md5", None) or None
                if source_md5 and _file_md5(local) != source_md5:
                    raise ValueError(
                        f"downloaded bytes do not match the source md5 ({source_md5})"
                    )
                manifest["files"].append(
                    {"name": name, "size": size, "sha256": _file_sha256(local)}
                )
                manifest["downloaded"] += 1
                continue
            # Expected content is the SOURCE's md5 (the public File
            # exposes `md5`, base64, from the listing — not `digest`).
            # Checking the downloaded bytes against it catches a
            # truncated download here; verify then compares the same
            # source md5 against the target's.
            source_md5 = getattr(f, "md5", None) or None
            if source_md5 and _file_md5(local) != source_md5:
                raise ValueError(
                    f"downloaded bytes do not match the source md5 ({source_md5})"
                )
            manifest["files"].append({"name": name, "size": size, "md5": source_md5})
            manifest["downloaded"] += 1
        except Exception as exc:  # per-file, like media downloads
            # Never leave partial bytes behind: import uploads every file
            # under run_files/, so a truncated copy would land silently.
            local.unlink(missing_ok=True)
            manifest["errors"] += 1
            manifest.setdefault("error_details", []).append(
                {"name": name, "error": _scrub_url_text(str(exc)[:200])}
            )
    manifest_path = (
        run_dir / BOOKKEEPING_FILES_MANIFEST
        if bookkeeping
        else run_dir / RUN_FILES_MANIFEST
    )
    _write_json(manifest_path, manifest)
    return manifest


def _export_bookkeeping_files(
    run: Any, run_dir: Path, options: RunExportOptions
) -> dict[str, Any]:
    return _export_run_files(run, run_dir, options, bookkeeping=True)


def _export_run_media(
    run: Any,
    run_dir: Path,
    media_paths: list[str],
    table_placeholders: dict[str, list[str]],
    options: RunExportOptions,
    table_refs: dict[str, str] | None = None,
) -> dict[str, int]:
    """Download the run files backing history/summary media placeholders.

    Media-column tables need a second step: their real per-cell media lives in
    the run's ``run_table`` artifact, not the run file, so after downloading the
    (degraded) run-file table copy we overlay the artifact's full table plus its
    media bytes via :func:`stage_table_artifact_media`.
    """
    entries: list[dict[str, Any]] = []
    table_entries: list[dict[str, Any]] = []
    if options.download_media:
        if media_paths:
            entries = download_run_media_files(
                run,
                media_paths,
                run_dir / MEDIA_FILES_DIR,
                stop_on_server_pressure=options.stop_on_server_pressure,
                workers=options.media_workers,
            )
        table_entries = stage_table_artifact_media(
            run,
            table_placeholders,
            run_dir / MEDIA_FILES_DIR,
            stop_on_server_pressure=options.stop_on_server_pressure,
            workers=options.media_workers,
            table_artifact_refs=table_refs,
        )
    all_entries = entries + table_entries
    manifest = {
        "download_media": options.download_media,
        "referenced_paths": media_paths,
        "files": all_entries,
    }
    _write_json(run_dir / MEDIA_MANIFEST, manifest)
    return {
        "downloaded": sum(entry["status"] == "downloaded" for entry in all_entries),
        "errors": sum(entry["status"] == "error" for entry in all_entries),
    }


def _export_run_system_events(
    run: Any, run_dir: Path, options: RunExportOptions
) -> dict[str, Any]:
    """Download exact system-metrics rows into ``wandb-events.jsonl``."""
    manifest: dict[str, Any] = {
        "download_system_events": options.download_system_events,
        "line_count": 0,
        "digest": None,
        "status": "skipped",
        "error_type": None,
        "message": None,
    }
    events_path = run_dir / EVENTS_FNAME

    if not options.download_system_events:
        _write_json(run_dir / EVENTS_MANIFEST, manifest)
        return {"rows": 0, "errors": 0, "digest": None}

    try:
        entity = getattr(run, "entity", None)
        project = getattr(run, "project", None)
        run_id = getattr(run, "id", None)
        if entity and project and run_id:
            run_ref = RunRef(str(entity), str(project), str(run_id))
            expected = _gql_events_line_count_for_exec(run, run_ref)
            if expected:
                emit(
                    f"  downloading {expected} system-event rows for {run_id} ..."
                )
        lines = gql_download_event_lines_for_run(run)
        write_events_jsonl(events_path, lines)
        digest = _file_sha256(events_path) if lines else None
        manifest.update(
            {
                "line_count": len(lines),
                "digest": digest,
                "status": "downloaded",
            }
        )
        _write_json(run_dir / EVENTS_MANIFEST, manifest)
        return {"rows": len(lines), "errors": 0, "digest": digest}
    except PartialEventLines as exc:
        # Legacy runs where eventsLineCount over-counts unparseable stored
        # lines: the returned rows are complete and valid, so discarding
        # them (the old behavior) silently lost the run's entire system
        # metrics while verification skipped the surface and passed.
        write_events_jsonl(events_path, exc.lines)
        digest = _file_sha256(events_path) if exc.lines else None
        manifest.update(
            {
                "line_count": len(exc.lines),
                "expected_line_count": exc.expected,
                "digest": digest,
                "status": "partial",
                "message": scrub_secrets(str(exc)),
            }
        )
        emit(
            f"  warning: system events for {getattr(run, 'id', 'unknown')} kept as "
            f"partial — server reported {exc.expected} lines but returned "
            f"{len(exc.lines)} parseable rows (legacy eventsLineCount mismatch); "
            "the returned rows migrate and verify normally"
        )
        _write_json(run_dir / EVENTS_MANIFEST, manifest)
        return {"rows": len(exc.lines), "errors": 0, "digest": digest}
    except Exception as exc:
        if (
            options.stop_on_server_pressure
            and server_pressure_from_exception(exc) is not None
        ):
            raise
        if events_path.exists():
            events_path.unlink()
        manifest.update(
            {
                "status": "error",
                "error_type": type(exc).__name__,
                "message": scrub_secrets(str(exc)),
            }
        )
        emit(
            f"  warning: system events export FAILED for "
            f"{getattr(run, 'id', 'unknown')}: {scrub_secrets(str(exc))} — "
            "verify-runs will fail this run until a re-export succeeds"
        )
        _write_json(run_dir / EVENTS_MANIFEST, manifest)
        return {"rows": 0, "errors": 1, "digest": None}


def _export_run_console_logs(
    run: Any, run_dir: Path, options: RunExportOptions
) -> dict[str, Any]:
    """Download exact console-log rows into ``console_logs.jsonl``."""
    manifest: dict[str, Any] = {
        "download_console_logs": options.download_console_logs,
        "line_count": 0,
        "digest": None,
        "status": "skipped",
        "error_type": None,
        "message": None,
    }
    logs_path = run_dir / CONSOLE_LOGS_FNAME

    if not options.download_console_logs:
        _write_json(run_dir / CONSOLE_LOGS_MANIFEST, manifest)
        return {"rows": 0, "errors": 0, "digest": None}

    try:
        rows = gql_download_log_rows_for_run(run)
        if rows:
            emit(
                f"  downloaded {len(rows)} console-log rows for "
                f"{getattr(run, 'id', 'unknown')} ..."
            )
        write_log_rows_jsonl(logs_path, rows)
        digest = _file_sha256(logs_path) if rows else None
        manifest.update(
            {
                "line_count": len(rows),
                "digest": digest,
                "status": "downloaded",
            }
        )
        _write_json(run_dir / CONSOLE_LOGS_MANIFEST, manifest)
        return {"rows": len(rows), "errors": 0, "digest": digest}
    except Exception as exc:
        if (
            options.stop_on_server_pressure
            and server_pressure_from_exception(exc) is not None
        ):
            raise
        if logs_path.exists():
            logs_path.unlink()
        manifest.update(
            {
                "status": "error",
                "error_type": type(exc).__name__,
                "message": scrub_secrets(str(exc)),
            }
        )
        _write_json(run_dir / CONSOLE_LOGS_MANIFEST, manifest)
        return {"rows": 0, "errors": 1, "digest": None}


@profile_run("export")
def _export_run_with_retry(
    run: Any,
    bundle_root: Path,
    options: RunExportOptions,
    delays: list[float] | None = None,
) -> dict[str, Any]:
    """Export a single run, retrying transient source failures with backoff.

    A source instance under load fails reads that succeed moments later: a
    history page whose response outruns the client deadline reports
    ``net/http: request canceled``, and one that outruns the server's own
    reports ``context deadline exceeded``. Neither says anything about the
    run, so giving up on the first refusal drops a run that is perfectly
    readable — and a dropped run fails its partition's strict id check, which
    costs a re-export of the entire partition.

    Errors known to be permanent (a run the API cannot find, a samples request
    over the project's server-side limit) skip the schedule entirely, so a
    genuinely unreadable run still fails fast instead of burning the budget.
    """
    schedule = export_retry_delays() if delays is None else delays
    # An explicit schedule (tests) is honored exactly; the configured one also
    # stops once the budget has elapsed, because the budget bounds waiting and
    # a failing attempt spends the client deadline before it even returns.
    budget = export_retry_seconds() if delays is None else None
    started = time.monotonic()
    run_id = getattr(run, "id", "unknown")
    last_exc: Exception | None = None
    attempts = 0
    # One attempt per delay, plus the initial try. Bounded by construction:
    # the schedule is a finite list, so a stubbed-out sleep makes this fast
    # rather than unbounded.
    for index, delay in enumerate([None, *schedule]):
        if delay is not None:
            elapsed = time.monotonic() - started
            if budget is not None and elapsed >= budget:
                emit(
                    f"  run {run_id}: retry budget of {format_duration(budget)} "
                    f"spent after {attempts} attempt(s); giving up"
                )
                break
            _discard_partial_run_dir(bundle_root, run_id)
            wait = jittered_delay(delay)
            remaining = (
                f", {format_duration(budget - elapsed)} of retry budget left"
                if budget is not None
                else ""
            )
            # Every retry is announced with its cause, so a run that spends
            # minutes in backoff never looks like a hang from the log.
            emit(
                f"  run {run_id}: export attempt {attempts} failed "
                f"({describe_exception(last_exc) if last_exc else 'unknown error'}); "
                f"retry {index}/{len(schedule)} in {format_duration(wait)}{remaining}"
            )
            timed_call("retry_backoff", time.sleep, wait)
        attempts += 1
        try:
            return _export_run(run, bundle_root, options)
        except Exception as exc:
            last_exc = exc
            if (
                options.stop_on_server_pressure
                and server_pressure_from_exception(exc) is not None
            ):
                raise
            if not is_retryable_source_error(exc):
                emit(
                    f"  run {run_id}: export failed with a non-retryable error "
                    f"({describe_exception(exc)}); not retrying"
                )
                break
    raise last_exc  # type: ignore[misc]


def _discard_partial_run_dir(bundle_root: Path, run_id: str) -> None:
    # This rmtree's whatever it is handed, so an id that is not a single path
    # component (the SDK's own validator permits '..') must never reach it.
    #
    # Called from the export loop's own except handler, so it must not raise:
    # an unsafe id would otherwise abort the whole export from inside the
    # handler that exists to record one failed run and continue. There is
    # nothing to clean up in that case anyway — _export_run refuses the same
    # id before it creates the directory.
    try:
        if native_source_is_pinned(bundle_root, run_id):
            return
    except (OSError, ValueError, TypeError, AttributeError):
        return
    try:
        run_dir = _run_dir(bundle_root, run_id)
    except UnsafePathError:
        return
    if run_dir.exists():
        shutil.rmtree(run_dir, ignore_errors=True)


def _run_dir(bundle_root: Path, run_id: Any) -> Path:
    """Resolve a run's bundle directory from its id."""
    return bundle_root / "runs" / safe_component(str(run_id), kind="run id")


def _record_dir(bundle_root: Path, bundle_path: Any) -> Path:
    """Resolve an index record's ``bundle_path`` under the bundle root.

    ``bundle_path`` is read back out of the bundle's own index, and
    ``Path("/bundle") / "/etc"`` is ``/etc`` — an absolute or '..'-bearing
    value would silently escape. Import, verify, and prune all reach a run's
    payload through here, so a tampered index cannot redirect a read or a
    delete outside the bundle.
    """
    return safe_join(bundle_root, str(bundle_path or ""), kind="run bundle_path")


def _upsert_index_records(
    rows: list[dict[str, Any]], new_records: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Replace matching index records in place; append records new to the index."""
    replacements = {record["id"]: record for record in new_records}
    merged = [replacements.pop(row["id"], row) for row in rows]
    merged.extend(replacements.values())
    return merged


def _merge_scoped_export_manifest(
    bundle_root: Path,
    *,
    base: dict[str, Any],
    exported_ids: list[str],
    failed: list[dict[str, Any]],
    pass_stats: dict[str, Any],
) -> dict[str, Any]:
    """Merge a scoped export pass into the shared bundle manifest.

    Top-level run counters are derived from the merged index so they stay
    project-accurate across partition passes; ``failed_runs`` merges by run id
    (a later successful export clears a prior failure). Keys owned by other
    surfaces or earlier passes are preserved.
    """

    def _merge(current: dict[str, Any]) -> dict[str, Any]:
        for key, value in base.items():
            current.setdefault(key, value)
        prior_failed = {
            item["id"]: item
            for item in current.get("failed_runs", [])
            if isinstance(item, dict) and "id" in item
        }
        for run_id in exported_ids:
            prior_failed.pop(run_id, None)
        for item in failed:
            prior_failed[item["id"]] = item
        merged_failed = [prior_failed[key] for key in sorted(prior_failed)]
        current["failed_runs"] = merged_failed
        current["runs_failed"] = len(merged_failed)
        # Counted inside the manifest lock so the last concurrent partition
        # pass to finish records the freshest index size (the index file is
        # atomically replaced, so an unlocked read is still a complete file).
        index_records = _read_jsonl(bundle_root / RUNS_INDEX)
        index_count = len(index_records)
        current["native_history_eligibility"] = summarize_native_eligibility(index_records)
        current["runs_exported"] = index_count
        current["runs_seen"] = index_count + len(merged_failed)
        current["last_export"] = pass_stats
        return current

    return locked_update_json(bundle_root / "manifest.json", _merge, default={})


# The per-run files prune-runs deletes: everything bulky. metadata.json and
# the per-run manifests are kept so metadata-only stages (import-lineage,
# verify-lineage, repair-run-states) and metadata-level verify keep working.
_RUN_PAYLOAD_FILES = ("history.jsonl", EVENTS_FNAME, CONSOLE_LOGS_FNAME, NATIVE_SPEC_FILE)


def prune_run_payloads(
    bundle_root: Path,
    *,
    run_ids: tuple[str, ...] = (),
    strict_run_ids: tuple[str, ...] = (),
    verification_reports: tuple[Path, ...] = (),
    force: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Delete the heavy exported payloads of verified runs to reclaim disk.

    Removes each selected run's history, system-event, and console-log rows,
    downloaded media and bookkeeping-file bytes, while keeping
    ``metadata.json`` and the per-run manifests. Pruned index records are
    marked ``payload_pruned``
    under the index lock: verify degrades those runs to a history row-count
    check instead of reporting a bogus zero-row mismatch, and an applying
    import refuses them ("re-export first") instead of silently replaying an
    empty history.

    Pruning is gated on proof the runs landed: every selected id must appear
    ``ok`` in one of the given run-verification reports, unless ``force``.
    A later scoped re-export of a pruned run rebuilds its payload and writes
    a fresh index record, which clears the mark.

    With ``dry_run=True`` nothing is deleted and no index record is marked:
    the same selection runs, the same bytes are measured, and the report
    carries the same keys describing what *would* be pruned, plus
    ``dry_run: true``. The proof requirement is enforced identically in a dry
    run — a preview that would be refused for lack of a verification report
    (or ``force``) raises the same error rather than previewing — so the dry
    run is a faithful rehearsal of the real invocation.
    """
    selected_ids = _union_run_ids(run_ids, strict_run_ids)
    if not selected_ids:
        raise ValueError(
            "prune-runs requires an explicit selection: pass --run-ids-file "
            "(e.g. a finished partition file) and/or --run-id"
        )
    records = _read_unique_run_records(bundle_root / RUNS_INDEX)
    selected = _select_run_records(bundle_root, records, selected_ids, ())
    _require_strict_run_ids(selected, strict_run_ids)
    # A pending native submission pins its staged snapshot: deleting it would
    # strand the job (import rejects the pruned record, re-export refuses to
    # rebuild while pinned). Refuse before any deletion, --force included.
    pinned = sorted(
        record["id"]
        for record in selected
        if native_source_is_pinned(bundle_root, record["id"])
    )
    if pinned:
        preview = ", ".join(pinned[:10])
        suffix = " ..." if len(pinned) > 10 else ""
        raise ValueError(
            f"{len(pinned)} selected run(s) have a pending native import and "
            f"cannot be pruned: {preview}{suffix}. Let the import finish "
            "first; a pinned snapshot is the only copy the job can resume."
        )
    if not force:
        if not verification_reports:
            raise ValueError(
                "prune-runs deletes bundle payloads and needs proof the runs "
                "landed: pass --verification-report <report.json> (repeatable, "
                "from verify passes covering these ids) or --force"
            )
        spec = CloneSpec.model_validate_json(
            (bundle_root / "clone_spec.json").read_text()
        )
        unproven = sorted(
            {record["id"] for record in selected}
            - _verified_ok_run_ids(
                verification_reports,
                source=spec.source.model_dump(mode="json"),
                target=spec.target.model_dump(mode="json"),
                expected_inputs=run_verification_inputs(bundle_root, spec.target),
            )
        )
        if unproven:
            preview = ", ".join(unproven[:10])
            suffix = " ..." if len(unproven) > 10 else ""
            raise ValueError(
                f"{len(unproven)} selected run(s) are not verified ok in the "
                f"given report(s): {preview}{suffix}. Verify them first or "
                "pass --force to prune anyway"
            )

    ledger = JsonlLedger(bundle_root)
    freed_bytes = 0
    pruned_ids: list[str] = []
    for record in selected:
        freed = _delete_run_payload(
            _record_dir(bundle_root, record["bundle_path"]), delete=not dry_run
        )
        freed_bytes += freed
        pruned_ids.append(record["id"])
        ledger.append(
            LedgerEvent(
                stage="prune",
                area=ProductArea.RUNS,
                status=LedgerStatus.SKIP if dry_run else LedgerStatus.SUCCESS,
                source_id=record["id"],
                message="would prune payload (dry run)"
                if dry_run
                else "payload pruned",
                payload={"freed_bytes": freed, "dry_run": dry_run},
            )
        )

    pruned_set = set(pruned_ids)

    def _mark(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        for row in rows:
            if row["id"] in pruned_set:
                row["payload_pruned"] = True
        return rows

    if not dry_run:
        locked_update_jsonl(bundle_root / RUNS_INDEX, _mark)
    freed_mib = freed_bytes / (1024 * 1024)
    if dry_run:
        message = (
            f"dry run: would prune payloads of "
            f"{len(pruned_ids)} run(s), freeing {freed_mib:.1f} MiB "
            "(nothing deleted; re-run without --dry-run to prune)"
        )
    else:
        message = (
            f"pruned payloads of {len(pruned_ids)} run(s), freed "
            f"{freed_mib:.1f} MiB (metadata kept; re-export "
            "the partition to restore payloads)"
        )
    emit(message)
    return {
        "pruned_runs": len(pruned_ids),
        "pruned_run_ids": pruned_ids,
        "freed_bytes": freed_bytes,
        "dry_run": dry_run,
    }


def _verified_ok_run_ids(
    report_paths: tuple[Path, ...],
    *,
    source: dict[str, Any],
    target: dict[str, Any],
    expected_inputs: dict[str, dict[str, str]],
) -> set[str]:
    """Run ids proven ok by structurally valid reports for this migration."""
    ok_ids: set[str] = set()
    for path in report_paths:
        report = json.loads(path.read_text())
        summary = report.get("summary") if isinstance(report, dict) else None
        rows = report.get("runs") if isinstance(report, dict) else None
        if (
            not isinstance(report, dict)
            or report.get("surface") != "runs"
            or report.get("source") != source
            or report.get("target") != target
            or not isinstance(summary, dict)
            or not isinstance(rows, list)
        ):
            raise ValueError(f"{path} is not a matching run-verification report")
        observed: list[tuple[str, bool]] = []
        for entry in rows:
            if (
                not isinstance(entry, dict)
                or not isinstance(entry.get("id"), str)
                or not isinstance(entry.get("ok"), bool)
                or not isinstance(entry.get("mismatches"), list)
            ):
                raise ValueError(f"{path} contains a malformed run result")
            expected = expected_inputs.get(entry["id"])
            if (
                expected is None
                or entry.get("target_id") != expected["target_id"]
                or entry.get("verification_input_sha256")
                != expected["verification_input_sha256"]
            ):
                raise ValueError(
                    f"{path} does not match the current bundle payload and run mapping "
                    "or verification contract; re-run verify-runs with this version"
                )
            if entry["ok"] is True and entry["mismatches"]:
                raise ValueError(f"{path} contains contradictory verification results")
            observed.append((entry["id"], entry["ok"]))
        ids = [run_id for run_id, _ok in observed]
        failed = [run_id for run_id, ok in observed if not ok]
        expected_counts = {
            "runs_checked": len(observed),
            "runs_ok": len(observed) - len(failed),
            "runs_failed": len(failed),
        }
        counts_match = all(
            isinstance(summary.get(key), int)
            and not isinstance(summary.get(key), bool)
            and summary.get(key) == expected
            for key, expected in expected_counts.items()
        )
        scoped = summary.get("scoped")
        scoped_matches = "scoped" not in summary or (
            scoped is True
            and isinstance(summary.get("runs_selected"), int)
            and not isinstance(summary.get("runs_selected"), bool)
            and summary.get("runs_selected") == len(observed)
        )
        if (
            len(set(ids)) != len(ids)
            or not counts_match
            or not scoped_matches
            or summary.get("ok") is not (not failed)
            or summary.get("failed_run_ids") != failed[:100]
        ):
            raise ValueError(f"{path} contains contradictory verification results")
        ok_ids.update(run_id for run_id, ok in observed if ok)
    return ok_ids


def run_verification_input_digest(
    record: dict[str, Any],
    target_id: str,
    mapping_entry: dict[str, Any] | None = None,
) -> str:
    """Bind proof to the verification checks, exported record and target id."""
    stable_record = {
        key: value for key, value in record.items() if key != "payload_pruned"
    }
    payload = json.dumps(
        {
            "verification_contract_version": RUN_VERIFICATION_CONTRACT_VERSION,
            "record": stable_record,
            "target_id": target_id,
            "mapping_entry": mapping_entry,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def run_verification_inputs(
    bundle_root: Path,
    target: ProjectRef,
    run_ids: Iterable[str] | None = None,
) -> dict[str, dict[str, str]]:
    """Current proof material for run reports that may authorize skip/prune."""
    selected = set(run_ids) if run_ids is not None else None
    target_ids = _target_run_ids(bundle_root, target)
    mapping_path = bundle_root / "target" / "mapping.json"
    mapping_entries: dict[str, dict[str, Any]] = {}
    if mapping_path.exists():
        runs = json.loads(mapping_path.read_text()).get("runs") or {}
        mapping_entries = {
            source_id: entry
            for source_id, entry in runs.items()
            if isinstance(entry, dict) and entry.get("target_project") == target.path
        }
    inputs: dict[str, dict[str, str]] = {}
    for record in _read_unique_run_records(bundle_root / RUNS_INDEX):
        source_id = record["id"]
        if selected is not None and source_id not in selected:
            continue
        target_id = target_ids.get(source_id, source_id)
        inputs[source_id] = {
            "target_id": target_id,
            "verification_input_sha256": run_verification_input_digest(
                record, target_id, mapping_entries.get(source_id)
            ),
        }
    return inputs


def _delete_run_payload(run_dir: Path, *, delete: bool = True) -> int:
    """Delete one run dir's payload files; returns the bytes freed.

    With ``delete=False`` the same files are measured but left in place, so a
    prune dry run reports exactly the bytes the real prune would free.
    """
    freed = 0
    for name in _RUN_PAYLOAD_FILES:
        path = run_dir / name
        if path.exists():
            freed += path.stat().st_size
            if delete:
                path.unlink()
    native_dir = run_dir / NATIVE_PARTITION_DIR
    if native_dir.exists():
        freed += sum(item.stat().st_size for item in native_dir.rglob("*") if item.is_file())
        if delete:
            shutil.rmtree(native_dir)
    files_dir = run_dir / MEDIA_FILES_DIR
    if files_dir.exists():
        freed += sum(
            item.stat().st_size for item in files_dir.rglob("*") if item.is_file()
        )
        if delete:
            shutil.rmtree(files_dir, ignore_errors=True)
    bookkeeping_dir = run_dir / BOOKKEEPING_FILES_DIR
    if bookkeeping_dir.exists():
        freed += sum(
            item.stat().st_size
            for item in bookkeeping_dir.rglob("*")
            if item.is_file()
        )
        if delete:
            shutil.rmtree(bookkeeping_dir, ignore_errors=True)
    # Native table staging: the rewritten remap snapshot and the referenced
    # artifact payloads are payload too; the spec/ledger entry above kept the
    # pending-submission protection.
    for name in ("native_artifacts", "native_history_remap"):
        extra = run_dir / name
        if extra.exists():
            freed += sum(
                item.stat().st_size for item in extra.rglob("*") if item.is_file()
            )
            if delete:
                shutil.rmtree(extra, ignore_errors=True)
    return freed


@profile_run("import")
def _import_run(
    bundle_root: Path,
    record: dict[str, Any],
    target: ProjectRef,
    sweep_map: dict[str, str] | None = None,
    incremental_tables: str = "replay",
    target_run_id: str | None = None,
    target_overridden: bool = False,
    history_import: str = "sdk",
) -> str:
    import wandb

    os.environ.setdefault("WANDB_SILENT", "true")
    metadata = json.loads(
        (_record_dir(bundle_root, record["bundle_path"]) / "metadata.json").read_text()
    )
    source_id = metadata["id"]
    # --replace-existing-runs imports under a repair id because the server
    # reserves deleted ids; everything else keeps the source id so target
    # URLs stay stable.
    run_id = target_run_id or source_id
    native_id = try_native_import(
        bundle_root,
        _record_dir(bundle_root, record["bundle_path"]),
        record,
        target.path,
        run_id,
        native_enabled=history_import == "native",
    )
    if native_id is not None:
        # Direct copy installed history, KeysInfo, config and summary. Console
        # logs and system events ride the filestream under the same run id,
        # independent of history, so replay them exactly as the SDK path does.
        # Their trailing completion re-derives the run state from the source's
        # exit code, which matches the state commit already wrote.
        exit_code = _terminal_exit_code(metadata.get("state"))
        timed_call("system_events", import_run_system_events, bundle_root, record, target,
                   run_id=native_id, exitcode=exit_code)
        timed_call("console_logs", import_run_console_logs, bundle_root, record, target,
                   run_id=native_id, exitcode=exit_code)
        return native_id
    # SDK replay chosen: a direct-copy candidate has no history.jsonl yet.
    ensure_history_jsonl(bundle_root, record)

    settings_kwargs: dict[str, Any] = {
        "silent": True,
        "init_timeout": 300,
        # Don't capture this process's own console output into the target
        # run; its output.log must contain only the replayed source lines.
        "console": "off",
        # Stream history out during the replay loop instead of letting the
        # SDK's default transmit interval batch the whole history into the
        # final filestream request alongside the run-completion marker. A
        # request that carries both is what races the target's on-finish
        # history snapshot (dedicated/on-prem servers export history to
        # parquet the moment a run terminates, and rows still in the
        # server's async ingest queue at that moment are permanently
        # shadowed). Small early batches keep that race window to the last
        # couple seconds of trailing rows; verify-runs is the gate that
        # catches any rows the snapshot still shadowed.
        "x_file_stream_transmit_interval": FILE_STREAM_TRANSMIT_INTERVAL_SECONDS,
    }
    # Membership only takes effect when the run is *created*; the server
    # ignores the sweep argument when resuming an existing run. Import-sweeps
    # must therefore have created the target sweep before this run imports.
    target_sweep_id = (sweep_map or {}).get(metadata.get("sweep") or "")
    if target_sweep_id:
        settings_kwargs["sweep_id"] = target_sweep_id
        emit(
            f"  creating {source_id} as a native member of target "
            f"sweep {target_sweep_id}"
        )

    try:
        run = timed_call("sdk_init", wandb.init,
            entity=target.entity,
            project=target.project,
            id=run_id,
            name=metadata.get("name"),
            notes=metadata.get("notes"),
            tags=metadata.get("tags") or None,
            config=imported_run_config(metadata) or None,
            group=metadata.get("group"),
            job_type=metadata.get("job_type"),
            resume="allow",
            reinit="create_new",
            settings=sdk_settings(wandb, **settings_kwargs),
        )
    except Exception as exc:
        _mark_destructive_repair(exc)
        # The backend's 409 for a tombstoned id; without this the SDK's
        # retry loop burns the whole init_timeout in silence (WANDB_SILENT)
        # and surfaces only a generic timeout.
        if "previously created and deleted" in str(exc):
            replacement = ValueError(
                f"target rejected run id {run_id}: deleted run ids are "
                "reserved server-side and cannot be recreated; re-import this "
                "run with --replace-existing-runs --yes to land it under a fresh "
                "repair id recorded in the mapping"
            )
            _mark_destructive_repair(replacement)
            raise replacement from exc
        if "timed out" in str(exc).lower():
            # Deployments that answer the tombstone 409 without the explicit
            # message land here instead: init retries silently until the
            # timeout, and the generic timeout hides the likely cause and
            # the deterministic repair.
            replacement = ValueError(
                f"wandb.init timed out for run id {run_id} "
                f"({describe_exception(exc)}). If this run id was ever "
                "deleted on the target, deleted run ids are reserved "
                "server-side and init retries silently until the timeout — "
                "re-import the run with --replace-existing-runs --yes to land "
                "it under a fresh repair id. Otherwise check WANDB_BASE_URL "
                "connectivity and re-run import-runs."
            )
            _mark_destructive_repair(replacement)
            raise replacement from exc
        raise
    try:
        overlay_singletons = metadata.get("overlay_singletons") or {}
        if not overlay_singletons and isinstance(metadata.get("config"), dict):
            cfg_wandb = metadata["config"].get("_wandb")
            if isinstance(cfg_wandb, dict):
                overlay_singletons = {
                    k: cfg_wandb[k]
                    for k in OVERLAY_SINGLETON_TYPES
                    if k in cfg_wandb and isinstance(cfg_wandb[k], dict)
                }
        if overlay_singletons:
            _restore_overlay_singletons(run, overlay_singletons)

        history_path = ensure_history_jsonl(bundle_root, record)
        media_root = _record_dir(bundle_root, record["bundle_path"]) / MEDIA_FILES_DIR
        # Mode-matching replay: incremental tables are re-logged in their
        # native INCREMENTAL log mode by default so the target mirrors the
        # source's logging mechanics; "materialize" flattens each series
        # into one regular immutable table instead.
        incremental = (
            IncrementalTableReplay() if incremental_tables == "replay" else None
        )
        unresolved_media: list[str] = []
        degraded_overlays: list[str] = []
        # Streamed row-by-row: materializing the whole history as a list is
        # what used to set a worker's peak memory on runs with large histories.
        for row in timed_iter("history_read", _iter_jsonl(history_path)):
            step = row.pop("_step", None)
            row, unresolved = timed_call("media_reconstruction", rebuild_media_values,
                row,
                media_root,
                incremental,
                overlay_singletons=overlay_singletons,
                degraded_overlays=degraded_overlays,
            )
            unresolved_media.extend(unresolved)
            if step is not None:
                timed_call("log_submission", run.log, row, step=int(step))
            else:
                timed_call("log_submission", run.log, row)
        if unresolved_media:
            preview = ", ".join(sorted(set(unresolved_media))[:10])
            emit(
                f"run {source_id}: {len(unresolved_media)} media value(s) "
                f"replayed as raw placeholders (no local bytes or unsupported type): {preview}"
            )
        if degraded_overlays:
            # The images themselves landed; only these mask/box overlays did
            # not. Re-exporting the run stages the missing overlay bytes.
            preview = ", ".join(sorted(set(degraded_overlays))[:10])
            emit(
                f"run {source_id}: {len(degraded_overlays)} image overlay(s) "
                f"dropped, images re-logged without them (re-export this run "
                f"to stage the overlay bytes): {preview}"
            )
        if incremental is not None and incremental.fallbacks:
            preview = ", ".join(sorted(set(incremental.fallbacks))[:10])
            emit(
                f"run {source_id}: {len(incremental.fallbacks)} incremental "
                f"table value(s) materialized as regular tables (series not natively "
                f"replayable): {preview}"
            )
        # Loose run files (code/, wandb.save uploads) re-upload while the run
        # is open; policy="now" so finish() waits for them like any run file.
        run_files_root = _record_dir(bundle_root, record["bundle_path"]) / RUN_FILES_DIR
        if run_files_root.is_dir():
            for item in sorted(run_files_root.rglob("*")):
                if item.is_file():
                    run.save(str(item), base_path=str(run_files_root), policy="now")

        # Media summary values are set by the history replay above with correct
        # target paths; replaying the exported placeholder dicts would point the
        # summary at source-project files that do not exist in the target.
        summary = strip_media_placeholders(metadata.get("summary") or {}) or {}
        if summary:
            timed_call("summary_update", run.summary.update, summary)
        # A second migration must preserve the first migration's provenance.
        if "wandb_migrate_source_project" not in summary:
            run.summary["wandb_migrate_source_project"] = metadata.get("url")
        state = metadata.get("state")
        exit_code = _terminal_exit_code(state)
        if exit_code:
            timed_call("sdk_finish_drain", run.finish, exit_code=exit_code)
        else:
            timed_call("sdk_finish_drain", run.finish)
        # finish() has waited for the run-file uploads by now, but it returns
        # normally even when some of them failed — the only record is the
        # run's debug log, so check it before this run can count as imported.
        timed_call("upload_error_check", _raise_on_failed_file_uploads,
            run, bundle_root, source_id, target, target_overridden
        )
        # Both replays end with a filestream completion that re-derives the
        # run's state from its exit code; it must match the finish above.
        timed_call("system_events", import_run_system_events, bundle_root, record, target,
                   run_id=run_id, exitcode=exit_code)
        timed_call("console_logs", import_run_console_logs, bundle_root, record, target,
                   run_id=run_id, exitcode=exit_code)
    except Exception as exc:
        # A pressure response can leave the first write in an unknown state.
        # Do not issue a second finish request before the partition scheduler
        # has a chance to stop; imports are intentionally never replayed
        # automatically after an ambiguous write.
        if server_pressure_from_exception(exc) is not None or (
            is_ambiguous_import_pressure_exception(exc)
        ):
            _mark_destructive_repair(exc)
            raise
        # A no-op for anything raised after the state finish above: finishing
        # an already-finished run returns immediately, preserving the state.
        _mark_destructive_repair(exc)
        try:
            timed_call("sdk_finish_drain", run.finish, exit_code=1)
        except Exception as finish_exc:
            _mark_destructive_repair(finish_exc)
            raise finish_exc from exc
        raise
    return run_id


def _replace_run_fix_command(
    bundle_root: Path,
    target: ProjectRef,
    source_id: str,
    target_overridden: bool,
) -> str:
    """The copy-pasteable deterministic repair for one broken target run."""
    target_flag = (
        f" --target {shlex.quote(target.path)}" if target_overridden else ""
    )
    return (
        f"wandb-migrate import-runs {shlex.quote(str(bundle_root))}"
        f"{target_flag} --run-id {shlex.quote(source_id)} --replace-existing-runs --yes"
    )


def _raise_on_failed_file_uploads(
    run: Any,
    bundle_root: Path,
    source_id: str,
    target: ProjectRef,
    target_overridden: bool,
) -> None:
    """Fail this run's import when the SDK recorded run-file upload failures.

    The pinned SDK exposes no programmatic upload-failure signal (see
    sdk_logs), so without this check a run whose media bytes never landed
    would get a success ledger entry — and plain ``verify-runs`` would not
    catch it either, because the re-logged placeholders compare clean and
    only ``--deep-media`` downloads the target bytes back. Scanning the
    run's own debug log turns the failure into a per-run import error at
    the moment it happens.
    """
    log_internal = getattr(getattr(run, "settings", None), "log_internal", None)
    if not log_internal:
        # The pinned SDK always exposes settings.log_internal; a run object
        # without it (an embedded or stand-in run) degrades detection rather
        # than failing the import — the same fail-open contract sdk_logs
        # applies to a missing log file.
        return
    log_path = Path(log_internal)
    failures = failed_file_uploads(log_path)
    if not failures:
        return
    preview = "; ".join(failures[:5])
    suffix = f"; ... {len(failures) - 5} more" if len(failures) > 5 else ""
    fix_command = _replace_runs_command(
        bundle_root,
        (source_id,),
        target=target.path if target_overridden else None,
    )
    raise ValueError(
        f"{len(failures)} run-file upload(s) failed inside the W&B SDK, so the "
        f"target run is missing those file bytes: {preview}{suffix} "
        f"(full records: {log_path}). A rejected upload usually means a "
        "storage or proxy misconfiguration on the target instance; fix that "
        f"first, then re-import this run deterministically with:\n  {fix_command}"
    )


def _event_points(rows: list[dict[str, Any]]) -> list[tuple[Any, str, str]]:
    """Flatten event rows to sorted (timestamp, key, value) measurement points.

    Row packing is a server-side storage decision that changes over time;
    the measurements are the data.
    """
    points: list[tuple[Any, str, str]] = []
    for row in rows:
        ts = row.get("_timestamp")
        for key, value in row.items():
            if key == "_timestamp":
                continue
            if value is None:
                # Compacted reads densify rows: every key appears in every
                # row, null where nothing was measured. A null is the
                # absence of a measurement, not a measurement.
                continue
            points.append((ts, key, json.dumps(value, sort_keys=True)))
    return sorted(points)


def _server_trimmed_histogram(expected: Any, actual: Any) -> bool:
    """True when the target returned a histogram summary stripped to its envelope.

    Some hosted servers trim ``values``/``bins`` from ``summaryMetrics`` on
    the public API while the run's UI summary and history keep the full
    histogram. The source read path (self-managed) returns them, so the
    comparison would fail every run that logged a ``wandb.Histogram`` with a
    mismatch no repair can fix — the destructive --replace-existing-runs
    round-trip lands on the identical trimmed read.
    """
    if not _is_histogram_payload(expected) or not isinstance(actual, dict):
        return False
    if actual.get("_type") != "histogram":
        return False
    if not (expected.get("values") or expected.get("bins") or expected.get("packedBins")):
        return False
    return not actual.get("values") and not actual.get("bins") and not actual.get("packedBins")


def _is_histogram_payload(value: Any) -> bool:
    """True for a histogram summary in any shape a source server returns.

    Older self-managed servers store the summary histogram without a
    ``_type`` key — a plain ``{"bins": [...], "values": [...]}`` dict (or
    ``packedBins`` for the packed form) — so the type marker alone misses
    exactly the sources that still carry full summary histograms.
    """
    if not isinstance(value, dict):
        return False
    if value.get("_type") == "histogram":
        return True
    return (
        "_type" not in value
        and isinstance(value.get("values"), list)
        and (isinstance(value.get("bins"), list) or isinstance(value.get("packedBins"), dict))
    )


def _verify_run(
    api: Any,
    bundle_root: Path,
    record: dict[str, Any],
    target: ProjectRef,
    include_internal_keys: bool,
    deep_media: bool = False,
    target_run_id: str | None = None,
    history_page_size: int = 1000,
) -> dict[str, Any]:
    source_id = record["id"]
    # Nothing verify compares encodes the run id, so a repair-id rename only
    # changes where the target surface is *looked up*, never what must match.
    lookup_id = target_run_id or source_id
    result: dict[str, Any] = {
        "id": source_id,
        "target_id": lookup_id,
        "ok": False,
        "mismatches": [],
        "unsupported": [],
    }
    try:
        expected_metadata = json.loads(
            (_record_dir(bundle_root, record["bundle_path"]) / "metadata.json").read_text()
        )
    except OSError as exc:
        # An index record whose run dir is gone (e.g. a scoped re-export that
        # failed after discarding the dir) must fail this run's verification,
        # not abort the whole pass with a raw traceback.
        result["mismatches"].append(
            f"bundle run dir missing or unreadable ({describe_exception(exc)}); "
            "re-export this run's partition and re-verify"
        )
        return result
    try:
        target_run = api.run(f"{target.path}/{lookup_id}")
    except Exception as exc:
        if server_pressure_from_exception(exc) is not None:
            raise
        result["mismatches"].append(f"target run missing: {describe_exception(exc)}")
        return result

    field_pairs = {
        "name": getattr(target_run, "name", None),
        "state": getattr(target_run, "state", None),
        "group": getattr(target_run, "group", None),
        "job_type": getattr(target_run, "job_type", None),
    }
    for field, actual in field_pairs.items():
        if expected_metadata.get(field) != actual:
            if field == "state" and expected_metadata.get(field) in UNREPLAYABLE_RUN_STATES:
                # 'crashed' is server-derived (heartbeat timeout) and cannot
                # be produced through the SDK finish path, so no repair can
                # ever converge this field. Report it as unsupported instead
                # of failing the run — otherwise a bundle containing any
                # crashed source run could never verify green.
                result["unsupported"].append(f"state:{expected_metadata.get(field)}")
                result["state_replayed_as"] = actual
                continue
            result["mismatches"].append(
                f"{field}: expected {expected_metadata.get(field)!r}, got {actual!r}"
            )

    run_dir = _record_dir(bundle_root, record["bundle_path"])
    # Row counts the source run_table artifacts actually stored: a source run
    # that hit the SDK's artifact cap has expected nrows above what any copy
    # can hold, so the stored count becomes the expected value at compare time.
    stored_table_rows = source_stored_table_rows(run_dir)
    tables_capped_on_source: list[dict[str, Any]] = []

    expected_tags = sorted(expected_metadata.get("tags") or [])
    actual_tags = sorted(list(getattr(target_run, "tags", None) or []))
    if expected_tags != actual_tags:
        result["mismatches"].append(f"tags: expected {expected_tags!r}, got {actual_tags!r}")

    actual_config = _filter_keys(
        _json_safe(getattr(target_run, "config", {}) or {}),
        include_internal_keys,
    )
    expected_config = imported_run_config(expected_metadata)
    if SOURCE_CREATED_AT in expected_config and SOURCE_CREATED_AT not in actual_config:
        # Older imports did not write provenance. Keep this separate from real
        # config drift so repair guidance can preserve their run identities.
        result["mismatches"].append(SOURCE_CREATED_AT_MISSING)
        result["expected_source_created_at"] = expected_config.pop(SOURCE_CREATED_AT)
    if not _approx_equal_json(expected_config, actual_config):
        result["mismatches"].append("config differs")

    expected_summary = expected_metadata.get("summary", {})
    actual_summary = _filter_keys(
        _json_safe(getattr(target_run, "summary_metrics", {}) or {}),
        include_internal_keys,
    )
    # A just-imported run's summary materializes asynchronously like its
    # history rows, so a key the bundle expects can briefly be absent or
    # still None on the first read. Poll only while an expected value is
    # still missing/None; two present values are compared as-is below, so a
    # genuine mismatch is never masked by waiting.
    if _summary_still_materializing(expected_summary, actual_summary):
        target_run, actual_summary = _poll_target_summary(
            api,
            target,
            lookup_id,
            expected_summary,
            include_internal_keys,
            target_run,
            actual_summary,
        )
    for key, expected_value in expected_summary.items():
        # Media placeholders re-upload under target-local paths/artifact refs,
        # so compare their stable content fields only. Floats are rounded so
        # backend re-serialization precision drift does not fail parity.
        expected_cmp = _round_floats(
            normalize_media_for_compare(
                apply_source_stored_rows(
                    expected_value, stored_table_rows, tables_capped_on_source
                )
            )
        )
        actual_cmp = _round_floats(normalize_media_for_compare(actual_summary.get(key)))
        if not _media_summary_approx_equal(expected_cmp, actual_cmp):
            if _server_trimmed_histogram(expected_cmp, actual_cmp):
                # Some hosted servers strip values/bins from histogram
                # summaries on the public API read path while the UI and
                # history keep the full histogram: nothing is repairable
                # and no data is missing, so report it instead of failing.
                result.setdefault("summary_histograms_trimmed", []).append(key)
                continue
            result["mismatches"].append(
                f"summary[{key!r}]: expected {expected_cmp!r}, got {actual_cmp!r}"
            )

    history_unsupported: list[str] = []
    # Populated only under --deep-media, which needs the raw normalized rows
    # (their media paths locate the backing files); the default comparison
    # streams instead, so no full history is ever held in memory.
    expected_rows: list[dict[str, Any]] = []
    if record.get("payload_pruned"):
        # prune-runs kept only this run's metadata, so history *content*
        # cannot be compared; check the target row count against the index
        # record and say so explicitly rather than reporting a bogus
        # "expected 0 rows" mismatch against the missing payload file.
        result["payload_pruned"] = True
        expected_len = record.get("history_rows")
        if isinstance(expected_len, int) and expected_len >= 0:
            actual_count, _ = _target_history_stats(
                target_run, include_internal_keys, page_size=history_page_size
            )
            if actual_count < expected_len:
                actual_count, _ = _poll_target_history_stats(
                    api, target, lookup_id, expected_len, include_internal_keys,
                    page_size=history_page_size,
                )
            if actual_count != expected_len:
                result["mismatches"].append(
                    f"history row count differs: expected {expected_len}, got "
                    f"{actual_count} (payload pruned; re-export this "
                    "run's partition for full content verification)"
                )
    else:
        history_path = ensure_history_jsonl(bundle_root, record)
        expected_normalized = (
            _normalize_history_row(
                apply_source_stored_rows(
                    row, stored_table_rows, tables_capped_on_source
                ),
                include_internal_keys,
            )
            for row in _iter_jsonl(history_path)
        )
        if deep_media:
            expected_rows = list(expected_normalized)
            expected_count, expected_digest, history_unsupported = (
                _expected_history_stats(expected_rows)
            )
        else:
            expected_count, expected_digest, history_unsupported = (
                _expected_history_stats(expected_normalized)
            )
        actual_count, actual_digest = _target_history_stats(
            target_run, include_internal_keys, page_size=history_page_size
        )
        # W&B materializes replayed history into the queryable store asynchronously,
        # so a freshly imported run can briefly under-report rows. Only when the target
        # has *fewer* rows than the bundle do we poll for it to catch up; a count that
        # already matches (or exceeds) is compared as-is so genuine value mismatches
        # are not masked by waiting.
        if (actual_count, actual_digest) != (
            expected_count,
            expected_digest,
        ) and actual_count < expected_count:
            actual_count, actual_digest = _poll_target_history_stats(
                api, target, lookup_id, expected_count, include_internal_keys,
                page_size=history_page_size,
            )
        if (expected_count, expected_digest) != (actual_count, actual_digest):
            result["mismatches"].append(
                f"history differs: expected {expected_count} rows digest {expected_digest}, "
                f"got {actual_count} rows digest {actual_digest}"
            )

    # Run-files parity: every bundled loose file must exist on the target
    # with matching content (md5 digest when both sides expose one, size
    # otherwise). Extra target files never fail — the import itself
    # regenerates bookkeeping files this surface deliberately skips.
    rf_manifest_path = run_dir / RUN_FILES_MANIFEST
    if rf_manifest_path.exists():
        rf_manifest = json.loads(rf_manifest_path.read_text())
        expected_files = rf_manifest.get("files") or []
        # A file that failed to export is missing from expected_files, so
        # comparing only those would pass the loss silently.
        for detail in rf_manifest.get("error_details") or []:
            result["mismatches"].append(
                f"run file failed to export: {detail.get('name')} ({detail.get('error')}); "
                "re-export this run (export-runs --run-id) to stage it"
            )
        if expected_files:
            target_files = {
                f.name: {"size": getattr(f, "size", None), "md5": getattr(f, "md5", None)}
                for f in target_run.files()
            }
            result["mismatches"].extend(_run_file_mismatches(expected_files, target_files))

    if (
        native_submission_info(bundle_root, target.path, lookup_id).get("history_import_path")
        == "direct_copy"
    ):
        # The ledger entry survives an SDK re-export, which removes the
        # sidecar; only records that still claim a native spec get native
        # file verification.
        if record.get("native_history_spec_digest"):
            if record.get("payload_pruned"):
                result["native_media_metadata_skipped"] = "payload pruned: native spec not available"
            else:
                result["mismatches"].extend(
                    verify_native_run_files(
                        _record_dir(bundle_root, record["bundle_path"]) / NATIVE_SPEC_FILE, target_run
                    )
                )
        bookkeeping_mismatches = verify_native_bookkeeping_files(
            _record_dir(bundle_root, record["bundle_path"]),
            target_run,
        )
        result["mismatches"].extend(bookkeeping_mismatches)

    if deep_media and record.get("payload_pruned"):
        # The bundled media bytes are gone; comparing against nothing would
        # report every media value as skipped-or-mismatched noise.
        result["deep_media_skipped"] = ["payload pruned: deep media not compared"]
    elif deep_media:
        actual_rows = [
            _decode_union_value(_normalize_history_row(row, include_internal_keys))
            for row in target_run.scan_history(page_size=history_page_size)
        ]
        deep_mismatches, deep_skipped = verify_media_content(
            target_run=target_run,
            files_root=run_dir / MEDIA_FILES_DIR,
            expected_summary=expected_summary,
            actual_summary=actual_summary,
            expected_history=[_decode_union_value(row) for row in expected_rows if row],
            actual_history=[row for row in actual_rows if row],
        )
        result["mismatches"].extend(deep_mismatches)
        if deep_skipped:
            result["deep_media_skipped"] = deep_skipped

    # Media types importing cannot rebuild are replayed as verbatim placeholder
    # dicts, which would compare equal without ever moving content. Surface
    # them as unsupported so a passing report is explicit about what it did
    # not verify. Does not fail verification. History rows were scanned during
    # the streaming digest pass above (history_unsupported).
    unsupported_media: list[str] = []
    for key, value in expected_summary.items():
        unsupported_media.extend(collect_unsupported_media(value, f"summary[{key!r}]"))
    unsupported_media.extend(history_unsupported)
    if unsupported_media:
        result["unsupported_media_count"] = len(unsupported_media)
        result["unsupported_media"] = unsupported_media[:20]

    events_path = _record_dir(bundle_root, record["bundle_path"]) / EVENTS_FNAME
    events_manifest_path = _record_dir(bundle_root, record["bundle_path"]) / EVENTS_MANIFEST
    if events_manifest_path.exists():
        events_manifest = json.loads(events_manifest_path.read_text())
        status = str(events_manifest.get("status") or "")
        if events_manifest.get("download_system_events") and status.startswith("error"):
            # The export recorded a failure and discarded the stream; with no
            # bundle file the comparison below would silently skip and the
            # run would pass with its system metrics missing on the target.
            result["mismatches"].append(
                "system events were never exported (export recorded: "
                f"{events_manifest.get('message')}); re-export this run"
            )
        elif status == "partial":
            result["system_events_partial"] = {
                "expected_line_count": events_manifest.get("expected_line_count"),
                "line_count": events_manifest.get("line_count"),
            }
    if events_path.exists():
        expected_events = normalize_event_rows_for_compare(read_events_jsonl(events_path))
        if expected_events:
            run_ref = RunRef(target.entity, target.project, lookup_id)
            # The bundle's events file downloaded exactly at export time for a
            # stream of this same size, so a target-side download failure is
            # backend lag or a genuine problem, never "stream too large".
            # Treat a failed first read as an empty target and let the poll
            # loop below retry it; if it never recovers, the run fails.
            download_error: Exception | None = None
            try:
                actual_events = _normalized_target_events(api, run_ref)
            except Exception as exc:
                if server_pressure_from_exception(exc) is not None:
                    raise
                download_error = exc
                actual_events = []
            # Same catch-up rule as history: only poll while the target is
            # short, so genuine content mismatches are not masked by waiting.
            if actual_events != expected_events and len(actual_events) < len(
                expected_events
            ):
                actual_events = _poll_target_events(
                    api, target, lookup_id, len(expected_events)
                )
            if expected_events != actual_events and _event_points(
                expected_events
            ) == _event_points(actual_events):
                # The server re-packs a run's events rows asynchronously after
                # it finishes (same measurements, redistributed across rows).
                # A bundle exported before that compaction then row-compares
                # unequal against a perfectly migrated target — both live
                # instances converge to the same packing while the bundle
                # keeps the frozen early state. Equal (timestamp, key, value)
                # points mean equal data, so report the packing difference
                # instead of failing.
                result["system_events_repacked"] = True
            elif expected_events != actual_events:
                message = (
                    f"system events differ: expected {len(expected_events)} rows "
                    f"digest {_digest_jsonl(expected_events)}, "
                    f"got {len(actual_events)} rows digest {_digest_jsonl(actual_events)}"
                )
                if download_error is not None and not actual_events:
                    message += (
                        f"; exact event download failed "
                        f"({describe_exception(download_error)}), "
                        "re-run verify-runs to retry"
                    )
                result["mismatches"].append(message)

    logs_path = _record_dir(bundle_root, record["bundle_path"]) / CONSOLE_LOGS_FNAME
    if logs_path.exists():
        log_rows = read_log_rows_jsonl(logs_path)
        expected_logs = expected_log_line_count(log_rows)
        if expected_logs:
            run_ref = RunRef(target.entity, target.project, lookup_id)
            actual_logs = gql_log_line_count(api, run_ref)
            if actual_logs != expected_logs:
                # logLineCount resolves to a run-metadata counter that the
                # backend bumps asynchronously when it processes filestream
                # chunks; for lines replayed after run completion it can lag
                # or stay 0 even though the lines are stored and render in
                # the UI. The logLines connection reads the stored lines
                # themselves (same query the UI uses), so count those before
                # reporting a mismatch.
                actual_logs = expected_log_line_count(
                    gql_download_log_rows_for_run(target_run)
                )
            if actual_logs < expected_logs:
                actual_logs = _poll_target_logs_count(
                    api, target, lookup_id, expected_logs
                )
            if actual_logs != expected_logs:
                result["mismatches"].append(
                    f"console logs differ: expected {expected_logs} lines, got {actual_logs}"
                )

    if tables_capped_on_source:
        result["tables_capped_on_source"] = tables_capped_on_source
    result["ok"] = not result["mismatches"]
    return result


def _target_sweep_ids(bundle_root: Path) -> dict[str, str]:
    """Applied source-sweep-id -> target-sweep-id map from import-sweeps.

    Empty when import-sweeps has not run against this bundle yet; runs then
    import without sweep membership (the legacy order, where import-sweeps
    attaches them afterwards as prior runs).
    """
    path = bundle_root / "target" / "sweep_mapping.json"
    if not path.exists():
        return {}
    sweeps = (json.loads(path.read_text()).get("sweeps")) or {}
    return {
        source_id: entry["target_id"]
        for source_id, entry in sweeps.items()
        if entry.get("applied") and entry.get("target_id")
    }


def _record_source_sweep(bundle_root: Path, record: dict[str, Any]) -> str | None:
    """The source sweep id a bundled run belongs to, from its metadata."""
    try:
        metadata = json.loads(
            (_record_dir(bundle_root, record["bundle_path"]) / "metadata.json").read_text()
        )
    except Exception:
        # A broken record fails properly inside the import loop (where it is
        # recorded and skipped) instead of aborting the whole pass up front.
        return None
    return metadata.get("sweep") or None


def _select_run_records(
    bundle_root: Path,
    records: list[dict[str, Any]],
    run_ids: tuple[str, ...],
    sweeps: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Scope a import pass to specific runs and/or member runs of source sweeps.

    A record is selected when it matches either selector, so
    ``--sweep sw1 --run-id r9`` imports sw1's members plus r9.
    """
    wanted_runs = set(run_ids)
    wanted_sweeps = set(sweeps)
    selected = [
        record
        for record in records
        if record["id"] in wanted_runs
        or (
            wanted_sweeps
            and _record_source_sweep(bundle_root, record) in wanted_sweeps
        )
    ]
    missing_runs = sorted(wanted_runs - {record["id"] for record in selected})
    if missing_runs:
        emit(
            f"warning: no bundle index record for requested run id(s): "
            f"{', '.join(missing_runs)}"
        )
    emit(
        f"selected {len(selected)}/{len(records)} run(s) "
        f"(run ids: {sorted(wanted_runs) or 'any'}, "
        f"source sweeps: {sorted(wanted_sweeps) or 'any'})"
    )
    return selected


def _union_run_ids(
    run_ids: tuple[str, ...], strict_run_ids: tuple[str, ...]
) -> tuple[str, ...]:
    """Union ad-hoc --run-id ids with --run-ids-file ids, preserving order."""
    seen: set[str] = set()
    merged: list[str] = []
    for run_id in (*run_ids, *strict_run_ids):
        if run_id not in seen:
            seen.add(run_id)
            merged.append(run_id)
    return tuple(merged)


def _collect_unique_source_runs(
    *,
    api: Any,
    source: ProjectRef,
    filters: dict[str, Any] | None,
    order: str,
    initial_runs: Iterable[Any],
    limit: int | None,
    expected: int | None,
    listing_attempts: int = 3,
) -> list[Any]:
    """Materialize one unique source run per id or fail before exporting.

    Cursor ordering fields such as ``created_at`` are not unique. When many
    runs share a value, adjacent pages can overlap while still yielding the
    advertised number of rows, silently omitting some run ids. Re-listing can
    recover transient overlap; a full export finally falls back to the unique
    run id as its traversal key.
    """

    unique: dict[str, Any] = {}

    def _add(collection: Iterable[Any], *, target: int | None) -> int:
        rows = 0
        for run in _limited(collection, limit):
            rows += 1
            run_id = getattr(run, "id", None)
            if isinstance(run_id, str):
                unique.setdefault(run_id, run)
            if target is not None and len(unique) >= target:
                break
        return rows

    rows = _add(initial_runs, target=expected)
    target = expected if expected is not None else rows
    if limit is not None:
        target = min(target, limit)

    # Switching traversal order does not change an unlimited full selection.
    # Keep limited selections on their requested order because that order
    # determines which N runs they mean.
    listing_order = order
    if len(unique) < target and limit is None and order != "+name":
        emit(
            "source ordering remained unstable; relisting by "
            "unique run id (+name) ..."
        )
        unique.clear()
        listing_order = "+name"
        rows = _add(
            _fresh_source_run_listing(
                api=api,
                source=source,
                filters=filters,
                order="+name",
            ),
            target=target,
        )

    attempt = 1
    while len(unique) < target and attempt < listing_attempts:
        emit(
            "source pagination returned "
            f"{rows} row(s) but only {len(unique)} unique run id(s); "
            f"relisting to recover overlaps (attempt {attempt + 1}/"
            f"{listing_attempts}) ..."
        )
        attempt += 1
        rows = _add(
            _fresh_source_run_listing(
                api=api,
                source=source,
                filters=filters,
                order=listing_order,
            ),
            target=target,
        )

    if len(unique) < target:
        raise RuntimeError(
            "source run pagination was unstable: server advertised "
            f"{target} run(s), but listing returned only {len(unique)} unique "
            "run id(s). No run payloads were exported; retry export-runs or "
            "use a frozen partition plan."
        )
    return list(unique.values())


def _fresh_source_run_listing(
    *,
    api: Any,
    source: ProjectRef,
    filters: dict[str, Any] | None,
    order: str,
) -> Iterable[Any]:
    """Start a server-backed listing instead of replaying the SDK run cache."""

    # wandb.Api caches runs() by path, filters, and order. Without flushing,
    # a retry with the same arguments only re-iterates the paginator that
    # already returned an incomplete set and never contacts the source again.
    flush = getattr(api, "flush", None)
    if callable(flush):
        flush()
    return api.runs(source.path, filters=filters, order=order, per_page=100)


def _read_unique_run_records(path: Path) -> list[dict[str, Any]]:
    """Read a run index, refusing ambiguous duplicate source ids."""

    records = _read_jsonl(path)
    counts: dict[str, int] = {}
    for record in records:
        run_id = record.get("id")
        if isinstance(run_id, str):
            counts[run_id] = counts.get(run_id, 0) + 1
    duplicates = sorted(run_id for run_id, count in counts.items() if count > 1)
    if duplicates:
        preview = ", ".join(duplicates[:20])
        suffix = " ..." if len(duplicates) > 20 else ""
        raise ValueError(
            f"bundle run index contains {len(duplicates)} duplicate run id(s): "
            f"{preview}{suffix}. Re-run an unscoped export-runs to rebuild a "
            "unique index, or export every frozen partition into a fresh bundle."
        )
    return records


def _require_strict_run_ids(
    records: list[dict[str, Any]], strict_run_ids: tuple[str, ...]
) -> None:
    """Fail when a partition-file run id has no record in the bundle index."""
    missing = sorted(set(strict_run_ids) - {record["id"] for record in records})
    if missing:
        raise ValueError(
            "run ids from --run-ids-file are missing from the bundle index "
            f"(export that partition first): {', '.join(missing)}"
        )


# Matches the `_type` of incremental-table placeholders in bundled history
# rows; a plain substring test keeps the common (non-incremental) case a
# cheap local scan with no JSON parsing. The full key-value pair is byte-
# stable because bundle history is always written by _append_jsonl
# (json.dumps with default separators), and matching it keeps a logged
# *string* that merely mentions the type name from triggering the guard.
_INCREMENTAL_TABLE_MARKER = '"_type": "incremental-table-file"'


def _history_has_incremental_tables(history_path: Path) -> bool:
    if not history_path.exists():
        return False
    with history_path.open(encoding="utf-8") as handle:
        return any(_INCREMENTAL_TABLE_MARKER in line for line in handle)


def _bundle_max_step(history_path: Path) -> int | None:
    max_step: int | None = None
    for row in _iter_jsonl(history_path):
        step = row.get("_step")
        if isinstance(step, (int, float)):
            step = int(step)
            if max_step is None or step > max_step:
                max_step = step
    return max_step


def _refuse_partial_incremental_reimport(
    api_factory: Callable[[], Any],
    bundle_root: Path,
    record: dict[str, Any],
    target: ProjectRef,
    *,
    target_overridden: bool,
    target_run_id: str | None = None,
) -> None:
    """Refuse re-importing a half-landed run whose history has incremental tables.

    Incremental-table replay rebuilds each series client-side from step 0 and
    assumes a fresh, empty target run, so that this session's increment
    sequence matches the target's. Resuming a *partially* imported run breaks
    that: increments at already-landed steps are dropped by the SDK's
    monotonic-step guard, and the first increment that does land references
    session-local predecessors that were never uploaded — a broken chain.

    Ordered so the common case costs nothing: the local placeholder scan is
    free, and the one target query happens only for incremental-table runs.
    A missing target run (fresh import), a target with no landed history rows
    (crashed before any row landed; a resumed replay starts at step 0 and is
    chain-consistent), and a fully landed target (every row drops, nothing
    uploads) all proceed exactly as before this guard existed.

    The check fails *closed*: a target query that errors for any reason other
    than "run not found" fails this run's import (recorded per-run, pass
    continues) rather than silently skipping the one protection this guard
    provides — a broken increment chain costs a delete-and-reimport, a refused
    run costs a retry.
    """
    history_path = _record_dir(bundle_root, record["bundle_path"]) / "history.jsonl"
    if not _history_has_incremental_tables(history_path):
        return
    bundle_max = _bundle_max_step(history_path)
    if bundle_max is None:
        return
    source_id = record["id"]
    run_id = target_run_id or source_id
    fix_command = _replace_runs_command(
        bundle_root,
        (source_id,),
        target=target.path if target_overridden else None,
    )
    try:
        target_run = api_factory().run(f"{target.path}/{run_id}")
    except Exception as exc:
        if _is_run_not_found(exc):
            # Fresh import: no target run to conflict with.
            return
        raise ValueError(
            f"could not check target run {run_id} for partially landed "
            f"history before replaying its incremental tables "
            f"({describe_exception(exc)}); re-run import-runs to retry, or re-import "
            f"deterministically with:\n  {fix_command}"
        ) from exc
    last_step = _target_last_history_step(target_run)
    if last_step is None or last_step < 0:
        return
    if last_step >= bundle_max:
        return
    error = ValueError(
        f"target run {run_id} is partially imported (target last history step "
        f"{last_step} < bundle max step {bundle_max}) and its bundled history "
        "contains incremental tables, whose replay cannot resume across import "
        "sessions; re-import just this run with:\n"
        f"  {fix_command}"
    )
    _mark_destructive_repair(error)
    raise error


def _is_run_not_found(exc: Exception) -> bool:
    """Whether a target-run lookup error means the run does not exist.

    The public API reports a missing run as ``ValueError("Could not find run
    ...")`` (message wording varies across wandb versions and backends), so
    this matches the message rather than the type. Anything unrecognized is
    treated as *not* a not-found, which fails the guard closed.
    """
    if server_pressure_from_exception(exc) is not None or (
        is_ambiguous_import_pressure_exception(exc)
    ):
        return False
    text = str(exc).lower()
    if any(
        phrase in text
        for phrase in (
            "project not found",
            "entity not found",
            "permission",
            "unauthorized",
            "forbidden",
            "access denied",
        )
    ):
        return False
    return bool(
        re.search(r"\bcould not find (?:the )?run\b", text)
        or re.search(r"\brun\b.*\bnot found\b", text)
    )


def _target_last_history_step(target_run: Any) -> int | None:
    """The last landed history step of a target run, or None when unreadable.

    ``lastHistoryStep`` is the public-API property (``historyKeys.lastStep``,
    ``-1`` for no history); the summary's ``_step`` is the fallback for
    stores that do not report history keys.
    """
    try:
        value = getattr(target_run, "lastHistoryStep", None)
    except Exception:
        value = None
    if value is None:
        summary = getattr(target_run, "summary_metrics", None) or {}
        value = summary.get("_step") if isinstance(summary, dict) else None
    if isinstance(value, (int, float)):
        return int(value)
    return None


def _delete_existing_target_run(api: Any, target: ProjectRef, run_id: str) -> bool:
    """Delete a target run so --replace-existing-runs can re-import it cleanly.

    A plain re-import of a landed run usually converges — history rows at
    landed steps are dropped by the SDK's monotonic-step guard on resume, and
    events/console-log replays overwrite the same filestream offsets — but
    none of that is contractual (client-side guard, protocol-implied
    overwrite), and a partially imported run's incremental tables can end up
    with increments referencing session-local predecessors the step guard
    dropped. Deleting first is the deterministic repair for whatever verify
    flagged; because the server reserves deleted ids, the re-import then lands
    under a fresh ``-rN`` repair id (see :func:`_next_repair_id`) recorded in
    the mapping. Artifacts are always retained (``delete_artifacts=False``) —
    replayed artifact versions logged by the run must survive the repair.
    Lineage edges replayed by import-lineage onto the deleted run are lost;
    re-run import-lineage afterward.
    """
    try:
        run = api.run(f"{target.path}/{run_id}")
    except Exception as exc:
        if server_pressure_from_exception(exc) is not None:
            raise
        if _is_run_not_found(exc):
            return False
        raise
    try:
        run.delete(delete_artifacts=False)
    except Exception as exc:
        _mark_destructive_repair(exc)
        raise
    emit(
        f"  deleted existing target run {run_id} before re-importing"
    )
    return True


def _target_run_ids(bundle_root: Path, target: ProjectRef) -> dict[str, str]:
    """Applied source-run-id -> target-run-id renames from prior import passes.

    Sourced from ``target/mapping.json``. Only entries imported into *this*
    target project apply (a ``--target`` override must not inherit renames
    recorded against another project), and identity entries are dropped so
    callers can treat an absent key as "target id equals source id".
    """
    path = bundle_root / "target" / "mapping.json"
    if not path.exists():
        return {}
    runs = json.loads(path.read_text()).get("runs") or {}
    return {
        source_id: entry["target_id"]
        for source_id, entry in runs.items()
        if entry.get("target_id")
        and entry["target_id"] != source_id
        and entry.get("target_project") == target.path
    }


def _pending_replacements(
    bundle_root: Path, target: ProjectRef
) -> dict[str, tuple[str, str, bool, bool]]:
    """Interrupted source-run replacement transactions for this target."""
    path = bundle_root / "target" / "mapping.json"
    if not path.exists():
        return {}
    runs = json.loads(path.read_text()).get("runs") or {}
    return {
        source_id: (
            entry["target_id"],
            entry["prior_target_id"],
            str(entry.get("status", "")).startswith(
                "replacement repair required"
            ),
            entry.get("replacement_delete_confirmed") is True,
        )
        for source_id, entry in runs.items()
        if entry.get("target_id")
        and entry.get("prior_target_id")
        and str(entry.get("status", "")).startswith(
            ("replacement pending", "replacement repair required")
        )
        and entry.get("target_project") == target.path
    }


def _recreate_deleted_ids(bundle_root: Path, target: ProjectRef) -> dict[str, str]:
    """Source-run-id -> tombstoned-target-id for runs a recreate deleted.

    ``import-sweeps --recreate`` deletes each mapped sweep's member runs and
    marks them in the run mapping (``prior_target_id`` carrying the deleted
    id, ``target_id`` cleared), because the server reserves deleted run ids:
    recreating one hangs ``wandb.init`` on silent 409 retries until the init
    timeout. A plain ``import-runs`` reads these marks and lands each marked
    run under a fresh ``-rN`` repair id instead — the same rename mechanism
    as ``--replace-existing-runs``, minus the delete that already happened.
    Only marks recorded against *this* target project apply. Once a repair id
    is selected, the mapping records it immediately so a retry resumes the
    same possibly-partial target run rather than creating another.
    """
    path = bundle_root / "target" / "mapping.json"
    if not path.exists():
        return {}
    runs = json.loads(path.read_text()).get("runs") or {}
    return {
        source_id: entry["prior_target_id"]
        for source_id, entry in runs.items()
        if entry.get("prior_target_id")
        and not entry.get("target_id")
        and entry.get("target_project") == target.path
    }


_REPAIR_ID_PROBE_LIMIT = 1000


def _next_repair_id(
    api: Any,
    target: ProjectRef,
    source_id: str,
    prior_target_id: str | None = None,
) -> str:
    """First free ``{source_id}-rN`` repair id in the target project.

    The server reserves deleted run ids for the undelete window, so a
    replace re-import can never land under the id it just deleted — and a
    tombstoned id is indistinguishable from a missing one through the public
    API. Repair ids are minted only here, so "not found" *is* a safe
    freeness probe for them, with one exception: the previous repair id
    recorded in the mapping was itself just deleted and would probe as free,
    which is why counting starts after it. Probe errors other than
    not-found fail the import (fail closed) rather than risk a collision.
    """
    start = 1
    if prior_target_id:
        match = re.fullmatch(rf"{re.escape(source_id)}-r(\d+)", prior_target_id)
        if match:
            start = int(match.group(1)) + 1
    for count in range(start, start + _REPAIR_ID_PROBE_LIMIT):
        candidate = f"{source_id}-r{count}"
        try:
            api.run(f"{target.path}/{candidate}")
        except Exception as exc:
            if _is_run_not_found(exc):
                return candidate
            raise
    raise ValueError(
        f"could not find a free repair id for run {source_id} within "
        f"{_REPAIR_ID_PROBE_LIMIT} candidates ({source_id}-r{start} through "
        f"{source_id}-r{start + _REPAIR_ID_PROBE_LIMIT - 1} all exist in "
        f"{target.path})"
    )


def _ensure_sweeps_are_mapped(
    bundle_root: Path,
    records: list[dict[str, Any]],
    sweep_map: dict[str, str],
) -> None:
    """Refuse to import sweep-member runs before their target sweeps exist.

    The server only honors sweep membership at run creation, so a run created
    without its mapped sweep id can never be attached later — the only repair
    is the destructive `import-sweeps --recreate` cycle. Failing up front turns
    that expensive mistake into a cheap re-ordering.
    """
    unmapped = sorted(
        {
            sweep_id
            for record in records
            if (sweep_id := _record_source_sweep(bundle_root, record))
            and sweep_id not in sweep_map
        }
    )
    if not unmapped:
        return
    preview = ", ".join(unmapped[:10])
    suffix = " ..." if len(unmapped) > 10 else ""
    raise ValueError(
        f"{len(unmapped)} source sweep(s) have no applied target sweep yet: "
        f"{preview}{suffix}. Importing their member runs now would create them "
        "without sweep membership, which is only repairable by the destructive "
        "`import-sweeps --recreate --yes` + `import-runs` cycle. Run "
        "`import-sweeps` first (after `export-sweeps` if the bundle has "
        "no sweep surface), or pass --allow-unmapped-sweeps to import these runs "
        "without sweep membership."
    )


_TERMINAL_EXIT_CODES = TERMINAL_EXIT_CODES
_terminal_exit_code = terminal_exit_code


def _repair_killed_run_state(target: ProjectRef, run_id: str) -> None:
    _repair_run_terminal_state(target, run_id, _TERMINAL_EXIT_CODES["killed"])


def _repair_failed_run_state(target: ProjectRef, run_id: str) -> None:
    _repair_run_terminal_state(target, run_id, _TERMINAL_EXIT_CODES["failed"])


def _repair_run_terminal_state(target: ProjectRef, run_id: str, exit_code: int) -> None:
    import wandb

    os.environ.setdefault("WANDB_SILENT", "true")
    try:
        run = wandb.init(
            entity=target.entity,
            project=target.project,
            id=run_id,
            resume="allow",
            reinit="create_new",
            settings=sdk_settings(
                wandb,
                # Stats and console capture off: this process resumes an
                # already-imported run only to write artifacts or a terminal
                # state, and a multi-minute upload would otherwise record
                # the migration host's CPU/memory as the run's system
                # metrics and fail verify on system events.
                silent=True,
                init_timeout=300,
                console="off",
            ),
        )
    except Exception as exc:
        # Same tombstoned-id 409 fail-fast as _import_run: without it the SDK
        # silently retries until init_timeout.
        if "previously created and deleted" in str(exc):
            raise ValueError(
                f"target rejected run id {run_id}: deleted run ids are "
                "reserved server-side and cannot be recreated; re-import this "
                "run with --replace-existing-runs --yes first so the mapping "
                "records its repair id"
            ) from exc
        raise
    run.finish(exit_code=exit_code)


def _target_run_state(api: Any, target: ProjectRef, run_id: str) -> str | None:
    target_run = api.run(f"{target.path}/{run_id}")
    return getattr(target_run, "state", None)


def _poll_target_run_state(
    *,
    target: ProjectRef,
    run_id: str,
    desired_state: str,
    api_factory: Callable[[], Any],
    attempts: int = 12,
    delay_seconds: float = 5.0,
) -> str | None:
    last_state = None
    for attempt in range(attempts):
        last_state = _target_run_state(api_factory(), target, run_id)
        if last_state == desired_state or attempt == attempts - 1:
            return last_state
        time.sleep(delay_seconds)
    return last_state


def _target_history_stats(
    target_run: Any, include_internal_keys: bool, page_size: int = 1000
) -> tuple[int, str]:
    """Row count and comparable-content digest of the target run's history.

    Streams ``scan_history`` pages row by row: verification only ever needs
    the count and the order-dependent digest (the same values the mismatch
    report prints), so the full target history is never held in memory.
    """
    count = 0
    digest = hashlib.sha256()
    for raw in target_run.scan_history(page_size=page_size):
        row = _normalize_history_row(raw, include_internal_keys)
        if not row:
            continue
        _digest_update_row(digest, _comparable_row(row))
        count += 1
    return count, digest.hexdigest()


def _poll_target_history_stats(
    api: Any,
    target: ProjectRef,
    run_id: str,
    expected_len: int,
    include_internal_keys: bool,
    attempts: int | None = None,
    delay_seconds: float = SETTLE_DELAY_SECONDS,
    page_size: int = 1000,
) -> tuple[int, str]:
    """Re-read target history until it has caught up to the expected row count.

    Replayed history becomes queryable on a backend delay, so the first read of a
    just-imported run can be short. Returns the stats of the best (longest)
    history seen; only counts and digests are kept across attempts, never rows.
    """
    if attempts is None:
        attempts = max(1, verify_settle_attempts(delay_seconds))
    best_count, best_digest = 0, hashlib.sha256().hexdigest()
    for attempt in range(attempts):
        target_run = api.run(f"{target.path}/{run_id}")
        count, digest = _target_history_stats(
            target_run, include_internal_keys, page_size=page_size
        )
        if count > best_count:
            best_count, best_digest = count, digest
        if best_count >= expected_len or attempt == attempts - 1:
            return best_count, best_digest
        time.sleep(delay_seconds)
    return best_count, best_digest


def _summary_still_materializing(
    expected_summary: dict[str, Any], actual_summary: dict[str, Any]
) -> int:
    """Count keys the bundle has a value for and the target still has None.

    A lagging backend can omit the key or return it as null; both compare as
    ``got None`` and both are still-landing, not a present-value mismatch.
    Keys the bundle itself stored as None are not waited on.
    """
    return sum(
        expected is not None and actual_summary.get(key) is None
        for key, expected in expected_summary.items()
    )


def _poll_target_summary(
    api: Any,
    target: ProjectRef,
    run_id: str,
    expected_summary: dict[str, Any],
    include_internal_keys: bool,
    target_run: Any,
    actual_summary: dict[str, Any],
    attempts: int | None = None,
    delay_seconds: float = SETTLE_DELAY_SECONDS,
) -> tuple[Any, dict[str, Any]]:
    """Re-read the target summary until every expected value is present.

    Only called when at least one expected value is still missing or None —
    a lagging materialization shape, the same as short history. Returns the
    read with the fewest unsettled keys (freshest on ties) together with its
    run object, so later comparisons (history, deep media) use the same
    refreshed view. Value comparison stays the caller's job: waiting never
    masks a mismatch between two present values.
    """
    if attempts is None:
        attempts = max(1, verify_settle_attempts(delay_seconds))

    best_run, best_summary = target_run, actual_summary
    for attempt in range(attempts):
        if (
            not _summary_still_materializing(expected_summary, best_summary)
            or attempt == attempts - 1
        ):
            return best_run, best_summary
        time.sleep(delay_seconds)
        try:
            # wandb.Api caches Run objects by path; without flushing, every
            # poll attempt re-reads the first stale summary instead of the server.
            flush = getattr(api, "flush", None)
            if callable(flush):
                flush()
            fresh_run = api.run(f"{target.path}/{run_id}")
            fresh_summary = _filter_keys(
                _json_safe(getattr(fresh_run, "summary_metrics", {}) or {}),
                include_internal_keys,
            )
        except Exception as exc:
            # Same contract as the events poll: a transient read failure
            # keeps the best view seen so far instead of aborting the poll.
            if server_pressure_from_exception(exc) is not None:
                raise
            continue
        if _summary_still_materializing(
            expected_summary, fresh_summary
        ) <= _summary_still_materializing(expected_summary, best_summary):
            best_run, best_summary = fresh_run, fresh_summary
    return best_run, best_summary


def _normalized_target_events(api: Any, run_ref: RunRef) -> list[dict[str, Any]]:
    return normalize_event_rows_for_compare(gql_download_event_lines_exact(api, run_ref))


def _poll_target_events(
    api: Any,
    target: ProjectRef,
    run_id: str,
    expected_len: int,
    attempts: int | None = None,
    delay_seconds: float = SETTLE_DELAY_SECONDS,
) -> list[dict[str, Any]]:
    """Re-download target system events until they catch up after filestream replay.

    Exact download can also raise transiently while the backend is still
    indexing (eventsLineCount can change mid-download), so a failed attempt
    keeps the best rows seen so far instead of aborting the poll.
    """
    if attempts is None:
        attempts = max(1, verify_settle_attempts(delay_seconds))
    best: list[dict[str, Any]] = []
    run_ref = RunRef(target.entity, target.project, run_id)
    for attempt in range(attempts):
        try:
            actual = _normalized_target_events(api, run_ref)
        except Exception as exc:
            if server_pressure_from_exception(exc) is not None:
                raise
            actual = []
        if len(actual) > len(best):
            best = actual
        if len(best) >= expected_len or attempt == attempts - 1:
            return best
        time.sleep(delay_seconds)
    return best


def _poll_target_logs_count(
    api: Any,
    target: ProjectRef,
    run_id: str,
    expected_len: int,
    attempts: int | None = None,
    delay_seconds: float = SETTLE_DELAY_SECONDS,
) -> int:
    """Re-read target console-log count until it catches up after filestream replay.

    Takes the best of the logLineCount metadata counter and the stored
    logLines rows, because the counter is updated asynchronously and can
    stay behind the stored lines indefinitely for post-completion replays.
    """
    if attempts is None:
        attempts = max(1, verify_settle_attempts(delay_seconds))
    best = 0
    run_ref = RunRef(target.entity, target.project, run_id)
    for attempt in range(attempts):
        target_run = api.run(f"{target.path}/{run_id}")
        actual = max(
            gql_log_line_count(api, run_ref),
            expected_log_line_count(gql_download_log_rows_for_run(target_run)),
        )
        best = max(best, actual)
        if best >= expected_len or attempt == attempts - 1:
            return best
        time.sleep(delay_seconds)
    return best


def _default_wandb_api() -> Any:
    from wandb_migrate.source_reads import default_wandb_api

    return default_wandb_api()


def _limited(values: Iterable[Any], limit: int | None) -> Iterable[Any]:
    for index, value in enumerate(values):
        if limit is not None and index >= limit:
            break
        yield value


def _filter_keys(value: Any, include_internal_keys: bool) -> Any:
    if include_internal_keys or not isinstance(value, dict):
        return value
    return {key: val for key, val in value.items() if not str(key).startswith("_")}


def _file_md5(path: Path) -> str:
    """W&B's file md5 (base64 of the binary MD5), via the SDK's FIPS-safe helper."""
    from wandb.sdk.lib.hashutil import md5_file_b64

    return str(md5_file_b64(path))


def _run_file_mismatches(
    expected_files: list[dict[str, Any]], target_files: dict[str, dict[str, Any]]
) -> list[str]:
    """Compare staged run files with the target: source md5 vs target md5
    when both sides expose one, size otherwise.

    Bundles exported before the md5 was recorded fall back to size (their
    ``digest`` field was always None: the public File has no such attribute).
    """
    mismatches = []
    for want in expected_files:
        got = target_files.get(want["name"])
        if got is None:
            mismatches.append(f"run file missing on target: {want['name']}")
        elif want.get("md5") and got.get("md5"):
            if want["md5"] != got["md5"]:
                mismatches.append(
                    f"run file content differs: {want['name']} "
                    f"(md5 {want['md5']} vs {got.get('md5')})"
                )
        elif got.get("size") not in (None, want.get("size")):
            mismatches.append(
                f"run file size differs: {want['name']} ({want.get('size')} vs {got.get('size')})"
            )
    return mismatches


def _approx_equal_json(a: Any, b: Any, rel_tol: float = 1e-9) -> bool:
    """Structural equality that tolerates float round-trip drift.

    Config and metadata values pass through more than one JSON serializer on
    their way to the target (bundle -> GraphQL upsert -> config store), and a
    17-significant-digit float can come back one ULP off (observed:
    0.0016152959074248545 -> ...8543). That is representation drift, not data
    drift — but exact `!=` flags it, and in the partitioned migrate pipeline a
    flagged run HALTS its whole partition with a repair command that can never
    converge (re-importing reproduces the same ULP). Compare floats with a
    relative tolerance; everything else stays exact.
    """
    if isinstance(a, float) and isinstance(b, (int, float)):
        return math.isclose(a, float(b), rel_tol=rel_tol, abs_tol=0.0)
    if isinstance(a, int) and isinstance(b, float):
        return math.isclose(float(a), b, rel_tol=rel_tol, abs_tol=0.0)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(
            _approx_equal_json(v, b[k], rel_tol) for k, v in a.items()
        )
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(
            _approx_equal_json(x, y, rel_tol) for x, y in zip(a, b)
        )
    return a == b


def _media_summary_approx_equal(expected: Any, actual: Any) -> bool:
    """Compare summary values tolerating SDK-generated batch media metadata.

    When source runs were exported, older W&B servers or SDKs often stored
    minimal stub placeholders in summary (for example ``{"_type": "images/separated"}``
    without calculated fields). During run replay, the SDK computes and populates
    target summary fields (``captions``, ``count``, ``width``, ``height``, ``format``).
    Every field present in expected must still match in actual; extra metadata
    fields computed by the target re-log do not fail parity.
    """
    if is_media_placeholder(expected) and is_media_placeholder(actual):
        if expected.get("_type") != actual.get("_type"):
            return False
        for k, exp_val in expected.items():
            if k not in actual:
                return False
            if not _media_summary_approx_equal(exp_val, actual[k]):
                return False
        return True
    if isinstance(expected, dict) and isinstance(actual, dict):
        return expected.keys() == actual.keys() and all(
            _media_summary_approx_equal(v, actual[k]) for k, v in expected.items()
        )
    return _approx_equal_json(expected, actual)


def _normalize_history_row(row: dict[str, Any], include_internal_keys: bool) -> dict[str, Any]:
    clean = _filter_keys(_json_safe(row), include_internal_keys)
    if not isinstance(clean, dict):
        return {}
    clean = _drop_none_values(clean)
    # `_step` is the log step the user chose (run.log(..., step=N)); unlike the
    # other internal keys it must survive filtering so import can replay each row
    # at the same step and verify can compare the step axis, not just values.
    if clean and "_step" in row and row["_step"] is not None:
        clean["_step"] = _json_safe(row["_step"])
    return clean


def _process_history_row(
    row: dict[str, Any],
    include_internal_keys: bool,
    table_refs: dict[str, str] | None = None,
) -> tuple[dict[str, Any], set[str], dict[str, list[str]]]:
    """Normalize a history row and collect its media/table refs in one walk.

    Equivalent to ``_normalize_history_row`` followed by ``collect_media_paths``
    and ``_collect_table_placeholders`` on the normalized row — one recursive
    traversal instead of three.
    """
    if not isinstance(row, dict):
        return {}, set(), {}
    media_paths: set[str] = set()
    table_paths: dict[str, list[str]] = {}

    def _walk(value: Any) -> Any:
        if isinstance(value, dict):
            out: dict[str, Any] = {}
            for key, val in value.items():
                if val is None:
                    continue
                if key in {"path", "filenames", "previous_increments_paths"}:
                    candidates = val if isinstance(val, (list, tuple)) else [val]
                    for candidate in candidates:
                        if isinstance(candidate, str) and candidate.startswith(
                            _MEDIA_PATH_PREFIX
                        ):
                            media_paths.add(candidate)
                out[str(key)] = _walk(val)
            return out
        if isinstance(value, list | tuple):
            return [_walk(item) for item in value]
        return _json_safe(value)

    clean: dict[str, Any] = {}
    for key, val in row.items():
        skey = str(key)
        if not include_internal_keys and skey.startswith("_"):
            continue
        if val is None:
            continue
        clean_val = _walk(val)
        clean[skey] = clean_val
        if (
            isinstance(clean_val, dict)
            and clean_val.get("_type") == "table-file"
            and isinstance(clean_val.get("path"), str)
        ):
            paths = table_paths.setdefault(skey, [])
            if clean_val["path"] not in paths:
                paths.append(clean_val["path"])
            if table_refs is not None:
                ref = clean_val.get("artifact_path")
                if isinstance(ref, str):
                    table_refs.setdefault(clean_val["path"], ref)
    if clean and "_step" in row and row["_step"] is not None:
        clean["_step"] = _json_safe(row["_step"])
    return clean, media_paths, table_paths


def _decode_union_value(value: Any) -> Any:
    """Unwrap the Arrow-union cells the server returns for mixed-type columns.

    A column whose values change type across rows comes back from
    ``scan_history`` as ``{"_type_<name>": member, ...}`` with the unused
    members null: the plain value is the single non-null member, recursively
    decoded (``_type_list`` to a list, ``_type_struct`` to a dict); an all-null
    union is None. Any dict carrying a non-``_type_`` key — including real
    media placeholders keyed ``_type`` — is left alone.
    """
    if isinstance(value, dict):
        if value and all(key.startswith("_type_") for key in value):
            non_null = {key: val for key, val in value.items() if val is not None}
            if not non_null:
                return None
            if len(non_null) == 1:
                (name, member), = non_null.items()
                if name == "_type_list" and isinstance(member, list):
                    return [_decode_union_value(item) for item in member]
                if name == "_type_struct" and isinstance(member, dict):
                    return {
                        key: _decode_union_value(val) for key, val in member.items()
                    }
                if name == "_type_utf8" and member in ("NaN", "Infinity", "-Infinity"):
                    # The arm type is trusted metadata: a utf8 "NaN" is a
                    # literal string, not the numeric non-finite the same
                    # spelling denotes in float arms and plain cells. The
                    # private marker keeps the digest distinct either way.
                    return {"\x00utf8_literal": member}
                return _decode_union_value(member)
        return {key: _decode_union_value(val) for key, val in value.items()}
    if isinstance(value, list):
        return [_decode_union_value(item) for item in value]
    return value


def _canonical_numbers(value: Any) -> Any:
    """Integral floats compare as their int value; everything else stays.

    The backend returns integral numbers it stored as float64 with a ``.0``
    suffix while the bundle's staged Parquet gives ints, and the two are the
    same value. NaN/inf and non-integral floats are untouched; ``bool`` is an
    int subclass but must stay a bool.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        # Staged Parquet emits non-finite cells as the JSON tokens "NaN",
        # "Infinity" and "-Infinity"; the API read path returns real floats.
        if value != value:  # NaN
            return "NaN"
        if value == float("inf"):
            return "Infinity"
        if value == float("-inf"):
            return "-Infinity"
    if isinstance(value, (int, float)):
        # Large numbers round-trip through Arrow/float64 with last-digit drift
        # (…82e+39 staged vs …8e+39 served; a 16-digit int 3 lower on the API);
        # 15 significant digits absorbs it while every smaller discrepancy
        # still compares exactly. Any float above 2**53 is integral, so the
        # int canonicalization runs on the significant-digit-rounded value.
        rounded = float(f"{value:.15g}")
        return int(rounded) if rounded.is_integer() else rounded
    if isinstance(value, dict):
        return {key: _canonical_numbers(val) for key, val in value.items()}
    if isinstance(value, list):
        return [_canonical_numbers(item) for item in value]
    return value


def _comparable_row(row: dict[str, Any]) -> dict[str, Any]:
    """One history row reduced to its stable comparable content.

    Media placeholders re-upload under target-local paths/artifact refs, so
    only their stable content fields compare; floats are rounded so backend
    re-serialization precision drift does not fail parity. Union-encoded
    cells and integral-float spellings are canonicalized because both are
    server serialization of the same stored value, not drift.
    """
    return _round_floats(
        _canonical_numbers(normalize_media_for_compare(_decode_union_value(row)))
    )


def _expected_history_stats(
    rows: Iterable[dict[str, Any]],
) -> tuple[int, str, list[str]]:
    """Count, comparable digest, and unsupported-media notes in one pass.

    Consumes normalized bundle history rows as a stream so the expected side
    of history verification never materializes; the digest is byte-identical
    to ``_digest_jsonl`` over the comparable rows.
    """
    count = 0
    digest = hashlib.sha256()
    unsupported: list[str] = []
    for row in rows:
        unsupported.extend(collect_unsupported_media(row, f"history[{count}]"))
        _digest_update_row(digest, _comparable_row(row))
        count += 1
    return count, digest.hexdigest(), unsupported


def _drop_none_values(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _drop_none_values(val)
            for key, val in value.items()
            if val is not None
        }
    if isinstance(value, list):
        return [_drop_none_values(item) for item in value]
    return value


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(val) for key, val in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(item) for item in value]
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True))
        handle.write("\n")


def _iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Yield rows one line at a time so large payload files never load whole.

    Same record semantics as ``_read_jsonl`` (missing file yields nothing,
    blank lines skipped); use this for run history and other per-run payloads
    whose full materialization is what drives worker peak memory.
    """
    if not path.exists():
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return list(_iter_jsonl(path))


def _file_sha256(path: Path) -> str:
    if not path.exists():
        return hashlib.sha256(b"").hexdigest()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _digest_update_row(digest: Any, row: dict[str, Any]) -> None:
    digest.update(json.dumps(row, sort_keys=True).encode())
    digest.update(b"\n")


def _digest_jsonl(rows: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        _digest_update_row(digest, row)
    return digest.hexdigest()
