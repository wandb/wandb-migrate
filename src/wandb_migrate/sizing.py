"""Read-only source size inventory. Never downloads run or artifact payloads."""

from __future__ import annotations

import queue
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import Any

from wandb_migrate.artifacts import UNREPLAYABLE_ARTIFACT_TYPES
from wandb_migrate.models import ProjectRef, ProjectSizeInventory, SizeBucket
from wandb_migrate.progress import emit
from wandb_migrate.redaction import describe_exception


def _file_category(name: str) -> str:
    if name.startswith("media/"):
        return "media"
    if name in {"wandb-history.jsonl", "wandb-history.parquet"}:
        return "history_files"
    if name == "wandb-events.jsonl":
        return "system_metrics_files"
    if name in {"output.log", "wandb-console.jsonl"}:
        return "console_logs"
    if name in {"wandb-metadata.json", "wandb-summary.json", "config.yaml"}:
        return "metadata_files"
    return "other_files"


def _size(obj: Any, *, run_file: bool = False) -> int | None:
    # Public SDK File.size turns a null sizeBytes into zero. Preserve unknown
    # rather than silently treating inaccessible/missing sizes as empty files.
    attrs = getattr(obj, "_attrs", None)
    if run_file and isinstance(attrs, dict) and "sizeBytes" in attrs:
        value = attrs["sizeBytes"]
    else:
        value = getattr(obj, "size", None)
    if isinstance(value, str) and value.isdecimal():
        value = int(value)
    return value if type(value) is int and value >= 0 else None


def _add(bucket: SizeBucket, size: int | None) -> None:
    bucket.items += 1
    if size is None:
        bucket.unknown_size_items += 1
    else:
        bucket.known_bytes += size


def _scan_run_files(
    run: Any,
) -> tuple[list[tuple[str, int | None]], list[str], bool]:
    files: list[tuple[str, int | None]] = []
    errors: list[str] = []
    listing_failed = False
    try:
        for file in run.files(per_page=100):
            try:
                size = _size(file, run_file=True)
            except Exception as exc:
                size = None
                errors.append(f"Run file size: {describe_exception(exc)}")
            files.append((_file_category(file.name), size))
    except Exception as exc:
        listing_failed = True
        errors.append(f"Run file listing: {describe_exception(exc)}")
    return files, errors, listing_failed


def _list_collections(
    type_name: str,
    collection_iter: Any,
    found: queue.Queue,
) -> tuple[list[str], bool]:
    errors: list[str] = []
    listing_failed = False
    try:
        for collection in collection_iter:
            found.put((type_name, collection))
    except Exception as exc:
        listing_failed = True
        errors.append(f"Artifact collection listing: {describe_exception(exc)}")
    return errors, listing_failed


def _scan_collection_versions(
    collection: Any,
) -> tuple[list[tuple[Any, int | None]], list[str], bool]:
    versions: list[tuple[Any, int | None]] = []
    errors: list[str] = []
    listing_failed = False
    try:
        for artifact in collection.artifacts():
            artifact_id = getattr(artifact, "id", None)
            try:
                size = _size(artifact)
            except Exception as exc:
                size = None
                errors.append(f"Artifact size: {describe_exception(exc)}")
            versions.append((artifact_id, size))
    except Exception as exc:
        listing_failed = True
        errors.append(f"Artifact version listing: {describe_exception(exc)}")
    return versions, errors, listing_failed


def collect_sizes(
    api: Any,
    project: Any,
    source: ProjectRef,
    *,
    run_filters: dict[str, Any] | None = None,
    run_order: str = "-created_at",
    run_limit: int | None = None,
    workers: int = 1,
) -> ProjectSizeInventory:
    if run_limit is not None and run_limit < 1:
        raise ValueError("--size-run-limit must be positive")
    if workers < 1:
        raise ValueError("--size-workers must be positive")
    report = ProjectSizeInventory(
        run_files={name: SizeBucket() for name in (
            "history_files", "media", "system_metrics_files", "console_logs",
            "metadata_files", "other_files",
        )},
        unavailable={
            "database_bytes": "Physical database rows, indexes and replication are not exposed by this inventory API.",
            "history_and_system_metrics_total_bytes": "File listings may omit backend history and system metrics; listed history files are not the full history size.",
            "reports_and_sweeps_bytes": "No byte totals collected for report and sweep records.",
            "bundle_bytes": "History JSONL expansion and reconstructed media require an export to measure.",
            "transfer_bytes": "Replay encoding, references, retries and target deduplication change transferred bytes.",
        },
        notes=[
            "Metadata-only scan; no history scan or payload downloads. Sizes are not an atomic snapshot of an active project.",
            "Run files include unreferenced files that export-runs may not copy.",
            "Artifact sizes include references and repeated content across versions; these are logical bytes, not unique stored bytes.",
            "Internal artifacts are shown separately; default artifact export excludes them, but run replay may use their content.",
            "The known subtotal sums listed run files and artifact versions, including internal types. Content may overlap between these surfaces.",
            "Unknown sizes and unlisted backend data are excluded from the subtotal. It is not an estimate of total migration disk requirements.",
            "Run filters affect only run files; artifacts cover the whole project.",
            "estimated_run_files_bytes, when present, is a rough mean-times-count extrapolation of the scanned run sample. Run sizes vary widely; treat it as order-of-magnitude guidance, not a budget.",
        ],
    )
    emit("Sizing source run files (metadata only)...")
    run_errors = False
    try:
        runs = api.runs(source.path, filters=run_filters or None, order=run_order, per_page=100)
        try:
            report.runs_total = len(runs)
        except Exception:
            pass
        run_iter = iter(runs)
        exhausted = False
        fully_iterated = False
        dispatched = 0
        pending = set()
        run_t0 = last_emit = time.monotonic()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            while True:
                while not exhausted and len(pending) < workers * 4:
                    try:
                        run = next(run_iter)
                    except StopIteration:
                        exhausted = True
                        fully_iterated = True
                        break
                    except Exception as exc:
                        exhausted = True
                        run_errors = True
                        report.errors.append(f"Run listing: {describe_exception(exc)}")
                        break
                    if run_limit is not None and dispatched >= run_limit:
                        exhausted = True
                        break
                    pending.add(pool.submit(_scan_run_files, run))
                    dispatched += 1
                if not pending:
                    break
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    files, errors, listing_failed = future.result()
                    if listing_failed:
                        run_errors = True
                    report.errors.extend(errors)
                    for category, size in files:
                        _add(report.run_files[category], size)
                    report.runs_scanned += 1
                now = time.monotonic()
                if now - last_emit >= 2.0:
                    total = report.runs_total if report.runs_total is not None else "?"
                    emit(f"Sized files for {report.runs_scanned}/{total} runs "
                         f"({report.runs_scanned / (now - run_t0):.0f}/s)")
                    last_emit = now
        report.runs_complete = fully_iterated and not run_errors
        emit(f"Run file scan finished: {report.runs_scanned} runs sized in "
             f"{time.monotonic() - run_t0:.1f}s")
    except Exception as exc:
        report.errors.append(f"Run listing: {describe_exception(exc)}")

    run_files_bytes = sum(b.known_bytes for b in report.run_files.values())
    if (report.runs_total is not None and 0 < report.runs_scanned < report.runs_total):
        report.estimated_run_files_bytes = int(
            run_files_bytes * report.runs_total / report.runs_scanned)

    total = report.runs_total if report.runs_total is not None else "?"
    lines = [f"Run files subtotal ({report.runs_scanned}/{total} runs): "
             f"{_human_bytes(run_files_bytes)}"]
    if report.estimated_run_files_bytes is not None:
        lines.append(f"  Estimated run-file total: "
                     f"~{_human_bytes(report.estimated_run_files_bytes)} (rough extrapolation)")
    for name, bucket in sorted(report.run_files.items()):
        lines.append(f"  {name}: {_human_bytes(bucket.known_bytes)} "
                     f"({bucket.items} items, {bucket.unknown_size_items} unknown sizes)")
    emit("\n".join(lines))

    emit("Sizing artifact versions (metadata only)...")
    seen: set[str] = set()
    versions_scanned = 0
    artifact_errors = False
    art_t0 = last_emit = time.monotonic()
    type_iters: list[tuple[str, Any]] = []
    try:
        for artifact_type in project.artifacts_types(per_page=100):
            try:
                type_iters.append((artifact_type.name, artifact_type.collections()))
            except Exception as exc:
                artifact_errors = True
                report.errors.append(f"Artifact collection listing: {describe_exception(exc)}")
            if time.monotonic() - last_emit >= 2.0:
                emit(f"Listing artifact types ({len(type_iters)} so far)...")
                last_emit = time.monotonic()
        emit(f"Enumerating and scanning {len(type_iters)} artifact types...")
        # Pipelined: enumeration workers stream each collection into a shared
        # queue the moment it is listed; the main loop dispatches version scans
        # from that stream while other types are still being enumerated.
        found_q: queue.Queue = queue.Queue()
        enum_pending: dict[Any, str] = {}
        scan_pending: dict[Any, str] = {}
        backlog: deque[tuple[str, Any]] = deque()
        collections_found = 0
        collections_done = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for type_name, collection_iter in type_iters:
                enum_pending[
                    pool.submit(_list_collections, type_name, collection_iter, found_q)
                ] = type_name
            while True:
                while True:
                    try:
                        backlog.append(found_q.get_nowait())
                        collections_found += 1
                    except queue.Empty:
                        break
                while backlog and len(scan_pending) < workers * 4:
                    type_name, collection = backlog.popleft()
                    scan_pending[pool.submit(_scan_collection_versions, collection)] = type_name
                if not enum_pending and not scan_pending and not backlog and found_q.empty():
                    break
                done, _ = wait(
                    list(enum_pending) + list(scan_pending),
                    timeout=2.0,
                    return_when=FIRST_COMPLETED,
                )
                for future in done:
                    if future in enum_pending:
                        enum_pending.pop(future)
                        errors, listing_failed = future.result()
                        if listing_failed:
                            artifact_errors = True
                        report.errors.extend(errors)
                        continue
                    type_name = scan_pending.pop(future)
                    groups = (report.internal_artifacts_by_type
                              if type_name in UNREPLAYABLE_ARTIFACT_TYPES
                              else report.artifacts_by_type)
                    bucket = groups.setdefault(type_name, SizeBucket())
                    versions, errors, listing_failed = future.result()
                    if listing_failed:
                        artifact_errors = True
                    report.errors.extend(errors)
                    for artifact_id, size in versions:
                        # A linked version can be listed in multiple collections.
                        if artifact_id is not None:
                            if artifact_id in seen:
                                continue
                            seen.add(artifact_id)
                        _add(bucket, size)
                        versions_scanned += 1
                    collections_done += 1
                now = time.monotonic()
                if now - last_emit >= 2.0:
                    emit(f"Sized {versions_scanned} artifact versions "
                         f"({collections_done}/{collections_found} artifact collections scanned/discovered so far, "
                         f"{versions_scanned / (now - art_t0):.0f}/s)")
                    last_emit = now
        report.artifacts_complete = not artifact_errors
        report.artifact_versions_scanned = versions_scanned
        report.artifact_collections_scanned = collections_done
        emit(f"Artifact scan finished: {versions_scanned} versions across "
             f"{collections_done} collections in {time.monotonic() - art_t0:.1f}s")
    except Exception as exc:
        report.errors.append(f"Artifact type listing: {describe_exception(exc)}")

    report.known_logical_bytes = sum(
        bucket.known_bytes
        for group in (report.run_files, report.artifacts_by_type, report.internal_artifacts_by_type)
        for bucket in group.values()
    )
    return report


def _human_bytes(value: int) -> str:
    amount = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB", "PiB"):
        if amount < 1024 or unit == "PiB":
            return f"{amount:.2f} {unit}"
        amount /= 1024
    raise AssertionError("unreachable")


def format_sizes(report: ProjectSizeInventory) -> str:
    lines = [
        "Source size breakdown — logical bytes, not physical storage or bundle size",
        "",
        f"Run file scan: {report.runs_scanned}/{report.runs_total if report.runs_total is not None else '?'} runs; "
        f"{'complete' if report.runs_complete else 'PARTIAL'}",
        f"Artifact version scan: {'complete' if report.artifacts_complete else 'PARTIAL'} "
        f"({report.artifact_versions_scanned} versions across "
        f"{report.artifact_collections_scanned} collections)",
        "",
    ]
    for label, group, empty_note in (
        ("Run files", report.run_files, "not in file listings"),
        ("Artifacts (public)", report.artifacts_by_type, "no listed versions"),
        ("Internal artifacts", report.internal_artifacts_by_type, "no listed versions"),
    ):
        lines.append(f"{label} subtotal: {_human_bytes(sum(b.known_bytes for b in group.values()))}")
        if label == "Run files" and report.estimated_run_files_bytes is not None:
            lines.append(
                f"  Estimated run-file total across {report.runs_total} runs: "
                f"~{_human_bytes(report.estimated_run_files_bytes)} "
                f"(rough extrapolation from {report.runs_scanned} scanned runs; run sizes vary widely)"
            )
        empty = []
        for name, bucket in sorted(group.items()):
            if bucket.items == 0:
                empty.append(name)
                continue
            unknown = (f", {bucket.unknown_size_items} unknown sizes"
                       if bucket.unknown_size_items else "")
            lines.append(f"  {name}: {_human_bytes(bucket.known_bytes)} "
                         f"({bucket.items} items{unknown})")
        if empty:
            lines.append(f"  {'/'.join(empty)}: 0 items — {empty_note}")
        lines.append("")
    lines.append(f"Known logical subtotal (may overlap): {_human_bytes(report.known_logical_bytes)}")
    if report.unavailable:
        lines.append("")
        lines.append("Not measurable via this API:")
        for name, reason in report.unavailable.items():
            lines.append(f"  {name}: unknown — {reason}")
    if report.notes:
        lines.append("")
        lines.extend(report.notes)
    if report.errors:
        lines.append("")
        lines.append(f"WARNING: {len(report.errors)} sizing errors; see sizes.errors in JSON.")
    return "\n".join(lines)
