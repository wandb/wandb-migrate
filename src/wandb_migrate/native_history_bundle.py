"""Stage direct-copy native history: the source's Parquet plus its stored KeysInfo.

A run takes the direct-copy path only when every check below passes before any
import job exists; otherwise it uses SDK replay and records the first failing
reason. Checks mirror Core's commit-time footer validation, so a commit should
only fail on a bug or a client/server mismatch.

The fallback scenarios come from the direct-copy RFC's "Measuring fallback"
section:

1. ``fork_or_rewind``: the run is forked or rewound, or that cannot be confirmed.
2. ``artifact_reference``: a ``wandb-artifact://`` string appears in the run's
   decoded Parquet values or summary.
3. ``history_mismatch``: the history artifact is missing, stale or incomplete,
   or does not match the stored KeysInfo.

Other reasons are ``not_yet_supported`` (media, tables, typed summary values and
other surfaces native import does not carry yet) or ``other``.
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import threading
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from wandb_migrate.bundle_io import atomic_write_json
from wandb_migrate.timing import phase
from wandb_migrate.progress import emit
from wandb_migrate.redaction import describe_exception
from wandb_migrate.native_history_references import (
    IneligibleReferences,
    collect_references,
    referenced_files,
    stage_referenced_artifacts,
)
from wandb_migrate.native_history_client import (
    KEYS_INFO_UPLOAD,
    MAX_KEYS_INFO_BYTES,
    MAX_PARTITION_BYTES,
    NativeHistoryClient,
    SourceKeysInfoClient,
    SourceKeysInfoRouteMissing,
    md5_hex_from_manifest,
)

SPEC_FILE = "native_history_spec.json"
PARTITION_DIR = "native_history"
KEYS_INFO_FILE = KEYS_INFO_UPLOAD
ARTIFACT_REFERENCE = "wandb-artifact://"
# Core's DefaultFooterLimits.
MAX_FOOTER_BYTES = 64 * 1024 * 1024
MAX_COLUMNS = 100_000
MAX_EXACT_STEP = (1 << 53) - 1
# The importer reads the sidecar whole and refuses anything larger; export
# must mark oversized specs ineligible so the run falls back to SDK replay.
MAX_SPEC_BYTES = 2 * 1024 * 1024

SCENARIO_FORK = "fork_or_rewind"
SCENARIO_ARTIFACT_REFERENCE = "artifact_reference"
SCENARIO_HISTORY_MISMATCH = "history_mismatch"
CATEGORY_NOT_YET_SUPPORTED = "not_yet_supported"
CATEGORY_UNAVAILABLE = "native_unavailable"
CATEGORY_OTHER = "other"
CATEGORY_NATIVE = "parquet"
FALLBACK_SCENARIOS = (SCENARIO_FORK, SCENARIO_ARTIFACT_REFERENCE, SCENARIO_HISTORY_MISMATCH)

# Every replay reason this module records, by category. Unknown reasons count
# as "other".
REASON_CATEGORIES = {
    # Scenario 1.
    "branch_point_reported": SCENARIO_FORK,
    "fork_status_unknown": SCENARIO_FORK,
    # Scenario 2.
    "artifact_reference_in_history": SCENARIO_ARTIFACT_REFERENCE,
    "artifact_reference_in_summary": SCENARIO_ARTIFACT_REFERENCE,
    # Scenario 3.
    "no_history_artifact": SCENARIO_HISTORY_MISMATCH,
    "snapshot_manifest_mismatch": SCENARIO_HISTORY_MISMATCH,
    "unsupported_partition_layout": SCENARIO_HISTORY_MISMATCH,
    "partition_footer_invalid": SCENARIO_HISTORY_MISMATCH,
    "partition_step_statistics_missing": SCENARIO_HISTORY_MISMATCH,
    "partitions_overlap": SCENARIO_HISTORY_MISMATCH,
    "partition_steps_not_increasing": SCENARIO_HISTORY_MISMATCH,
    "keys_info_not_stored": SCENARIO_HISTORY_MISMATCH,
    "keys_info_overflow_unreadable": SCENARIO_HISTORY_MISMATCH,
    "keys_info_version_unsupported": SCENARIO_HISTORY_MISMATCH,
    "keys_info_column_mismatch": SCENARIO_HISTORY_MISMATCH,
    "keys_info_row_count_mismatch": SCENARIO_HISTORY_MISMATCH,
    "keys_info_step_range_mismatch": SCENARIO_HISTORY_MISMATCH,
    # Not supported yet; each is lifted by a later change.
    "non_scalar_history": CATEGORY_NOT_YET_SUPPORTED,
    "null_typed_column": CATEGORY_NOT_YET_SUPPORTED,
    "typed_summary_value": CATEGORY_NOT_YET_SUPPORTED,
    "unsupported_surfaces": CATEGORY_NOT_YET_SUPPORTED,
    "unsupported_metadata": CATEGORY_NOT_YET_SUPPORTED,
    "unsupported_artifact_lineage": CATEGORY_NOT_YET_SUPPORTED,
    "snapshot_spec_too_large": CATEGORY_NOT_YET_SUPPORTED,
    "referenced_file_missing": SCENARIO_HISTORY_MISMATCH,
    "table_reference_incomplete": CATEGORY_NOT_YET_SUPPORTED,
    "table_artifact_unresolved": SCENARIO_HISTORY_MISMATCH,
    "table_artifact_unsupported": CATEGORY_NOT_YET_SUPPORTED,
    "unsupported_artifact_reference_cell": CATEGORY_NOT_YET_SUPPORTED,
    # Once per migration.
    "sdk_selected": CATEGORY_UNAVAILABLE,
    "history_source_scan": CATEGORY_UNAVAILABLE,
    "source_keys_info_route_missing": CATEGORY_UNAVAILABLE,
    "source_credentials_unavailable": CATEGORY_UNAVAILABLE,
    "native_reader_unavailable": CATEGORY_UNAVAILABLE,
    "target_unavailable": CATEGORY_UNAVAILABLE,
    "target_rejected": CATEGORY_UNAVAILABLE,
    # Direct copy.
    "keys_info_matches_footers": CATEGORY_NATIVE,
}


def reason_category(reason: str | None) -> str:
    return REASON_CATEGORIES.get(reason or "", CATEGORY_OTHER)


class IneligibleSnapshot(ValueError):
    def __init__(self, message: str, reason: str):
        super().__init__(message)
        self.reason = reason


# -- once per migration ---------------------------------------------------------


class NativeSourceProbe:
    """Source-side direct-copy availability, decided once per export process.

    The first KeysInfo request answers whether the source has the route; after
    a missing route every later run is SDK replay without another request.
    """

    def __init__(self, project: str, client_factory=SourceKeysInfoClient):
        self.project = project
        self._client_factory = client_factory
        self._client = None
        self._lock = threading.Lock()
        self.unavailable_reason: str | None = None

    def fetch(self, run_name: str):
        with self._lock:
            if self.unavailable_reason is not None:
                return None
            if self._client is None:
                try:
                    self._client = self._client_factory(self.project)
                except ValueError:
                    self.unavailable_reason = "source_credentials_unavailable"
                    return None
            client = self._client
        try:
            return client.fetch(run_name)
        except SourceKeysInfoRouteMissing:
            with self._lock:
                self.unavailable_reason = "source_keys_info_route_missing"
            return None


_PROBES: dict[tuple[str, str], NativeSourceProbe] = {}
_PROBES_LOCK = threading.Lock()


def native_source_probe(project: str) -> NativeSourceProbe:
    import os

    key = (os.environ.get("WANDB_BASE_URL", "").rstrip("/"), project)
    with _PROBES_LOCK:
        probe = _PROBES.get(key)
        if probe is None:
            probe = _PROBES[key] = NativeSourceProbe(project)
        return probe


def reset_native_source_probes() -> None:
    with _PROBES_LOCK:
        _PROBES.clear()


# -- fork / rewind ---------------------------------------------------------------

_BRANCH_POINT_QUERY = """
query NativeImportBranchPoint($entity: String!, $project: String!, $run: String!) {
  project(name: $project, entityName: $entity) {
    run(name: $run) { branchPoint { step } }
  }
}
"""


def source_lineage(run: Any) -> str:
    """``branch_point_reported``, ``no_branch_point`` or ``unknown``.

    The pinned SDK's run listing does not request ``branchPoint``, so ask for
    it explicitly. A query error (for example an older source without the
    field) is unknown, which counts as forked.
    """
    attrs = getattr(run, "_attrs", {})
    if isinstance(attrs, dict) and isinstance(attrs.get("branchPoint"), dict):
        return "branch_point_reported"
    client = getattr(run, "client", None) or getattr(run, "_service_api", None)
    entity = getattr(run, "entity", None)
    project = getattr(run, "project", None)
    execute = getattr(client, "execute", None)
    execute_graphql = getattr(client, "execute_graphql", None)
    if client is None or not (callable(execute) or callable(execute_graphql)) or not entity or not project:
        return "unknown"
    try:


        import requests
        from wandb.sdk.lib.service.service_connection import WandbApiFailedError

        variables = {"entity": entity, "project": project, "run": run.id}
        if callable(execute):
            data = execute(_BRANCH_POINT_QUERY, variable_values=variables)
        else:
            data = execute_graphql(_BRANCH_POINT_QUERY, variables=variables)
    except (requests.RequestException, WandbApiFailedError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        # An older source rejects the branchPoint field, or the read failed.
        # Unknown lineage counts as forked, so say why the run lost direct copy.
        emit(f"  {getattr(run, 'id', '?')}: fork status unknown ({describe_exception(exc)}); using SDK replay")
        return "unknown"
    found = ((data or {}).get("project") or {}).get("run")
    if not isinstance(found, dict) or "branchPoint" not in found:
        return "unknown"
    return "branch_point_reported" if found["branchPoint"] is not None else "no_branch_point"


# -- Parquet inspection --------------------------------------------------------


def _scalar_type(dtype: Any, pa: Any) -> str | None:
    for predicate, name in (
        (pa.types.is_float64, "float64"),
        (pa.types.is_int64, "int64"),
        (pa.types.is_string, "utf8"),
        (pa.types.is_boolean, "bool"),
    ):
        if predicate(dtype):
            return name
    return None


def _is_union(dtype: Any, pa: Any) -> bool:
    return (
        pa.types.is_struct(dtype)
        and dtype.num_fields >= 2
        and all(
            _scalar_type(arm.type, pa) is not None
            and arm.nullable
            and arm.name == "_type_" + _scalar_type(arm.type, pa)
            for arm in dtype
        )
    )


def _scalar_schema_reason(schema: Any, pa: Any) -> str | None:
    """Why the schema is outside scalar history, or None.

    Media and table cells export as struct and list columns; they keep SDK
    replay until native media and table support lands.
    """
    for column in schema:
        if pa.types.is_null(column.type) or (
            pa.types.is_struct(column.type)
            and any(pa.types.is_null(arm.type) for arm in column.type)
        ):
            return "null_typed_column"
    # Struct and list columns (media, tables, histograms) are copied byte for
    # byte; the files and table artifacts they name travel as references.
    return None


def _has_reference(array: Any, pa: Any, pc: Any) -> bool:
    """Whether any decoded string value under ``array`` contains a reference."""
    dtype = array.type
    if pa.types.is_dictionary(dtype):
        return _has_reference(array.dictionary, pa, pc)
    if pa.types.is_string(dtype) or pa.types.is_large_string(dtype):
        if len(array) == array.null_count:
            return False
        return bool(pc.any(pc.match_substring(array, ARTIFACT_REFERENCE)).as_py())
    if pa.types.is_struct(dtype):
        return any(
            _has_reference(array.field(i), pa, pc) for i in range(dtype.num_fields)
        )
    if pa.types.is_map(dtype):
        return _has_reference(array.keys, pa, pc) or _has_reference(
            array.items, pa, pc
        )
    if (
        pa.types.is_list(dtype)
        or pa.types.is_large_list(dtype)
        or pa.types.is_fixed_size_list(dtype)
    ):
        return _has_reference(array.flatten(), pa, pc)
    return False


def value_has_reference(value: Any) -> bool:
    if isinstance(value, str):
        return ARTIFACT_REFERENCE in value
    if isinstance(value, dict):
        return any(
            value_has_reference(k) or value_has_reference(v) for k, v in value.items()
        )
    if isinstance(value, (list, tuple)):
        return any(value_has_reference(item) for item in value)
    return False


def _has_typed_value(value: Any) -> bool:
    if isinstance(value, dict):
        return "_type" in value or any(_has_typed_value(v) for v in value.values())
    if isinstance(value, list):
        return any(_has_typed_value(v) for v in value)
    return False


def _present(array: Any, pa: Any, pc: Any) -> Any:
    """Row mask of cells the SDK history export would keep (non-null values)."""
    valid = pc.is_valid(array)
    if _is_union(array.type, pa):
        arms = None
        for i in range(array.type.num_fields):
            arm = pc.is_valid(array.field(i))
            arms = arm if arms is None else pc.or_(arms, arm)
        valid = pc.and_(valid, arms)
    return valid


def _exact_step(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and (not value.is_integer()):
        return None
    step = int(value)
    return step if 0 <= step <= MAX_EXACT_STEP else None


@dataclass
class SnapshotInspection:
    partitions: list[dict]
    rows: int
    # Rows the SDK history export would write (rows with a visible value).
    visible_rows: int
    columns: set[str]


def _footer(path: Path, pq: Any) -> tuple[Any, int, int, int]:
    """Check one footer; return (ParquetFile, rows, min_step, max_step)."""
    size = path.stat().st_size
    if size < 12 or size > MAX_PARTITION_BYTES:
        raise IneligibleSnapshot(f"{path.name}: invalid size", "partition_footer_invalid")
    with path.open("rb") as handle:
        handle.seek(-8, 2)
        trailer = handle.read(8)
    footer = int.from_bytes(trailer[:4], "little")
    if trailer[4:] != b"PAR1" or not 0 < footer <= min(size - 12, MAX_FOOTER_BYTES):
        raise IneligibleSnapshot(f"{path.name}: invalid footer", "partition_footer_invalid")
    try:
        parquet = pq.ParquetFile(path)
        schema = parquet.schema_arrow
    except Exception as exc:
        raise IneligibleSnapshot(
            f"{path.name}: unreadable Parquet ({exc})", "partition_footer_invalid"
        ) from None
    metadata = parquet.metadata
    names = schema.names
    if (
        metadata.num_columns > MAX_COLUMNS
        or len(set(names)) != len(names)
        or "" in names
        or "_step" not in names
    ):
        raise IneligibleSnapshot(
            f"{path.name}: needs unique columns including _step",
            "partition_footer_invalid",
        )
    leaf = next(
        (
            i
            for i in range(metadata.num_columns)
            if metadata.schema.column(i).path == "_step"
        ),
        None,
    )
    if metadata.num_rows <= 0 or leaf is None:
        raise IneligibleSnapshot(f"{path.name}: empty partition", "partition_footer_invalid")
    lows, highs = [], []
    for group in range(metadata.num_row_groups):
        if metadata.row_group(group).num_rows == 0:
            continue
        stats = metadata.row_group(group).column(leaf).statistics
        if stats is None or not stats.has_min_max:
            raise IneligibleSnapshot(
                f"{path.name}: _step has no footer statistics",
                "partition_step_statistics_missing",
            )
        low, high = _exact_step(stats.min), _exact_step(stats.max)
        if low is None or high is None:
            raise IneligibleSnapshot(
                f"{path.name}: _step statistics are not exact steps",
                "partition_step_statistics_missing",
            )
        lows.append(low)
        highs.append(high)
    if not lows:
        raise IneligibleSnapshot(f"{path.name}: empty partition", "partition_footer_invalid")
    return parquet, metadata.num_rows, min(lows), max(highs)


def check_manifest(artifact: Any, paths: list[Path], root: Path) -> dict[str, str]:
    """Require every manifest entry downloaded with matching size and MD5.

    Returns each partition's lowercase-hex MD5.
    """
    manifest = getattr(artifact, "manifest", None)
    entries = getattr(manifest, "entries", None)
    if not isinstance(entries, dict) or not entries:
        raise IneligibleSnapshot(
            "history artifact manifest is unavailable", "snapshot_manifest_mismatch"
        )
    downloaded = {path.relative_to(root).as_posix(): path for path in paths}
    if set(entries) != set(downloaded):
        raise IneligibleSnapshot(
            "downloaded files differ from the artifact manifest",
            "snapshot_manifest_mismatch",
        )
    md5s = {}
    for name, entry in entries.items():
        expected = md5_hex_from_manifest(str(getattr(entry, "digest", "")))
        size, _, md5 = NativeHistoryClient.file_digests(downloaded[name])
        if expected is None or expected != md5 or getattr(entry, "size", size) != size:
            raise IneligibleSnapshot(
                f"{name} does not match its manifest digest",
                "snapshot_manifest_mismatch",
            )
        md5s[name] = md5
    return md5s


def inspect_snapshot(
    paths: list[Path],
    keys_info: dict,
    md5s: dict[str, str] | None = None,
    *,
    include_internal: bool,
) -> SnapshotInspection:
    """Run Core's footer checks plus the decoded-value reference scan.

    Raises the first failing reason in the RFC's order: history files versus
    KeysInfo (scenario 3), then ``wandb-artifact://`` references (scenario 2),
    then content native import does not support yet.
    """
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    if not paths:
        raise IneligibleSnapshot("history artifact has no partitions", "unsupported_partition_layout")
    footers = []
    for path in paths:
        NativeHistoryClient.partition_path(path.parent, path.name)
        if len(path.name.encode()) > 128:
            raise IneligibleSnapshot("partition name exceeds 128 bytes", "unsupported_partition_layout")
        footers.append((path, *_footer(path, pq)))
    footers.sort(key=lambda item: item[3])
    previous = -1
    for _, _, _, low, high in footers:
        if low <= previous:
            raise IneligibleSnapshot("partitions overlap", "partitions_overlap")
        previous = high
    md5s = md5s or {}
    if len({md5s.get(item[0].name) or item[0].name for item in footers}) != len(footers):
        raise IneligibleSnapshot("two partitions share an MD5", "snapshot_manifest_mismatch")

    columns: set[str] = set()
    for path, parquet, *_ in footers:
        columns |= set(parquet.schema_arrow.names)
    keys = keys_info.get("keys") or {}
    if columns != set(keys):
        missing = sorted(columns - set(keys))[:3]
        extra = sorted(set(keys) - columns)[:3]
        raise IneligibleSnapshot(
            f"Parquet columns and KeysInfo keys differ (columns without keys "
            f"{missing}, keys without columns {extra})",
            "keys_info_column_mismatch",
        )
    rows = sum(item[2] for item in footers)
    step_info = keys.get("_step") or {}
    type_counts = step_info.get("typeCounts") or []
    step_count = type_counts[0].get("count", 0) if type_counts else 0
    if step_count != rows:
        raise IneligibleSnapshot(
            f"KeysInfo _step count {step_count} differs from {rows} footer rows",
            "keys_info_row_count_mismatch",
        )
    first, last = footers[0][3], footers[-1][4]
    if (
        step_info.get("min") != first
        or step_info.get("max") != last
        or keys_info.get("lastStep") != last
    ):
        raise IneligibleSnapshot(
            f"KeysInfo _step range does not match footer steps {first}-{last}",
            "keys_info_step_range_mismatch",
        )

    # Decoded-value pass: exact increasing steps, the reference scan, and the
    # rows the SDK history export would keep. Searching compressed bytes would
    # miss references, so every string value is decoded.
    referenced = False
    visible = 0
    partitions = []
    for path, parquet, count, low, high in footers:
        last_step = low - 1
        for batch in parquet.iter_batches(batch_size=65536):
            for value in batch.column(batch.schema.get_field_index("_step")).to_pylist():
                step = _exact_step(value)
                if step is None or step <= last_step:
                    raise IneligibleSnapshot(
                        f"{path.name}: steps are not exact and strictly increasing",
                        "partition_steps_not_increasing",
                    )
                last_step = step
            mask = None
            for name, column in zip(batch.schema.names, batch.columns):
                if not referenced and _has_reference(column, pa, pc):
                    referenced = True
                if include_internal or not name.startswith("_"):
                    present = _present(column, pa, pc)
                    mask = present if mask is None else pc.or_(mask, present)
            if include_internal:
                visible += batch.num_rows
            elif mask is not None:
                visible += pc.sum(pc.cast(pc.fill_null(mask, False), pa.int64())).as_py() or 0
        if last_step != high:
            raise IneligibleSnapshot(
                f"{path.name}: rows do not match footer statistics",
                "partition_steps_not_increasing",
            )
        size, sha256, md5 = NativeHistoryClient.file_digests(path)
        partitions.append(
            {
                "name": path.name,
                "size": size,
                "sha256": sha256,
                "md5": md5,
                "rows": count,
                "min_step": low,
                "max_step": high,
            }
        )
    if referenced:
        raise IneligibleSnapshot(
            "history contains a wandb-artifact:// reference",
            "artifact_reference_in_history",
        )
    for path, parquet, *_ in footers:
        reason = _scalar_schema_reason(parquet.schema_arrow, pa)
        if reason is not None:
            raise IneligibleSnapshot(f"{path.name}: {reason}", reason)
    return SnapshotInspection(partitions, rows, visible, columns)


# -- export ------------------------------------------------------------------------


@dataclass
class NativeStaging:
    """Result of the pre-history native checks for one run.

    ``downloaded`` lists the history artifact's Parquet files (in a temporary
    directory the caller removes) whenever they were fetched, so SDK replay
    can convert them instead of downloading again.
    """

    eligibility: dict
    downloaded: list[Path] = field(default_factory=list)
    temp_dir: Path | None = None
    artifact: Any = None
    inspection: SnapshotInspection | None = None
    keys_info: dict | None = None
    export_receipt: str | None = None
    media_paths: set = field(default_factory=set)
    table_placeholders: dict = field(default_factory=dict)
    table_ids: dict = field(default_factory=dict)

    @property
    def eligible(self) -> bool:
        return self.eligibility.get("status") == "native_candidate"

    def cleanup(self) -> None:
        if self.temp_dir is not None:
            shutil.rmtree(self.temp_dir, ignore_errors=True)
            self.temp_dir = None


def _eligibility(reason: str, lineage: str) -> dict:
    return {
        "status": "native_candidate" if reason == "keys_info_matches_footers" else "sdk_required",
        "reason": reason,
        "category": reason_category(reason),
        "source_lineage": lineage,
        "verification_basis": "keys_info_footers",
    }


def unavailable_eligibility(reason: str) -> dict:
    return _eligibility(reason, "not_checked")


def _artifact_version(artifact: Any) -> int:
    try:
        return int(str(getattr(artifact, "version", "")).removeprefix("v"))
    except ValueError:
        return -1


def latest_history_artifact(run: Any) -> Any | None:
    artifacts = [
        a
        for a in run.logged_artifacts()
        if a.type == "wandb-history" and a.name.split(":")[0] == f"run-{run.id}-history"
    ]
    return max(artifacts, key=_artifact_version) if artifacts else None


def stage_native_snapshot(
    run: Any,
    run_dir: Path,
    metadata: dict,
    *,
    probe: NativeSourceProbe | None,
    include_internal: bool,
) -> NativeStaging:
    """Run every pre-history check; stage partitions and KeysInfo when they pass.

    Writes ``native_history/`` (partitions and ``keys_info.json``) for a
    candidate. The spec is written later by :func:`finalize_native_snapshot`,
    after the run's other surfaces are known.
    """
    (run_dir / SPEC_FILE).unlink(missing_ok=True)
    shutil.rmtree(run_dir / PARTITION_DIR, ignore_errors=True)
    if probe is not None and probe.unavailable_reason is not None:
        return NativeStaging(unavailable_eligibility(probe.unavailable_reason))
    lineage = "not_checked"
    staging = NativeStaging(_eligibility("not_inspected", lineage))

    def reject(reason: str) -> NativeStaging:
        staging.eligibility = _eligibility(reason, lineage)
        return staging

    try:
        import pyarrow  # noqa: F401
    except ImportError:
        return reject("native_reader_unavailable")
    # Scenario 1: finished and confirmed not forked or rewound.
    if metadata.get("state") != "finished" or getattr(run, "state", None) != "finished":
        return reject("run_not_finished")
    lineage = source_lineage(run)
    if lineage == "branch_point_reported":
        return reject("branch_point_reported")
    if lineage != "no_branch_point":
        return reject("fork_status_unknown")
    staging.eligibility = _eligibility("not_inspected", lineage)
    if probe is None or not callable(getattr(run, "logged_artifacts", None)) or not callable(
        getattr(run, "load", None)
    ):
        return reject("source_api_unavailable")
    # Scenario 3: the latest history artifact, copied whole, matches KeysInfo.
    artifact = latest_history_artifact(run)
    if artifact is None:
        return reject("no_history_artifact")
    staging.artifact = artifact
    staging.temp_dir = Path(tempfile.mkdtemp(prefix=".native-staging-", dir=run_dir))
    try:
        return _stage_downloaded(
            run, run_dir, metadata, staging, artifact, probe, reject,
            include_internal=include_internal,
        )
    except BaseException:
        staging.cleanup()
        raise


def _stage_downloaded(
    run, run_dir, metadata, staging, artifact, probe, reject, *, include_internal
) -> NativeStaging:
    root = Path(artifact.download(root=str(staging.temp_dir)))
    staging.downloaded = sorted(
        path for path in root.rglob("*") if path.is_file() and not path.is_symlink()
    )
    try:
        if any(path.parent != root or path.suffix != ".parquet" for path in staging.downloaded):
            return reject("unsupported_partition_layout")
        md5s = check_manifest(artifact, staging.downloaded, root)
        result = probe.fetch(run.id)
        if result is None:
            return reject(probe.unavailable_reason or "source_credentials_unavailable")
        if result.keys_info is None:
            return reject(result.unavailable_reason)
        staging.keys_info = result.keys_info
        staging.export_receipt = result.export_receipt
        staging.inspection = inspect_snapshot(
            staging.downloaded, result.keys_info, md5s, include_internal=include_internal
        )
    except IneligibleSnapshot as exc:
        return reject(exc.reason)
    # Scenario 2 in the summary. Config is not checked: references there are
    # copied as-is, matching SDK replay.
    summary = dict(getattr(run, "summary_metrics", {}) or {})
    if value_has_reference(summary):
        return reject("artifact_reference_in_summary")
    try:
        staging.media_paths, staging.table_placeholders, staging.table_ids = collect_references(
            staging.downloaded, summary
        )
    except IneligibleReferences as exc:
        return reject(exc.reason)
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,127}", str(run.id)):
        return reject("unsupported_run_name")
    if any(not tag.strip() or len(tag.encode()) > 256 for tag in metadata.get("tags", [])):
        return reject("unsupported_tags")
    if metadata.get("sweep"):
        return reject("unsupported_metadata")
    # Logged artifacts are not history. Table artifacts the cells name travel
    # as references; other logged artifacts are migrated by import-artifacts,
    # which resumes the destination run as it does after SDK replay. Used
    # artifacts are likewise not history: import-lineage reconnects each run's
    # "used" links after import, as it does after SDK replay.
    keys_info_bytes = result.raw_keys_info or json.dumps(
        staging.keys_info, separators=(",", ":"), allow_nan=False
    ).encode()
    if len(keys_info_bytes) > MAX_KEYS_INFO_BYTES:
        return reject("keys_info_too_large")
    destination = run_dir / PARTITION_DIR
    destination.mkdir()
    for path in staging.downloaded:
        shutil.copyfile(path, destination / path.name)
    (destination / KEYS_INFO_FILE).write_bytes(keys_info_bytes)
    staging.eligibility = _eligibility(
        "keys_info_matches_footers", staging.eligibility["source_lineage"]
    )
    return staging


def finalize_native_snapshot(
    run: Any, run_dir: Path, metadata: dict, record: dict, staging: NativeStaging,
    *, include_internal: bool,
) -> bool:
    """Write the spec for a candidate, or reject it; the sidecar is written last.

    Rejects when the run has surfaces native import does not carry, or when the
    source changed during staging.
    """
    lineage = staging.eligibility.get("source_lineage", "unknown")

    def reject(reason: str) -> bool:
        # The caller converts the staged partitions for SDK replay, then
        # removes them.
        staging.eligibility = _eligibility(reason, lineage)
        (run_dir / SPEC_FILE).unlink(missing_ok=True)
        return False

    # Media cells live inside history, which direct copy installs unchanged,
    # and the scalar-only server rejects their columns, so media runs replay.
    # Loose run files (exported under the default `--run-files code`, which
    # stages code/ and diff.patch) need an open SDK run to upload; exporting
    # with `--run-files none` makes such runs direct-copy eligible. Console
    # logs and system
    # events are filestream surfaces the import stage replays under the same
    # run id after a native commit, so they do not block direct copy.
    if any(record.get(key) for key in ("media_errors", "run_files", "run_files_errors")):
        return reject("unsupported_surfaces")
    try:
        with phase("native_snapshot_recheck"):
            # Listed runs are lazy; load(force=True) would refetch only the
            # lightweight fragment and drop config and summary.
            reload_full = getattr(run, "load_full_data", None)
            if callable(reload_full):
                reload_full(force=True)
            else:
                run.load(force=True)
            refreshed = getattr(run, "_attrs", {})
            if isinstance(refreshed, dict) and isinstance(refreshed.get("branchPoint"), dict):
                lineage = "branch_point_reported"
                return reject("branch_point_reported")
            after = latest_history_artifact(run)
            if run.state != "finished" or after is None or after.id != staging.artifact.id:
                return reject("source_changed")
            if any(
                getattr(run, key, None) != metadata.get(key) for key in ("notes", "group", "job_type")
            ) or getattr(run, "sweep_name", None) != metadata.get("sweep"):
                return reject("metadata_changed")
            rawconfig = getattr(run, "rawconfig", None)
            if not isinstance(rawconfig, dict):
                return reject("raw_config_unavailable")

            def projected(value):
                return value if include_internal else {
                    key: item for key, item in value.items() if not key.startswith("_")
                }


            summary = dict(getattr(run, "summary_metrics", {}) or {})
            if (
                projected(rawconfig) != metadata["config"]
                or projected(summary) != metadata["summary"]
                or list(run.tags or []) != metadata["tags"]
                or run.display_name != metadata.get("display_name")
            ):
                return reject("metadata_changed")
            if value_has_reference(summary):
                return reject("artifact_reference_in_summary")
            # SDK replay's provenance keys ride the config/summary surfaces.
            if metadata.get("url") is not None:
                summary.setdefault("wandb_migrate_source_project", metadata["url"])

        try:
            with phase("native_reference_staging"):
                manifest_path = run_dir / "media_manifest.json"
                manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
                references = {
                    "files": referenced_files(run_dir, staging.media_paths, manifest),
                    "artifacts": stage_referenced_artifacts(run, staging.table_ids, run_dir),
                }
        except IneligibleReferences as exc:
            return reject(exc.reason)
        keys_info_path = run_dir / PARTITION_DIR / KEYS_INFO_FILE
        size, sha256, _ = NativeHistoryClient.file_digests(keys_info_path)
        # Keep the run's raw config (including its `_wandb` display mapping)
        # and add the same provenance SDK replay writes on the destination.
        provenance_config = dict(rawconfig)
        if metadata.get("created_at") is not None:
            provenance_config.setdefault(
                "wandb_migrate_source_created_at", metadata["created_at"]
            )
        spec = {
            **({"export_receipt": staging.export_receipt} if staging.export_receipt else {}),
            "run_name": run.id,
            "state": "finished",
            "display_name": metadata.get("display_name"),
            **{
                key: metadata[key]
                for key in ("notes", "group", "job_type")
                if metadata.get(key) is not None
            },
            "config": {key: {"value": value} for key, value in provenance_config.items()},
            "tags": metadata["tags"],
            "summary": summary,
            **({"references": {k: v for k, v in references.items() if v}}
               if any(references.values()) else {}),
            "keys_info": {"size": size, "sha256": sha256},
            "snapshot": {
                "version": 1,
                "source_snapshot_id": staging.artifact.id,
                "complete": True,
                "materialized": True,
                "rows": staging.inspection.rows,
                "partitions": staging.inspection.partitions,
            },
        }
        # Reject non-JSON metadata and oversized specs before making this
        # sidecar discoverable; the byte count matches atomic_write_json's
        # serialization exactly, the size the importer enforces.
        serialized = json.dumps(spec, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if len(serialized.encode()) > MAX_SPEC_BYTES:
            return reject("snapshot_spec_too_large")
        atomic_write_json(run_dir / SPEC_FILE, spec)
    except (ValueError, OSError, AttributeError, KeyError, TypeError):
        return reject("snapshot_inspection_failed")
    return True


# -- measurement -------------------------------------------------------------------


def summarize_native_eligibility(records: list[dict]) -> dict:
    """Per-project export-time path counts; no source request or history read.

    ``unavailable_reasons`` counts runs a once-per-migration check sent to SDK
    replay (``sdk_selected`` when native import was not requested).
    """
    unavailable: Counter = Counter()
    reasons: Counter = Counter()
    categories: Counter = Counter()
    lineage: Counter = Counter()
    candidates = 0
    for record in records:
        info = record.get("native_history_eligibility", {})
        reason = info.get("reason", "not_recorded")
        reasons[reason] += 1
        lineage[info.get("source_lineage", "unknown")] += 1
        if info.get("status") == "native_candidate":
            candidates += 1
            continue
        category = info.get("category") or reason_category(reason)
        categories[category] += 1
        if category == CATEGORY_UNAVAILABLE:
            unavailable[reason] += 1
    return {
        "runs": len(records),
        "parquet_candidates": candidates,
        "relog_required_or_unclassified": len(records) - candidates,
        "unavailable_reasons": dict(unavailable),
        "fallback_scenarios": {name: categories.get(name, 0) for name in FALLBACK_SCENARIOS},
        "fallback_categories": dict(categories),
        "source_lineage": dict(lineage),
        "reasons": dict(reasons),
    }


def summarize_history_import_paths(entries: list[dict]) -> dict:
    """Per-project final path counts from the import ledger."""
    paths: Counter = Counter()
    reasons: Counter = Counter()
    categories: Counter = Counter()
    for entry in entries:
        native = entry.get("mode") == "NATIVE"
        paths["parquet" if native else "relog"] += 1
        if native:
            continue
        reason = entry.get("reason") or "not_recorded"
        reasons[reason] += 1
        categories[entry.get("category") or reason_category(reason)] += 1
    states = Counter(entry.get("state") for entry in entries if entry.get("mode") == "NATIVE")
    unavailable = Counter(
        entry.get("reason")
        for entry in entries
        if entry.get("mode") != "NATIVE"
        and (entry.get("category") or reason_category(entry.get("reason"))) == CATEGORY_UNAVAILABLE
    )
    return {
        "runs": len(entries),
        "unavailable_reasons": dict(unavailable),
        "parquet": paths.get("parquet", 0),
        "relog": paths.get("relog", 0),
        "parquet_states": dict(states),
        "fallback_scenarios": {name: categories.get(name, 0) for name in FALLBACK_SCENARIOS},
        "fallback_categories": dict(categories),
        "reasons": dict(reasons),
    }
