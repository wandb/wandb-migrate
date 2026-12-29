"""Run-history media support: download, rebuild, and comparison normalization.

W&B stores media logged through ``run.log()`` as placeholder dicts in history
rows (for example ``{"_type": "image-file", "path": "media/images/...", ...}``)
with the actual bytes uploaded as run files. Replaying those placeholder dicts
through ``run.log()`` produces dead references in the target project, so wandb-migrate:

1. collects every ``media/...`` run-file path referenced by history/summary and
   downloads the bytes into the bundle at export time;
2. rebuilds real ``wandb`` media objects from the bundled files at import time so
   the target run re-uploads the media correctly;
3. normalizes volatile media fields (paths, artifact refs, re-serialized table
   digests) at verify time so parity checks compare stable content only.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from wandb_migrate.paths import UnsafePathError, assert_within, safe_join, safe_relpath
from wandb_migrate.pressure import server_pressure_from_exception
from wandb_migrate.redaction import describe_exception, scrub_secrets

MEDIA_FILES_DIR = "files"
MEDIA_MANIFEST = "media_manifest.json"
_MEDIA_PATH_PREFIX = "media/"

# Media downloads and table-artifact staging are independent per item, so they
# fan out across a small pool. Downloads hit signed storage URLs rather than
# GraphQL; staging runs one artifact.download() chain per job.
DEFAULT_MEDIA_WORKERS = 32

# The SDK's default cap on rows stored in a run_table artifact's table.json
# (wandb.Table.MAX_ARTIFACT_ROWS). Verify must compare against this constant,
# not the live SDK attribute: import raises the attribute in-process to fit an
# over-cap source table, so reading it at verify time would mask real losses.
SOURCE_TABLE_ARTIFACT_ROW_LIMIT = 200_000

# Placeholders whose bytes live in a single run file under `path`.
# `incremental-table-file` increments each write one run file with that
# increment's delta rows; the placeholder also lists all prior increment
# files under `previous_increments_paths`, so it self-describes the full
# accumulated table content.
SINGLE_FILE_MEDIA_TYPES = {
    "image-file",
    "audio-file",
    "video-file",
    "html-file",
    "table-file",
    "incremental-table-file",
    "plotly-file",
    "bokeh-file",
    "object3D-file",
    "molecule-file",
    "graph-file",
}
# Placeholders for `run.log({"k": [media, media, ...]})` batches. Most carry
# their items as nested single-file placeholders (audio/videos/html under a
# same-named key, object3D under `objects`); `molecule` carries only the
# run-file paths under `filenames`, and per-item captions live in a
# batch-level `captions` list (or `false` when no item has one).
BATCHED_MEDIA_TYPES = {
    "images/separated",
    "audio",
    "videos",
    "html",
    "object3D",
    "molecule",
}
# Placeholders that carry their full payload inline (no run file).
# `wb_trace_tree` embeds its whole content as JSON-dumped strings
# (root_span_dumps/model_dict_dumps), so baseline verification already
# compares it completely.
INLINE_MEDIA_TYPES = {"histogram", "wb_trace_tree"}

MEDIA_TYPES = SINGLE_FILE_MEDIA_TYPES | BATCHED_MEDIA_TYPES | INLINE_MEDIA_TYPES

# Types wandb-migrate cannot rebuild in a target project. Their placeholders are
# replayed verbatim (dead references), so verify records their occurrences
# as unsupported instead of letting the verbatim copy pass as verified.
# partitioned/joined tables need artifact-surface part files; eval-table
# data routes through the W&B Weave product, which this tool does not
# migrate — its occurrences are reported under unsupported_media.
UNREBUILDABLE_MEDIA_TYPES = {"partitioned-table", "joined-table", "eval-table"}

# Volatile per-upload keys that never survive a relog into another project.
_VOLATILE_MEDIA_KEYS = {"path", "artifact_path", "_latest_artifact_path", "filenames"}
# Types whose file bytes are re-serialized during rebuild, so content digests
# (sha256/size) are not stable across a correct relog. Structural fields such
# as nrows/ncols/count remain and are still compared. bokeh-file is not here:
# wandb's Bokeh(path) keeps the original file bytes, so its digest is stable
# and stays byte-verified.
_CONTENT_UNSTABLE_TYPES = {
    "table-file",
    "incremental-table-file",
    "partitioned-table",
    "joined-table",
    "plotly-file",
    "graph-file",
}
# Table placeholders are normalized to one canonical shape so an incremental
# table materialized as a regular table at import time still compares equal
# (both report cumulative nrows/ncols); log_mode is dropped because rebuilds
# always produce IMMUTABLE tables.
_TABLE_PLACEHOLDER_TYPES = {"table-file", "incremental-table-file"}

# Types the deep media verifier can check beyond placeholder comparison:
# tables, plotly charts, and graphs lose their content digests to
# re-serialization, and batched image placeholders never carried per-file
# digests at all.
DEEP_VERIFIABLE_MEDIA_TYPES = {
    "table-file",
    "incremental-table-file",
    "plotly-file",
    "graph-file",
    "images/separated",
    # The molecule batch carries no nested placeholders (just filenames), so
    # unlike the other file batches its bytes are never digest-compared by the
    # baseline placeholder check.
    "molecule",
}
# Autogenerated per-figure identifiers that differ across a correct relog.
_CHART_VOLATILE_KEYS = {"uid"}
# wandb.sdk.data_types.trace_tree.Span dataclass fields, used to reconstruct
# the root span from its exported `root_span_dumps` JSON.
_TRACE_TREE_SPAN_FIELDS = (
    "span_id",
    "name",
    "start_time_ms",
    "end_time_ms",
    "status_code",
    "status_message",
    "attributes",
    "results",
    "child_spans",
    "span_kind",
)
# Cap per-table cell mismatch reports so one wrong column in a huge table does
# not flood the verification report.
_DEEP_CELL_MISMATCH_LIMIT = 10


def is_media_placeholder(value: Any) -> bool:
    return isinstance(value, dict) and value.get("_type") in MEDIA_TYPES


def collect_media_paths(value: Any) -> set[str]:
    """Collect every run-file path referenced by media placeholders.

    Walks nested dicts/lists so batched image `filenames`, mask/box overlay
    paths, and media nested inside user dict keys are all found.
    """
    paths: set[str] = set()
    _collect_media_paths(value, paths)
    return paths


def _collect_media_paths(value: Any, paths: set[str]) -> None:
    if isinstance(value, dict):
        for key, val in value.items():
            if key in {"path", "filenames", "previous_increments_paths"}:
                candidates = val if isinstance(val, list) else [val]
                for candidate in candidates:
                    if isinstance(candidate, str) and candidate.startswith(
                        _MEDIA_PATH_PREFIX
                    ):
                        paths.add(candidate)
            _collect_media_paths(val, paths)
    elif isinstance(value, list):
        for item in value:
            _collect_media_paths(item, paths)


def download_run_media_files(
    run: Any,
    paths: list[str],
    files_root: Path,
    *,
    stop_on_server_pressure: bool = False,
    workers: int = DEFAULT_MEDIA_WORKERS,
) -> list[dict[str, Any]]:
    """Download run files into ``files_root``, one manifest entry per path.

    A failed download is recorded (not raised) so one missing media file does
    not abort the run export; import falls back to the raw placeholder for it.
    A path that would escape ``files_root`` is refused the same way, so a
    hostile source placeholder degrades to that same fallback instead of
    writing outside the bundle.

    The SDK joins its download root with the file name *the server returned*
    rather than the one requested (``wandb/apis/public/files.py``), so the
    resolved handle is validated too, not just the requested path.
    """
    files_root.mkdir(parents=True, exist_ok=True)

    # One paginated run.files() listing resolves every path's handle up front,
    # replacing the per-path GraphQL query run.file() would issue. Paths the
    # listing misses fall back to a per-path query inside the worker, which
    # also keeps fakes that only implement run.file() working. A listing
    # failure degrades to per-path lookups rather than failing every entry.
    handles: dict[str, Any] = {}
    try:
        files_method = getattr(run, "files", None)
        if callable(files_method):
            for f in files_method():
                name = getattr(f, "name", None)
                if name:
                    handles[str(name)] = f
    except Exception as exc:
        if (
            stop_on_server_pressure
            and server_pressure_from_exception(exc) is not None
        ):
            raise

    def _download(path: str) -> dict[str, Any]:
        entry: dict[str, Any] = {"path": path}
        try:
            safe_relpath(path, kind="media path")
            handle = handles.get(path)
            if handle is None:
                handle = run.file(path)
            safe_relpath(
                str(getattr(handle, "name", None) or path), kind="media file name"
            )
            handle.download(root=str(files_root), replace=True)
            local = assert_within(files_root, files_root / path, kind="media file")
            entry["status"] = "downloaded"
            entry["size"] = local.stat().st_size
            entry["sha256"] = _file_sha256(local)
        except Exception as exc:
            if (
                stop_on_server_pressure
                and server_pressure_from_exception(exc) is not None
            ):
                raise
            entry["status"] = "error"
            entry["error_type"] = type(exc).__name__
            entry["message"] = scrub_secrets(str(exc))
        return entry

    if len(paths) <= 1 or workers <= 1:
        return [_download(path) for path in paths]

    # Entries keep the caller's path order regardless of completion order.
    results: list[dict[str, Any] | None] = [None] * len(paths)
    with ThreadPoolExecutor(max_workers=min(workers, len(paths))) as pool:
        future_index = {pool.submit(_download, path): i for i, path in enumerate(paths)}
        for future in as_completed(future_index):
            results[future_index[future]] = future.result()
    return [entry for entry in results if entry is not None]


class IncrementalTableReplay:
    """Per-run state for replaying incremental tables in their native log mode.

    Importing replays history rows in step order through a live wandb run, which
    is exactly how incremental tables are produced in the first place: one
    ``wandb.Table(log_mode="INCREMENTAL")`` instance per series, appended to
    and re-logged at each step. This class holds that live instance per series
    so ``rebuild_media_values`` can return the *same* object for every
    increment of a key, making the SDK emit real increments in the target —
    the target then mirrors the source's log mode and increment-per-step
    structure instead of a flattened immutable table.

    A series that cannot be replayed cleanly (missing increment bytes,
    restarted increment numbering, underivable series identity) is marked
    broken and every occurrence falls back to materialization; ``fallbacks``
    records the materialized occurrences for the import warning.
    """

    def __init__(self) -> None:
        self._tables: dict[tuple[str, str], Any] = {}
        self._next_increment: dict[tuple[str, str], int] = {}
        self._broken: set[tuple[str, str]] = set()
        self.fallbacks: list[str] = []

    def replay(self, value: dict[str, Any], files_root: Path) -> Any | None:
        import wandb

        series = _incremental_series_key(value)
        increment = value.get("increment_num")
        if series is None or not isinstance(increment, int) or series in self._broken:
            return None
        start = self._next_increment.get(series, 0)
        if increment < start:
            # Increment numbers went backwards: the source restarted the
            # series under the same key. Appending into the existing live
            # table would duplicate rows, so degrade to materialization.
            self._broken.add(series)
            return None
        # Catch up any increments between the last replayed one and this one,
        # so a history row that was not exported cannot silently drop rows.
        try:
            deltas = [
                _read_increment_payload(files_root, number, value)
                for number in range(start, increment + 1)
            ]
        except _MissingIncrementError:
            self._broken.add(series)
            return None
        table = self._tables.get(series)
        if table is None:
            columns = next(
                (
                    payload.get("columns")
                    for payload in deltas
                    if payload.get("columns")
                ),
                None,
            )
            if columns is None:
                self._broken.add(series)
                return None
            table = wandb.Table(columns=columns, log_mode="INCREMENTAL")
            self._tables[series] = table
        for payload in deltas:
            for row in payload.get("data") or []:
                table.add_data(*row)
        self._next_increment[series] = increment + 1
        return table


def _incremental_series_key(value: dict[str, Any]) -> tuple[str, str] | None:
    """Identify an increment's series by its run-file naming.

    Increment files are named ``<key>_<increment>_<hash>.table.json``, so
    stripping the increment-specific suffix leaves a prefix that is stable
    across the series and distinct per history key within the directory.
    """
    own_path = value.get("path")
    increment = value.get("increment_num")
    if not isinstance(own_path, str) or not isinstance(increment, int):
        return None
    local = Path(own_path)
    prefix, sep, _ = local.name.rpartition(f"_{increment}_")
    if not sep:
        return None
    return (str(local.parent), prefix)


class _MissingIncrementError(Exception):
    pass


def _read_increment_payload(
    files_root: Path, number: int, value: dict[str, Any]
) -> dict[str, Any]:
    """Read one increment's delta rows from the bundle, by increment number."""
    previous = value.get("previous_increments_paths") or []
    candidate = previous[number] if number < len(previous) else value.get("path")
    local = _local_media_file(files_root, candidate) or _increment_file_for_number(
        files_root, number, value
    )
    if local is None:
        raise _MissingIncrementError(str(candidate))
    return json.loads(local.read_text())


def rebuild_media_values(
    value: Any,
    files_root: Path,
    incremental: IncrementalTableReplay | None = None,
    overlay_singletons: dict[str, Any] | None = None,
    degraded_overlays: list[str] | None = None,
) -> tuple[Any, list[str]]:
    """Replace media placeholder dicts with real ``wandb`` media objects.

    ``incremental`` carries per-run replay state for incremental tables: when
    provided, incremental-table placeholders are replayed in their native
    INCREMENTAL log mode (the same live table instance is returned for every
    increment of a series); when omitted — or when a series cannot be replayed
    cleanly — the increments are materialized into one regular immutable table.

    ``overlay_singletons`` carries the source run's ``mask/class_labels`` and
    ``bounding_box/class_labels`` config singletons so image mask/box overlays
    rebuilt from the bundle recover their class names.

    ``degraded_overlays``, when given, collects a label for every image
    mask/box overlay that could not be rebuilt (bytes missing from the bundle
    or unreadable). The image itself is still rebuilt and re-logged without
    that overlay — an image without its overlay is what the source showed a
    user who lost the overlay file, whereas a dead placeholder loses the image
    too — so these are reported separately from ``unresolved``.

    Returns the converted value plus a list of placeholders that could not be
    rebuilt (unknown type or missing local bytes); those keep their raw dict so
    importing degrades to today's behavior instead of failing.
    """
    unresolved: list[str] = []
    converted = _rebuild(
        value, files_root, unresolved, incremental, overlay_singletons, degraded_overlays
    )
    return converted, unresolved


def _rebuild(
    value: Any,
    files_root: Path,
    unresolved: list[str],
    incremental: IncrementalTableReplay | None = None,
    overlay_singletons: dict[str, Any] | None = None,
    degraded: list[str] | None = None,
    parent_key: str | None = None,
) -> Any:
    if isinstance(value, dict):
        if is_media_placeholder(value):
            rebuilt = _rebuild_placeholder(
                value, files_root, incremental, overlay_singletons, degraded, parent_key=parent_key
            )
            if rebuilt is None:
                unresolved.append(_placeholder_label(value))
                return value
            return rebuilt
        return {
            key: _rebuild(
                val, files_root, unresolved, incremental, overlay_singletons, degraded, parent_key=str(key)
            )
            for key, val in value.items()
        }
    if isinstance(value, list):
        return [
            _rebuild(item, files_root, unresolved, incremental, overlay_singletons, degraded, parent_key=parent_key)
            for item in value
        ]
    return value


def _placeholder_label(value: dict[str, Any]) -> str:
    path = value.get("path")
    media_type = value.get("_type", "unknown")
    return f"{media_type}:{path}" if isinstance(path, str) else str(media_type)


def _coerce_class_label_keys(labels: dict[Any, Any]) -> dict[Any, Any]:
    """Turn JSON-stringified class ids back into ints.

    Class ids are ints when a user logs them, but they travel through JSON
    (the ``.boxes2D.json`` run file and the ``_wandb`` config singletons) and
    come back as strings. ``BoundingBoxes2D.validate`` rejects non-numeric
    keys, so without this coercion every bounding-box image would fail to
    rebuild. Keys that are not integer literals are left as-is.
    """
    coerced: dict[Any, Any] = {}
    for key, name in labels.items():
        if isinstance(key, str):
            try:
                key = int(key)
            except ValueError:
                pass
        coerced[key] = name
    return coerced


def _find_class_labels(
    key: str,
    singleton_type: str,
    overlay_singletons: dict[str, Any] | None,
    parent_key: str | None = None,
) -> dict[Any, str] | None:
    """Class labels for an overlay sub-key from the source run's config singletons.

    Singleton keys are ``<history-key>_wandb_delimeter_<overlay-key>``.
    When ``parent_key`` is given, an exact match is checked first. Otherwise,
    or on fallback, this matches on the overlay-key suffix.
    When more than one media key carries an overlay with this sub-key *and*
    they disagree on the labels, the choice would be a guess, so nothing is
    returned and the SDK's own defaults apply rather than a wrong class map.
    """
    if not overlay_singletons or singleton_type not in overlay_singletons:
        return None
    type_singletons = overlay_singletons[singleton_type]
    if not isinstance(type_singletons, dict):
        return None

    if parent_key is not None:
        exact_delimeter_key = f"{parent_key}_wandb_delimeter_{key}"
        if exact_delimeter_key in type_singletons:
            s_entry = type_singletons[exact_delimeter_key]
            val = (
                s_entry.get("value")
                if isinstance(s_entry, dict) and "value" in s_entry
                else s_entry
            )
            if isinstance(val, dict):
                return _coerce_class_label_keys(val)

    suffix = f"_wandb_delimeter_{key}"
    candidates: list[dict[Any, Any]] = []
    for s_key, s_entry in type_singletons.items():
        if s_key == key or s_key.endswith(suffix):
            val = (
                s_entry.get("value")
                if isinstance(s_entry, dict) and "value" in s_entry
                else s_entry
            )
            if isinstance(val, dict):
                candidates.append(_coerce_class_label_keys(val))
    if not candidates:
        return None
    first = candidates[0]
    if any(candidate != first for candidate in candidates[1:]):
        return None
    return first


def _rebuild_masks(
    masks_dict: Any,
    files_root: Path,
    overlay_singletons: dict[str, Any] | None = None,
    degraded: list[str] | None = None,
    class_labels_from_classes: dict[Any, str] | None = None,
    parent_key: str | None = None,
) -> dict[str, Any] | None:
    """Rebuild an image's ``masks`` dict as ``ImageMask`` objects.

    An overlay whose bytes are missing or unreadable is dropped and recorded in
    ``degraded``; the caller still logs the image with whatever overlays did
    rebuild. Returns ``None`` when nothing rebuilt.
    """
    if not isinstance(masks_dict, dict) or not masks_dict:
        return None
    from wandb.data_types import ImageMask

    rebuilt_masks: dict[str, Any] = {}
    for key, mask_info in masks_dict.items():
        if not isinstance(mask_info, dict):
            continue
        mask_path = mask_info.get("path")
        if not isinstance(mask_path, str):
            continue
        local_mask = _local_media_file(files_root, mask_path)
        if local_mask is None:
            _note_degraded(degraded, "mask", key, mask_path, "no local bytes")
            continue
        mask_val: dict[str, Any] = {"path": str(local_mask)}
        class_labels = mask_info.get("class_labels")
        if isinstance(class_labels, dict):
            class_labels = _coerce_class_label_keys(class_labels)
        elif class_labels_from_classes:
            class_labels = _coerce_class_label_keys(class_labels_from_classes)
        else:
            class_labels = _find_class_labels(
                str(key), "mask/class_labels", overlay_singletons, parent_key=parent_key
            )
        if isinstance(class_labels, dict):
            mask_val["class_labels"] = class_labels
        else:
            try:
                from PIL import Image
                import numpy as np

                with Image.open(local_mask) as mask_img:
                    mask_arr = np.array(mask_img)
                    unique_ids = np.unique(mask_arr).astype(int).tolist()
                    mask_val["class_labels"] = {int(c): f"class_{c}" for c in unique_ids}
            except Exception:
                pass
        try:
            mask_obj = ImageMask(mask_val, key=str(key))
            if "class_labels" in mask_val:
                # ImageMask(path=...) skips the class-label bookkeeping its
                # array constructor does; set it so bind_to_run publishes the
                # mask/class_labels singleton the UI toggles need.
                mask_obj._val = mask_val
                mask_obj._key = str(key)
            rebuilt_masks[str(key)] = mask_obj
        except Exception as exc:
            _note_degraded(degraded, "mask", key, mask_path, describe_exception(exc))
    return rebuilt_masks or None


def _rebuild_boxes(
    boxes_dict: Any,
    files_root: Path,
    overlay_singletons: dict[str, Any] | None = None,
    degraded: list[str] | None = None,
    class_labels_from_classes: dict[Any, str] | None = None,
    parent_key: str | None = None,
) -> dict[str, Any] | None:
    """Rebuild an image's ``boxes`` dict as ``BoundingBoxes2D`` objects.

    The ``.boxes2D.json`` run file holds ``{"box_data": [...], "class_labels":
    {...}}`` with class ids stringified by JSON; they are coerced back to ints
    because the SDK validator rejects string keys. Table cells may store box
    data directly as a list of box dicts. A box set whose bytes are missing or
    unreadable is dropped and recorded in ``degraded``; the caller still logs
    the image. Returns ``None`` when nothing rebuilt.

    The SDK re-serializes the value it is given into the target's box file,
    and ``verify-runs`` byte-verifies that file (its sha256/size are kept for
    comparison). So a file-backed value is handed to the SDK exactly as the
    source file had it: labels recovered from anywhere else (the placeholder,
    a ``classes`` set, or the config singletons) are attached to the object
    after construction, which still publishes them as the singleton the UI
    reads, without changing the file bytes.
    """
    if not isinstance(boxes_dict, dict) or not boxes_dict:
        return None
    from wandb.data_types import BoundingBoxes2D

    rebuilt_boxes: dict[str, Any] = {}
    for key, box_info in boxes_dict.items():
        box_val: dict[str, Any] | None = None
        box_path: str | None = None
        if isinstance(box_info, dict):
            box_path = box_info.get("path")
            if isinstance(box_path, str):
                local_box = _local_media_file(files_root, box_path)
                if local_box is None:
                    _note_degraded(degraded, "boxes", key, box_path, "no local bytes")
                    continue
                try:
                    loaded = json.loads(local_box.read_text())
                except Exception as exc:
                    _note_degraded(degraded, "boxes", key, box_path, describe_exception(exc))
                    continue
                if isinstance(loaded, list):
                    box_val = {"box_data": loaded}
                elif isinstance(loaded, dict):
                    box_val = (
                        dict(loaded)
                        if "box_data" in loaded
                        else {"box_data": loaded.get("boxes", [])}
                    )
            elif "box_data" in box_info:
                box_val = dict(box_info)
            elif "boxes" in box_info:
                box_val = {"box_data": box_info["boxes"]}
        elif isinstance(box_info, list):
            box_val = {"box_data": box_info}
        else:
            continue

        if box_val is None or "box_data" not in box_val:
            _note_degraded(degraded, "boxes", key, box_path, "no box_data")
            continue
        class_labels = box_val.get("class_labels")
        recovered_labels: dict[Any, str] | None = None
        if isinstance(class_labels, dict):
            box_val["class_labels"] = _coerce_class_label_keys(class_labels)
        else:
            box_val.pop("class_labels", None)
            if isinstance(box_info, dict) and isinstance(box_info.get("class_labels"), dict):
                recovered_labels = _coerce_class_label_keys(box_info["class_labels"])
            elif class_labels_from_classes:
                recovered_labels = _coerce_class_label_keys(class_labels_from_classes)
            else:
                recovered_labels = _find_class_labels(
                    str(key), "bounding_box/class_labels", overlay_singletons, parent_key=parent_key
                )
            if isinstance(recovered_labels, dict) and box_path is None:
                # No source file to stay byte-identical to (a table cell's
                # inline box list): the labels can travel in the value.
                box_val["class_labels"] = recovered_labels
                recovered_labels = None
        try:
            box_obj = BoundingBoxes2D(box_val, key=str(key))
        except Exception as exc:
            _note_degraded(degraded, "boxes", key, box_path, describe_exception(exc))
            continue
        if isinstance(recovered_labels, dict):
            # File-backed value: the SDK has already written the target file
            # from ``box_val`` (byte-identical to the source), so attach the
            # labels here; bind_to_run publishes ``_class_labels`` as the
            # bounding_box/class_labels singleton.
            box_obj._class_labels = recovered_labels
        rebuilt_boxes[str(key)] = box_obj
    return rebuilt_boxes or None


def _note_degraded(
    degraded: list[str] | None, kind: str, key: Any, path: Any, reason: str
) -> None:
    if degraded is not None:
        where = f":{path}" if isinstance(path, str) else ""
        degraded.append(f"{kind}[{key}]{where} ({reason})")


def _rebuild_classes(
    classes_val: Any,
    files_root: Path,
) -> Any:
    """Rebuild a ``wandb.Classes`` object from a placeholder or class set."""
    if classes_val is None:
        return None
    from wandb.data_types import Classes

    if isinstance(classes_val, Classes):
        return classes_val

    if isinstance(classes_val, dict):
        if "path" in classes_val:
            local = _local_media_file(files_root, classes_val["path"])
            if local is not None and local.exists():
                try:
                    loaded = json.loads(local.read_text())
                    if isinstance(loaded, dict) and "class_set" in loaded:
                        return Classes(loaded["class_set"])
                    if isinstance(loaded, list):
                        return Classes(loaded)
                except Exception:
                    pass
        if "class_set" in classes_val and isinstance(classes_val["class_set"], list):
            return Classes(classes_val["class_set"])
        if not any(k in classes_val for k in ("type", "path", "digest", "_type")):
            class_set = [{"id": k, "name": str(v)} for k, v in classes_val.items()]
            return Classes(class_set)

    if isinstance(classes_val, list):
        if all(isinstance(x, dict) and "id" in x and "name" in x for x in classes_val):
            return Classes(classes_val)
        if all(isinstance(x, str) for x in classes_val):
            return Classes([{"id": i, "name": x} for i, x in enumerate(classes_val)])

    return None


def _synthesize_classes(
    masks: dict[str, Any] | None,
    boxes: dict[str, Any] | None,
) -> Any:
    """Synthesize a ``wandb.Classes`` object from rebuilt masks and boxes.

    Required when images with overlays are logged as artifact members (e.g. inside
    a ``wandb.Table``); the SDK raises ValueError if ``classes`` is None.
    """
    from wandb.data_types import Classes

    labels: dict[Any, str] = {}
    if boxes:
        for b in boxes.values():
            if hasattr(b, "_class_labels") and isinstance(b._class_labels, dict):
                labels.update(b._class_labels)
    if masks:
        for m in masks.values():
            m_val = getattr(m, "_val", None)
            if isinstance(m_val, dict) and "class_labels" in m_val:
                labels.update(m_val["class_labels"])
    if not labels:
        labels = {0: "class_0"}
    class_set = [{"id": k, "name": str(v)} for k, v in labels.items()]
    try:
        return Classes(class_set)
    except Exception:
        return None


def _image_overlay_kwargs(
    masks_value: Any,
    boxes_value: Any,
    classes_value: Any,
    files_root: Path,
    overlay_singletons: dict[str, Any] | None,
    degraded: list[str] | None,
    parent_key: str | None = None,
) -> dict[str, Any]:
    """``masks``/``boxes``/``classes`` kwargs for ``wandb.Image``, omitting what did not rebuild."""
    kwargs: dict[str, Any] = {}
    classes = _rebuild_classes(classes_value, files_root)
    class_labels_from_classes = None
    if classes is not None and hasattr(classes, "_class_set"):
        class_labels_from_classes = {
            item["id"]: item["name"]
            for item in classes._class_set
            if isinstance(item, dict) and "id" in item and "name" in item
        }
    if masks_value:
        masks = _rebuild_masks(
            masks_value,
            files_root,
            overlay_singletons,
            degraded,
            class_labels_from_classes,
            parent_key=parent_key,
        )
        if masks is not None:
            kwargs["masks"] = masks
    if boxes_value:
        boxes = _rebuild_boxes(
            boxes_value,
            files_root,
            overlay_singletons,
            degraded,
            class_labels_from_classes,
            parent_key=parent_key,
        )
        if boxes is not None:
            kwargs["boxes"] = boxes

    # If classes was not explicitly provided but we have masks or boxes,
    # synthesize classes so that if this image is logged in a Table / Artifact,
    # wandb will not raise "classes must be passed to wandb.Image...".
    if classes is None and ("masks" in kwargs or "boxes" in kwargs):
        classes = _synthesize_classes(kwargs.get("masks"), kwargs.get("boxes"))

    if classes is not None:
        kwargs["classes"] = classes
    return kwargs


def _table_for_import(wandb: Any, columns: Any, data: list[Any]) -> Any:
    """Build a Table that keeps every row the source artifact stored.

    The SDK writes the run_table artifact copy through
    ``Table._to_table_json(Table.MAX_ARTIFACT_ROWS)`` (200k by default), so a
    re-logged table over the cap silently loses rows. Raising the cap before
    construction keeps the relog lossless for sources whose own cap was
    raised; the attribute only ever goes up, never down.
    """
    limit = getattr(
        wandb.Table, "MAX_ARTIFACT_ROWS", SOURCE_TABLE_ARTIFACT_ROW_LIMIT
    )
    if isinstance(data, list) and len(data) > limit:
        wandb.Table.MAX_ARTIFACT_ROWS = len(data)
    return wandb.Table(columns=columns, data=data)


def _rebuild_placeholder(
    value: dict[str, Any],
    files_root: Path,
    incremental: IncrementalTableReplay | None = None,
    overlay_singletons: dict[str, Any] | None = None,
    degraded: list[str] | None = None,
    parent_key: str | None = None,
) -> Any:
    import wandb

    media_type = value["_type"]
    try:
        if media_type == "histogram":
            bins = _histogram_bin_edges(value)
            if bins is None:
                return None
            return wandb.Histogram(
                np_histogram=(list(value["values"]), bins)
            )

        if media_type == "images/separated":
            filenames = value.get("filenames") or []
            captions = value.get("captions") or [None] * len(filenames)
            all_masks = value.get("all_masks") or [None] * len(filenames)
            all_boxes = value.get("all_boxes") or [None] * len(filenames)
            images = []
            for idx, (filename, caption) in enumerate(zip(filenames, captions)):
                local = _local_media_file(files_root, filename)
                if local is None:
                    return None
                kwargs: dict[str, Any] = {"caption": caption}
                kwargs.update(
                    _image_overlay_kwargs(
                        all_masks[idx] if idx < len(all_masks) else None,
                        all_boxes[idx] if idx < len(all_boxes) else None,
                        None,
                        files_root,
                        overlay_singletons,
                        degraded,
                        parent_key=parent_key,
                    )
                )
                images.append(wandb.Image(str(local), **kwargs))
            return images or None

        if media_type == "audio":
            items = value.get("audio") or []
            durations = value.get("durations") or [None] * len(items)
            sample_rates = value.get("sampleRates") or [None] * len(items)
            rebuilt = []
            for item, duration, sample_rate in zip(items, durations, sample_rates):
                audio = (
                    _rebuild_placeholder(
                        item, files_root, overlay_singletons=overlay_singletons, degraded=degraded
                    )
                    if is_media_placeholder(item)
                    else None
                )
                if audio is None:
                    return None
                # A path-built Audio leaves _duration/_sample_rate None (the
                # SDK only computes them from raw arrays), and seq_to_json
                # emits the batch durations/sampleRates from those private
                # attrs. Restore them from the source placeholder so the
                # relogged batch keeps its metadata without re-encoding the
                # byte-identical files.
                audio._duration = duration
                audio._sample_rate = sample_rate
                rebuilt.append(audio)
            return rebuilt or None

        if media_type == "videos":
            items = value.get("videos") or []
            # Nested video-file placeholders do not carry their caption; the
            # batch-level captions list does (or `false` when none is set), so
            # inject each caption before delegating to the single-file rebuild.
            captions = value.get("captions") or [None] * len(items)
            rebuilt = []
            for item, caption in zip(items, captions):
                if not is_media_placeholder(item):
                    return None
                video = _rebuild_placeholder(
                    dict(item, caption=caption),
                    files_root,
                    overlay_singletons=overlay_singletons,
                    degraded=degraded,
                )
                if video is None:
                    return None
                # A path-built Video loses the tensor-derived dimensions the
                # SDK serializes, so restore them from the source placeholder
                # (same pattern as the audio batch's durations/sampleRates).
                if item.get("width") is not None:
                    video._width = item["width"]
                if item.get("height") is not None:
                    video._height = item["height"]
                rebuilt.append(video)
            return rebuilt or None

        if media_type == "html":
            items = value.get("html") or []
            rebuilt = []
            for item in items:
                html = (
                    _rebuild_placeholder(
                        item, files_root, overlay_singletons=overlay_singletons, degraded=degraded
                    )
                    if is_media_placeholder(item)
                    else None
                )
                if html is None:
                    return None
                rebuilt.append(html)
            return rebuilt or None

        if media_type == "object3D":
            # The batch's `filenames` are basenames relative to the media
            # subdir; the full placeholders (with run-file paths) live under
            # `objects`.
            items = value.get("objects") or []
            rebuilt = []
            for item in items:
                obj = (
                    _rebuild_placeholder(
                        item, files_root, overlay_singletons=overlay_singletons, degraded=degraded
                    )
                    if is_media_placeholder(item)
                    else None
                )
                if obj is None:
                    return None
                rebuilt.append(obj)
            return rebuilt or None

        if media_type == "molecule":
            filenames = value.get("filenames") or []
            captions = value.get("captions") or [None] * len(filenames)
            rebuilt = []
            for filename, caption in zip(filenames, captions):
                local = _local_media_file(files_root, filename)
                if local is None:
                    return None
                rebuilt.append(wandb.Molecule(str(local), caption=caption))
            return rebuilt or None

        if media_type == "wb_trace_tree":
            # The placeholder embeds the full content inline as JSON-dumped
            # strings; reconstructing the root Span with the exact field set
            # (nested spans/results stay plain dicts, enums stay their string
            # values) makes WBTraceTree.to_json re-emit identical dumps, so
            # the relogged placeholder matches the source byte-for-byte.
            from wandb.sdk.data_types.trace_tree import Span, WBTraceTree

            root_payload = json.loads(value.get("root_span_dumps") or "null")
            if not isinstance(root_payload, dict):
                return None
            model_dumps = value.get("model_dict_dumps")
            return WBTraceTree(
                root_span=Span(
                    **{key: root_payload.get(key) for key in _TRACE_TREE_SPAN_FIELDS}
                ),
                model_dict=json.loads(model_dumps) if model_dumps else None,
            )

        if media_type == "incremental-table-file":
            if incremental is not None:
                table = incremental.replay(value, files_root)
                if table is not None:
                    return table
            # Materialization fallback (and the only behavior without replay
            # state): the increments are flattened into one regular Table with
            # the full accumulated rows at this step. The final step therefore
            # carries the complete table content.
            accumulated = _accumulate_incremental_table(value, files_root)
            if accumulated is None:
                return None
            if incremental is not None:
                incremental.fallbacks.append(_placeholder_label(value))
            columns, data = accumulated
            return _table_for_import(wandb, columns, data)

        local = _local_media_file(files_root, value.get("path"))
        if local is None:
            return None
        caption = value.get("caption")

        if media_type == "image-file":
            kwargs = {"caption": caption}
            kwargs.update(
                _image_overlay_kwargs(
                    value.get("masks"),
                    value.get("boxes"),
                    value.get("classes"),
                    files_root,
                    overlay_singletons,
                    degraded,
                    parent_key=parent_key,
                )
            )
            return wandb.Image(str(local), **kwargs)
        if media_type == "audio-file":
            return wandb.Audio(str(local), caption=caption)
        if media_type == "video-file":
            return wandb.Video(str(local), caption=caption, format=local.suffix.lstrip("."))
        if media_type == "html-file":
            # inject=False keeps the exported bytes unchanged, so content
            # digests stay comparable across the relog.
            return wandb.Html(str(local), inject=False)
        if media_type == "table-file":
            payload = json.loads(local.read_text())
            data = _rebuild_table_data(
                _restore_table_arrays(payload, files_root),
                files_root, overlay_singletons, degraded,
            )
            if data is None:
                # A media cell's bytes are missing: fall back to the raw
                # placeholder rather than logging a table with holes.
                return None
            return _table_for_import(wandb, payload.get("columns"), data)
        if media_type == "plotly-file":
            import plotly.io

            return wandb.Plotly(plotly.io.from_json(local.read_text()))
        if media_type == "bokeh-file":
            # wandb's Bokeh(path) keeps the original file bytes (it validates
            # the JSON but uploads the file as-is), so the relog stays
            # byte-identical and the placeholder sha256 remains verifiable.
            # wandb accesses bokeh.document without importing the submodule,
            # which breaks on bokeh 3.x; import it explicitly first.
            import bokeh.document  # noqa: F401
            from wandb import data_types

            return data_types.Bokeh(str(local))
        if media_type == "object3D-file":
            return wandb.Object3D(open(local), caption=caption)  # noqa: SIM115 - wandb consumes the handle
        if media_type == "molecule-file":
            return wandb.Molecule(str(local), caption=caption)
        if media_type == "graph-file":
            return _rebuild_graph(local)
    except Exception:
        return None
    # partitioned/joined tables and eval-table need surfaces we do not
    # rebuild yet (see UNREBUILDABLE_MEDIA_TYPES).
    return None


# Sentinel distinguishing "a media cell whose bytes are missing" from a
# legitimate ``None`` cell value, so one unrecoverable cell fails the whole
# table (caller keeps the raw placeholder) instead of silently dropping media.
_CELL_UNRESOLVED = object()


def _restore_table_arrays(
    payload: dict[str, Any], files_root: Path, *, as_lists: bool = False,
) -> list[Any]:
    """Restore cells stored in NPZ sidecars instead of the table's JSON.

    The SDK stores the entire column in the sidecar, even when it caps the
    JSON rows. Restore only those rows; do not invent the missing other cells.
    Invalid/missing sidecars raise so import keeps the unresolved placeholder
    and verification reports the unreadable content, rather than accepting nulls.
    """
    rows = payload.get("data") or []
    columns = payload.get("columns") or []
    type_map = (payload.get("column_types") or {}).get("params", {}).get("type_map", {})

    def array_ref(node: Any) -> dict[str, str] | None:
        if not isinstance(node, dict):
            return None
        params = node.get("params") or {}
        if node.get("wb_type") == "ndarray":
            ref = params.get("serialization_path")
            if ref is not None:
                if not isinstance(ref, dict) or not ref.get("path") or not ref.get("key"):
                    raise ValueError("invalid table array serialization_path")
                return ref
        if node.get("wb_type") == "union":
            for allowed in params.get("allowed_types", []):
                ref = array_ref(allowed)
                if ref is not None:
                    return ref
        return None

    restored = None
    for index, column in enumerate(columns):
        ref = array_ref(type_map.get(str(column)))
        if ref is None:
            continue
        import numpy as np

        local = safe_join(files_root, ref["path"], kind="table array sidecar")
        # Never unpickle untrusted object arrays.
        with np.load(local, allow_pickle=False) as archive:
            values = archive[ref["key"]]
        if len(values) < len(rows):
            raise ValueError(f"table array column {column!r} has fewer values than rows")
        if restored is None:
            restored = [list(row) for row in rows]
        for row_index, row in enumerate(restored):
            value = values[row_index]
            row[index] = value.tolist() if as_lists else value
    return restored if restored is not None else rows


def _rebuild_table_data(
    rows: Any,
    files_root: Path,
    overlay_singletons: dict[str, Any] | None = None,
    degraded: list[str] | None = None,
) -> list[Any] | None:
    """Rebuild table rows, turning media placeholder cells into media objects.

    A ``wandb.Table`` with an image (or other media) column stores its media in
    the run's ``run_table`` artifact, not the run file — the run-file copy
    degrades every media cell to its class-name string (for example ``"Image"``)
    and drops ``column_types``. Export stages the artifact's full ``table.json``
    (whose cells are real ``image-file`` placeholders) plus the referenced media
    bytes (see :func:`stage_table_artifact_media`), so a cell here can be a
    media placeholder that rebuilds exactly like a top-level one.

    Returns ``None`` if any media cell's bytes are missing, so the caller falls
    back to the raw placeholder instead of logging a table with holes. A table
    of plain scalar cells rebuilds to identical rows, so non-media tables are
    unaffected.
    """
    if not isinstance(rows, list):
        return rows
    rebuilt_rows: list[Any] = []
    for row in rows:
        if not isinstance(row, list):
            rebuilt_rows.append(row)
            continue
        rebuilt_cells: list[Any] = []
        for cell in row:
            rebuilt = _rebuild_table_cell(cell, files_root, overlay_singletons, degraded)
            if rebuilt is _CELL_UNRESOLVED:
                return None
            rebuilt_cells.append(rebuilt)
        rebuilt_rows.append(rebuilt_cells)
    return rebuilt_rows


def _rebuild_table_cell(
    cell: Any,
    files_root: Path,
    overlay_singletons: dict[str, Any] | None = None,
    degraded: list[str] | None = None,
) -> Any:
    """Rebuild one table cell; returns ``_CELL_UNRESOLVED`` if media is missing."""
    if is_media_placeholder(cell):
        rebuilt = _rebuild_placeholder(
            cell, files_root, overlay_singletons=overlay_singletons, degraded=degraded
        )
        return rebuilt if rebuilt is not None else _CELL_UNRESOLVED
    if isinstance(cell, list):
        rebuilt_items: list[Any] = []
        for item in cell:
            rebuilt = _rebuild_table_cell(item, files_root, overlay_singletons, degraded)
            if rebuilt is _CELL_UNRESOLVED:
                return _CELL_UNRESOLVED
            rebuilt_items.append(rebuilt)
        return rebuilt_items
    return cell


def _run_table_key(
    artifact_name: str | None,
    run_id: str | None,
    table_placeholders: dict[str, str] | None = None,
) -> str | None:
    """The history/summary key a ``run_table`` artifact backs, or ``None``.

    W&B names these artifacts ``run-<run-id>-<key>``; the key is what the table
    was logged under. When keys contain special characters (e.g. slashes or spaces),
    the SDK sanitizes the collection name via ``sanitize_artifact_name``, which
    appends a CRC-based suffix. This checks exact match first, then sanitized match
    against known ``table_placeholders``.
    """
    if not artifact_name or not run_id:
        return None
    name = artifact_name.split(":", 1)[0]
    prefix = f"run-{run_id}-"
    if not name.startswith(prefix):
        return None
    candidate = name[len(prefix):]
    if table_placeholders is None or candidate in table_placeholders:
        return candidate or None
    try:
        from wandb.sdk.artifacts._internal_artifact import sanitize_artifact_name
    except Exception:
        sanitize_artifact_name = None  # type: ignore[assignment]
    if sanitize_artifact_name is not None:
        for key in table_placeholders:
            try:
                if name == sanitize_artifact_name(f"run-{run_id}-{key}"):
                    return key
            except Exception:
                continue
    return candidate or None


def _artifact_manifest_paths(artifact: Any) -> list[str]:
    try:
        return list(artifact.manifest.entries)
    except Exception:
        return []


def _artifact_table_json(root: Path) -> Path | None:
    candidates = sorted(root.rglob("*.table.json"))
    return candidates[0] if candidates else None


def _artifact_version_index(artifact: Any) -> int | None:
    """Extract integer version number (e.g. 0 from 'v0') from an artifact."""
    ver = getattr(artifact, "version", None)
    if isinstance(ver, str) and ver.startswith("v") and ver[1:].isdigit():
        return int(ver[1:])
    name = getattr(artifact, "name", None)
    if isinstance(name, str) and ":" in name:
        tag = name.split(":")[-1]
        if tag.startswith("v") and tag[1:].isdigit():
            return int(tag[1:])
    return None


CLIENT_ARTIFACT_REF = "wandb-client-artifact://"

_CLIENT_ARTIFACT_ID = re.compile(r"[A-Za-z0-9_-]+")


def client_id_from_ref(ref: Any) -> str | None:
    """The client ID a ``wandb-client-artifact://<id>/...`` URI names.

    ``None`` for other schemes and for a first path segment that is not a
    bare client ID (for example an ``id:alias`` form).
    """
    if not isinstance(ref, str) or not ref.startswith(CLIENT_ARTIFACT_REF):
        return None
    segment = ref[len(CLIENT_ARTIFACT_REF) :].split("/", 1)[0]
    return segment if _CLIENT_ARTIFACT_ID.fullmatch(segment) else None


_TABLE_REF_BY_CLIENT_ID = """
query TableArtifactByClientID($id: ID!) {
  clientIDMapping(clientID: $id) {
    entry { __typename ... on Artifact {
      versionIndex artifactType { name }
      artifactSequence { name project { name entityName } } } }
  }
}
"""


def _table_ref_gql(query: str, variables: dict[str, Any]) -> dict[str, Any]:
    """One table-reference read using the active source or target credentials."""
    from wandb_migrate.registry import _gql

    return _gql(query, variables)


def _resolve_table_artifact_ref(ref: str) -> str | None:
    """Placeholder ``artifact_path`` -> ``entity/project/sequence:vN``.

    ``None`` for unrecognized schemes, unresolved client IDs, non-``run_table``
    or incomplete entries; GraphQL errors propagate so the caller can separate
    server pressure (re-raise) from ordinary failures (leave the copy).
    """
    client_id = client_id_from_ref(ref)
    if client_id is None:
        return None
    data = _table_ref_gql(_TABLE_REF_BY_CLIENT_ID, {"id": client_id})
    entry = ((data.get("clientIDMapping") or {}).get("entry")) or {}
    if (entry.get("artifactType") or {}).get("name") != "run_table":
        return None
    sequence = entry.get("artifactSequence") or {}
    project = sequence.get("project") or {}
    version_index = entry.get("versionIndex")
    if not (
        sequence.get("name")
        and project.get("entityName")
        and project.get("name")
        and version_index is not None
    ):
        return None
    return (
        f"{project['entityName']}/{project['name']}/"
        f"{sequence['name']}:v{version_index}"
    )


def stage_table_artifact_media(
    run: Any,
    table_placeholders: dict[str, Any],
    files_root: Path,
    *,
    stop_on_server_pressure: bool = False,
    workers: int = DEFAULT_MEDIA_WORKERS,
    table_artifact_refs: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Stage the full content of media-column tables from their run_table artifacts.

    For each history/summary ``table-file`` placeholder whose backing
    ``run_table`` artifact (``run-<id>-<key>``) embeds media — or whose run-file
    copy is missing/unreadable or sits at the SDK's ``Table.MAX_ROWS`` cap and
    may be truncated — this downloads the artifact's full ``.table.json`` over
    the degraded run-file copy already staged by
    :func:`download_run_media_files`, and stages the artifact's referenced
    media bytes (``media/...``) alongside it.

    ``table_placeholders`` maps a top-level history/summary key to the run-file
    ``path`` (or list of paths across steps) its ``table-file`` placeholder uses.
    ``table_artifact_refs`` maps each run-file path to the placeholder's
    ``artifact_path``, which names the exact version that produced it —
    needed once deduped logs leave fewer versions than paths. An unresolved
    plain table keeps its run-file copy (``skipped``); candidates embedding
    media still stage positionally, later wins.
    Returns manifest entries for the staged files (empty when there is nothing to stage).
    A per-table failure is recorded as an ``error`` entry and skipped, never raised,
    so one unrecoverable table does not abort the run export.
    """
    entries: list[dict[str, Any]] = []
    if not table_placeholders:
        return entries
    try:
        logged = list(run.logged_artifacts())
    except Exception as exc:
        if (
            stop_on_server_pressure
            and server_pressure_from_exception(exc) is not None
        ):
            raise
        return entries
    run_id = getattr(run, "id", None)
    jobs: list[tuple[Any, str]] = []
    for artifact in logged:
        if getattr(artifact, "type", None) != "run_table":
            continue
        key = _run_table_key(getattr(artifact, "name", None), run_id, table_placeholders)
        if key is None or key not in table_placeholders:
            continue
        raw_paths = table_placeholders[key]
        paths = [raw_paths] if isinstance(raw_paths, str) else list(raw_paths)
        if not paths:
            continue
        ver_idx = _artifact_version_index(artifact)
        if ver_idx is not None and ver_idx < len(paths):
            placeholder_path = paths[ver_idx]
        elif ver_idx is not None and ver_idx >= len(paths):
            placeholder_path = paths[-1]
        else:
            placeholder_path = paths[0]
        jobs.append((artifact, placeholder_path))

    def _stage_group(path: str) -> list[dict[str, Any]]:
        def _error_entry(exc: Exception) -> dict[str, Any]:
            return {
                "path": path,
                "status": "error",
                "error_type": type(exc).__name__,
                "message": scrub_secrets(str(exc)),
                "source": "run_table_artifact",
            }

        try:
            # Decide once per path, from the ORIGINAL run-file copy, before any
            # candidate in this group can overwrite it.
            media_jobs = [
                artifact
                for artifact, _ in groups[path]
                if any(
                    p.startswith("media/")
                    for p in _artifact_manifest_paths(artifact)
                )
            ]
            if not (
                _run_file_table_may_be_truncated(files_root, path) or media_jobs
            ):
                return []
            # The ref names the exact version that produced this path.
            ref = (table_artifact_refs or {}).get(path)
            if ref is not None:
                try:
                    qualified = _resolve_table_artifact_ref(ref)
                    if qualified is not None:
                        from wandb_migrate.source_reads import default_wandb_api

                        artifact = default_wandb_api().artifact(qualified)
                        return _stage_one_table_artifact(
                            artifact, path, files_root, record_rows=True
                        )
                except Exception as exc:
                    if (
                        stop_on_server_pressure
                        and server_pressure_from_exception(exc) is not None
                    ):
                        raise
            # Fallback: media candidates stage positionally (later wins, as on
            # main). A plain table cannot be matched with confidence — leave
            # the run-file copy rather than overlay a possibly wrong version.
            staged: list[dict[str, Any]] = []
            for artifact in media_jobs:
                try:
                    staged.extend(
                        _stage_one_table_artifact(
                            artifact, path, files_root, record_rows=False
                        )
                    )
                except Exception as exc:
                    if (
                        stop_on_server_pressure
                        and server_pressure_from_exception(exc) is not None
                    ):
                        raise
                    staged.append(_error_entry(exc))
            if staged:
                return staged
            return [
                {
                    "path": path,
                    "status": "skipped",
                    "reason": "table_artifact_unresolved",
                    "source": "run_table_artifact",
                }
            ]
        except Exception as exc:
            if (
                stop_on_server_pressure
                and server_pressure_from_exception(exc) is not None
            ):
                raise
            return [_error_entry(exc)]

    # Jobs sharing a placeholder_path write the same destination, so they run
    # serially inside one group in logged-artifact order — the same later-wins
    # outcome the serial loop produced. Distinct destinations still run in
    # parallel, and grouped order is preserved for a deterministic manifest.
    groups: dict[str, list[tuple[Any, str]]] = {}
    group_order: list[str] = []
    for job in jobs:
        path = job[1]
        if path not in groups:
            groups[path] = []
            group_order.append(path)
        groups[path].append(job)
    # A ref-owned path with no positional candidate still gets a group so its
    # run-file check runs in the pool; the ref is then its only route.
    for path in table_artifact_refs or {}:
        if path not in groups:
            groups[path] = []
            group_order.append(path)

    if len(group_order) <= 1 or workers <= 1:
        for path in group_order:
            entries.extend(_stage_group(path))
        return entries

    # Group outputs keep the logged_artifacts order regardless of completion order.
    results: list[list[dict[str, Any]] | None] = [None] * len(group_order)
    with ThreadPoolExecutor(max_workers=min(workers, len(group_order))) as pool:
        future_index = {
            pool.submit(_stage_group, path): i for i, path in enumerate(group_order)
        }
        for future in as_completed(future_index):
            results[future_index[future]] = future.result()
    for job_entries in results:
        if job_entries:
            entries.extend(job_entries)
    return entries


def _run_file_table_may_be_truncated(files_root: Path, placeholder_path: str) -> bool:
    """True when the run-file table copy may have lost rows to the SDK cap.

    The SDK writes run-file table JSON through ``_to_table_json``, which cuts
    ``data`` to ``Table.MAX_ROWS`` (10,000); the ``run_table`` artifact keeps
    the full table. A copy at/above the cap, missing, or unreadable is suspect;
    a copy below the cap is complete.
    """
    import wandb

    try:
        payload = json.loads((files_root / placeholder_path).read_text())
    except (OSError, ValueError):
        return True
    if not isinstance(payload, dict):
        return True
    data = payload.get("data")
    if not isinstance(data, list):
        return True
    return len(data) >= wandb.Table.MAX_ROWS


def _keeps_run_file_table_copy(
    *,
    record_rows: bool,
    has_media: bool,
    run_rows: int | None,
    artifact_rows: int | None,
    artifact_is_capped: bool,
) -> bool:
    """Whether staging keeps the run-file table copy over the artifact's.

    Mirrored by tests/live/parity.py's oracle — keep both in sync.
    """
    if not (record_rows and not has_media):
        return False
    if run_rows is None or artifact_rows is None:
        return False
    # A cap-shaped artifact is known-truncated, so a strictly longer run-file
    # copy holds rows it provably lost. Ties go to the artifact.
    return artifact_is_capped and run_rows > artifact_rows


def _stage_one_table_artifact(
    artifact: Any,
    placeholder_path: str,
    files_root: Path,
    record_rows: bool,
) -> list[dict[str, Any]]:
    safe_relpath(placeholder_path, kind="table media path")
    files_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(files_root)) as tmp:
        download_root = Path(artifact.download(root=tmp))
        table_src = _artifact_table_json(download_root)
        if table_src is None:
            raise FileNotFoundError("no .table.json entry in run_table artifact")
        entries: list[dict[str, Any]] = []
        # The full table.json replaces the degraded run-file copy at the exact
        # path the placeholder references, so import reads it unchanged.
        dest = assert_within(
            files_root, files_root / placeholder_path, kind="table media file"
        )
        dest.parent.mkdir(parents=True, exist_ok=True)
        run_rows = _table_json_rows(dest)
        artifact_rows = _table_json_rows(table_src)
        has_media = any(
            p.startswith("media/")
            for p in _artifact_manifest_paths(artifact)
        )
        artifact_is_capped = (
            artifact_rows is not None
            and artifact_rows >= SOURCE_TABLE_ARTIFACT_ROW_LIMIT
        )
        # Only an exact ref match on a table without media columns may keep
        # the run-file copy — see _keeps_run_file_table_copy. Media tables
        # always stage the artifact (its media references rebuild while the
        # run file's class-name strings cannot), and positional overlays are
        # unconditional because `dest` is not necessarily the original copy.
        keep_run_copy = _keeps_run_file_table_copy(
            record_rows=record_rows,
            has_media=has_media,
            run_rows=run_rows,
            artifact_rows=artifact_rows,
            artifact_is_capped=artifact_is_capped,
        )
        if not keep_run_copy:
            # Validate sidecars before replacing a usable run-file copy.
            _restore_table_arrays(json.loads(table_src.read_text()), download_root)
            shutil.copyfile(table_src, dest)
        table_entry = _staged_entry(placeholder_path, dest)
        # The row count the kept source copy actually stored (its table.json
        # may already have been cut at the SDK's MAX_ARTIFACT_ROWS cap, in
        # which case the placeholder's logged nrows overstates reality). Only
        # ref-resolved matches earn the waiver — never positional fallbacks —
        # and not when the staged copy provably dropped rows a longer run file
        # held (media tables). Serialized arrays were validated before staging.
        # Only a cap-shaped artifact is known-truncated, so only a longer run
        # file paired with one means staged content provably lost rows; a
        # below-cap artifact is its version's exact content and keeps the
        # waiver even when shorter (the run file may be a later version).
        staged_dropped_rows = (
            artifact_is_capped
            and not keep_run_copy
            and run_rows is not None
            and artifact_rows is not None
            and run_rows > artifact_rows
        )
        if record_rows and not staged_dropped_rows:
            stored_rows = _table_json_rows(dest)
            if stored_rows is not None:
                table_entry["rows"] = stored_rows
        entries.append(table_entry)
        # The media bytes the table cells reference (image-file paths are
        # artifact-relative, e.g. media/images/<hash>.png, which lands under
        # files_root at the same relative path import resolves against).
        for media_file in sorted(download_root.rglob("*")):
            if not media_file.is_file():
                continue
            rel = media_file.relative_to(download_root).as_posix()
            if not rel.startswith("media/"):
                continue
            safe_relpath(rel, kind="table media path")
            target = assert_within(
                files_root, files_root / rel, kind="table media file"
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(media_file, target)
            entries.append(_staged_entry(rel, target))
        return entries


def _staged_entry(path: str, local: Path) -> dict[str, Any]:
    return {
        "path": path,
        "status": "downloaded",
        "size": local.stat().st_size,
        "sha256": _file_sha256(local),
        "source": "run_table_artifact",
    }


def _table_json_rows(table_json: Path) -> int | None:
    """Row count stored in a ``.table.json`` payload, or None if unreadable."""
    try:
        data = json.loads(table_json.read_text()).get("data")
    except (OSError, ValueError, AttributeError):
        return None
    return len(data) if isinstance(data, list) else None


def _rebuild_graph(local: Path) -> Any:
    """Reconstruct a ``wandb.Graph`` from its exported ``.graph.json`` file.

    The file holds ``{"format", "nodes": [attribute dicts], "edges":
    [[from_id, to_id], ...]}`` (Node.to_json returns its raw attribute dict
    and Edge.to_json an id pair). Graph has no path-based constructor, so the
    nodes and edges are re-added programmatically; assigning each node's
    attribute dict wholesale preserves attribute keys and ordering, keeping
    the re-serialized file content identical to the source.
    """
    from wandb.sdk.data_types.graph import Graph, Node

    payload = json.loads(local.read_text())
    graph = Graph(format=payload.get("format", "keras"))
    for attributes in payload.get("nodes") or []:
        node = Node()
        node._attributes = dict(attributes)
        graph.add_node(node)
    for from_id, to_id in payload.get("edges") or []:
        graph.add_edge(graph.nodes_by_id[from_id], graph.nodes_by_id[to_id])
    return graph


def _histogram_bin_edges(value: dict[str, Any]) -> list[float] | None:
    """Bin edges from either the explicit or the packed placeholder shape.

    W&B serializes uniform-width histograms as ``packedBins`` ``{min, size,
    count}`` (count buckets, so count + 1 edges) instead of an explicit
    ``bins`` list; both shapes appear in exported history.
    """
    if value.get("bins") is not None:
        return list(value["bins"])
    packed = value.get("packedBins")
    if not isinstance(packed, dict):
        return None
    return _packed_bin_edges(packed)


def _packed_bin_edges(packed: dict[str, Any]) -> list[float]:
    count = int(packed["count"])
    start = float(packed["min"])
    size = float(packed["size"])
    return [start + index * size for index in range(count + 1)]


def _accumulate_incremental_table(
    value: dict[str, Any], files_root: Path
) -> tuple[list[Any], list[list[Any]]] | None:
    """Concatenate an incremental table's bundled increment files.

    The placeholder lists every prior increment under
    ``previous_increments_paths`` and its own delta under ``path``, in log
    order, so the full accumulated table is the concatenation of all their
    ``data`` rows. Returns None when any increment's bytes are missing from
    the bundle.
    """
    paths = [
        path
        for path in (value.get("previous_increments_paths") or [])
        if isinstance(path, str)
    ]
    own_path = value.get("path")
    if isinstance(own_path, str):
        paths.append(own_path)
    if not paths:
        return None

    columns: list[Any] | None = None
    data: list[list[Any]] = []
    for increment, path in enumerate(paths):
        local = _local_media_file(files_root, path) or _increment_file_for_number(
            files_root, increment, value
        )
        if local is None:
            return None
        payload = json.loads(local.read_text())
        if columns is None:
            columns = payload.get("columns")
        data.extend(payload.get("data") or [])
    if columns is None:
        return None
    return columns, data


def _increment_file_for_number(
    files_root: Path, increment: int, value: dict[str, Any]
) -> Path | None:
    """Locate an increment's bundled bytes by its position in the series.

    Live exports record ``previous_increments_paths`` as
    ``wandb-client-artifact://`` URIs, not run-file paths, and their
    basenames are unreliable (the first increment serializes as
    ``None-<timestamp>...``). The list is in log order though, so the entry
    index is the increment number, and that increment's bytes are exported
    into the bundle under the run-file naming of the placeholder's own
    ``path`` (``<key>_<increment>_<hash>.table.json``). Substituting the
    increment number into that shape finds the file.
    """
    own_path = value.get("path")
    own_increment = value.get("increment_num")
    if not isinstance(own_path, str) or own_increment is None:
        return None
    # The placeholder's own path is bundle-controlled and its *parent* is used
    # as a glob root below, so validate it before it becomes a directory.
    try:
        safe_relpath(own_path, kind="bundled increment path")
    except UnsafePathError:
        return None
    own_local = Path(own_path)
    prefix, sep, _ = own_local.name.rpartition(f"_{own_increment}_")
    if not sep:
        return None

    matches = sorted(
        (files_root / own_local.parent).glob(f"{prefix}_{increment}_*.table.json")
    )
    return matches[0] if matches else None


def _local_media_file(files_root: Path, path: Any) -> Path | None:
    # The single point where a media path read back out of a bundle becomes a
    # local file. A path that escapes the run's files directory is treated as
    # unusable rather than raising: every caller already handles "no local
    # bytes" by falling back to the raw placeholder, which is the right
    # outcome for a tampered bundle too.
    if not isinstance(path, str) or not path:
        return None
    try:
        local = safe_join(files_root, path, kind="bundled media path")
    except UnsafePathError:
        return None
    return local if local.exists() else None


def strip_media_placeholders(value: Any) -> Any:
    """Drop media placeholders from a summary payload before replaying it.

    History replay already sets media summary values with correct target
    paths; overwriting them with source-project placeholder dicts would point
    the target summary at files that do not exist there.
    """
    if is_media_placeholder(value):
        return None
    if isinstance(value, dict):
        stripped = {}
        for key, val in value.items():
            clean = strip_media_placeholders(val)
            if clean is not None:
                stripped[key] = clean
        return stripped or None
    if isinstance(value, list):
        if any(is_media_placeholder(item) for item in value):
            return None
        return [strip_media_placeholders(item) for item in value]
    return value


def normalize_media_for_compare(value: Any) -> Any:
    """Erase per-upload volatility from media placeholders for parity checks.

    Keeps stable content signals (`_type`, sha256/size for byte-identical
    relogs, captions, counts, dimensions, nrows/ncols) and drops target-local
    paths, artifact refs, and digests of re-serialized table/plot files.

    Table placeholders (regular and incremental) collapse to one canonical
    shape of `_type`/`ncols`/`nrows`: importing materializes incremental tables
    as regular tables and always produces IMMUTABLE log modes, and both
    variants report cumulative nrows, so shape is the stable signal; content
    parity is the deep media verifier's job.
    """
    if isinstance(value, dict):
        media_type = value.get("_type")
        if media_type in _TABLE_PLACEHOLDER_TYPES:
            normalized = {"_type": "table-file"}
            for key in ("ncols", "nrows"):
                if key in value:
                    normalized[key] = value[key]
            return normalized
        if media_type == "histogram":
            # packedBins {min, size, count} and an explicit bins list encode
            # the same edges; canonicalize to explicit edges so a packed
            # source placeholder compares equal to its relogged target form
            # regardless of which shape the server returns. The caller's
            # float rounding absorbs edge-recomputation drift.
            return {
                "_type": "histogram",
                "values": normalize_media_for_compare(value.get("values")),
                "bins": _histogram_bin_edges(value),
            }
        # Overlay records (image masks/boxes) carry media paths but their own
        # `_type` values, so path-shape also marks a dict as media-like.
        media_like = media_type in MEDIA_TYPES or (
            isinstance(value.get("path"), str)
            and value["path"].startswith(_MEDIA_PATH_PREFIX)
        )
        normalized: dict[str, Any] = {}
        for key, val in value.items():
            if media_like:
                if key in _VOLATILE_MEDIA_KEYS:
                    continue
                if media_type in _CONTENT_UNSTABLE_TYPES and key in {"sha256", "size"}:
                    continue
            normalized[key] = normalize_media_for_compare(val)
        return normalized
    if isinstance(value, list):
        return [normalize_media_for_compare(item) for item in value]
    return value


def collect_unsupported_media(value: Any, label: str) -> list[str]:
    """Labels of media placeholders wandb-migrate cannot rebuild in a target project.

    Importing replays these placeholder dicts verbatim, so the target holds a
    dead reference whose copied fields would compare equal. Verify surfaces
    them as unsupported instead of letting that verbatim copy pass silently
    as verified content.
    """
    found: list[str] = []
    _collect_unsupported_media(value, label, found)
    return found


def _collect_unsupported_media(value: Any, label: str, found: list[str]) -> None:
    if isinstance(value, dict):
        if value.get("_type") in UNREBUILDABLE_MEDIA_TYPES:
            found.append(f"{label}: {value['_type']}")
            return
        for key, val in value.items():
            _collect_unsupported_media(val, f"{label}[{key!r}]", found)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _collect_unsupported_media(item, f"{label}[{index}]", found)


def source_stored_table_rows(run_dir: Path) -> dict[str, int]:
    """Placeholder path -> row count the source run_table artifact stored.

    Reads the run's media manifest; entries without a recorded ``rows`` field
    (old bundles, media-byte entries, failed staging) are simply absent.
    """
    manifest_path = run_dir / MEDIA_MANIFEST
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, ValueError):
        return {}
    stored: dict[str, int] = {}
    files = manifest.get("files") if isinstance(manifest, dict) else None
    for entry in files or []:
        if not isinstance(entry, dict):
            continue
        rows = entry.get("rows")
        path = entry.get("path")
        if (
            entry.get("source") == "run_table_artifact"
            and isinstance(rows, int)
            and isinstance(path, str)
        ):
            stored[path] = rows
    return stored


def apply_source_stored_rows(
    value: Any, stored: dict[str, int], capped: list[dict[str, Any]]
) -> Any:
    """Rewrite expected table nrows to what the source artifact stored.

    When the source run itself hit the artifact row cap, the placeholder's
    nrows (the logged count) exceeds every stored copy; treating the recorded
    stored count as expected keeps a migration that lost nothing relative to
    the source from failing. Places where the manifest recorded no ``rows``
    (old bundles) or where the stored count is below the default cap (the cap
    cannot explain the difference) stay untouched and remain mismatches.
    """
    if not stored:
        return value
    if isinstance(value, dict):
        if value.get("_type") in _TABLE_PLACEHOLDER_TYPES:
            path = value.get("path")
            nrows = value.get("nrows")
            stored_rows = stored.get(path) if isinstance(path, str) else None
            if (
                stored_rows is not None
                and isinstance(nrows, int)
                and stored_rows < nrows
                and stored_rows >= SOURCE_TABLE_ARTIFACT_ROW_LIMIT
            ):
                if not any(item["path"] == path for item in capped):
                    capped.append(
                        {"path": path, "nrows": nrows, "stored": stored_rows}
                    )
                rewritten = dict(value)
                rewritten["nrows"] = stored_rows
                return rewritten
            return value
        return {
            key: apply_source_stored_rows(val, stored, capped)
            for key, val in value.items()
        }
    if isinstance(value, list):
        return [apply_source_stored_rows(item, stored, capped) for item in value]
    return value


def round_floats(value: Any, ndigits: int = 6) -> Any:
    """Round floats recursively so parity checks tolerate precision drift.

    The W&B backend can re-serialize replayed metric values with slightly
    different float precision than the source export (e.g. float64 -> float32
    round-trips). Those differences are invisible in the UI but break the
    character-level history digests, so both sides of every comparison are
    rounded to ndigits decimal places first. Bundle files keep full precision;
    only the in-memory comparison values are rounded.
    """
    if isinstance(value, float):
        return round(value, ndigits)
    if isinstance(value, dict):
        return {key: round_floats(val, ndigits) for key, val in value.items()}
    if isinstance(value, list):
        return [round_floats(item, ndigits) for item in value]
    return value


def verify_media_content(
    *,
    target_run: Any,
    files_root: Path,
    expected_summary: dict[str, Any],
    actual_summary: dict[str, Any],
    expected_history: list[dict[str, Any]],
    actual_history: list[dict[str, Any]],
) -> tuple[list[str], list[str]]:
    """Deep-verify media file contents between the bundle and the target run.

    The placeholder comparison in the run verifier is structural only for
    re-serialized types (tables, plotly charts) and never checks the bytes of
    batched images. This walks summary and history values, pairs every
    deep-verifiable placeholder with its target counterpart, downloads the
    target's backing files, and compares contents:

    - table-file: columns, row count, then cell-by-cell with float rounding;
    - incremental-table-file: the accumulated increment rows from the bundle
      against the target's table content, checked once per key at its final
      state (each placeholder self-describes the full content via
      previous_increments_paths, so intermediate increments are covered).
      A natively replayed target is accumulated from its own increment files;
      a materialized target is read from its one complete table file;
    - plotly-file: full figure JSON with volatile trace uids dropped and
      floats rounded;
    - graph-file: full graph JSON (format/nodes/edges) with floats rounded;
    - images/separated and molecule batches: per-file sha256 of bundled bytes
      vs target bytes (their placeholders carry no per-file digests).

    Returns ``(mismatches, skipped)``. Mismatches fail verification; skipped
    records pairs that could not be deep-checked (e.g. a bundle exported with
    --media none) without failing.
    """
    collected: list[tuple[str, int, str, dict[str, Any], Any]] = []
    for key, expected_value in expected_summary.items():
        pairs: list[tuple[str, dict[str, Any], Any]] = []
        _collect_deep_pairs(expected_value, actual_summary.get(key), f"[{key!r}]", pairs)
        collected.extend(
            ("summary", -1, keypath, exp, act) for keypath, exp, act in pairs
        )
    actual_by_step = {
        row["_step"]: row
        for row in actual_history
        if isinstance(row, dict) and row.get("_step") is not None
    }
    for index, expected_row in enumerate(expected_history):
        step = expected_row.get("_step")
        actual_row = actual_by_step.get(step) if step is not None else None
        if actual_row is None and index < len(actual_history):
            actual_row = actual_history[index]
        pairs = []
        _collect_deep_pairs(expected_row, actual_row, "", pairs)
        collected.extend(
            ("history", index, keypath, exp, act) for keypath, exp, act in pairs
        )

    regular: list[tuple[str, dict[str, Any], Any]] = []
    # keypath -> (priority, label, expected, actual). Each incremental
    # placeholder carries its whole increment history, so only the final
    # state per key needs a content check: the summary occurrence wins over
    # any history row, and later history rows win over earlier ones.
    final_incremental: dict[str, tuple[int, str, dict[str, Any], Any]] = {}
    # keypath -> increment number -> target run-file path. A natively
    # replayed target spreads its content across its own increment files;
    # each target history row's placeholder carries only its own delta under
    # `path` (its previous_increments_paths are client-artifact URIs), so the
    # per-increment paths are collected here for the deep content check.
    target_increment_paths: dict[str, dict[int, str]] = {}
    for container, order, keypath, expected, actual in collected:
        label = f"summary{keypath}" if container == "summary" else f"history[{order}]{keypath}"
        if expected.get("_type") == "incremental-table-file":
            if (
                isinstance(actual, dict)
                and actual.get("_type") == "incremental-table-file"
                and isinstance(actual.get("increment_num"), int)
                and isinstance(actual.get("path"), str)
            ):
                target_increment_paths.setdefault(keypath, {})[
                    actual["increment_num"]
                ] = actual["path"]
            priority = 10**9 if container == "summary" else order
            best = final_incremental.get(keypath)
            if best is None or priority >= best[0]:
                final_incremental[keypath] = (priority, label, expected, actual)
        else:
            regular.append((label, expected, actual))

    mismatches: list[str] = []
    skipped: list[str] = []
    with tempfile.TemporaryDirectory(prefix="wandb-migrate-deep-media-") as tmp:
        fetcher = _TargetFileFetcher(
            target_run, Path(tmp), artifact_tables=_staged_artifact_table_paths(files_root),
        )
        for label, expected, actual in regular:
            _deep_verify_pair(
                label, expected, actual, files_root, fetcher, mismatches, skipped
            )
        for keypath, (_, label, expected, actual) in final_incremental.items():
            _deep_verify_incremental_table(
                label,
                expected,
                actual,
                files_root,
                fetcher,
                mismatches,
                skipped,
                target_increment_paths.get(keypath, {}),
            )
    return mismatches, skipped


def _collect_deep_pairs(
    expected: Any,
    actual: Any,
    label: str,
    pairs: list[tuple[str, dict[str, Any], Any]],
) -> None:
    if isinstance(expected, dict):
        if expected.get("_type") in DEEP_VERIFIABLE_MEDIA_TYPES:
            pairs.append((label, expected, actual))
            return
        if isinstance(actual, dict):
            for key, val in expected.items():
                _collect_deep_pairs(val, actual.get(key), f"{label}[{key!r}]", pairs)
        return
    if isinstance(expected, list) and isinstance(actual, list):
        for index, item in enumerate(expected):
            actual_item = actual[index] if index < len(actual) else None
            _collect_deep_pairs(item, actual_item, f"{label}[{index}]", pairs)


class _TargetFileFetcher:
    """Cache target run files and full table artifacts in a scratch directory."""

    def __init__(
        self, target_run: Any, root: Path, *, artifact_tables: set[str] | None = None,
    ) -> None:
        self._run = target_run
        self._root = root
        self.artifact_tables = artifact_tables or set()
        self._cache: dict[str, Path | Exception] = {}
        self._tables: dict[str, tuple[Path, Path] | Exception] = {}

    def fetch_table(self, ref: Any) -> tuple[Path, Path] | Exception:
        """Fetch the exact target artifact version, with its array sidecars."""
        if not isinstance(ref, str) or not ref:
            return ValueError("target table has no artifact_path")
        if ref not in self._tables:
            try:
                qualified = _resolve_table_artifact_ref(ref)
                if qualified is None:
                    raise ValueError(f"could not resolve target table artifact {ref!r}")
                from wandb_migrate.source_reads import default_wandb_api

                artifact = default_wandb_api().artifact(qualified)
                root = self._root / f"table-{len(self._tables)}"
                artifact.download(root=str(root))
                member = ref[len(CLIENT_ARTIFACT_REF):].partition("/")[2]
                path = safe_join(root, member, kind="target table artifact member")
                if not path.is_file():
                    raise FileNotFoundError(f"target table artifact member {member!r} missing")
                self._tables[ref] = (path, root)
            except Exception as exc:
                if server_pressure_from_exception(exc) is not None:
                    raise
                self._tables[ref] = exc
        return self._tables[ref]

    def fetch(self, path: str) -> Path | Exception:
        if path not in self._cache:
            try:
                # Same containment check as the export-side download: these
                # paths come from the *target* server's history rows.
                safe_relpath(path, kind="target media path")
                handle = self._run.file(path)
                safe_relpath(
                    str(getattr(handle, "name", None) or path),
                    kind="target media file name",
                )
                handle.download(root=str(self._root), replace=True)
                self._cache[path] = assert_within(
                    self._root, self._root / path, kind="target media file"
                )
            except Exception as exc:
                if server_pressure_from_exception(exc) is not None:
                    raise
                self._cache[path] = exc
        return self._cache[path]


def _deep_verify_pair(
    label: str,
    expected: dict[str, Any],
    actual: Any,
    files_root: Path,
    fetcher: _TargetFileFetcher,
    mismatches: list[str],
    skipped: list[str],
) -> None:
    media_type = expected.get("_type")
    if not isinstance(actual, dict) or actual.get("_type") != media_type:
        # The structural placeholder comparison already reports this pair as a
        # summary/history mismatch; nothing to deep-check.
        skipped.append(f"{label}: target {media_type} placeholder missing")
        return

    if media_type in {"images/separated", "molecule"}:
        _deep_verify_file_batch(
            label,
            expected,
            actual,
            files_root,
            fetcher,
            mismatches,
            skipped,
            kind="image" if media_type == "images/separated" else "molecule",
        )
        return

    expected_path = expected.get("path")
    local = _local_media_file(files_root, expected_path)
    if local is None:
        skipped.append(
            f"{label}: no bundled bytes for {expected_path!r} "
            "(bundle exported with --media none?)"
        )
        return
    if media_type == "table-file" and expected_path in fetcher.artifact_tables:
        artifact_table = fetcher.fetch_table(actual.get("artifact_path"))
        if isinstance(artifact_table, Exception):
            mismatches.append(
                f"{label}: could not download target table artifact: "
                f"{describe_exception(artifact_table)}"
            )
            return
        target_file, target_root = artifact_table
        mismatches.extend(_deep_compare_table_files(
            label, local, target_file, expected_root=files_root, actual_root=target_root,
        ))
        return
    actual_path = actual.get("path")
    if not isinstance(actual_path, str) or not actual_path:
        mismatches.append(f"{label}: target {media_type} has no file path")
        return
    fetched = fetcher.fetch(actual_path)
    if isinstance(fetched, Exception):
        mismatches.append(
            f"{label}: could not download target file {actual_path!r}: "
            f"{describe_exception(fetched)}"
        )
        return

    if media_type == "table-file":
        mismatches.extend(_deep_compare_table_files(
            label, local, fetched, expected_root=files_root,
        ))
    elif media_type == "plotly-file":
        mismatches.extend(_deep_compare_json_media_files(label, local, fetched, "chart"))
    elif media_type == "graph-file":
        mismatches.extend(_deep_compare_json_media_files(label, local, fetched, "graph"))


def _deep_verify_file_batch(
    label: str,
    expected: dict[str, Any],
    actual: dict[str, Any],
    files_root: Path,
    fetcher: _TargetFileFetcher,
    mismatches: list[str],
    skipped: list[str],
    kind: str = "image",
) -> None:
    """Byte-compare a filename-listed media batch (images/separated, molecule)."""
    expected_files = [f for f in (expected.get("filenames") or []) if isinstance(f, str)]
    actual_files = [f for f in (actual.get("filenames") or []) if isinstance(f, str)]
    if not expected_files and not actual_files:
        return
    if not expected_files:
        skipped.append(f"{label}: expected {kind} placeholder carries no filenames")
        return
    if len(expected_files) != len(actual_files):
        mismatches.append(
            f"{label}: {kind} batch size differs: expected {len(expected_files)} "
            f"files, got {len(actual_files)}"
        )
        return
    for index, (expected_name, actual_name) in enumerate(
        zip(expected_files, actual_files)
    ):
        local = _local_media_file(files_root, expected_name)
        if local is None:
            skipped.append(f"{label}[{index}]: no bundled bytes for {expected_name!r}")
            continue
        fetched = fetcher.fetch(actual_name)
        if isinstance(fetched, Exception):
            mismatches.append(
                f"{label}[{index}]: could not download target file {actual_name!r}: "
                f"{describe_exception(fetched)}"
            )
            continue
        expected_sha = _file_sha256(local)
        actual_sha = _file_sha256(fetched)
        if expected_sha != actual_sha:
            mismatches.append(
                f"{label}[{index}]: {kind} bytes differ: expected sha256 "
                f"{expected_sha}, got {actual_sha}"
            )


def _deep_verify_incremental_table(
    label: str,
    expected: dict[str, Any],
    actual: Any,
    files_root: Path,
    fetcher: _TargetFileFetcher,
    mismatches: list[str],
    skipped: list[str],
    target_increments: dict[int, str] | None = None,
) -> None:
    """Compare accumulated bundle increments against the target's table content.

    Importing replays incremental tables natively by default, so the target
    counterpart is an ``incremental-table-file`` whose content is spread
    across its own increment files (accumulated via ``target_increments``).
    The materialization fallback (and ``--incremental-tables materialize``)
    produces a ``table-file`` whose one file holds the complete content.
    """
    actual_type = actual.get("_type") if isinstance(actual, dict) else None
    if actual_type not in _TABLE_PLACEHOLDER_TYPES:
        # The structural placeholder comparison already reports this pair.
        skipped.append(f"{label}: target table placeholder missing")
        return
    try:
        accumulated = _accumulate_incremental_table(expected, files_root)
    except Exception as exc:
        mismatches.append(
            f"{label}: unreadable bundle increment json: {describe_exception(exc)}"
        )
        return
    if accumulated is None:
        skipped.append(
            f"{label}: no bundled increment bytes (bundle exported with --media none?)"
        )
        return
    columns, data = accumulated

    if actual_type == "incremental-table-file":
        actual_payload = _accumulate_target_increments(
            label, actual, target_increments or {}, fetcher, mismatches, skipped
        )
        if actual_payload is None:
            return
    else:
        actual_path = actual.get("path")
        if not isinstance(actual_path, str) or not actual_path:
            mismatches.append(f"{label}: target table has no file path")
            return
        fetched = fetcher.fetch(actual_path)
        if isinstance(fetched, Exception):
            mismatches.append(
                f"{label}: could not download target file {actual_path!r}: "
                f"{describe_exception(fetched)}"
            )
            return
        try:
            actual_payload = json.loads(fetched.read_text())
        except Exception as exc:
            mismatches.append(
                f"{label}: unreadable target table json: {describe_exception(exc)}"
            )
            return
    mismatches.extend(
        _deep_compare_table_payloads(
            label, {"columns": columns, "data": data}, actual_payload
        )
    )


def _accumulate_target_increments(
    label: str,
    actual: dict[str, Any],
    target_increments: dict[int, str],
    fetcher: _TargetFileFetcher,
    mismatches: list[str],
    skipped: list[str],
) -> dict[str, Any] | None:
    """Concatenate a natively replayed target table's own increment files."""
    final_increment = actual.get("increment_num")
    if not isinstance(final_increment, int):
        skipped.append(f"{label}: target incremental table has no increment_num")
        return None
    paths = dict(target_increments)
    if isinstance(actual.get("path"), str):
        paths[final_increment] = actual["path"]
    columns: list[Any] | None = None
    data: list[list[Any]] = []
    for number in range(final_increment + 1):
        path = paths.get(number)
        if path is None:
            skipped.append(
                f"{label}: target increment {number} not found in target history"
            )
            return None
        fetched = fetcher.fetch(path)
        if isinstance(fetched, Exception):
            mismatches.append(
                f"{label}: could not download target file {path!r}: "
                f"{describe_exception(fetched)}"
            )
            return None
        try:
            payload = json.loads(fetched.read_text())
        except Exception as exc:
            mismatches.append(
                f"{label}: unreadable target increment json: {describe_exception(exc)}"
            )
            return None
        if columns is None:
            columns = payload.get("columns")
        data.extend(payload.get("data") or [])
    return {"columns": columns, "data": data}


def _staged_artifact_table_paths(files_root: Path) -> set[str]:
    try:
        manifest = json.loads((files_root.parent / MEDIA_MANIFEST).read_text())
    except (OSError, ValueError):
        return set()
    files = manifest.get("files", []) if isinstance(manifest, dict) else []
    return {
        entry["path"] for entry in files
        if isinstance(entry, dict) and isinstance(entry.get("path"), str)
        and entry.get("source") == "run_table_artifact"
        and entry.get("status") == "downloaded"
    }


def _deep_compare_table_files(
    label: str, expected_file: Path, actual_file: Path, *,
    expected_root: Path | None = None, actual_root: Path | None = None,
) -> list[str]:
    payloads = []
    for side, path, root in (
        ("bundle", expected_file, expected_root), ("target", actual_file, actual_root),
    ):
        try:
            payload = json.loads(path.read_text())
            payload["data"] = _restore_table_arrays(payload, root or path.parent, as_lists=True)
            payloads.append(payload)
        except Exception as exc:
            return [f"{label}: unreadable {side} table json: {describe_exception(exc)}"]
    return _deep_compare_table_payloads(label, payloads[0], payloads[1])


def _deep_compare_table_payloads(
    label: str, expected: dict[str, Any], actual: dict[str, Any]
) -> list[str]:
    columns = expected.get("columns") or []
    if columns != (actual.get("columns") or []):
        return [
            f"{label}: table columns differ: expected {expected.get('columns')!r}, "
            f"got {actual.get('columns')!r}"
        ]
    expected_rows = expected.get("data") or []
    actual_rows = actual.get("data") or []
    if len(expected_rows) != len(actual_rows):
        return [
            f"{label}: table row count differs: expected {len(expected_rows)}, "
            f"got {len(actual_rows)}"
        ]

    cell_mismatches: list[str] = []
    for row_index, (expected_row, actual_row) in enumerate(
        zip(expected_rows, actual_rows)
    ):
        for col_index, (expected_cell, actual_cell) in enumerate(
            zip(expected_row, actual_row)
        ):
            # Cells can hold nested media (e.g. wandb.Image), so apply the
            # same normalization and float rounding as top-level values.
            expected_cmp = round_floats(normalize_media_for_compare(expected_cell))
            actual_cmp = round_floats(normalize_media_for_compare(actual_cell))
            if not _table_cells_equal(expected_cmp, actual_cmp):
                column = columns[col_index] if col_index < len(columns) else col_index
                cell_mismatches.append(
                    f"{label}: table cell differs at row {row_index}, column "
                    f"{column!r}: expected {expected_cmp!r}, got {actual_cmp!r}"
                )
    if len(cell_mismatches) > _DEEP_CELL_MISMATCH_LIMIT:
        overflow = len(cell_mismatches) - _DEEP_CELL_MISMATCH_LIMIT
        cell_mismatches = cell_mismatches[:_DEEP_CELL_MISMATCH_LIMIT] + [
            f"{label}: ... {overflow} more table cell mismatch(es)"
        ]
    return cell_mismatches


def _table_cells_equal(expected: Any, actual: Any) -> bool:
    """Corresponding NaNs represent the same stored value, including in arrays."""
    if isinstance(expected, float) and isinstance(actual, float):
        if math.isnan(expected) and math.isnan(actual):
            return True
    if isinstance(expected, (list, tuple)) and isinstance(actual, type(expected)):
        return len(expected) == len(actual) and all(
            _table_cells_equal(left, right) for left, right in zip(expected, actual)
        )
    if isinstance(expected, dict) and isinstance(actual, dict):
        return expected.keys() == actual.keys() and all(
            _table_cells_equal(expected[key], actual[key]) for key in expected
        )
    return expected == actual


def _deep_compare_json_media_files(
    label: str, expected_file: Path, actual_file: Path, kind: str
) -> list[str]:
    """Compare two re-serialized JSON media files (plotly charts, graphs)."""
    payloads = []
    for side, path in (("bundle", expected_file), ("target", actual_file)):
        try:
            payloads.append(json.loads(path.read_text()))
        except Exception as exc:
            return [
                f"{label}: unreadable {side} {kind} json: {describe_exception(exc)}"
            ]
    expected, actual = payloads

    expected_cmp = round_floats(_strip_chart_volatile(expected))
    actual_cmp = round_floats(_strip_chart_volatile(actual))
    if expected_cmp != actual_cmp:
        return [f"{label}: {kind} content differs"]
    return []


def _strip_chart_volatile(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _strip_chart_volatile(val)
            for key, val in value.items()
            if key not in _CHART_VOLATILE_KEYS
        }
    if isinstance(value, list):
        return [_strip_chart_volatile(item) for item in value]
    return value


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
