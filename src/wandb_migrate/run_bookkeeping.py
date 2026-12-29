"""Run bookkeeping files copied by native direct-copy imports."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from wandb_migrate.paths import safe_join
from wandb_migrate.pressure import server_pressure_from_exception
from wandb_migrate.progress import emit
from wandb_migrate.redaction import describe_exception
from wandb_migrate.source_reads import (
    execute_graphql,
    export_retry_delays,
    export_retry_seconds,
    retry_wait,
)

BOOKKEEPING_FILES = (
    "config.yaml",
    "requirements.txt",
    "wandb-metadata.json",
    "wandb-summary.json",
)
BOOKKEEPING_FILES_DIR = "bookkeeping_files"
BOOKKEEPING_FILES_MANIFEST = "bookkeeping_files_manifest.json"
_BOOKKEEPING_FILE_SET = frozenset(BOOKKEEPING_FILES)
_SHA256 = re.compile(r"[0-9a-f]{64}")

# The public run-file upload API only PUTs bytes to minted URLs; a run's file
# listing is populated by a separate "files uploaded" notification — the
# filestream's `uploaded[]` for SDK-written runs, or bucket storage events. A
# direct upload must report itself or deployments without bucket events never
# index the files.
_MARK_RUN_FILES_UPLOADED = """
mutation MarkRunFilesUploaded(
  $entityName: String!
  $projectName: String!
  $runName: String!
  $files: [String!]!
) {
  markRunFilesUploaded(
    input: {
      entityName: $entityName
      projectName: $projectName
      runName: $runName
      files: $files
    }
  ) {
    success
  }
}
"""

_UNKNOWN_FIELD_MARKERS = (
    "cannot query field",
    "unknown field",
    "unknown argument",
    "not defined",
    "did you mean",
)


def _is_unknown_upload_notification(exc: BaseException) -> bool:
    """True when the target's schema predates markRunFilesUploaded."""
    text = str(exc).lower()
    return "markrunfilesuploaded" in text and any(
        marker in text for marker in _UNKNOWN_FIELD_MARKERS
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _retry_429_write(write: Callable[[], Any]) -> Any:
    budget = export_retry_seconds()
    deadline = time.monotonic() + budget
    delays = iter(export_retry_delays(budget))
    while True:
        try:
            return write()
        except Exception as exc:
            pressure = server_pressure_from_exception(exc)
            if pressure is None or pressure.status_code != 429:
                raise
            wait = retry_wait(pressure.retry_after, next(delays, None))
            if wait is None or time.monotonic() + wait > deadline:
                raise
            time.sleep(wait)


_target_apis: dict[tuple[str, str], Any] = {}
_target_apis_lock = threading.Lock()


def _cached_target_api(wandb_module: Any) -> Any:
    """One ``wandb.Api`` per process and credential pair.

    ``wandb.Api()`` opens a service session and validates the key, which costs
    per direct-copied run; the connection only depends on the base URL and API
    key, so different credentials still get their own client.
    """
    base_url = os.environ.get("WANDB_BASE_URL", "")
    key_fingerprint = hashlib.sha256(
        os.environ.get("WANDB_API_KEY", "").encode()
    ).hexdigest()
    cache_key = (base_url, key_fingerprint)
    with _target_apis_lock:
        api = _target_apis.get(cache_key)
        if api is None:
            api = wandb_module.Api()
            _target_apis[cache_key] = api
        return api


def prepare_bookkeeping_files(run_dir: Path) -> tuple[list[tuple[Path, str]], Path]:
    """Validate the bookkeeping manifest and stage the files it names.

    Runs before a native commit so a bundle whose bookkeeping files are
    missing fails fast, before the destination run is created.
    """
    manifest_path = run_dir / BOOKKEEPING_FILES_MANIFEST
    if not manifest_path.exists():
        raise ValueError("Bookkeeping files manifest is missing; re-export this run")
    manifest = json.loads(manifest_path.read_text())
    if not isinstance(manifest, dict):
        raise ValueError("Bookkeeping files manifest is invalid")
    entries = manifest.get("files")
    if not isinstance(entries, list):
        raise ValueError("Bookkeeping files manifest has no files list")
    root = run_dir / BOOKKEEPING_FILES_DIR
    if root.is_symlink():
        raise ValueError("Bookkeeping files directory must not be a symlink")
    staged: list[tuple[Path, str]] = []
    seen: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Bookkeeping files manifest contains an invalid entry")
        name = entry.get("name")
        size = entry.get("size")
        digest = entry.get("sha256")
        if not isinstance(name, str) or name not in _BOOKKEEPING_FILE_SET or name in seen:
            raise ValueError(f"Bookkeeping files manifest has an invalid name: {name!r}")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError(f"Bookkeeping files manifest has an invalid size for {name}")
        if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
            raise ValueError(f"Bookkeeping files manifest has an invalid SHA-256 for {name}")
        path = safe_join(root, name, kind="bookkeeping file name")
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Bookkeeping file is missing or not a regular file: {name}")
        if path.stat().st_size != size or _sha256(path) != digest:
            raise ValueError(f"Bookkeeping file does not match its manifest: {name}")
        staged.append((path, name))
        seen.add(name)
    return staged, root


def upload_prepared_bookkeeping_files(
    staged: list[tuple[Path, str]], root: Path, project: str, run_name: str
) -> None:
    if not staged:
        return

    import wandb

    api = _cached_target_api(wandb)
    destination = api.run(f"{project}/{run_name}")
    # The staged files are independent PUTs; wandb.Api serializes its requests
    # onto a single service socket inside an asyncio manager, so calls from
    # worker threads are safe (wandb.sdk.lib.service service_client/mailbox).
    workers = min(4, len(staged))
    if workers == 1:
        path, _name = staged[0]
        _retry_429_write(lambda: destination.upload_file(str(path), root=str(root)))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(
                    _retry_429_write,
                    lambda path=path: destination.upload_file(
                        str(path), root=str(root)
                    ),
                )
                for path, _name in staged
            ]
            for future in futures:
                future.result()
    names = [name for _, name in staged]
    try:
        variables = {
            "entityName": destination.entity,
            "projectName": destination.project,
            "runName": destination.id,
            "files": names,
        }
        client = getattr(api, "client", None)
        if client is not None and callable(getattr(client, "execute", None)):
            _retry_429_write(
                lambda: client.execute(
                    _MARK_RUN_FILES_UPLOADED, variable_values=variables
                )
            )
        else:
            _retry_429_write(
                lambda: execute_graphql(
                    api, _MARK_RUN_FILES_UPLOADED, variables
                )
            )
    except Exception as exc:
        if not _is_unknown_upload_notification(exc):
            raise
        # An older target has no markRunFilesUploaded; bucket storage events
        # may still index the files, and verify checks them either way.
        emit(
            f"target does not support markRunFilesUploaded; run {run_name}'s "
            "bookkeeping files are indexed only if bucket storage events report them"
        )


def upload_bookkeeping_files(run_dir: Path, project: str, run_name: str) -> None:
    staged, root = prepare_bookkeeping_files(run_dir)
    upload_prepared_bookkeeping_files(staged, root, project, run_name)


def verify_native_bookkeeping_files(run_dir: Path, target_run: Any) -> list[str]:
    manifest_path = run_dir / BOOKKEEPING_FILES_MANIFEST
    if not manifest_path.exists():
        return ["bookkeeping files manifest is missing; re-export this run"]
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        return [f"bookkeeping files manifest is unreadable: {exc}"]
    if not isinstance(manifest, dict):
        return ["bookkeeping files manifest is invalid"]

    mismatches: list[str] = []
    details = manifest.get("error_details")
    if not isinstance(details, list):
        details = []
    for detail in details:
        if isinstance(detail, dict):
            mismatches.append(
                f"bookkeeping file failed to export: {detail.get('name')} "
                f"({detail.get('error')}); re-export this run"
            )
        else:
            mismatches.append("bookkeeping files manifest contains an invalid error detail")
    if manifest.get("errors") and not details:
        mismatches.append("bookkeeping files failed to export; re-export this run")

    entries = manifest.get("files")
    if not isinstance(entries, list):
        return [*mismatches, "bookkeeping files manifest has an invalid files list"]
    if not entries:
        return mismatches

    try:
        target_files = {
            getattr(file, "name", None): file for file in target_run.files()
        }
    except Exception as exc:
        if server_pressure_from_exception(exc) is not None:
            raise
        return [
            *mismatches,
            f"bookkeeping files could not be listed on target: {describe_exception(exc)}",
        ]
    with tempfile.TemporaryDirectory(prefix="wandb-migrate-bookkeeping-") as temp_dir:
        temp_root = Path(temp_dir)
        for entry in entries:
            if not isinstance(entry, dict):
                mismatches.append("bookkeeping files manifest contains an invalid entry")
                continue
            name = entry.get("name")
            size = entry.get("size")
            digest = entry.get("sha256")
            if not isinstance(name, str) or name not in _BOOKKEEPING_FILE_SET:
                mismatches.append(f"bookkeeping files manifest has an invalid name: {name!r}")
                continue
            if isinstance(size, bool) or not isinstance(size, int) or size < 0:
                mismatches.append(f"bookkeeping files manifest has an invalid size for {name}")
                continue
            if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
                mismatches.append(f"bookkeeping files manifest has an invalid SHA-256 for {name}")
                continue
            target_file = target_files.get(name)
            if target_file is None:
                mismatches.append(f"bookkeeping file missing on target: {name}")
                continue
            try:
                target_file.download(root=str(temp_root), replace=True)
            except Exception as exc:
                if server_pressure_from_exception(exc) is not None:
                    raise
                mismatches.append(
                    f"bookkeeping file could not be downloaded from target: {name} "
                    f"({describe_exception(exc)})"
                )
                continue
            path = safe_join(temp_root, name, kind="bookkeeping file name")
            if not path.is_file():
                mismatches.append(f"bookkeeping file missing on target: {name}")
                continue
            actual_size = path.stat().st_size
            if actual_size != size:
                mismatches.append(
                    f"bookkeeping file size differs: {name} (expected {size}, got {actual_size})"
                )
            if _sha256(path) != digest:
                mismatches.append(f"bookkeeping file SHA-256 differs: {name}")
    return mismatches
