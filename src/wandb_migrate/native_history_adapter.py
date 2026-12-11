"""Persist native submission identity before any potentially accepted write."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path

from wandb_migrate.bundle_io import locked_update_json
from wandb_migrate.native_history_bundle import (
    KEYS_INFO_FILE,
    PARTITION_DIR,
    SPEC_FILE,
    reason_category,
    MAX_SPEC_BYTES,
)
from wandb_migrate.native_history_client import (
    PERMANENT_FAILURE_ACTION,
    NativeHistoryClient,
    NativeHistoryError,
    NativeHistoryImportFailed,
    NativeHistoryJobTerminal,
    NativeImportLimits,
    NativeImportUnavailable,
    upload_staged_objects,
)
from wandb_migrate.native_history_references import (
    reference_uploads,
    remap_for_destination,
    taken_client_ids,
)
from wandb_migrate.run_bookkeeping import (
    BOOKKEEPING_FILES_MANIFEST,
    prepare_bookkeeping_files,
    upload_prepared_bookkeeping_files,
)
from wandb_migrate.timing import timed_call


def _target_gql_client():
    import wandb

    api = wandb.Api(timeout=60)
    return getattr(api, "client", None) or api._service_api

LEDGER_FILE = "native_history_imports.json"
_TERMINAL = {"FAILED", "CANCELLED"}


class NativeResumeRequired(RuntimeError):
    native_history_resume_required = True
    native_history_permanent_failure = False

    def __init__(
        self,
        run_name: str,
        job_id: int | None,
        terminal_state: str | None = None,
        *,
        hint: str | None = None,
        detail: str | None = None,
        http_status: int | None = None,
        error_code: str | None = None,
    ):
        self.http_status = http_status
        self.error_code = error_code
        identity = (
            f"job {job_id}" if job_id is not None else "the persisted submission key"
        )
        if terminal_state is None:
            message = f"Native import for {run_name} must resume {identity} ({detail or 'last attempt failed'}); rerun the same bundle and target. SDK replay is disabled for this submission."
        elif terminal_state == "FAILED":
            message = f"Native import {identity} for {run_name} failed permanently ({detail or 'no detail'}); {PERMANENT_FAILURE_ACTION}. SDK replay under {run_name} is disabled."
        else:
            message = f"Native import {identity} is {terminal_state}; its destination ID remains reserved. Choose a fresh destination identity for an explicit replacement; SDK replay under {run_name} is disabled."
        if hint:
            message = f"{message} {hint}"
        super().__init__(message)
        self.target_run_id = run_name
        self.native_history_job_id = job_id
        if terminal_state == "FAILED":
            # Commit returned FAILED: never retried, never replayed. The fix
            # is the destructive replace (delete the run, migrate it again).
            self.native_history_permanent_failure = True
            self._wandb_migrate_destructive_repair = True


class NativeDestinationMissing(RuntimeError):
    """Create replayed a SUCCEEDED job whose destination run no longer exists."""

    native_history_unrepairable = True


def _identity(project: str, run_name: str) -> str:
    base = os.environ.get("WANDB_BASE_URL", "").rstrip("/")
    return hashlib.sha256(
        json.dumps([base, project, run_name], separators=(",", ":")).encode()
    ).hexdigest()


def _update_ledger(path: Path, update):
    result = locked_update_json(path, update, default={})
    # Finish persistence before network work. The shared bundle helper makes
    # atomic replacements; syncing the file and directory also covers restart.
    with path.open("rb") as handle:
        os.fsync(handle.fileno())
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return result


def _read_entry(path: Path, identity: str) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text()).get("imports", {}).get(identity)


def read_ledger_entries(bundle: Path) -> list[dict]:
    path = bundle / "target" / LEDGER_FILE
    if not path.exists():
        return []
    return list(json.loads(path.read_text()).get("imports", {}).values())


def _native_succeeded(entry: dict | None) -> bool:
    return entry is not None and entry.get("mode") == "NATIVE" and entry.get("state") == "SUCCEEDED"


def native_source_is_pinned(bundle: Path, source_id: str) -> bool:
    """A pending native submission pins its source snapshot.

    A succeeded import no longer needs its sidecar, so the run can be pruned and
    exported again; its ledger entry (the destination identity) is kept. A
    failed or cancelled job is terminal and pins nothing either.
    """
    return any(
        entry.get("mode") == "NATIVE"
        and entry.get("source_id") == source_id
        and not _native_succeeded(entry)
        and entry.get("state") not in _TERMINAL
        for entry in read_ledger_entries(bundle)
    )


def native_submission_info(bundle: Path, project: str, run_name: str) -> dict:
    entry = _read_entry(bundle / "target" / LEDGER_FILE, _identity(project, run_name))
    if entry is None:
        return {}
    if entry.get("mode") != "NATIVE":
        return {
            "history_import_path": "sdk_replay",
            "history_import_reason": entry.get("reason"),
        }
    return {
        "history_import_path": "direct_copy",
        "history_import_reason": entry.get("reason"),
        "native_history_job_id": entry.get("job_id"),
        "native_history_state": entry.get("state"),
    }


# A target whose create rejected as unavailable stays unavailable for the
# rest of the migration, remembered once per import process per target.
_UNAVAILABLE: set[tuple[str, str]] = set()
_UNAVAILABLE_LOCK = threading.Lock()


def _target_unavailable(project: str) -> bool:
    key = (os.environ.get("WANDB_BASE_URL", "").rstrip("/"), project)
    with _UNAVAILABLE_LOCK:
        return key in _UNAVAILABLE


def _mark_target_unavailable(project: str) -> None:
    key = (os.environ.get("WANDB_BASE_URL", "").rstrip("/"), project)
    with _UNAVAILABLE_LOCK:
        _UNAVAILABLE.add(key)


def reset_target_capabilities() -> None:
    with _UNAVAILABLE_LOCK:
        _UNAVAILABLE.clear()


def _choose_sdk(
    ledger: Path,
    identity: str,
    record: dict,
    project: str,
    run_name: str,
    reason: str,
    detail: str | None = None,
) -> None:
    """Record SDK replay for this run, unless a native intent already won."""

    def choose_sdk(current):
        current.setdefault("imports", {}).setdefault(
            identity,
            {
                "mode": "SDK",
                "state": "INTENT",
                "source_id": record["id"],
                "target_run_id": run_name,
                "target_project": project,
                "reason": reason,
                "category": reason_category(reason),
            },
        )
        return current

    stored = _update_ledger(ledger, choose_sdk)["imports"][identity]
    if stored["mode"] != "SDK":
        raise NativeResumeRequired(run_name, stored.get("job_id"))


def _record_sdk(
    ledger: Path,
    identity: str,
    record: dict,
    project: str,
    run_name: str,
    reason: str,
    detail: str | None = None,
) -> None:
    """Replace a fresh NATIVE intent with the SDK choice after a
    pre-acceptance create rejection. Nothing was submitted, so no pending
    native entry may remain."""

    def sdk(current):
        entry = current["imports"][identity]
        entry.clear()
        entry.update(
            {
                "mode": "SDK",
                "state": "INTENT",
                "source_id": record["id"],
                "target_run_id": run_name,
                "target_project": project,
                "reason": reason,
                "category": reason_category(reason),
            }
        )
        if detail:
            entry["reason_detail"] = detail
        return current

    _update_ledger(ledger, sdk)


def _default_dest_run_exists(project: str, run_name: str) -> bool:
    import wandb
    from wandb.errors import CommError

    try:
        wandb.Api().run(f"{project}/{run_name}")
    except (CommError, ValueError):
        return False
    return True


def try_native_import(
    bundle: Path,
    run_dir: Path,
    record: dict,
    project: str,
    run_name: str,
    *,
    native_enabled: bool = False,
    client_factory=NativeHistoryClient,
    commit_deadline_seconds: float = 30 * 60,
    dest_run_exists=_default_dest_run_exists,
) -> str | None:
    """Choose SDK before submission; once intent exists, only native resume is legal.

    Without ``native_enabled`` (the default, ``--history-import sdk``) the
    target is never contacted and the run is recorded for SDK replay, except a
    run whose native submission is already pending, which must resume natively.
    """
    ledger = bundle / "target" / LEDGER_FILE
    identity = _identity(project, run_name)
    previous = _read_entry(ledger, identity)
    if previous is not None and previous.get("mode") == "SDK":
        return None
    if _native_succeeded(previous):
        # Already imported natively; a pruned or re-exported bundle must not
        # resubmit or SDK-replay it. Bookkeeping files are still (re-)uploaded:
        # a re-export staged to repair a failed upload would otherwise never
        # reach the target.
        if (run_dir / BOOKKEEPING_FILES_MANIFEST).exists():
            staged, root = prepare_bookkeeping_files(run_dir)
            upload_prepared_bookkeeping_files(staged, root, project, run_name)
        return run_name
    native_pending = previous is not None and previous.get("mode") == "NATIVE"
    if not native_enabled:
        if native_pending:
            raise NativeResumeRequired(
                run_name,
                previous.get("job_id"),
                hint="Rerun with --history-import native to resume it.",
            )
        _choose_sdk(ledger, identity, record, project, run_name, "sdk_selected")
        return None
    try:
        path = run_dir / SPEC_FILE
        if not path.exists():
            if native_pending:
                raise NativeResumeRequired(run_name, previous.get("job_id"))
            reason = record.get("native_history_eligibility", {}).get(
                "reason", "no_native_snapshot"
            )
            _choose_sdk(ledger, identity, record, project, run_name, reason)
            return None
        if path.is_symlink():
            raise ValueError("Native sidecar must be a regular bundle file")
        raw = path.read_bytes()
        if len(raw) > MAX_SPEC_BYTES or hashlib.sha256(raw).hexdigest() != record.get(
            "native_history_spec_digest"
        ):
            raise ValueError(
                "Native snapshot sidecar does not match the exported bundle"
            )
        spec = json.loads(raw)
        spec["run_name"] = run_name
        directory = run_dir / PARTITION_DIR
        remap = False
        if (spec.get("references") or {}).get("artifacts"):
            # Within one instance the source's table client IDs are taken;
            # derive new ones for this destination and rewrite the cells.
            if native_pending:
                remap = bool(previous.get("client_id_remap"))
            else:
                ids = [
                    cid
                    for a in spec["references"]["artifacts"]
                    for cid in (a["client_id"], a["sequence_client_id"])
                ]
                remap = bool(timed_call("native_client_ids", taken_client_ids, _target_gql_client(), ids))
            if remap:
                destination_key = "|".join([os.environ["WANDB_BASE_URL"].rstrip("/"), project, run_name])
                spec, directory = timed_call(
                    "native_client_id_remap",
                    remap_for_destination,
                    spec,
                    run_dir,
                    directory,
                    destination_key,
                    {"*"},
                )
        encoded = json.dumps(
            spec, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
        digest = hashlib.sha256(encoded).hexdigest()
        if native_pending and previous.get("spec_sha256") != digest:
            raise NativeResumeRequired(run_name, previous.get("job_id"))
        client = client_factory(project)
        keys_info_path = directory / KEYS_INFO_FILE
        # Validate all local bytes before the first create request. This also
        # prevents silently uploading a refreshed source into an older intent.
        timed_call(
            "native_local_validation",
            client.validate_object,
            keys_info_path,
            spec["keys_info"]["size"],
            spec["keys_info"]["sha256"],
        )
        for partition in spec["snapshot"]["partitions"]:
            timed_call(
                "native_local_validation",
                client.validate_partition,
                partition,
                directory,
            )
        mode, reason = "NATIVE", "keys_info_matches_footers"
        if not native_pending and _target_unavailable(project):
            mode, reason = "SDK", "target_unavailable"
        preexisting_pending = native_pending
        candidate = {
            "mode": mode,
            "reason": reason,
            "category": reason_category(reason),
            "state": "INTENT",
            "spec_sha256": digest,
            "idempotency_key": "dc-" + identity,
            "target_project": project,
            "target_base_url": os.environ["WANDB_BASE_URL"].rstrip("/"),
            "source_id": record["id"],
            "target_run_id": run_name,
            "client_id_remap": remap,
        }

        def claim(current):
            current.setdefault("imports", {}).setdefault(identity, candidate)
            return current

        stored = _update_ledger(ledger, claim)["imports"][identity]
        if stored["mode"] == "SDK":
            return None
        native_pending = True
        previous = stored
        if stored["spec_sha256"] != digest:
            raise NativeResumeRequired(run_name, stored.get("job_id"))
        key = stored["idempotency_key"]

        def create() -> dict:
            # Create is the whole submission contract: it returns the job's
            # current state plus its upload receipts, so it serves first
            # submission, resume and lost-response recovery alike.
            response = timed_call("native_create", client.create, key, spec)
            job = response.get("job", response)
            job_id = job.get("id")
            if isinstance(job_id, bool) or not isinstance(job_id, int) or job_id <= 0:
                raise ValueError("Native create returned an invalid job identity")

            def remember(current):
                entry = current["imports"][identity]
                existing = entry.get("job_id")
                if existing is not None and existing != job_id:
                    raise ValueError(
                        "Native idempotency key returned inconsistent job identities"
                    )
                entry["job_id"] = job_id
                if entry.get("state") == "INTENT":
                    # SUCCEEDED is written only once the destination run is
                    # confirmed; a replayed success whose run was deleted must
                    # re-check on the next attempt, not shortcut to success.
                    state = job.get("state", "STAGING")
                    entry["state"] = state if state != "SUCCEEDED" else "INTENT"
                return current

            _update_ledger(ledger, remember)
            return response

        try:
            response = create()
        except (NativeImportUnavailable, NativeImportLimits) as exc:
            # Pre-acceptance rejections pick SDK instead; a pending submission
            # can never fall back, so it still resumes natively.
            if preexisting_pending:
                raise
            if isinstance(exc, NativeImportUnavailable):
                _mark_target_unavailable(project)
                reason = "target_unavailable"
            else:
                reason = "target_limits"
            _record_sdk(ledger, identity, record, project, run_name, reason)
            return None
        except NativeHistoryError as exc:
            # Any other pre-acceptance create failure: a 405 means the route
            # is absent (same as 404, SDK for the whole migration); a
            # 400/409/413 or an unparseable/garbled body rejects this run's
            # spec, so only this run falls back to SDK. Once a job id exists
            # (a pending submission) falling back is never legal.
            if preexisting_pending:
                raise
            if exc.status == 405:
                _mark_target_unavailable(project)
                _record_sdk(
                    ledger, identity, record, project, run_name, "target_unavailable"
                )
                return None
            # Only structured rejections prove the server declined the spec
            # before acceptance. A malformed success body or an unstructured
            # gateway error is ambiguous — the job may already exist — so the
            # intent stays pending and the run resumes natively instead of
            # writing against a reserved destination through SDK replay.
            if exc.structured and exc.status in {400, 409, 413}:
                detail = f"http {exc.status}: {exc.detail[:160]}" if exc.detail else f"http {exc.status}"
                _record_sdk(
                    ledger,
                    identity,
                    record,
                    project,
                    run_name,
                    "target_rejected",
                    detail=detail,
                )
                return None
            raise
        job = response.get("job", response)
        job_id = job["id"]
        previous = {**stored, "job_id": job_id}
        state = job.get("state")
        if state == "SUCCEEDED":
            # The key is content-blind: a deleted destination run still
            # replays SUCCEEDED, so confirm the run is actually there.
            if not dest_run_exists(project, run_name):
                detail = (
                    f"native job {job_id} is SUCCEEDED but destination run "
                    f"{project}/{run_name} does not exist (the destination was "
                    "deleted after the import). Choose a fresh destination "
                    "identity, or rerun with --replace-existing-runs --yes to "
                    "rebuild it; SDK replay under this identity is disabled."
                )

                def missing(current):
                    current["imports"][identity]["error_message"] = detail
                    return current

                _update_ledger(ledger, missing)
                raise NativeDestinationMissing(detail)
        if state == "FAILED":
            raise NativeHistoryImportFailed(
                job_id, job.get("error_code"), job.get("error_message")
            )
        if state == "CANCELLED":
            raise NativeHistoryJobTerminal(job_id, state)
        if state == "STAGING":
            selected = {
                item["partition_name"]
                for item in response.get("uploads", [])
                if item.get("state") == "SELECTED"
            }
            upload_staged_objects(
                client,
                job_id,
                spec,
                directory,
                keys_info_path,
                selected=selected,
                recreate=create,
                upload=lambda fn, *args: timed_call("native_upload", fn, *args),
                references=reference_uploads(spec, run_dir),
            )
        # Validate bookkeeping payloads before the commit so a bundle whose
        # files are missing fails fast, before the destination run exists.
        bookkeeping_staged, bookkeeping_root = timed_call(
            "native_bookkeeping_prepare", prepare_bookkeeping_files, run_dir
        )
        if state != "SUCCEEDED":
            job = timed_call(
                "native_commit",
                client.commit_until_final,
                job_id,
                probe=create,
                deadline_seconds=commit_deadline_seconds,
            )
        if job.get("id", job_id) != job_id or job.get("run_name", run_name) != run_name:
            raise ValueError("Native commit returned a different destination")

        timed_call(
            "native_bookkeeping_files",
            upload_prepared_bookkeeping_files,
            bookkeeping_staged,
            bookkeeping_root,
            project,
            run_name,
        )

        def finish(current):
            current["imports"][identity]["state"] = "SUCCEEDED"
            return current

        _update_ledger(ledger, finish)
        return run_name
    except NativeHistoryJobTerminal as exc:
        terminal_state = exc.state
        error_code = getattr(exc, "error_code", None)
        error_message = getattr(exc, "error_message", None)

        def terminal(current):
            entry = current["imports"][identity]
            entry["state"] = terminal_state
            if error_code is not None:
                entry["error_code"] = error_code
            if error_message is not None:
                entry["error_message"] = error_message
            return current

        _update_ledger(ledger, terminal)
        detail = None
        if terminal_state == "FAILED":
            detail = f"{error_code or 'unknown_error'}: {error_message or 'no detail'}"
        raise NativeResumeRequired(
            run_name, exc.job_id, terminal_state=terminal_state, detail=detail
        ) from None
    except NativeResumeRequired:
        raise
    except Exception as exc:
        if native_pending:
            if getattr(exc, "native_history_unrepairable", False):
                raise
            if isinstance(exc, NativeHistoryError):
                detail = f"http {exc.status}: {exc.detail}" if exc.detail else f"http {exc.status}"
                if exc.error_code:
                    detail = f"{detail} ({exc.error_code})"
            else:
                detail = str(exc) or exc.__class__.__name__

            def last_error(current):
                current["imports"][identity]["error_message"] = detail
                return current

            _update_ledger(ledger, last_error)
            raise NativeResumeRequired(
                run_name,
                (previous or {}).get("job_id"),
                detail=detail,
                http_status=getattr(exc, "status", None),
                error_code=getattr(exc, "error_code", None),
            ) from None
        raise
