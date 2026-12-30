"""Authenticated clients for direct-copy native Parquet history import.

``NativeHistoryClient`` speaks the target's version-two history import API.
``SourceKeysInfoClient`` reads a run's stored KeysInfo from the source.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote, urlsplit

import requests

from .pressure import parse_retry_after
from .sdk_settings import application_headers
from .source_reads import export_retry_delays, export_retry_seconds, retry_wait
from wandb_migrate.timing import phase

SOURCE_KEYS_INFO_VERSION = 1
KEYS_INFO_UPLOAD = "keys_info.json"
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
MAX_KEYS_INFO_BYTES = 64 * 1024 * 1024
MAX_EXPORT_RECEIPT_BYTES = 512 * 1024
MAX_PARTITION_BYTES = (1 << 40) - 1
_ERROR_DETAIL_BYTES = 64 * 1024
NATIVE_UPLOAD_RETRY_ENV_VAR = "WANDB_MIGRATE_NATIVE_UPLOAD_RETRY_SECONDS"
_DEFAULT_UPLOAD_RETRY_SECONDS = 300.0
_RETRYABLE_UPLOAD_STATUSES = {408, 429, 502, 503, 504}


def native_upload_retry_seconds() -> float:
    """Wall-clock retry budget for one staged upload, from the environment."""
    raw = os.environ.get(NATIVE_UPLOAD_RETRY_ENV_VAR)
    if raw is None:
        return _DEFAULT_UPLOAD_RETRY_SECONDS
    try:
        value = float(raw)
    except ValueError:
        return _DEFAULT_UPLOAD_RETRY_SECONDS
    if not math.isfinite(value):
        return _DEFAULT_UPLOAD_RETRY_SECONDS
    return max(0.0, value)
_LOCALHOSTS = {"localhost", "127.0.0.1", "::1"}
PERMANENT_FAILURE_ACTION = "delete the destination run and migrate it again"


class NativeHistoryError(RuntimeError):
    """A native request failed; accepted jobs must resume through this protocol."""

    def __init__(
        self,
        status: int,
        operation: str,
        detail: str = "",
        *,
        error_code: str | None = None,
        retry_after: float | None = None,
        structured: bool = False,
    ):
        message = f"Parquet history {operation} failed (HTTP {status})"
        if detail:
            message = f"{message}: {detail}"
        super().__init__(message)
        self.status = status
        self.operation = operation
        self.detail = detail
        self.error_code = error_code
        self.retry_after = retry_after
        self.structured = structured


class NativeImportUnavailable(NativeHistoryError):
    """Create hit a missing route or `native_import_unavailable`.

    The target does not serve native imports for this project: SDK replay for
    this and the remaining runs of the migration.
    """


class NativeImportLimits(NativeHistoryError):
    """Create rejected the spec as `native_import_limits`.

    The snapshot exceeds the target's configured limits: SDK replay for that
    run only.
    """


class NativeHistoryJobTerminal(RuntimeError):
    def __init__(self, job_id: int, state: str):
        super().__init__(f"Parquet history job {job_id} ended in {state}")
        self.job_id = job_id
        self.state = state


class NativeHistoryImportFailed(NativeHistoryJobTerminal):
    """Commit returned FAILED: a permanent error. Never retried or replayed."""

    def __init__(self, job_id: int, error_code: str | None, error_message: str | None):
        RuntimeError.__init__(
            self,
            f"Parquet history job {job_id} failed "
            f"({error_code or 'unknown_error'}): {error_message or 'no detail'}; "
            f"{PERMANENT_FAILURE_ACTION}",
        )
        self.job_id = job_id
        self.state = "FAILED"
        self.error_code = error_code
        self.error_message = error_message


class TargetProjectMissing(RuntimeError):
    """The target speaks version two but the project is not created yet."""


class SourceKeysInfoRouteMissing(RuntimeError):
    """The source predates the stored-KeysInfo route: SDK replay for every run."""


def _origin() -> tuple[str, str]:
    base = os.environ.get("WANDB_BASE_URL", "").rstrip("/")
    key = os.environ.get("WANDB_API_KEY", "")
    parsed = urlsplit(base)
    if not base or not key:
        raise ValueError("WANDB_BASE_URL and WANDB_API_KEY are required")
    if (
        not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("WANDB_BASE_URL must be an origin without credentials")
    if parsed.scheme != "https" and not (
        parsed.scheme == "http" and parsed.hostname in _LOCALHOSTS
    ):
        raise ValueError("Parquet history requires HTTPS (except localhost)")
    return base, key


def _project_path(project: str) -> str:
    parts = project.split("/")
    if len(parts) != 2 or any(not p or p in {".", ".."} for p in parts):
        raise ValueError("Project must be entity/project")
    return "/".join(quote(p, safe="") for p in parts)


def _error_detail(response: requests.Response) -> tuple[str, bool, str | None]:
    """A bounded error message, whether the body was a JSON error object, and
    its machine-readable `error_code` when the server sent one."""
    data = bytearray()
    try:
        for chunk in response.iter_content(16 * 1024):
            data.extend(chunk)
            if len(data) >= _ERROR_DETAIL_BYTES:
                break
    except requests.RequestException:
        return "", False, None
    try:
        value = json.loads(bytes(data))
    except ValueError:
        return bytes(data[:200]).decode("utf-8", "replace").strip(), False, None
    if isinstance(value, dict) and isinstance(value.get("error"), str):
        code = value.get("error_code")
        return value["error"][:500], True, code if isinstance(code, str) else None
    return "", False, None


class _HttpJsonClient:
    """Environment credentials, fixed-origin requests and bounded responses."""

    def __init__(self, url: str, *, session: requests.Session | None = None):
        base, key = _origin()
        self.base_url = base
        self.url = base + url
        self.session = session or requests.Session()
        self.auth = ("api", key)

    def _request(
        self,
        method: str,
        suffix: str,
        *,
        operation: str,
        max_bytes: int = MAX_RESPONSE_BYTES,
        timeout: tuple[float, float] = (10, 60),
        on_error: Callable[[NativeHistoryError], Any] | None = None,
        decode_json: Callable[[bytearray], Any] = json.loads,
        **kwargs: Any,
    ) -> dict:
        # Never follow redirects with credentials or retry an ambiguous write here.
        headers = {**application_headers(), **kwargs.pop("headers", {})}
        with self.session.request(
            method,
            self.url + suffix,
            auth=self.auth,
            allow_redirects=False,
            timeout=timeout,
            stream=True,
            headers=headers,
            **kwargs,
        ) as response:
            if not 200 <= response.status_code < 300:
                detail, structured, error_code = _error_detail(response)
                exc = NativeHistoryError(
                    response.status_code,
                    operation,
                    detail,
                    error_code=error_code,
                    retry_after=parse_retry_after(response.headers.get("Retry-After")),
                    structured=structured,
                )
                if on_error is not None:
                    on_error(exc)
                raise exc
            data = bytearray()
            for chunk in response.iter_content(64 * 1024):
                data.extend(chunk)
                if len(data) > max_bytes:
                    raise RuntimeError(
                        f"Parquet history {operation} response exceeds {max_bytes} bytes"
                    )
            if not data:
                return {}
            try:
                value = decode_json(data)
            except ValueError as exc:
                raise NativeHistoryError(
                    200, operation, "response body is not JSON"
                ) from exc
            if not isinstance(value, dict):
                raise NativeHistoryError(
                    200, operation, "response body is not a JSON object"
                )
            return value


@dataclass(frozen=True)
class SourceKeysInfo:
    """One run's stored KeysInfo, or why the source could not return it."""

    keys_info: dict | None
    # None when keys_info is present; otherwise a stable replay reason.
    unavailable_reason: str | None = None
    export_receipt: str | None = None
    raw_keys_info: bytes | None = None


def _decode_keys_info_response(data: bytearray) -> dict:
    result = json.loads(data)
    if not isinstance(result, dict):
        return result
    receipt = result.get("export_receipt")
    if not isinstance(receipt, str) or not 0 < len(receipt) <= MAX_EXPORT_RECEIPT_BYTES:
        result.pop("export_receipt", None)
        return result

    # The receipt signs the wire bytes, not a Python reserialization.
    source = data.decode("utf-8")
    decoder = json.JSONDecoder()
    whitespace = re.compile(r"[ \n\t\r]*")
    pos = whitespace.match(source).end() + 1
    while True:
        pos = whitespace.match(source, pos).end()
        key, pos = decoder.raw_decode(source, pos)
        pos = whitespace.match(source, pos).end() + 1  # colon
        start = whitespace.match(source, pos).end()
        _, pos = decoder.raw_decode(source, start)
        if key == "keys_info":
            result["_raw_keys_info"] = source[start:pos].encode()
        pos = whitespace.match(source, pos).end()
        if source[pos] == "}":
            return result
        pos += 1  # comma


class SourceKeysInfoClient(_HttpJsonClient):
    """Read stored KeysInfo exactly; never ``run.historyKeys``."""

    def __init__(self, project: str, *, session: requests.Session | None = None):
        super().__init__(
            "/history-exports/" + _project_path(project), session=session
        )

    def fetch(self, run_name: str) -> SourceKeysInfo:
        """Return the run's KeysInfo or a per-run reason; raise if the route is absent.

        A structured 404 is the handler's own answer (no stored KeysInfo); an
        unstructured 404 or a 405 comes from the router, meaning the source
        release has no such route. 422 means the stored value is an overflow
        stub the source cannot read. Other failures propagate.
        """

        def classify(exc: NativeHistoryError) -> None:
            if exc.status == 405 or (exc.status == 404 and not exc.structured):
                raise SourceKeysInfoRouteMissing(
                    "source has no stored-KeysInfo export route"
                )

        try:
            result = self._request(
                "GET",
                "/runs/" + quote(run_name, safe="") + "/keys-info",
                operation="source KeysInfo export",
                max_bytes=MAX_KEYS_INFO_BYTES + MAX_EXPORT_RECEIPT_BYTES + 1024,
                timeout=(10, 300),
                on_error=classify,
                decode_json=_decode_keys_info_response,
            )
        except NativeHistoryError as exc:
            if exc.status == 404:
                return SourceKeysInfo(None, "keys_info_not_stored")
            if exc.status == 422:
                return SourceKeysInfo(None, "keys_info_overflow_unreadable")
            raise
        if result.get("version") != SOURCE_KEYS_INFO_VERSION:
            return SourceKeysInfo(None, "keys_info_version_unsupported")
        keys_info = result.get("keys_info")
        if (
            not isinstance(keys_info, dict)
            or not isinstance(keys_info.get("keys"), dict)
            or keys_info.get("overflowed")
        ):
            return SourceKeysInfo(None, "keys_info_overflow_unreadable")
        return SourceKeysInfo(
            keys_info,
            export_receipt=result.get("export_receipt"),
            raw_keys_info=result.get("_raw_keys_info") if result.get("export_receipt") else None,
        )


class NativeHistoryClient(_HttpJsonClient):
    """The target's version-two history import API."""

    def __init__(self, project: str, *, session: requests.Session | None = None):
        super().__init__(
            "/history-imports/" + _project_path(project), session=session
        )

    def create(
        self,
        key: str,
        spec: dict,
        *,
        page_token: str | None = None,
        export_receipt: str | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> dict:
        """Create or re-find the job for ``key``; returns ``{"job", "uploads"}``.

        Create is idempotent on the key, so repeating it serves resume and
        lost-response recovery: the response always carries the job's current
        state and one page of upload receipts. Repeat with the same key and
        spec and the returned next_page_token to resume listing. On the first
        page a structured 404 means the target project does not exist yet
        (TargetProjectMissing); an unstructured 404 means the route is absent
        or disabled (NativeImportUnavailable). A pre-acceptance 422 with an
        `error_code` classifies into NativeImportUnavailable or
        NativeImportLimits. 429 pressure is retried on the shared jittered
        backoff, honoring Retry-After.
        """

        def classify(exc: NativeHistoryError) -> None:
            if exc.status == 404:
                if exc.structured:
                    raise TargetProjectMissing("target project does not exist yet")
                raise NativeImportUnavailable(exc.status, "create", exc.detail)
            if exc.status == 422:
                if exc.error_code == "native_import_limits":
                    raise NativeImportLimits(exc.status, "create", exc.detail)
                if exc.error_code == "native_import_unavailable":
                    raise NativeImportUnavailable(exc.status, "create", exc.detail)

        if not key or len(key) > 128:
            raise ValueError(
                "A stable idempotency key of at most 128 characters is required"
            )
        delays = iter(export_retry_delays())
        body = {"idempotency_key": key, "spec": spec}
        if export_receipt:
            body["export_receipt"] = export_receipt
        deadline = time.monotonic() + export_retry_seconds()
        while True:
            try:
                return self._request(
                    "POST",
                    "",
                    operation="create",
                    json=body,
                    on_error=classify if page_token is None else None,
                    params={"page_token": page_token} if page_token is not None else None,
                )
            except NativeHistoryError as exc:
                if exc.status != 429:
                    raise
                wait = retry_wait(exc.retry_after, next(delays, None))
                if wait is None or time.monotonic() + wait > deadline:
                    raise
                sleep(wait)

    def upload(self, job_id: int, partition: dict, directory: Path) -> dict:
        path = self.partition_path(directory, partition["name"])
        self.validate_partition(partition, directory)
        return self._put(job_id, partition["name"], path)

    def upload_keys_info(self, job_id: int, keys_info: dict, path: Path) -> dict:
        self.validate_object(path, keys_info["size"], keys_info["sha256"])
        return self._put(job_id, KEYS_INFO_UPLOAD, path)

    def upload_reference(self, job_id: int, name: str, path: Path, declared: dict) -> dict:
        self.validate_object(path, declared["size"], declared["sha256"])
        return self._put(job_id, name, path)

    def _put(self, job_id: int, name: str, path: Path) -> dict:
        # Reference names are files/<path> and artifacts/<client id>/<path>;
        # the route matches the rest of the URL, so slashes stay literal.
        with path.open("rb") as handle:
            return self._request(
                "PUT",
                self._job_path(job_id) + "/uploads/" + quote(name, safe="/"),
                operation="upload",
                timeout=(10, 600),
                data=handle,
                headers={"Content-Type": "application/octet-stream"},
            )

    def commit(self, job_id: int) -> dict:
        """One synchronous commit attempt; 200 carries the final job."""
        return self._request(
            "POST",
            self._job_path(job_id) + "/commit",
            operation="commit",
            timeout=(10, 16 * 60),
        )

    def commit_until_final(
        self,
        job_id: int,
        *,
        probe: Callable[[], dict] | None = None,
        deadline_seconds: float = 30 * 60,
        sleep: Callable[[float], None] | None = None,
    ) -> dict:
        """Commit until the job is SUCCEEDED; raise on FAILED.

        Any non-200 commit (in progress, 429, 503, 5xx) and any transport
        failure is retryable: commit resumes where the last attempt stopped.
        Before each retry ``probe`` — a repeated create — catches a response
        that was lost after the job finished. Authentication failures and the
        deadline propagate, and the caller resumes the same job later.
        """
        started = time.monotonic()
        delay = 2.0
        while True:
            try:
                job = self.commit(job_id)
                job = job.get("job", job)
            except NativeHistoryError as exc:
                if exc.status in {401, 403}:
                    raise
                job = None
            except (requests.RequestException, OSError):
                job = None
            if (
                job is None
                and probe is not None
                and time.monotonic() - started <= deadline_seconds
            ):
                try:
                    response = probe()
                    job = response.get("job", response)
                except NativeHistoryError as exc:
                    if exc.status in {401, 403}:
                        raise
                    job = None
                except (requests.RequestException, OSError):
                    job = None
            state = (job or {}).get("state")
            if state == "SUCCEEDED":
                return job
            if state == "FAILED":
                raise NativeHistoryImportFailed(
                    job_id, job.get("error_code"), job.get("error_message")
                )
            if state == "CANCELLED":
                raise NativeHistoryJobTerminal(job_id, "CANCELLED")
            if time.monotonic() - started + delay > deadline_seconds:
                raise TimeoutError(
                    f"Parquet history job {job_id} commit did not finish; "
                    "rerun to resume the same job"
                )
            (sleep or time.sleep)(delay)
            delay = min(delay * 2, 60.0)

    @staticmethod
    def file_digests(path: Path) -> tuple[int, str, str]:
        """Size, lowercase SHA256 and lowercase MD5 of one file."""
        sha256 = hashlib.sha256()
        md5 = hashlib.md5(usedforsecurity=False)
        size = 0
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                size += len(chunk)
                sha256.update(chunk)
                md5.update(chunk)
        return size, sha256.hexdigest(), md5.hexdigest()

    @classmethod
    def validate_partition(cls, partition: dict, directory: Path) -> None:
        name = partition["name"]
        path = cls.partition_path(directory, name)
        size, sha256, md5 = cls.file_digests(path)
        if (
            size != partition["size"]
            or sha256 != partition["sha256"]
            or ("md5" in partition and md5 != partition["md5"])
        ):
            raise ValueError(f"Native partition {name} does not match its manifest")

    @classmethod
    def validate_object(cls, path: Path, size: int, sha256: str) -> None:
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Native object {path.name} must be a regular bundle file")
        actual_size, actual_sha256, _ = cls.file_digests(path)
        if actual_size != size or actual_sha256 != sha256:
            raise ValueError(f"Native object {path.name} does not match its manifest")

    @staticmethod
    def _job_path(job_id: int) -> str:
        if isinstance(job_id, bool) or not isinstance(job_id, int) or job_id <= 0:
            raise ValueError("Parquet history job id must be a positive integer")
        return f"/{job_id}"

    @staticmethod
    def partition_path(directory: Path, name: str) -> Path:
        if not name.endswith(".parquet") or Path(name).name != name or "\\" in name:
            raise ValueError("Native partition must be a plain .parquet filename")
        path = directory / name
        if directory.is_symlink() or path.is_symlink() or not path.is_file():
            raise ValueError("Native partition must be a regular bundle file")
        return path


def md5_hex_from_manifest(digest: str) -> str | None:
    """Artifact manifests store base64 MD5; the import spec wants lowercase hex."""
    try:
        raw = base64.b64decode(digest, validate=True)
    except (ValueError, TypeError):
        return None
    return raw.hex() if len(raw) == 16 else None


def collect_create_uploads(
    first_page: dict, next_page: Callable[[str], dict]
) -> dict:
    """Collect Create receipts before choosing which staged files to upload."""
    page = first_page
    token = page.get("next_page_token")
    if token is None or token == "":
        return page
    job_id = page["job"]["id"]
    uploads = list(page["uploads"])
    seen = set()
    while token is not None and token != "":
        if not isinstance(token, str) or token in seen:
            raise ValueError("Parquet Create returned an invalid or repeated page token")
        seen.add(token)
        page = next_page(token)
        if page["job"]["id"] != job_id or isinstance(page["job"]["id"], bool):
            raise ValueError("Parquet Create pagination returned a different job")
        uploads.extend(page["uploads"])
        token = page.get("next_page_token")
    return {**page, "uploads": uploads}


def upload_staged_objects(
    client: NativeHistoryClient,
    job_id: int,
    spec: dict,
    directory: Path,
    keys_info_path: Path,
    *,
    selected: set[str],
    recreate: Callable[[], Any],
    upload: Callable[..., Any] | None = None,
    references: list[tuple[str, Path, dict]] | None = None,
    reference_workers: int = 8,
) -> None:
    """Upload KeysInfo and every unselected partition.

    A 409 saying the import has no history artifact yet means create did not
    finish its reservation: create again with the same key, then retry once.
    """
    call = upload or (lambda fn, *args: fn(*args))

    def put(fn, *args):
        # Uploads are idempotent: the server keys each staged object by name,
        # so a retry resumes or replaces it. 408/429/502/503/504 plus dropped
        # connections and timeouts retry on the shared jittered schedule that
        # honors Retry-After, bounded by WANDB_MIGRATE_NATIVE_UPLOAD_RETRY_SECONDS
        # (default 300 s; 0 disables retrying).
        delays = iter(export_retry_delays(native_upload_retry_seconds()))

        def wait_or_stop(retry_after: float | None) -> bool:
            wait = retry_wait(retry_after, next(delays, None))
            if wait is None:
                return False
            time.sleep(wait)
            return True

        while True:
            try:
                return call(fn, *args)
            except NativeHistoryError as exc:
                if exc.status == 409 and "history artifact" in exc.detail.lower():
                    # Create did not finish its reservation; recreate and retry once.
                    recreate()
                    return call(fn, *args)
                if (
                    exc.status in _RETRYABLE_UPLOAD_STATUSES
                    and wait_or_stop(exc.retry_after)
                ):
                    continue
                raise
            except (requests.RequestException, OSError):
                if wait_or_stop(None):
                    continue
                raise

    if KEYS_INFO_UPLOAD not in selected:
        put(client.upload_keys_info, job_id, spec["keys_info"], keys_info_path)
    for partition in spec["snapshot"]["partitions"]:
        if partition["name"] not in selected:
            put(client.upload, job_id, partition, directory)
    pending = [item for item in (references or []) if item[0] not in selected]
    if pending:
        from concurrent.futures import ThreadPoolExecutor

        # Timed in the calling thread: worker threads see a different timing
        # ContextVar, so an inner timed_call records nothing for this block.
        with phase("native_references"):
            with ThreadPoolExecutor(max_workers=reference_workers) as pool:
                for result in pool.map(
                    lambda item: put(client.upload_reference, job_id, *item), pending
                ):
                    del result



def main() -> None:
    """Submit or resume an internal native-only import, without SDK replay."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project")
    parser.add_argument("spec", type=Path)
    parser.add_argument(
        "partition_directory",
        type=Path,
        help=f"Directory holding the partitions and {KEYS_INFO_UPLOAD}",
    )
    parser.add_argument("--idempotency-key", required=True)
    parser.add_argument(
        "--job-id", type=int, help="Expected job identity when resuming"
    )
    args = parser.parse_args()
    if args.spec.stat().st_size > MAX_RESPONSE_BYTES:
        parser.error("The spec must be no larger than 2 MiB")
    spec = json.loads(args.spec.read_text())
    receipt = spec.pop("export_receipt", None)
    client = NativeHistoryClient(args.project)

    def create(page_token=None):
        return client.create(args.idempotency_key, spec, page_token=page_token, export_receipt=receipt)

    keys_info_path = args.partition_directory / KEYS_INFO_UPLOAD
    client.validate_object(
        keys_info_path, spec["keys_info"]["size"], spec["keys_info"]["sha256"]
    )
    for partition in spec["snapshot"]["partitions"]:
        client.validate_partition(partition, args.partition_directory)
    try:
        response = create()
    except NativeImportUnavailable as exc:
        parser.error(str(exc))
    job = response.get("job", response)
    job_id = job["id"]
    print(json.dumps({"job_id": job_id, "state": job["state"]}), flush=True)
    if args.job_id is not None and args.job_id != job_id:
        parser.error("Idempotency key resolved to a different job than --job-id")
    response = collect_create_uploads(
        response, create
    )
    job = response.get("job", response)
    if job["state"] == "STAGING":
        selected = {
            item["partition_name"]
            for item in response.get("uploads", [])
            if item.get("state") == "SELECTED"
        }
        upload_staged_objects(
            client,
            job_id,
            spec,
            args.partition_directory,
            keys_info_path,
            selected=selected,
            recreate=create,
        )
    if job["state"] != "SUCCEEDED":
        job = client.commit_until_final(
            job_id, probe=create
        )
    print(json.dumps(job), flush=True)


if __name__ == "__main__":
    main()
