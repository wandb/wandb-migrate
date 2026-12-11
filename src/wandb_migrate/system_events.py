"""Exact system-metrics replay via filestream (client-side only).

Downloads every live events row from a source run (no downsampling) and
re-uploads them as ``wandb-events.jsonl`` chunks on a destination run.

This does NOT use ``run.history(stream="system")`` (default samples=500).
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests
import wandb

from wandb_migrate.media import round_floats
from wandb_migrate.models import ProjectRef
from wandb_migrate.paths import safe_join
from wandb_migrate.pressure import parse_retry_after
from wandb_migrate.progress import emit
from wandb_migrate.sdk_settings import application_headers, sdk_settings
from wandb_migrate.source_reads import export_retry_delays, retry_wait

# SDK exit codes that make the server derive each replayable terminal state.
# `crashed` has no exit code: no API can set it (a server-enforced limit).
TERMINAL_EXIT_CODES = {"failed": 1, "killed": 255}


def terminal_exit_code(state: Any) -> int:
    return TERMINAL_EXIT_CODES.get(str(state or ""), 0)

EVENTS_FNAME = "wandb-events.jsonl"
EVENTS_MANIFEST = "events_manifest.json"
DEFAULT_BATCH_SIZE = 200

#: Statuses that mean the target rejected the post without processing it, so
#: resending the same chunk is safe. Only rate limiting qualifies: 5xx
#: (including a generic 503, which proxies also return on upstream resets)
#: may mean the write landed, and resending would rely on same-offset
#: overwrite semantics that are protocol-implied rather than guaranteed.
FILESTREAM_REJECTED_STATUSES = frozenset({429})
#: Retry-admission budget per post; an in-flight request may finish after it.
FILESTREAM_RETRY_ENV_VAR = "WANDB_MIGRATE_FILESTREAM_RETRY_SECONDS"
FILESTREAM_RETRY_SECONDS = 300.0
#: Below this much remaining budget another attempt is not worth starting.
_FILESTREAM_MIN_ATTEMPT_SECONDS = 1.0


def filestream_retry_seconds() -> float:
    """Read the per-post retry budget; zero disables retries, not the first attempt."""
    raw = os.environ.get(FILESTREAM_RETRY_ENV_VAR)
    if raw is None:
        return FILESTREAM_RETRY_SECONDS
    try:
        value = float(raw)
    except ValueError:
        return FILESTREAM_RETRY_SECONDS
    if not math.isfinite(value):
        return FILESTREAM_RETRY_SECONDS
    return max(0.0, value)


@dataclass(frozen=True)
class RunRef:
    entity: str
    project: str
    run_id: str

    @classmethod
    def parse(cls, value: str) -> RunRef:
        parts = value.strip("/").split("/")
        if len(parts) != 3 or not all(parts):
            raise ValueError(f"run refs must use entity/project/run_id, got {value!r}")
        return cls(entity=parts[0], project=parts[1], run_id=parts[2])

    @property
    def path(self) -> str:
        return f"{self.entity}/{self.project}/{self.run_id}"


@dataclass(frozen=True)
class SystemEventsReplayOptions:
    batch_size: int = DEFAULT_BATCH_SIZE
    verify: bool = True
    live: bool = False
    skip_create_dest: bool = False
    verify_retries: int = 8
    verify_retry_delay_s: float = 5.0
    # Exit code for the closing completion. None = keep the destination's
    # current state when replaying onto an existing run, else 0.
    exitcode: int | None = None


def replay_exit_code(
    options: Any, dest_api: Any, dest: ProjectRef, run_id: str
) -> int:
    """Exit code the standalone replay's closing completion must carry.

    The completion re-derives the run's state from its exit code, so replaying
    onto an existing failed/killed run with a 0 would flip it to finished.
    """
    if options.exitcode is not None:
        return int(options.exitcode)
    if not options.skip_create_dest:
        return 0
    from wandb_migrate.source_reads import default_wandb_api

    api = dest_api or default_wandb_api()
    try:
        state = api.run(f"{dest.path}/{run_id}").state
    except Exception as exc:
        raise ValueError(
            f"could not read the state of destination run {dest.path}/{run_id} "
            f"to preserve it ({exc}); pass --exitcode explicitly "
            "(1 failed, 255 killed, 0 finished)"
        ) from exc
    return terminal_exit_code(state)


def read_events_jsonl(path: str | Path) -> list[str]:
    lines: list[str] = []
    for raw in Path(path).read_text().splitlines():
        raw = raw.strip()
        if raw:
            lines.append(raw)
    return lines


def write_events_jsonl(path: str | Path, lines: list[str]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()
    with target.open("w", encoding="utf-8") as handle:
        for line in lines:
            handle.write(line.rstrip("\n"))
            handle.write("\n")


class PartialEventLines(RuntimeError):
    """The server reported more event lines than it returned.

    Deterministic on some legacy runs: ``eventsLineCount`` counts raw stored
    lines while ``events()`` returns only parseable rows, so the counts never
    converge no matter how often the download retries. Carries the rows that
    WERE returned so the caller can keep them instead of discarding the
    run's entire system-metrics stream.
    """

    def __init__(self, lines: list[str], expected: int) -> None:
        super().__init__(
            f"server reported {expected} event lines but returned "
            f"{len(lines)} parseable rows"
        )
        self.lines = lines
        self.expected = expected


def gql_download_event_lines_for_run(run: Any) -> list[str]:
    """Download all live event rows from a public ``wandb.Api`` run object."""
    entity = getattr(run, "entity", None)
    project = getattr(run, "project", None)
    run_id = getattr(run, "id", None)
    if not entity or not project or not run_id:
        raise ValueError("run is missing entity, project, or id for system-events export")
    return gql_download_event_lines_exact_for_exec(
        run,
        RunRef(str(entity), str(project), str(run_id)),
    )


def gql_download_event_lines_exact_for_exec(run: Any, run_ref: RunRef) -> list[str]:
    """Download exact event rows using a run object's ``_exec`` GraphQL helper."""
    expected = _gql_events_line_count_for_exec(run, run_ref)
    if expected == 0:
        return []

    query = """
    query($entity: String!, $project: String!, $name: String!, $samples: Int!) {
      project(name: $project, entityName: $entity) {
        run(name: $name) {
          eventsLineCount
          events(samples: $samples)
        }
      }
    }"""
    res = run._exec(
        query,
        entity=run_ref.entity,
        project=run_ref.project,
        name=run_ref.run_id,
        samples=expected,
    )
    run_node = res["project"]["run"]
    reported = int(run_node["eventsLineCount"] or 0)
    lines: list[str] = list(run_node["events"] or [])

    if reported != expected:
        raise RuntimeError(
            f"eventsLineCount changed during download ({expected} -> {reported})"
        )
    if len(lines) != expected:
        if lines and _all_lines_parse(lines):
            # Every returned row is valid JSON: the shortfall is the
            # eventsLineCount-vs-events() legacy mismatch, not truncation.
            raise PartialEventLines(lines, expected)
        raise RuntimeError(
            f"exact download failed: expected {expected} event lines, got {len(lines)}. "
            "Try a local wandb-events.jsonl export or ensure the run finished exporting."
        )
    return lines


def _all_lines_parse(lines: list[str]) -> bool:
    for line in lines:
        try:
            if not isinstance(json.loads(line), dict):
                return False
        except (ValueError, TypeError):
            return False
    return True


def _gql_events_line_count_for_exec(run: Any, run_ref: RunRef) -> int:
    query = """
    query($entity: String!, $project: String!, $name: String!) {
      project(name: $project, entityName: $entity) {
        run(name: $name) {
          eventsLineCount
        }
      }
    }"""
    res = run._exec(
        query,
        entity=run_ref.entity,
        project=run_ref.project,
        name=run_ref.run_id,
    )
    count = res["project"]["run"]["eventsLineCount"]
    return int(count or 0)


def normalize_event_rows_for_compare(
    lines: list[str], ndigits: int = 6
) -> list[dict[str, Any]]:
    """Canonicalize event lines into rows suitable for content parity checks.

    Raw string equality never holds across a correct replay: importing
    re-serializes each line and force-adds the ``_wandb`` marker
    (``ensure_wandb_marker``), and the backend can re-emit floats with
    different precision. Parse each line, drop the marker, and round floats
    so both sides reduce to comparable dicts.
    """
    rows: list[dict[str, Any]] = []
    for line in lines:
        row = json.loads(line)
        if isinstance(row, dict):
            row = {key: val for key, val in row.items() if key != "_wandb"}
        rows.append(round_floats(row, ndigits))
    return rows


def ensure_wandb_marker(line: str) -> str:
    """Add ``_wandb`` only when missing; otherwise preserve the line verbatim."""
    if '"_wandb"' in line or "'_wandb'" in line:
        return line
    row = json.loads(line)
    row["_wandb"] = True
    return json.dumps(row, separators=(",", ":"))


def _prepare_event_line(line: str) -> str:
    """Replay measured fields, omitting null padding from compacted reads.

    System-event columns are flattened. A null is an absent measurement;
    replaying it can erase the latest numeric value used by the destination
    to select columns for compaction. Keep rows, timestamps, zeros and
    duplicate measurements intact. This does not apply to run history.
    """
    row = json.loads(line)
    sparse = {k: v for k, v in row.items() if v is not None or k.startswith("_")}
    if len(sparse) != len(row):
        line = json.dumps(sparse, separators=(",", ":"))
    return ensure_wandb_marker(line)


def gql_events_line_count(api: wandb.Api, run_ref: RunRef) -> int:
    run = api.run(run_ref.path)
    return _gql_events_line_count_for_exec(run, run_ref)


def gql_download_event_lines_exact(api: wandb.Api, run_ref: RunRef) -> list[str]:
    """Download all live event rows as raw JSON strings (no downsampling)."""
    run = api.run(run_ref.path)
    return gql_download_event_lines_exact_for_exec(run, run_ref)


def filestream_url(base_url: str, entity: str, project: str, run_id: str) -> str:
    """Build a filestream endpoint URL with each identifier encoded.

    These identifiers reach here from a bundle's ``clone_spec.json`` and run
    index, not only from a parsed CLI ref, so a value containing '/', '?' or
    '#' would otherwise repoint an authenticated POST at a different endpoint
    on the target server. Encoding every segment keeps the request shape fixed
    regardless of what the bundle says.
    """
    segments = "/".join(quote(part, safe="") for part in (entity, project, run_id))
    return f"{base_url.rstrip('/')}/files/{segments}/file_stream"


def post_filestream(url: str, api_key: str, payload: dict[str, Any], *, timeout: float) -> None:
    """POST one payload, retrying 429 responses at the same offset.

    Retry-After is honored but never shortens the jittered backoff, and an
    exhausted schedule stops retrying. Request time and
    waits count toward the retry budget, but an in-flight request may finish
    after it. Requests' timeout bounds connection/read inactivity, not total
    duration. Zero budget allows the initial attempt without any retries.
    """
    budget = filestream_retry_seconds()
    deadline = time.monotonic() + budget
    delays = iter(export_retry_delays(budget))
    attempt_timeout = timeout
    while True:
        resp = requests.post(
            url,
            json=payload,
            auth=("api", api_key),
            headers=application_headers(),
            timeout=attempt_timeout,
        )
        if resp.status_code not in FILESTREAM_REJECTED_STATUSES:
            resp.raise_for_status()
            return
        backoff = next(delays, None)
        wait = retry_wait(parse_retry_after(resp.headers.get("Retry-After")), backoff)
        remaining = deadline - time.monotonic()
        if wait is None or remaining - wait < _FILESTREAM_MIN_ATTEMPT_SECONDS:
            resp.raise_for_status()
        time.sleep(wait)
        remaining = deadline - time.monotonic()
        if remaining < _FILESTREAM_MIN_ATTEMPT_SECONDS:
            resp.raise_for_status()
        attempt_timeout = min(timeout, remaining)


def filestream_push(
    base_url: str,
    api_key: str,
    entity: str,
    project: str,
    run_id: str,
    lines: list[str],
    offset: int,
) -> None:
    post_filestream(
        filestream_url(base_url, entity, project, run_id),
        api_key,
        {"files": {EVENTS_FNAME: {"offset": offset, "content": lines}}, "dropped": 0},
        timeout=120,
    )


def filestream_complete(
    base_url: str,
    api_key: str,
    entity: str,
    project: str,
    run_id: str,
    exitcode: int = 0,
) -> None:
    post_filestream(
        filestream_url(base_url, entity, project, run_id),
        api_key,
        {"complete": True, "exitcode": exitcode, "dropped": 0, "uploaded": []},
        timeout=60,
    )


def upload_event_lines(
    base_url: str,
    api_key: str,
    entity: str,
    project: str,
    run_id: str,
    lines: list[str],
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    post_finish: bool = True,
    exitcode: int = 0,
) -> int:
    prepared = [_prepare_event_line(line) for line in lines]
    offset = 0
    try:
        for i in range(0, len(prepared), batch_size):
            batch = prepared[i : i + batch_size]
            filestream_push(base_url, api_key, entity, project, run_id, batch, offset)
            offset += len(batch)
    except Exception:
        if post_finish:
            close_after_failed_replay(base_url, api_key, entity, project, run_id, exitcode)
        raise
    if post_finish:
        filestream_complete(base_url, api_key, entity, project, run_id, exitcode=exitcode)
    return len(prepared)


def close_after_failed_replay(
    base_url: str, api_key: str, entity: str, project: str, run_id: str, exitcode: int
) -> None:
    """Best-effort completion after a replay gave up partway.

    Replay posts reopen the finished run; without a closing completion the
    server later times it out as ``crashed``. Closing with the real exit code
    keeps the state right while the original error still fails the import.
    """
    try:
        filestream_complete(base_url, api_key, entity, project, run_id, exitcode=exitcode)
    except Exception as exc:  # the replay error is the one that matters
        emit(f"  could not close run {run_id} after a failed replay: {exc}")


def verify_destination_count(
    api: wandb.Api,
    run_ref: RunRef,
    expected: int,
) -> int:
    got = gql_events_line_count(api, run_ref)
    if got != expected:
        raise RuntimeError(
            f"destination verification failed: expected {expected} events, got {got}"
        )
    return got


def create_destination_run(
    dest: ProjectRef,
    *,
    run_id: str | None = None,
    run_name: str | None = None,
) -> str:
    kwargs: dict[str, Any] = {
        "entity": dest.entity,
        "project": dest.project,
        # console="off" keeps this process's own output out of the destination
        # run's console logs, which must contain only replayed lines.
        "settings": sdk_settings(
            wandb, silent=True, init_timeout=300, console="off"
        ),
        "reinit": "create_new",
    }
    if run_id:
        kwargs["id"] = run_id
        kwargs["resume"] = "allow"
    if run_name:
        kwargs["name"] = run_name
    run = wandb.init(**kwargs)
    rid = run.id
    run.finish()
    return rid


class SystemEventsReplayer:
    def __init__(
        self,
        *,
        source_api: wandb.Api | None = None,
        dest_api: wandb.Api | None = None,
    ) -> None:
        self._source_api = source_api
        self._dest_api = dest_api

    def download_lines(self, source: RunRef) -> list[str]:
        api = self._source_api or wandb.Api()
        return gql_download_event_lines_exact(api, source)

    def replay(
        self,
        *,
        lines: list[str],
        dest: ProjectRef,
        dest_base_url: str,
        dest_api_key: str,
        dest_run_id: str | None = None,
        dest_run_name: str | None = None,
        options: SystemEventsReplayOptions | None = None,
    ) -> dict[str, Any]:
        options = options or SystemEventsReplayOptions()
        resolved_run_id = dest_run_id

        if options.skip_create_dest:
            if not resolved_run_id:
                raise ValueError("--dest-run-id is required with --skip-create-dest")
        elif options.live:
            init_kwargs: dict[str, Any] = {
                "entity": dest.entity,
                "project": dest.project,
                "settings": sdk_settings(wandb, silent=True),
            }
            if resolved_run_id:
                init_kwargs["id"] = resolved_run_id
                init_kwargs["resume"] = "allow"
            if dest_run_name:
                init_kwargs["name"] = dest_run_name
            run = wandb.init(**init_kwargs)
            resolved_run_id = run.id
        else:
            resolved_run_id = create_destination_run(
                dest,
                run_id=resolved_run_id,
                run_name=dest_run_name,
            )

        assert resolved_run_id is not None
        uploaded = upload_event_lines(
            dest_base_url,
            dest_api_key,
            dest.entity,
            dest.project,
            resolved_run_id,
            lines,
            batch_size=options.batch_size,
            post_finish=not options.live,
            exitcode=0 if options.live else replay_exit_code(
                options, self._dest_api, dest, resolved_run_id
            ),
        )

        if options.live:
            wandb.finish()

        dest_ref = RunRef(dest.entity, dest.project, resolved_run_id)
        verified = uploaded
        if options.verify:
            api = self._dest_api or wandb.Api()
            for attempt in range(options.verify_retries):
                if attempt:
                    time.sleep(options.verify_retry_delay_s)
                try:
                    verified = verify_destination_count(api, dest_ref, uploaded)
                    break
                except RuntimeError:
                    if attempt == options.verify_retries - 1:
                        raise

        return {
            "destination": dest_ref.path,
            "uploaded": uploaded,
            "verified": verified,
        }


def import_run_system_events(
    bundle_root: Path,
    record: dict[str, Any],
    target: ProjectRef,
    *,
    run_id: str,
    exitcode: int = 0,
) -> int:
    """Replay bundled ``wandb-events.jsonl`` lines onto an already-finished run.

    The trailing filestream completion makes the server re-derive the run's
    terminal state from ``exitcode``, so it must carry the run's real exit
    code (1 failed, 255 killed) — a hard-coded 0 flips a finished ``failed``
    run to ``finished``.
    """
    events_path = (
        safe_join(bundle_root, str(record["bundle_path"] or ""), kind="run bundle_path")
        / EVENTS_FNAME
    )
    if not events_path.exists():
        return 0

    lines = read_events_jsonl(events_path)
    if not lines:
        return 0

    base_url = os.environ.get("WANDB_BASE_URL", "").rstrip("/")
    api_key = os.environ.get("WANDB_API_KEY", "")
    if not base_url or not api_key:
        raise ValueError(
            "WANDB_BASE_URL and WANDB_API_KEY are required to import system events"
        )

    return upload_event_lines(
        base_url,
        api_key,
        target.entity,
        target.project,
        run_id,
        lines,
        post_finish=True,
        exitcode=exitcode,
    )
