"""Exact console-log replay via filestream (client-side only).

Downloads every console log line from a source run through the GraphQL
``logLines`` connection (paginated, no truncation) and re-uploads them as
``output.log`` chunks on a destination run.

Each replayed line uses the structured filestream format the W&B SDK emits::

    {"level":"error","ts":"2023-04-05T10:15:30.000000","label":"rank_0","content":"..."}

which preserves the original timestamp, log level, and stream label (e.g.
``rank_0`` from mode="shared" runs). Line numbers are preserved by pushing
each chunk at its original filestream offset.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import wandb

from wandb_migrate.models import ProjectRef
from wandb_migrate.paths import safe_join
from wandb_migrate.sdk_settings import sdk_settings
from wandb_migrate.system_events import (
    RunRef,
    close_after_failed_replay,
    create_destination_run,
    filestream_complete,
    filestream_url,
    replay_exit_code,
    post_filestream,
)

LOGS_FNAME = "output.log"
CONSOLE_LOGS_FNAME = "console_logs.jsonl"
CONSOLE_LOGS_MANIFEST = "console_logs_manifest.json"
DEFAULT_LOGS_BATCH_SIZE = 1000
DEFAULT_LOGS_PAGE_SIZE = 1000


@dataclass(frozen=True)
class ConsoleLogsReplayOptions:
    batch_size: int = DEFAULT_LOGS_BATCH_SIZE
    verify: bool = True
    live: bool = False
    skip_create_dest: bool = False
    verify_retries: int = 8
    verify_retry_delay_s: float = 5.0
    exitcode: int | None = None  # see SystemEventsReplayOptions.exitcode


def _console_logs_api():
    import wandb

    from wandb_migrate.source_reads import env_http_timeout_kwargs

    return wandb.Api(**env_http_timeout_kwargs())


def read_log_rows_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in Path(path).read_text().splitlines():
        raw = raw.strip()
        if raw:
            rows.append(json.loads(raw))
    return rows


def write_log_rows_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True))
            handle.write("\n")


def _gql_log_line_count_for_exec(run: Any, run_ref: RunRef) -> int:
    query = """
    query($entity: String!, $project: String!, $name: String!) {
      project(name: $project, entityName: $entity) {
        run(name: $name) {
          logLineCount
        }
      }
    }"""
    res = run._exec(
        query,
        entity=run_ref.entity,
        project=run_ref.project,
        name=run_ref.run_id,
    )
    count = res["project"]["run"]["logLineCount"]
    return int(count or 0)


def gql_log_line_count(api: wandb.Api, run_ref: RunRef) -> int:
    run = api.run(run_ref.path)
    return _gql_log_line_count_for_exec(run, run_ref)


def gql_download_log_rows_for_run(run: Any) -> list[dict[str, Any]]:
    """Download all console log rows from a public ``wandb.Api`` run object."""
    entity = getattr(run, "entity", None)
    project = getattr(run, "project", None)
    run_id = getattr(run, "id", None)
    if not entity or not project or not run_id:
        raise ValueError("run is missing entity, project, or id for console-log export")
    return gql_download_log_rows_for_exec(
        run,
        RunRef(str(entity), str(project), str(run_id)),
    )


def gql_download_log_rows_for_exec(
    run: Any,
    run_ref: RunRef,
    *,
    page_size: int = DEFAULT_LOGS_PAGE_SIZE,
) -> list[dict[str, Any]]:
    """Download every console log line via cursor pagination (ascending order)."""
    query = """
    query($entity: String!, $project: String!, $name: String!, $first: Int!, $after: String) {
      project(name: $project, entityName: $entity) {
        run(name: $name) {
          logLines(first: $first, after: $after, useImprovedPagination: true) {
            edges {
              node {
                label
                level
                line
                number
                timestamp
              }
            }
            pageInfo {
              endCursor
              hasNextPage
            }
          }
        }
      }
    }"""

    rows: list[dict[str, Any]] = []
    after: str | None = None
    while True:
        res = run._exec(
            query,
            entity=run_ref.entity,
            project=run_ref.project,
            name=run_ref.run_id,
            first=page_size,
            after=after,
        )
        connection = (res["project"]["run"] or {}).get("logLines")
        if not connection:
            break
        edges = connection.get("edges") or []
        for edge in edges:
            node = edge["node"]
            rows.append(
                {
                    "number": node.get("number"),
                    "timestamp": node.get("timestamp"),
                    "level": node.get("level"),
                    "label": node.get("label"),
                    "line": node.get("line"),
                }
            )
        page_info = connection.get("pageInfo") or {}
        after = page_info.get("endCursor")
        if not page_info.get("hasNextPage") or not edges or not after:
            break

    # Line numbers drive replay offsets; fill any missing ones positionally
    # so a replay is still possible on stores that do not report them.
    for index, row in enumerate(rows):
        if row.get("number") is None:
            row["number"] = index
    rows.sort(key=lambda row: int(row["number"]))
    return rows


def log_row_to_filestream_line(row: dict[str, Any]) -> str:
    """Serialize a downloaded log row into the structured filestream format."""
    payload: dict[str, Any] = {
        "level": row.get("level") or "info",
        "ts": row.get("timestamp") or "",
        "content": row.get("line") or "",
    }
    if row.get("label"):
        payload["label"] = row["label"]
    return json.dumps(payload, separators=(",", ":"))


def expected_log_line_count(rows: list[dict[str, Any]]) -> int:
    """The ``logLineCount`` a destination reports after an exact replay.

    The backend tracks ``max(offset + len(chunk))``, i.e. the highest line
    number plus one, not the number of distinct rows.
    """
    if not rows:
        return 0
    return max(int(row["number"]) for row in rows) + 1


def filestream_push_logs(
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
        {"files": {LOGS_FNAME: {"offset": offset, "content": lines}}, "dropped": 0},
        timeout=120,
    )


def _contiguous_chunks(
    rows: list[dict[str, Any]], batch_size: int
) -> Iterator[tuple[int, list[dict[str, Any]]]]:
    """Group number-sorted rows into filestream chunks.

    A chunk must be contiguous because the backend assigns line numbers as
    ``chunk offset + index within chunk``; any gap in the source numbering
    starts a new chunk at the new offset.
    """
    chunk: list[dict[str, Any]] = []
    chunk_start = 0
    previous = None
    for row in rows:
        number = int(row["number"])
        if chunk and (previous is None or number != previous + 1 or len(chunk) >= batch_size):
            yield chunk_start, chunk
            chunk = []
        if not chunk:
            chunk_start = number
        chunk.append(row)
        previous = number
    if chunk:
        yield chunk_start, chunk


def upload_log_rows(
    base_url: str,
    api_key: str,
    entity: str,
    project: str,
    run_id: str,
    rows: list[dict[str, Any]],
    *,
    batch_size: int = DEFAULT_LOGS_BATCH_SIZE,
    post_finish: bool = True,
    exitcode: int = 0,
) -> int:
    uploaded = 0
    try:
        for offset, chunk in _contiguous_chunks(rows, batch_size):
            lines = [log_row_to_filestream_line(row) for row in chunk]
            filestream_push_logs(base_url, api_key, entity, project, run_id, lines, offset)
            uploaded += len(lines)
    except Exception:
        if post_finish:
            close_after_failed_replay(base_url, api_key, entity, project, run_id, exitcode)
        raise
    if post_finish:
        filestream_complete(base_url, api_key, entity, project, run_id, exitcode=exitcode)
    return uploaded


def verify_destination_log_count(
    api: wandb.Api,
    run_ref: RunRef,
    expected: int,
) -> int:
    got = gql_log_line_count(api, run_ref)
    if got != expected:
        raise RuntimeError(
            f"destination verification failed: expected {expected} log lines, got {got}"
        )
    return got


class ConsoleLogsReplayer:
    def __init__(
        self,
        *,
        source_api: wandb.Api | None = None,
        dest_api: wandb.Api | None = None,
    ) -> None:
        self._source_api = source_api
        self._dest_api = dest_api

    def download_rows(self, source: RunRef) -> list[dict[str, Any]]:
        api = self._source_api or _console_logs_api()
        run = api.run(source.path)
        return gql_download_log_rows_for_exec(run, source)

    def replay(
        self,
        *,
        rows: list[dict[str, Any]],
        dest: ProjectRef,
        dest_base_url: str,
        dest_api_key: str,
        dest_run_id: str | None = None,
        dest_run_name: str | None = None,
        options: ConsoleLogsReplayOptions | None = None,
    ) -> dict[str, Any]:
        options = options or ConsoleLogsReplayOptions()
        resolved_run_id = dest_run_id

        if options.skip_create_dest:
            if not resolved_run_id:
                raise ValueError("--dest-run-id is required with --skip-create-dest")
        elif options.live:
            init_kwargs: dict[str, Any] = {
                "entity": dest.entity,
                "project": dest.project,
                # console="off" keeps this process's own output from being
                # captured into the destination run's console logs, which
                # would collide with the replayed line numbers.
                "settings": sdk_settings(
                    wandb, silent=True, console="off"
                ),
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
        uploaded = upload_log_rows(
            dest_base_url,
            dest_api_key,
            dest.entity,
            dest.project,
            resolved_run_id,
            rows,
            batch_size=options.batch_size,
            post_finish=not options.live,
            exitcode=0 if options.live else replay_exit_code(
                options, self._dest_api, dest, resolved_run_id
            ),
        )

        if options.live:
            wandb.finish()

        dest_ref = RunRef(dest.entity, dest.project, resolved_run_id)
        expected = expected_log_line_count(rows)
        verified = expected
        if options.verify:
            api = self._dest_api or _console_logs_api()
            for attempt in range(options.verify_retries):
                if attempt:
                    time.sleep(options.verify_retry_delay_s)
                try:
                    verified = verify_destination_log_count(api, dest_ref, expected)
                    break
                except RuntimeError:
                    if attempt == options.verify_retries - 1:
                        raise

        return {
            "destination": dest_ref.path,
            "uploaded": uploaded,
            "verified": verified,
        }


def import_run_console_logs(
    bundle_root: Path,
    record: dict[str, Any],
    target: ProjectRef,
    *,
    run_id: str,
    exitcode: int = 0,
) -> int:
    """Replay bundled console log rows onto an already-finished run.

    ``exitcode`` rides the trailing filestream completion; see
    ``import_run_system_events`` for why it must be the run's real code.
    """
    logs_path = (
        safe_join(bundle_root, str(record["bundle_path"] or ""), kind="run bundle_path")
        / CONSOLE_LOGS_FNAME
    )
    if not logs_path.exists():
        return 0

    rows = read_log_rows_jsonl(logs_path)
    if not rows:
        return 0

    base_url = os.environ.get("WANDB_BASE_URL", "").rstrip("/")
    api_key = os.environ.get("WANDB_API_KEY", "")
    if not base_url or not api_key:
        raise ValueError(
            "WANDB_BASE_URL and WANDB_API_KEY are required to import console logs"
        )

    return upload_log_rows(
        base_url,
        api_key,
        target.entity,
        target.project,
        run_id,
        rows,
        post_finish=True,
        exitcode=exitcode,
    )
