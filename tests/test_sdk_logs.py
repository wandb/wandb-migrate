"""The debug-log scan that stands in for the SDK's missing upload-failure signal.

These logs are wandb-core's, not ours: the record shapes are validated against
the pinned SDK release, and the fixtures below mirror the real slog
JSON output (one ERROR per failed upload task, carrying the task description
as a ``task`` attribute).
"""

from __future__ import annotations

import json
from pathlib import Path

from wandb_migrate.sdk_logs import failed_file_uploads


def _upload_error_line(
    name: str,
    msg: str = "file transfer: upload: failed to upload: status: 405 Method Not Allowed: body: <error/>",
) -> str:
    return json.dumps(
        {
            "time": "2026-08-12T10:00:00-07:00",
            "level": "ERROR",
            "msg": msg,
            "task": (
                f"DefaultUploadTask{{FileKind: 2, Path: /scratch/files/{name}, "
                f"Name: {name}, Url: https://target.example.com/storage?sig=x, "
                "Size: 123}"
            ),
        }
    )


def _write_log(tmp_path: Path, lines: list[str]) -> Path:
    log = tmp_path / "debug-internal.log"
    log.write_text("\n".join(lines) + "\n")
    return log


def test_failed_uploads_are_reported_per_task_with_file_names(tmp_path) -> None:
    log = _write_log(
        tmp_path,
        [
            json.dumps({"level": "INFO", "msg": "handler: started"}),
            _upload_error_line("media/images/step_0.png"),
            _upload_error_line("wandb-summary.json"),
        ],
    )

    failures = failed_file_uploads(log)

    assert len(failures) == 2
    assert failures[0].startswith("media/images/step_0.png: ")
    assert failures[1].startswith("wandb-summary.json: ")
    assert "405" in failures[0]


def test_scan_ignores_everything_that_is_not_a_failed_upload(tmp_path) -> None:
    log = _write_log(
        tmp_path,
        [
            "not json at all",
            json.dumps({"level": "INFO", "msg": "default file transfer: uploading file"}),
            # A failed *download* task goes through the same choke point but
            # is not an upload failure.
            json.dumps(
                {
                    "level": "ERROR",
                    "msg": "download failed: status: 404",
                    "task": "DefaultDownloadTask{FileKind: 0, Path: /x, Name: x, Url: u, Size: 0}",
                }
            ),
            # Unrelated ERROR records (filestream, sender) must not count as
            # upload failures.
            json.dumps({"level": "ERROR", "msg": "sender: sendRecord: unexpected type"}),
            json.dumps(["level", "ERROR"]),  # JSON but not an object
        ],
    )

    assert failed_file_uploads(log) == []


def test_create_run_files_batch_failure_is_reported_without_a_name(tmp_path) -> None:
    # When the batch call that creates upload URLs fails, no upload tasks were
    # ever scheduled, so there is no per-file record to name.
    msg = "runfiles: CreateRunFiles returned error: returned error 401: unauthorized"
    log = _write_log(tmp_path, [json.dumps({"level": "ERROR", "msg": msg})])

    assert failed_file_uploads(log) == [msg]


def test_long_error_bodies_are_flattened_and_truncated(tmp_path) -> None:
    # Upload errors carry up to 1 KiB of HTTP response body, possibly
    # multi-line; the ledger entry needs the diagnosis, not the payload.
    msg = (
        "file transfer: upload: failed to upload: status: 405 Method Not "
        "Allowed: body: <html>\n" + "x" * 2000 + "\n</html>"
    )
    log = _write_log(tmp_path, [_upload_error_line("media/table.json", msg=msg)])

    (failure,) = failed_file_uploads(log)

    assert failure.startswith("media/table.json: file transfer: upload: failed to upload")
    assert "\n" not in failure
    assert len(failure) < 300
    assert failure.endswith(" ...")


def test_missing_or_unreadable_log_detects_nothing(tmp_path) -> None:
    # The scan fails open: a missing log must not fail an otherwise clean
    # import (e.g. an SDK layout change would degrade detection, not imports).
    assert failed_file_uploads(tmp_path / "does-not-exist.log") == []


def test_upload_task_without_parseable_name_still_counts(tmp_path) -> None:
    # The count must stay truthful even if the task string's shape drifts;
    # only the name extraction degrades.
    log = _write_log(
        tmp_path,
        [
            json.dumps(
                {
                    "level": "ERROR",
                    "msg": "file transfer: upload: failed to upload: status: 405",
                    "task": "DefaultUploadTask{reshaped}",
                }
            )
        ],
    )

    (failure,) = failed_file_uploads(log)

    assert failure.startswith("<unknown file>: ")
