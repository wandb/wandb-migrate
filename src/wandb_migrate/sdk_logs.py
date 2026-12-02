"""Detect run-file upload failures in the W&B SDK's per-run debug log.

The pinned SDK gives the importing process no programmatic
signal when a run-file upload fails. Uploads happen inside the wandb-core
service process; ``run.finish()`` waits for them but returns normally
whether they succeeded or not, and the final exit stats count a failed
upload exactly like a successful one (the task-completion callback records
the file as fully uploaded even when the task errored). Four media uploads
rejected with HTTP 405 therefore look, from the importing process,
identical to four successes.

The one in-process record of the failure is wandb-core's per-run
``debug-internal.log``. Its file-transfer manager logs one ERROR record per
upload task that failed for any reason, always attaching the task
description as a ``task`` attribute::

    {"time": "...", "level": "ERROR",
     "msg": "file transfer: upload: failed to upload: status: 405 ...",
     "task": "DefaultUploadTask{FileKind: 2, Path: /...,
              Name: media/images/step_0.png, Url: https://..., Size: 123}"}

The ``task`` attribute is the match anchor rather than the message text,
because the message varies by failure mode (HTTP status errors, exhausted
network retries, unreadable local files) while the attribute is attached by
the single choke point every failed transfer task passes through. The one
failure mode without a task record — the batch call that creates upload
URLs failing outright, so no tasks were ever scheduled — is matched by its
message prefix instead.

Matching log text is normally too fragile to build on; here it is tenable
because the dependency pins freeze the tested SDK release. The scan fails open: a missing or unreadable
log detects nothing rather than failing the import.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

# File name inside wandb-core's task description, e.g.
# "DefaultUploadTask{FileKind: 2, Path: /..., Name: media/x.png, Url: ...}".
_TASK_NAME_RE = re.compile(r"\bName: (?P<name>.*?), Url: ")

# Upload errors embed up to 1 KiB of HTTP response body; keep enough to
# diagnose (status line plus the body's opening) without flooding the ledger.
_MAX_DETAIL_CHARS = 200


def failed_file_uploads(log_path: Path) -> list[str]:
    """Describe every run-file upload the SDK recorded as failed.

    Returns one ``<run file name>: <error text>`` entry per failed upload
    task in the run's ``debug-internal.log``, plus one bare-text entry per
    batch that could not even create upload URLs (those records do not say
    which files were in the batch). An empty list means the log records no
    upload failures — or the log itself is missing or unreadable, which is
    deliberately not an import failure.
    """
    try:
        lines = log_path.read_text(errors="replace").splitlines()
    except OSError:
        return []

    failures: list[str] = []
    for line in lines:
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if not isinstance(record, dict) or record.get("level") != "ERROR":
            continue
        message = _flatten(str(record.get("msg", "")))
        task = str(record.get("task", ""))
        if "UploadTask" in task:
            match = _TASK_NAME_RE.search(task)
            name = match.group("name") if match else "<unknown file>"
            failures.append(f"{name}: {_truncate(message)}")
        elif message.startswith("runfiles: CreateRunFiles returned error"):
            failures.append(_truncate(message))
    return failures


def _flatten(text: str) -> str:
    return " ".join(text.split())


def _truncate(text: str) -> str:
    if len(text) <= _MAX_DETAIL_CHARS:
        return text
    return text[:_MAX_DETAIL_CHARS] + " ..."
