from __future__ import annotations

import io
import os
import sys
from pathlib import Path

from wandb_migrate.stderr_filter import (
    SuppressStepGuardWarnings,
    is_step_guard_warning,
)

# The literal line the SDK emits once per history row it refuses.
STEP_GUARD_LINE = (
    "wandb: WARNING Tried to log to step 125 that is less than the current step "
    "126. Steps must be monotonically increasing, so this data will be ignored. "
    "See https://wandb.me/define-metric to log data out of order.\n"
)


def test_recognizes_the_sdk_step_guard_warning() -> None:
    assert is_step_guard_warning(STEP_GUARD_LINE)


def test_does_not_swallow_other_warnings() -> None:
    # Suppression must stay surgical: everything except the dropped-row
    # warning has to reach the operator.
    for line in (
        "wandb: WARNING Artifact upload failed, retrying\n",
        "wandb-migrate: importing run 3/10 (30%): abc123 ...\n",
        "wandb: WARNING Deprecated setting, use define_metric instead\n",
        "",
    ):
        assert not is_step_guard_warning(line)


def _run_with_filter(tmp_path: Path, monkeypatch, lines: list[str]):
    """Write lines to the real stderr descriptor under the filter.

    The warning originates in the wandb-core process, which inherits this
    process's stderr descriptor, so the test writes at the descriptor level
    rather than through ``sys.stderr`` to reproduce that path faithfully.
    """
    captured = tmp_path / "stderr.txt"
    with open(captured, "w", encoding="utf-8") as fake_stderr:
        monkeypatch.setattr(sys, "stderr", fake_stderr)
        with SuppressStepGuardWarnings() as filt:
            for line in lines:
                os.write(fake_stderr.fileno(), line.encode())
        dropped = filt.dropped_rows
    return dropped, captured.read_text()


def test_drops_step_guard_lines_and_counts_them(tmp_path, monkeypatch) -> None:
    dropped, text = _run_with_filter(
        tmp_path,
        monkeypatch,
        [STEP_GUARD_LINE, STEP_GUARD_LINE, STEP_GUARD_LINE],
    )

    assert dropped == 3  # one per refused history row
    assert "monotonically increasing" not in text


def test_passes_everything_else_through_in_order(tmp_path, monkeypatch) -> None:
    dropped, text = _run_with_filter(
        tmp_path,
        monkeypatch,
        [
            "wandb-migrate: importing run 1/2 (50%): a ...\n",
            STEP_GUARD_LINE,
            "wandb: WARNING artifact upload retried\n",
            STEP_GUARD_LINE,
            "wandb-migrate: importing run 2/2 (100%): b ...\n",
        ],
    )

    assert dropped == 2
    assert text.splitlines() == [
        "wandb-migrate: importing run 1/2 (50%): a ...",
        "wandb: WARNING artifact upload retried",
        "wandb-migrate: importing run 2/2 (100%): b ...",
    ]


def test_restores_the_descriptor_even_when_the_body_raises(
    tmp_path, monkeypatch
) -> None:
    # A leaked redirection would silently swallow the rest of the migration's
    # output, so the descriptor must be restored on the error path too.
    captured = tmp_path / "stderr.txt"
    with open(captured, "w", encoding="utf-8") as fake_stderr:
        monkeypatch.setattr(sys, "stderr", fake_stderr)
        before = os.fstat(fake_stderr.fileno())
        try:
            with SuppressStepGuardWarnings():
                raise RuntimeError("import blew up")
        except RuntimeError:
            pass
        after = os.fstat(fake_stderr.fileno())

    assert (before.st_dev, before.st_ino) == (after.st_dev, after.st_ino)


def test_is_a_no_op_when_stderr_has_no_descriptor(monkeypatch) -> None:
    # Under a capture harness or an embedded runner, sys.stderr may not be
    # backed by a real descriptor; importing must still work normally.
    monkeypatch.setattr(sys, "stderr", io.StringIO())
    with SuppressStepGuardWarnings() as filt:
        print(STEP_GUARD_LINE, file=sys.stderr, end="")
    assert filt.dropped_rows == 0
    assert "monotonically increasing" in sys.stderr.getvalue()
