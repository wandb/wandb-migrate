from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from wandb_migrate.console_logs import (
    CONSOLE_LOGS_FNAME,
    ConsoleLogsReplayOptions,
    ConsoleLogsReplayer,
    _contiguous_chunks,
    expected_log_line_count,
    gql_download_log_rows_for_exec,
    gql_download_log_rows_for_run,
    log_row_to_filestream_line,
    read_log_rows_jsonl,
    import_run_console_logs,
    upload_log_rows,
    write_log_rows_jsonl,
)
from wandb_migrate.models import CloneSpec, ProjectRef
from wandb_migrate.runs import RunBundleExporter, RunExportOptions, _import_run
from wandb_migrate.system_events import RunRef


def _row(number: int, line: str = "hello", label: str | None = None, level: str = "info"):
    return {
        "number": number,
        "timestamp": "2026-07-16T18:19:29.123456",
        "level": level,
        "label": label,
        "line": line,
    }


def test_log_rows_jsonl_round_trip(tmp_path: Path) -> None:
    path = tmp_path / CONSOLE_LOGS_FNAME
    rows = [_row(0), _row(1, label="rank_0")]
    write_log_rows_jsonl(path, rows)
    assert read_log_rows_jsonl(path) == rows


def test_log_row_to_filestream_line_with_label() -> None:
    payload = json.loads(log_row_to_filestream_line(_row(0, line="step 1", label="rank_2")))
    assert payload == {
        "level": "info",
        "ts": "2026-07-16T18:19:29.123456",
        "content": "step 1",
        "label": "rank_2",
    }


def test_log_row_to_filestream_line_without_label_defaults_level() -> None:
    row = _row(0, line="plain")
    row["level"] = None
    payload = json.loads(log_row_to_filestream_line(row))
    assert payload == {
        "level": "info",
        "ts": "2026-07-16T18:19:29.123456",
        "content": "plain",
    }


def test_log_row_to_filestream_line_preserves_error_level() -> None:
    payload = json.loads(log_row_to_filestream_line(_row(0, level="error")))
    assert payload["level"] == "error"


def test_contiguous_chunks_splits_on_gaps_and_batch_size() -> None:
    rows = [_row(0), _row(1), _row(2), _row(10), _row(11)]
    chunks = list(_contiguous_chunks(rows, batch_size=2))
    assert [(offset, [r["number"] for r in chunk]) for offset, chunk in chunks] == [
        (0, [0, 1]),
        (2, [2]),
        (10, [10, 11]),
    ]


def test_expected_log_line_count_uses_max_number() -> None:
    assert expected_log_line_count([]) == 0
    assert expected_log_line_count([_row(0), _row(5)]) == 6


@patch("wandb_migrate.console_logs.filestream_complete")
@patch("wandb_migrate.console_logs.filestream_push_logs")
def test_upload_log_rows_pushes_chunks_at_offsets(push: MagicMock, complete: MagicMock) -> None:
    rows = [_row(0), _row(1), _row(5)]
    uploaded = upload_log_rows(
        "https://api.wandb.ai",
        "key",
        "entity",
        "project",
        "run1",
        rows,
        batch_size=100,
        post_finish=True,
    )
    assert uploaded == 3
    assert push.call_count == 2
    offsets = [call.args[6] for call in push.call_args_list]
    assert offsets == [0, 5]
    complete.assert_called_once()


@patch("wandb_migrate.console_logs.filestream_complete")
@patch("wandb_migrate.console_logs.filestream_push_logs")
def test_upload_log_rows_skips_complete_when_live(push: MagicMock, complete: MagicMock) -> None:
    upload_log_rows(
        "https://api.wandb.ai",
        "key",
        "entity",
        "project",
        "run1",
        [_row(0)],
        post_finish=False,
    )
    push.assert_called_once()
    complete.assert_not_called()


def test_gql_download_log_rows_paginates() -> None:
    run_ref = RunRef("entity", "project", "run1")
    fake_run = MagicMock()
    fake_run._exec.side_effect = [
        {
            "project": {
                "run": {
                    "logLines": {
                        "edges": [
                            {"node": {"number": 0, "timestamp": "t0", "level": "info", "label": "rank_0", "line": "a"}},
                            {"node": {"number": 1, "timestamp": "t1", "level": "info", "label": "rank_0", "line": "b"}},
                        ],
                        "pageInfo": {"endCursor": "c1", "hasNextPage": True},
                    }
                }
            }
        },
        {
            "project": {
                "run": {
                    "logLines": {
                        "edges": [
                            {"node": {"number": 2, "timestamp": "t2", "level": "error", "label": "rank_1", "line": "c"}},
                        ],
                        "pageInfo": {"endCursor": "c2", "hasNextPage": False},
                    }
                }
            }
        },
    ]

    rows = gql_download_log_rows_for_exec(fake_run, run_ref, page_size=2)

    assert [row["number"] for row in rows] == [0, 1, 2]
    assert rows[2]["label"] == "rank_1"
    assert fake_run._exec.call_count == 2
    first_kwargs = fake_run._exec.call_args_list[0].kwargs
    assert first_kwargs["first"] == 2
    assert first_kwargs["after"] is None
    assert fake_run._exec.call_args_list[1].kwargs["after"] == "c1"


def test_gql_download_log_rows_fills_missing_numbers() -> None:
    run_ref = RunRef("entity", "project", "run1")
    fake_run = MagicMock()
    fake_run._exec.return_value = {
        "project": {
            "run": {
                "logLines": {
                    "edges": [
                        {"node": {"number": None, "timestamp": "t0", "level": "info", "label": None, "line": "a"}},
                        {"node": {"number": None, "timestamp": "t1", "level": "info", "label": None, "line": "b"}},
                    ],
                    "pageInfo": {"endCursor": None, "hasNextPage": False},
                }
            }
        }
    }

    rows = gql_download_log_rows_for_exec(fake_run, run_ref)
    assert [row["number"] for row in rows] == [0, 1]


def test_gql_download_log_rows_for_run_requires_run_path_fields() -> None:
    run = MagicMock()
    run.entity = None
    with pytest.raises(ValueError, match="console-log export"):
        gql_download_log_rows_for_run(run)


@patch("wandb_migrate.console_logs.verify_destination_log_count", return_value=2)
@patch("wandb_migrate.console_logs.upload_log_rows", return_value=2)
@patch("wandb_migrate.console_logs.create_destination_run", return_value="dest-run")
def test_replayer_replay_post_finish(
    create_run: MagicMock,
    upload: MagicMock,
    verify: MagicMock,
) -> None:
    result = ConsoleLogsReplayer(dest_api=MagicMock()).replay(
        rows=[_row(0), _row(1)],
        dest=ProjectRef(entity="entity", project="project"),
        dest_base_url="https://api.wandb.ai",
        dest_api_key="key",
        dest_run_name="replay-test",
    )
    create_run.assert_called_once()
    upload.assert_called_once()
    verify.assert_called_once()
    assert verify.call_args.args[2] == 2  # expected count from max line number + 1
    assert result["destination"] == "entity/project/dest-run"
    assert result["uploaded"] == 2
    assert result["verified"] == 2


@patch("wandb_migrate.console_logs.wandb")
@patch("wandb_migrate.console_logs.verify_destination_log_count", return_value=1)
@patch("wandb_migrate.console_logs.upload_log_rows", return_value=1)
def test_replayer_replay_live(upload: MagicMock, verify: MagicMock, wandb_mod: MagicMock) -> None:
    fake_run = MagicMock()
    fake_run.id = "live-run"
    wandb_mod.init.return_value = fake_run

    result = ConsoleLogsReplayer(dest_api=MagicMock()).replay(
        rows=[_row(0)],
        dest=ProjectRef(entity="entity", project="project"),
        dest_base_url="https://api.wandb.ai",
        dest_api_key="key",
        options=ConsoleLogsReplayOptions(live=True),
    )

    wandb_mod.init.assert_called_once()
    wandb_mod.Settings.assert_called_once_with(
        silent=True,
        console="off",
        x_disable_stats=True,
        x_application="wandb-migrate",
    )
    upload.assert_called_once()
    assert upload.call_args.kwargs["post_finish"] is False
    wandb_mod.finish.assert_called_once()
    assert result["destination"] == "entity/project/live-run"


def test_replayer_skip_create_dest_requires_run_id() -> None:
    with pytest.raises(ValueError, match="--dest-run-id"):
        ConsoleLogsReplayer(dest_api=MagicMock()).replay(
            rows=[_row(0)],
            dest=ProjectRef(entity="entity", project="project"),
            dest_base_url="https://api.wandb.ai",
            dest_api_key="key",
            options=ConsoleLogsReplayOptions(skip_create_dest=True),
        )


class FakeLogsSourceRun:
    id = "r1"
    entity = "source"
    project = "project"
    name = "train"
    display_name = "train"
    state = "finished"
    created_at = None
    tags: list[str] = []
    notes = None
    group = None
    job_type = None
    url = None
    config: dict[str, object] = {}
    summary_metrics: dict[str, object] = {}

    def scan_history(self, page_size: int = 1000):
        yield {"_step": 0, "loss": 1.0}

    def _exec(self, query: str, **kwargs):
        if "logLines" in query:
            return {
                "project": {
                    "run": {
                        "logLines": {
                            "edges": [
                                {
                                    "node": {
                                        "number": 0,
                                        "timestamp": "2026-07-16T18:19:16Z",
                                        "level": "info",
                                        "label": "rank_0",
                                        "line": "[rank_0] step 2: acc=0.5621 loss=0.6752",
                                    }
                                },
                                {
                                    "node": {
                                        "number": 1,
                                        "timestamp": "2026-07-16T18:19:17Z",
                                        "level": "error",
                                        "label": "rank_0",
                                        "line": "wandb: WARNING shared mode",
                                    }
                                },
                            ],
                            "pageInfo": {"endCursor": "c1", "hasNextPage": False},
                        }
                    }
                }
            }
        if "events(samples" in query:
            return {"project": {"run": {"eventsLineCount": 0, "events": []}}}
        return {"project": {"run": {"eventsLineCount": 0}}}


class _SingleRunApi:
    def __init__(self, run: object) -> None:
        self._run = run

    def runs(self, path, filters=None, order=None, per_page=100):
        return [self._run]


def _spec() -> CloneSpec:
    return CloneSpec.default(
        source=ProjectRef.parse("source/project"),
        target=ProjectRef.parse("target/project"),
    )


def test_run_export_downloads_console_logs(tmp_path: Path) -> None:
    bundle = RunBundleExporter(api=_SingleRunApi(FakeLogsSourceRun())).export(
        spec=_spec(), bundle_root=tmp_path
    )

    logs = bundle / "runs/r1" / CONSOLE_LOGS_FNAME
    assert logs.exists()
    rows = read_log_rows_jsonl(logs)
    assert len(rows) == 2
    assert rows[0]["label"] == "rank_0"
    manifest = json.loads((bundle / "runs/r1/console_logs_manifest.json").read_text())
    assert manifest["status"] == "downloaded"
    assert manifest["line_count"] == 2
    record = json.loads((bundle / "runs/index.jsonl").read_text())
    assert record["logs_rows"] == 2
    assert record["logs_errors"] == 0


def test_run_export_console_logs_can_be_disabled(tmp_path: Path) -> None:
    bundle = RunBundleExporter(api=_SingleRunApi(FakeLogsSourceRun())).export(
        spec=_spec(),
        bundle_root=tmp_path,
        options=RunExportOptions(download_console_logs=False),
    )

    assert not (bundle / "runs/r1" / CONSOLE_LOGS_FNAME).exists()
    manifest = json.loads((bundle / "runs/r1/console_logs_manifest.json").read_text())
    assert manifest["download_console_logs"] is False
    assert manifest["status"] == "skipped"


def test_import_run_console_logs_uploads_bundle_rows(monkeypatch, tmp_path: Path) -> None:
    run_dir = tmp_path / "runs/r1"
    write_log_rows_jsonl(run_dir / CONSOLE_LOGS_FNAME, [_row(0), _row(1)])

    monkeypatch.setenv("WANDB_BASE_URL", "https://api.wandb.ai")
    monkeypatch.setenv("WANDB_API_KEY", "key")

    with patch("wandb_migrate.console_logs.upload_log_rows", return_value=2) as upload:
        uploaded = import_run_console_logs(
            tmp_path,
            {"id": "r1", "bundle_path": "runs/r1"},
            ProjectRef.parse("target/project"),
            run_id="r1",
        )

    assert uploaded == 2
    upload.assert_called_once()


def test_import_run_console_logs_noop_without_bundle_file(tmp_path: Path) -> None:
    uploaded = import_run_console_logs(
        tmp_path,
        {"id": "r1", "bundle_path": "runs/r1"},
        ProjectRef.parse("target/project"),
        run_id="r1",
    )
    assert uploaded == 0


@patch("wandb_migrate.runs.import_run_console_logs", return_value=2)
@patch("wandb_migrate.runs.import_run_system_events", return_value=0)
def test_import_run_replays_console_logs_after_finish(
    import_events: MagicMock, import_logs: MagicMock, monkeypatch, tmp_path: Path
) -> None:
    finish_calls: list[object] = []

    class FakeSettings:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

    class FakeRun:
        def __init__(self) -> None:
            self.summary = {}

        def log(self, row, step=None) -> None:
            pass

        def finish(self, exit_code=None) -> None:
            finish_calls.append(exit_code)

    import sys
    from types import SimpleNamespace

    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(init=lambda **kwargs: FakeRun(), Settings=FakeSettings),
    )

    run_dir = tmp_path / "runs/r1"
    run_dir.mkdir(parents=True)
    (run_dir / "metadata.json").write_text(
        json.dumps(
            {
                "id": "r1",
                "name": "train",
                "state": "finished",
                "config": {},
                "summary": {},
            }
        )
    )
    (run_dir / "history.jsonl").write_text('{"_step":0,"loss":1.0}\n')

    _import_run(tmp_path, {"id": "r1", "bundle_path": "runs/r1"}, ProjectRef.parse("target/project"))

    assert finish_calls == [None]
    import_logs.assert_called_once()


def test_console_log_replay_completion_carries_the_run_exit_code(monkeypatch) -> None:
    import wandb_migrate.console_logs as console_logs

    sent = {}
    monkeypatch.setattr(console_logs, "filestream_push_logs", lambda *a, **k: None)
    monkeypatch.setattr(
        console_logs, "filestream_complete",
        lambda *a, **k: sent.update(exitcode=k.get("exitcode")),
    )
    console_logs.upload_log_rows(
        "https://api.wandb.ai", "key", "e", "p", "r",
        [{"number": 0, "line": "hello", "level": "info", "timestamp": "2026-01-01T00:00:00"}],
        exitcode=1,
    )
    assert sent["exitcode"] == 1


@patch("wandb_migrate.console_logs.close_after_failed_replay")
@patch("wandb_migrate.console_logs.filestream_push_logs", side_effect=RuntimeError("429"))
def test_failed_log_replay_still_closes_run(push: MagicMock, close: MagicMock) -> None:
    # Without the closing completion the reopened run later times out as crashed.
    with pytest.raises(RuntimeError, match="429"):
        upload_log_rows(
            "https://api.wandb.ai", "key", "entity", "project", "run1",
            [_row(0)], exitcode=255,
        )
    assert close.call_args.args[-1] == 255
