from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from wandb_migrate.models import CloneSpec, ProjectRef
from wandb_migrate.runs import RunBundleExporter, RunExportOptions, _import_run
from wandb_migrate.system_events import (
    EVENTS_FNAME,
    RunRef,
    SystemEventsReplayOptions,
    SystemEventsReplayer,
    ensure_wandb_marker,
    gql_download_event_lines_exact,
    gql_download_event_lines_for_run,
    read_events_jsonl,
    upload_event_lines,
    write_events_jsonl,
)


def test_run_ref_parse() -> None:
    ref = RunRef.parse("entity/project/run123")
    assert ref.entity == "entity"
    assert ref.project == "project"
    assert ref.run_id == "run123"
    assert ref.path == "entity/project/run123"


def test_run_ref_parse_rejects_bad_path() -> None:
    with pytest.raises(ValueError, match="entity/project/run_id"):
        RunRef.parse("entity/project")


def test_ensure_wandb_marker_preserves_existing() -> None:
    line = '{"system.cpu":1.0,"_wandb":true}'
    assert ensure_wandb_marker(line) == line


def test_ensure_wandb_marker_adds_flag() -> None:
    line = '{"system.cpu":1.0}'
    assert json.loads(ensure_wandb_marker(line))["_wandb"] is True


def test_read_events_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "wandb-events.jsonl"
    path.write_text('{"a":1}\n\n{"b":2}\n')
    assert read_events_jsonl(path) == ['{"a":1}', '{"b":2}']


def test_gql_download_event_lines_exact() -> None:
    run_ref = RunRef("entity", "project", "run1")
    fake_run = MagicMock()
    fake_run._exec.side_effect = [
        {"project": {"run": {"eventsLineCount": 2}}},
        {
            "project": {
                "run": {
                    "eventsLineCount": 2,
                    "events": ['{"system.cpu":1.0,"_wandb":true}', '{"system.cpu":2.0,"_wandb":true}'],
                }
            }
        },
    ]
    api = MagicMock()
    api.run.return_value = fake_run

    lines = gql_download_event_lines_exact(api, run_ref)
    assert len(lines) == 2
    api.run.assert_called_once_with("entity/project/run1")


def test_gql_download_event_lines_exact_count_mismatch() -> None:
    # A parseable shortfall is the legacy eventsLineCount mismatch: it must
    # surface as PartialEventLines CARRYING the rows, never as the hard
    # failure that made the exporter discard the run's whole events stream.
    from wandb_migrate.system_events import PartialEventLines

    run_ref = RunRef("entity", "project", "run1")
    fake_run = MagicMock()
    fake_run._exec.side_effect = [
        {"project": {"run": {"eventsLineCount": 3}}},
        {"project": {"run": {"eventsLineCount": 3, "events": ["{}"]}}},
    ]
    api = MagicMock()
    api.run.return_value = fake_run

    with pytest.raises(PartialEventLines) as excinfo:
        gql_download_event_lines_exact(api, run_ref)
    assert excinfo.value.lines == ["{}"]
    assert excinfo.value.expected == 3


@patch("wandb_migrate.system_events.filestream_complete")
@patch("wandb_migrate.system_events.filestream_push")
def test_upload_event_lines_batches(push: MagicMock, complete: MagicMock) -> None:
    lines = ['{"system.cpu":1.0}', '{"system.cpu":2.0}', '{"system.cpu":3.0}']
    uploaded = upload_event_lines(
        "https://api.wandb.ai",
        "key",
        "entity",
        "project",
        "run1",
        lines,
        batch_size=2,
        post_finish=True,
    )
    assert uploaded == 3
    assert push.call_count == 2
    complete.assert_called_once()


@patch("wandb_migrate.system_events.filestream_complete")
@patch("wandb_migrate.system_events.filestream_push")
def test_event_replay_omits_null_padding_without_losing_measurements(
    push: MagicMock, complete: MagicMock,
) -> None:
    # A compacted source densifies sparse columns with nulls. Sending those
    # placeholders back makes the last null replace a numeric system metric;
    # the destination then omits that entire column during compaction.
    lines = [
        '{"_timestamp":1,"system.cpu":0,"system.gpu":null}',
        '{"_timestamp":2,"system.cpu":null,"system.gpu":12.5,"_wandb":true}',
        '{"_timestamp":2,"system.cpu":null,"system.gpu":12.5}',
    ]
    original = list(lines)
    assert upload_event_lines("https://unused.invalid", "fake", "e", "p", "r", lines) == 3
    replayed = [json.loads(line) for line in push.call_args.args[5]]
    assert replayed == [
        {"_timestamp": 1, "system.cpu": 0, "_wandb": True},
        {"_timestamp": 2, "system.gpu": 12.5, "_wandb": True},
        {"_timestamp": 2, "system.gpu": 12.5, "_wandb": True},
    ]
    assert lines == original
    assert push.call_args.args[6] == 0
    complete.assert_called_once()


@patch("wandb_migrate.system_events.verify_destination_count", return_value=2)
@patch("wandb_migrate.system_events.upload_event_lines", return_value=2)
@patch("wandb_migrate.system_events.create_destination_run", return_value="dest-run")
def test_replayer_replay_post_finish(
    create_run: MagicMock,
    upload: MagicMock,
    verify: MagicMock,
) -> None:
    result = SystemEventsReplayer(dest_api=MagicMock()).replay(
        lines=['{"system.cpu":1.0}', '{"system.cpu":2.0}'],
        dest=ProjectRef(entity="entity", project="project"),
        dest_base_url="https://api.wandb.ai",
        dest_api_key="key",
        dest_run_name="replay-test",
    )
    create_run.assert_called_once()
    upload.assert_called_once()
    verify.assert_called_once()
    assert result["destination"] == "entity/project/dest-run"
    assert result["uploaded"] == 2
    assert result["verified"] == 2


@patch("wandb_migrate.system_events.wandb")
def test_create_destination_run_uses_migration_sdk_settings(wandb_mod: MagicMock) -> None:
    from wandb_migrate.system_events import create_destination_run

    fake_run = MagicMock()
    fake_run.id = "created-run"
    wandb_mod.init.return_value = fake_run

    run_id = create_destination_run(
        ProjectRef(entity="entity", project="project"),
        run_id="r1",
        run_name="replay-test",
    )

    assert run_id == "created-run"
    wandb_mod.Settings.assert_called_once_with(
        silent=True,
        init_timeout=300,
        console="off",
        x_disable_stats=True,
        x_application="wandb-migrate",
    )
    fake_run.finish.assert_called_once_with()


@patch("wandb_migrate.system_events.wandb")
@patch("wandb_migrate.system_events.verify_destination_count", return_value=1)
@patch("wandb_migrate.system_events.upload_event_lines", return_value=1)
def test_replayer_replay_live(upload: MagicMock, verify: MagicMock, wandb_mod: MagicMock) -> None:
    fake_run = MagicMock()
    fake_run.id = "live-run"
    wandb_mod.init.return_value = fake_run

    result = SystemEventsReplayer(dest_api=MagicMock()).replay(
        lines=['{"system.cpu":1.0}'],
        dest=ProjectRef(entity="entity", project="project"),
        dest_base_url="https://api.wandb.ai",
        dest_api_key="key",
        options=SystemEventsReplayOptions(live=True),
    )

    wandb_mod.init.assert_called_once()
    wandb_mod.Settings.assert_called_once_with(
        silent=True,
        x_disable_stats=True,
        x_application="wandb-migrate",
    )
    upload.assert_called_once()
    assert upload.call_args.kwargs["post_finish"] is False
    wandb_mod.finish.assert_called_once()
    assert result["destination"] == "entity/project/live-run"


class FakeEventsSourceRun:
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
        if "events(samples" in query:
            return {
                "project": {
                    "run": {
                        "eventsLineCount": 2,
                        "events": [
                            '{"system.cpu":1.0,"_wandb":true,"_timestamp":1.0}',
                            '{"system.cpu":2.0,"_wandb":true,"_timestamp":2.0}',
                        ],
                    }
                }
            }
        return {"project": {"run": {"eventsLineCount": 2}}}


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


def test_gql_download_event_lines_for_run() -> None:
    lines = gql_download_event_lines_for_run(FakeEventsSourceRun())
    assert len(lines) == 2


def test_run_export_downloads_system_events(tmp_path: Path) -> None:
    bundle = RunBundleExporter(api=_SingleRunApi(FakeEventsSourceRun())).export(
        spec=_spec(), bundle_root=tmp_path
    )

    events = bundle / "runs/r1" / EVENTS_FNAME
    assert events.exists()
    lines = read_events_jsonl(events)
    assert len(lines) == 2
    manifest = json.loads((bundle / "runs/r1/events_manifest.json").read_text())
    assert manifest["status"] == "downloaded"
    assert manifest["line_count"] == 2
    record = json.loads((bundle / "runs/index.jsonl").read_text())
    assert record["events_rows"] == 2
    assert record["events_errors"] == 0


def test_run_export_system_events_can_be_disabled(tmp_path: Path) -> None:
    bundle = RunBundleExporter(api=_SingleRunApi(FakeEventsSourceRun())).export(
        spec=_spec(),
        bundle_root=tmp_path,
        options=RunExportOptions(download_system_events=False),
    )

    assert not (bundle / "runs/r1" / EVENTS_FNAME).exists()
    manifest = json.loads((bundle / "runs/r1/events_manifest.json").read_text())
    assert manifest["download_system_events"] is False
    assert manifest["status"] == "skipped"


@patch("wandb_migrate.runs.import_run_system_events", return_value=2)
def test_import_run_replays_system_events_after_finish(
    import_events: MagicMock, monkeypatch, tmp_path: Path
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
    write_events_jsonl(
        run_dir / EVENTS_FNAME,
        ['{"system.cpu":1.0,"_wandb":true}', '{"system.cpu":2.0,"_wandb":true}'],
    )

    _import_run(tmp_path, {"id": "r1", "bundle_path": "runs/r1"}, ProjectRef.parse("target/project"))

    assert finish_calls == [None]
    import_events.assert_called_once()


def test_parseable_shortfall_raises_partial_with_rows() -> None:
    # Legacy runs: eventsLineCount counts unparseable stored lines that
    # events() skips, deterministically. The rows that come back are valid
    # and must reach the caller instead of being discarded.
    import pytest

    from wandb_migrate.system_events import (
        PartialEventLines,
        gql_download_event_lines_exact_for_exec,
    )
    from wandb_migrate.system_events import RunRef

    rows = ['{"cpu": 1}', '{"cpu": 2}']

    class _Run:
        def _exec(self, query, **variables):
            if "samples" in variables:
                return {"project": {"run": {"eventsLineCount": 3, "events": rows}}}
            return {"project": {"run": {"eventsLineCount": 3}}}

    with pytest.raises(PartialEventLines) as excinfo:
        gql_download_event_lines_exact_for_exec(_Run(), RunRef("e", "p", "r"))
    assert excinfo.value.lines == rows
    assert excinfo.value.expected == 3


def test_unparseable_shortfall_still_hard_fails() -> None:
    import pytest

    from wandb_migrate.system_events import (
        PartialEventLines,
        gql_download_event_lines_exact_for_exec,
        RunRef,
    )

    class _Run:
        def _exec(self, query, **variables):
            if "samples" in variables:
                return {"project": {"run": {"eventsLineCount": 3, "events": ["not json", "{}"]}}}
            return {"project": {"run": {"eventsLineCount": 3}}}

    with pytest.raises(RuntimeError) as excinfo:
        gql_download_event_lines_exact_for_exec(_Run(), RunRef("e", "p", "r"))
    assert not isinstance(excinfo.value, PartialEventLines)


@patch("wandb_migrate.system_events.filestream_complete")
@patch("wandb_migrate.system_events.filestream_push")
def test_replay_completion_carries_the_run_exit_code(push: MagicMock, complete: MagicMock) -> None:
    # The trailing completion re-derives the run's terminal state from its
    # exitcode. Sending 0 after finish(exit_code=1) flipped imported
    # failed runs to finished; the real code must ride through.
    upload_event_lines(
        "https://api.wandb.ai", "key", "entity", "project", "run1",
        ['{"system.cpu":1.0}'], exitcode=1,
    )
    assert complete.call_args.kwargs["exitcode"] == 1


def test_terminal_exit_codes() -> None:
    from wandb_migrate.runs import _terminal_exit_code

    assert _terminal_exit_code("failed") == 1
    assert _terminal_exit_code("killed") == 255
    assert _terminal_exit_code("finished") == 0
    assert _terminal_exit_code("crashed") == 0  # not replayable; server-enforced
    assert _terminal_exit_code(None) == 0


@patch("wandb_migrate.system_events.filestream_complete")
@patch("wandb_migrate.system_events.filestream_push", side_effect=RuntimeError("429 for good"))
def test_failed_replay_still_closes_run_with_its_exit_code(
    push: MagicMock, complete: MagicMock
) -> None:
    # A replay that gave up mid-way used to leave the reopened run without a
    # completion, so the server later marked it crashed.
    with pytest.raises(RuntimeError, match="429 for good"):
        upload_event_lines(
            "https://api.wandb.ai", "key", "entity", "project", "run1",
            ['{"system.cpu":1.0}'], exitcode=1,
        )
    assert complete.call_args.kwargs["exitcode"] == 1


def test_replay_exit_code_preserves_existing_destination_state() -> None:
    from wandb_migrate.system_events import replay_exit_code

    dest = ProjectRef.parse("e/p")
    api = MagicMock()
    api.run.return_value.state = "failed"
    existing = SystemEventsReplayOptions(skip_create_dest=True)
    assert replay_exit_code(existing, api, dest, "r1") == 1
    api.run.return_value.state = "killed"
    assert replay_exit_code(existing, api, dest, "r1") == 255
    # explicit override wins; a freshly created run closes as finished
    assert replay_exit_code(SystemEventsReplayOptions(skip_create_dest=True, exitcode=0), api, dest, "r1") == 0
    assert replay_exit_code(SystemEventsReplayOptions(), api, dest, "r1") == 0


def test_replay_exit_code_refuses_to_guess_when_state_unreadable() -> None:
    from wandb_migrate.system_events import replay_exit_code

    api = MagicMock()
    api.run.side_effect = RuntimeError("boom")
    with pytest.raises(ValueError, match="--exitcode"):
        replay_exit_code(
            SystemEventsReplayOptions(skip_create_dest=True), api, ProjectRef.parse("e/p"), "r1"
        )
class _FakeResponse:
    def __init__(self, status_code: int, headers: dict[str, str] | None = None) -> None:
        self.status_code = status_code
        self.headers = headers or {}

    def raise_for_status(self) -> None:
        import requests

        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Error", response=self)


def _scripted_post(monkeypatch, module: str, statuses: list[tuple[int, dict[str, str]]]):
    calls: list[dict] = []
    responses = iter(_FakeResponse(code, headers) for code, headers in statuses)

    def fake_post(url, **kwargs):
        calls.append({"url": url, **kwargs})
        return next(responses)

    sleeps: list[float] = []
    monkeypatch.setattr(f"{module}.requests.post", fake_post)
    monkeypatch.setattr("wandb_migrate.system_events.time.sleep", sleeps.append)
    return calls, sleeps


def test_filestream_push_retries_rejected_429_then_succeeds(monkeypatch) -> None:
    from wandb_migrate.system_events import filestream_push

    # Observed live: the post-finish events replay hit 429 right after the
    # SDK's own upload burst, and one rejection failed the whole run import.
    calls, sleeps = _scripted_post(
        monkeypatch, "wandb_migrate.system_events", [(429, {}), (429, {}), (200, {})]
    )
    filestream_push("https://api.wandb.ai", "key", "e", "p", "r", ['{"a":1}'], 7)
    assert len(calls) == 3
    # Same chunk, same offset on every attempt: a 429 is a rejection, so the
    # resend cannot duplicate lines.
    assert all(c["json"] == calls[0]["json"] for c in calls)
    assert all(
        c["headers"] == {"X-Wandb-Application": "wandb-migrate"} for c in calls
    )
    assert calls[0]["json"]["files"]["wandb-events.jsonl"]["offset"] == 7
    assert len(sleeps) == 2 and all(s > 0 for s in sleeps)


def test_filestream_retry_honors_retry_after(monkeypatch) -> None:
    from wandb_migrate.system_events import filestream_complete

    calls, sleeps = _scripted_post(
        monkeypatch, "wandb_migrate.system_events", [(429, {"Retry-After": "17"}), (200, {})]
    )
    filestream_complete("https://api.wandb.ai", "key", "e", "p", "r")
    assert len(calls) == 2
    assert sleeps == [17.0]


@pytest.mark.parametrize("status", [500, 502, 503, 504, 400, 401])
def test_filestream_does_not_retry_ambiguous_or_permanent_errors(monkeypatch, status) -> None:
    import requests

    from wandb_migrate.system_events import filestream_push

    # 5xx (including a generic 503, which proxies also return on upstream
    # resets) may mean the server processed the write; resending would rely on
    # same-offset overwrite semantics that are not contractual, so those keep
    # failing fast for the existing repair path. 4xx other than 429 are permanent.
    calls, sleeps = _scripted_post(monkeypatch, "wandb_migrate.system_events", [(status, {})])
    with pytest.raises(requests.HTTPError):
        filestream_push("https://api.wandb.ai", "key", "e", "p", "r", ['{"a":1}'], 0)
    assert len(calls) == 1
    assert sleeps == []


def test_filestream_retry_is_bounded(monkeypatch) -> None:
    import requests

    from wandb_migrate.system_events import FILESTREAM_RETRY_SECONDS, filestream_push

    calls, sleeps = _scripted_post(
        monkeypatch, "wandb_migrate.system_events", [(429, {})] * 1000
    )
    with pytest.raises(requests.HTTPError) as excinfo:
        filestream_push("https://api.wandb.ai", "key", "e", "p", "r", ['{"a":1}'], 0)
    assert excinfo.value.response.status_code == 429
    assert 1 < len(calls) < 50
    assert sum(sleeps) <= FILESTREAM_RETRY_SECONDS


def test_console_log_push_retries_rejected_429(monkeypatch) -> None:
    from wandb_migrate.console_logs import filestream_push_logs

    calls, sleeps = _scripted_post(
        monkeypatch, "wandb_migrate.system_events", [(429, {}), (200, {})]
    )
    filestream_push_logs("https://api.wandb.ai", "key", "e", "p", "r", ["x"], 3)
    assert len(calls) == 2
    assert all(
        c["headers"] == {"X-Wandb-Application": "wandb-migrate"} for c in calls
    )
    assert calls[1]["json"]["files"]["output.log"]["offset"] == 3
    assert len(sleeps) == 1


def test_filestream_retry_deadline_counts_request_time(monkeypatch) -> None:
    import requests

    from wandb_migrate import system_events
    from wandb_migrate.system_events import FILESTREAM_RETRY_SECONDS, filestream_push

    # Slow rejections: each request takes 100 simulated seconds. The budget is
    # checked between attempts (requests + sleeps), and each retry timeout
    # is capped by what is left. This fake models bounded response times;
    # real Requests timeouts bound inactivity rather than total duration.
    clock = [0.0]
    timeouts: list[float] = []

    def fake_post(url, **kwargs):
        timeouts.append(kwargs["timeout"])
        clock[0] += min(100.0, kwargs["timeout"])
        return _FakeResponse(429)

    monkeypatch.setattr("wandb_migrate.system_events.requests.post", fake_post)
    monkeypatch.setattr(system_events.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(system_events.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))

    with pytest.raises(requests.HTTPError):
        filestream_push("https://api.wandb.ai", "key", "e", "p", "r", ['{"a":1}'], 0)
    assert clock[0] <= FILESTREAM_RETRY_SECONDS
    assert timeouts[0] == 120
    assert len(timeouts) >= 2
    # The last attempt only gets what was left of the budget.
    assert timeouts[-1] < 120


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, 300.0), ("0", 0.0), ("-1", 0.0), ("12.5", 12.5),
     ("600", 600.0), ("invalid", 300.0), ("nan", 300.0), ("inf", 300.0)],
)
def test_filestream_retry_budget_environment(monkeypatch, raw, expected) -> None:
    from wandb_migrate.system_events import FILESTREAM_RETRY_ENV_VAR, filestream_retry_seconds

    if raw is None:
        monkeypatch.delenv(FILESTREAM_RETRY_ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(FILESTREAM_RETRY_ENV_VAR, raw)
    assert filestream_retry_seconds() == expected


@pytest.mark.parametrize("headers", [{}, {"Retry-After": "0"}])
def test_filestream_zero_budget_disables_retries(monkeypatch, headers) -> None:
    import requests
    from wandb_migrate.system_events import FILESTREAM_RETRY_ENV_VAR, filestream_push

    monkeypatch.setenv(FILESTREAM_RETRY_ENV_VAR, "0")
    calls, sleeps = _scripted_post(monkeypatch, "wandb_migrate.system_events", [(429, headers)])
    with pytest.raises(requests.HTTPError):
        filestream_push("https://unused.invalid", "fake", "e", "p", "r", ["x"], 0)
    assert len(calls) == 1
    assert sleeps == []


def test_filestream_custom_budget_controls_retry_admission(monkeypatch) -> None:
    import requests
    from wandb_migrate.system_events import FILESTREAM_RETRY_ENV_VAR, filestream_push

    monkeypatch.setenv(FILESTREAM_RETRY_ENV_VAR, "5")
    calls, sleeps = _scripted_post(
        monkeypatch, "wandb_migrate.system_events", [(429, {"Retry-After": "10"})]
    )
    with pytest.raises(requests.HTTPError):
        filestream_push("https://unused.invalid", "fake", "e", "p", "r", ["x"], 0)
    assert len(calls) == 1
    assert sleeps == []


def test_filestream_does_not_retry_after_sleep_overshoots_budget(monkeypatch) -> None:
    import requests
    from wandb_migrate import system_events

    monkeypatch.setenv(system_events.FILESTREAM_RETRY_ENV_VAR, "5")
    clock = [0.0]
    calls, _ = _scripted_post(
        monkeypatch, "wandb_migrate.system_events", [(429, {"Retry-After": "1"})]
    )
    monkeypatch.setattr(system_events.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(system_events.time, "sleep", lambda _: clock.__setitem__(0, 6.0))
    with pytest.raises(requests.HTTPError) as error:
        system_events.filestream_push("https://unused.invalid", "fake", "e", "p", "r", ["x"], 0)
    assert error.value.response.status_code == 429
    assert len(calls) == 1


def test_filestream_retry_after_zero_does_not_tight_loop(monkeypatch) -> None:
    # A proxy answering 429 + Retry-After: 0 drove ~1.9M POSTs/s until the
    # budget ran out; every retry must wait at least the jittered backoff.
    from wandb_migrate import system_events

    monkeypatch.setenv(system_events.FILESTREAM_RETRY_ENV_VAR, "30")
    clock = {"now": 0.0}
    monkeypatch.setattr(system_events.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(system_events.time, "sleep", lambda s: clock.__setitem__("now", clock["now"] + s))
    posts = []

    class Resp:
        status_code = 429
        headers = {"Retry-After": "0"}

        def raise_for_status(self):
            import requests

            raise requests.HTTPError("429")

    monkeypatch.setattr(system_events.requests, "post", lambda *a, **k: posts.append(1) or Resp())
    import requests

    with pytest.raises(requests.HTTPError):
        system_events.post_filestream("u", "k", {}, timeout=10)
    assert len(posts) < 15
