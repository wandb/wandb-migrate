from __future__ import annotations

import json
import re
import shlex
import shutil
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from wandb_migrate.cli import _build_parser
from wandb_migrate.models import CloneSpec, ProjectRef
from wandb_migrate.runs import (
    FILE_STREAM_TRANSMIT_INTERVAL_SECONDS,
    RunBundleExporter,
    RunBundleImporter,
    RunExportOptions,
    RunParityVerifier,
    RunStateRepairer,
    _export_run_with_retry,
    _import_run,
    _raise_on_failed_file_uploads,
    prune_run_payloads,
    run_verification_inputs,
)
from wandb_migrate.source_reads import EXPORT_RETRY_ENV_VAR
from wandb_migrate.system_events import EVENTS_FNAME, write_events_jsonl


@dataclass
class FakeTargetRun:
    name: str = "train"
    state: str = "finished"
    group: str | None = None
    job_type: str | None = None
    tags: list[str] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)
    summary_metrics: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)
    seen_keys: list[str] | None = None

    def scan_history(self, keys=None, page_size: int = 1000):
        self.seen_keys = keys
        yield from self.history


class FakeApi:
    def __init__(self, run: FakeTargetRun) -> None:
        self.run_obj = run

    def run(self, path: str) -> FakeTargetRun:
        assert path == "target/project/r1"
        return self.run_obj


def test_run_parity_verifier_scans_sparse_history_without_key_filter(tmp_path) -> None:
    target_run = FakeTargetRun(
        summary_metrics={"a": 3, "b": 4},
        history=[
            {"_step": 0, "_runtime": 1, "a": 1},
            {"_step": 1, "_runtime": 1, "b": 2},
            {"_step": 2, "_runtime": 1, "a": 3, "b": 4},
        ],
    )
    bundle = _write_run_bundle(
        tmp_path,
        history=[
            {"_step": 0, "a": 1, "b": None},
            {"_step": 1, "a": None, "b": 2},
            {"_step": 2, "a": 3, "b": 4},
        ],
        summary={"a": 3, "b": 4},
    )

    report = RunParityVerifier(api=FakeApi(target_run)).verify(bundle_root=bundle)

    assert report["summary"]["ok"] is True
    assert target_run.seen_keys is None


def test_run_parity_verifier_tolerates_float_precision_drift(tmp_path) -> None:
    # The backend can re-serialize replayed floats with less precision than the
    # exported float64 values; differences past 6 decimal places must not fail
    # history or summary parity.
    target_run = FakeTargetRun(
        summary_metrics={"acc": 0.9155536},
        history=[
            {"_step": 0, "loss": 0.0884999538952},
            {"_step": 1, "loss": 0.0290361214463},
        ],
    )
    bundle = _write_run_bundle(
        tmp_path,
        history=[
            {"_step": 0, "loss": 0.08849995389521093},
            {"_step": 1, "loss": 0.029036121446306164},
        ],
        summary={"acc": 0.9155535635206931},
    )

    report = RunParityVerifier(api=FakeApi(target_run)).verify(bundle_root=bundle)

    assert report["summary"]["ok"] is True


def test_run_parity_verifier_still_detects_real_value_differences(monkeypatch, tmp_path) -> None:
    # Rounding must only absorb precision noise; a difference within the first
    # 6 decimal places is a genuine mismatch and must still fail.
    monkeypatch.setattr("wandb_migrate.runs.time.sleep", lambda *a, **k: None)
    target_run = FakeTargetRun(
        summary_metrics={"acc": 0.915},
        history=[{"_step": 0, "loss": 0.0885}],
    )
    bundle = _write_run_bundle(
        tmp_path,
        history=[{"_step": 0, "loss": 0.0884}],
        summary={"acc": 0.916},
    )

    report = RunParityVerifier(api=FakeApi(target_run)).verify(bundle_root=bundle)

    assert report["summary"]["ok"] is False
    mismatches = report["runs"][0]["mismatches"]
    assert any("history differs" in item for item in mismatches)
    assert any("summary" in item for item in mismatches)


def test_run_parity_verifier_checks_system_events_content(monkeypatch, tmp_path) -> None:
    # The target's replayed lines carry the importing-added _wandb marker and
    # backend float-precision drift; both must be normalized away so content
    # parity holds for a correct replay.
    target_run = FakeTargetRun(history=[{"_step": 0, "loss": 1.0}])
    bundle = _write_run_bundle(tmp_path, history=[{"_step": 0, "loss": 1.0}], summary={})
    write_events_jsonl(
        bundle / "runs/r1" / EVENTS_FNAME,
        ['{"system.cpu":1.0000000001}', '{"system.cpu":2.0,"_wandb":true}'],
    )

    monkeypatch.setattr(
        "wandb_migrate.runs.gql_download_event_lines_exact",
        lambda api, run_ref: [
            '{"_wandb":true,"system.cpu":1.0}',
            '{"system.cpu":2.0,"_wandb":true}',
        ],
    )

    report = RunParityVerifier(api=FakeApi(target_run)).verify(bundle_root=bundle)

    assert report["summary"]["ok"] is True
    assert "system metrics" not in report["caveats"][0]


def test_run_parity_verifier_detects_system_events_mismatch(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr("wandb_migrate.runs.time.sleep", lambda *a, **k: None)
    target_run = FakeTargetRun(history=[{"_step": 0, "loss": 1.0}])
    bundle = _write_run_bundle(tmp_path, history=[{"_step": 0, "loss": 1.0}], summary={})
    write_events_jsonl(bundle / "runs/r1" / EVENTS_FNAME, ['{"system.cpu":1.0,"_wandb":true}'])

    monkeypatch.setattr(
        "wandb_migrate.runs.gql_download_event_lines_exact",
        lambda api, run_ref: [],
    )

    report = RunParityVerifier(api=FakeApi(target_run)).verify(bundle_root=bundle)

    assert report["summary"]["ok"] is False
    assert any("system events differ" in item for item in report["runs"][0]["mismatches"])


def test_run_parity_verifier_detects_system_events_value_mismatch(monkeypatch, tmp_path) -> None:
    # Same row count but a different metric value must fail: this is exactly
    # what the previous count-only check could not see.
    target_run = FakeTargetRun(history=[{"_step": 0, "loss": 1.0}])
    bundle = _write_run_bundle(tmp_path, history=[{"_step": 0, "loss": 1.0}], summary={})
    write_events_jsonl(bundle / "runs/r1" / EVENTS_FNAME, ['{"system.cpu":1.0,"_wandb":true}'])

    monkeypatch.setattr(
        "wandb_migrate.runs.gql_download_event_lines_exact",
        lambda api, run_ref: ['{"system.cpu":7.0,"_wandb":true}'],
    )

    report = RunParityVerifier(api=FakeApi(target_run)).verify(bundle_root=bundle)

    assert report["summary"]["ok"] is False
    mismatches = report["runs"][0]["mismatches"]
    assert any("system events differ" in item and "digest" in item for item in mismatches)


def test_run_parity_verifier_fails_when_event_download_keeps_failing(
    monkeypatch, tmp_path
) -> None:
    # The bundle's events downloaded exactly at export time, so a target-side
    # download that never recovers within the poll budget is a verification
    # failure (with a retry hint), not a silent degradation to count parity.
    monkeypatch.setattr("wandb_migrate.runs.time.sleep", lambda *a, **k: None)
    target_run = FakeTargetRun(history=[{"_step": 0, "loss": 1.0}])
    bundle = _write_run_bundle(tmp_path, history=[{"_step": 0, "loss": 1.0}], summary={})
    write_events_jsonl(
        bundle / "runs/r1" / EVENTS_FNAME,
        ['{"system.cpu":1.0,"_wandb":true}', '{"system.cpu":2.0,"_wandb":true}'],
    )

    def _raise(api, run_ref):
        raise RuntimeError("eventsLineCount changed during download (2 -> 1)")

    monkeypatch.setattr("wandb_migrate.runs.gql_download_event_lines_exact", _raise)

    report = RunParityVerifier(api=FakeApi(target_run)).verify(bundle_root=bundle)

    assert report["summary"]["ok"] is False
    mismatches = report["runs"][0]["mismatches"]
    assert any(
        "system events differ" in item and "re-run verify-runs to retry" in item
        for item in mismatches
    )


def test_run_parity_verifier_recovers_events_via_polling(monkeypatch, tmp_path) -> None:
    # A transient first-read failure (backend still indexing the replay) must
    # be retried by the poll loop and pass once the download recovers.
    monkeypatch.setattr("wandb_migrate.runs.time.sleep", lambda *a, **k: None)
    target_run = FakeTargetRun(history=[{"_step": 0, "loss": 1.0}])
    bundle = _write_run_bundle(tmp_path, history=[{"_step": 0, "loss": 1.0}], summary={})
    write_events_jsonl(bundle / "runs/r1" / EVENTS_FNAME, ['{"system.cpu":1.0,"_wandb":true}'])

    calls = {"n": 0}

    def _flaky(api, run_ref):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("eventsLineCount changed during download (0 -> 1)")
        return ['{"system.cpu":1.0,"_wandb":true}']

    monkeypatch.setattr("wandb_migrate.runs.gql_download_event_lines_exact", _flaky)

    report = RunParityVerifier(api=FakeApi(target_run)).verify(bundle_root=bundle)

    assert report["summary"]["ok"] is True
    assert calls["n"] >= 2


def test_run_parity_verifier_propagates_first_event_read_pressure(
    monkeypatch, tmp_path
) -> None:
    target_run = FakeTargetRun(history=[{"_step": 0, "loss": 1.0}])
    bundle = _write_run_bundle(tmp_path, history=[{"_step": 0, "loss": 1.0}], summary={})
    write_events_jsonl(bundle / "runs/r1" / EVENTS_FNAME, ['{"system.cpu":1.0}'])
    calls = 0

    def _rate_limited(api, run_ref):
        nonlocal calls
        calls += 1
        raise _pressure_error(429, "37")

    monkeypatch.setattr(
        "wandb_migrate.runs.gql_download_event_lines_exact", _rate_limited
    )

    with pytest.raises(RuntimeError, match="HTTP 429"):
        RunParityVerifier(api=FakeApi(target_run)).verify(bundle_root=bundle)

    assert calls == 1


def test_run_parity_verifier_checks_console_logs_count(monkeypatch, tmp_path) -> None:
    from wandb_migrate.console_logs import CONSOLE_LOGS_FNAME, write_log_rows_jsonl

    target_run = FakeTargetRun(history=[{"_step": 0, "loss": 1.0}])
    bundle = _write_run_bundle(tmp_path, history=[{"_step": 0, "loss": 1.0}], summary={})
    write_log_rows_jsonl(
        bundle / "runs/r1" / CONSOLE_LOGS_FNAME,
        [
            {"number": 0, "timestamp": "t0", "level": "info", "label": None, "line": "a"},
            {"number": 1, "timestamp": "t1", "level": "info", "label": None, "line": "b"},
        ],
    )

    monkeypatch.setattr(
        "wandb_migrate.runs.gql_log_line_count",
        lambda api, run_ref: 2,
    )

    report = RunParityVerifier(api=FakeApi(target_run)).verify(bundle_root=bundle)

    assert report["summary"]["ok"] is True


def test_run_parity_verifier_detects_console_logs_mismatch(monkeypatch, tmp_path) -> None:
    from wandb_migrate.console_logs import CONSOLE_LOGS_FNAME, write_log_rows_jsonl

    monkeypatch.setattr("wandb_migrate.runs.time.sleep", lambda *a, **k: None)
    target_run = FakeTargetRun(history=[{"_step": 0, "loss": 1.0}])
    bundle = _write_run_bundle(tmp_path, history=[{"_step": 0, "loss": 1.0}], summary={})
    write_log_rows_jsonl(
        bundle / "runs/r1" / CONSOLE_LOGS_FNAME,
        [{"number": 0, "timestamp": "t0", "level": "info", "label": None, "line": "a"}],
    )

    monkeypatch.setattr(
        "wandb_migrate.runs.gql_log_line_count",
        lambda api, run_ref: 0,
    )
    monkeypatch.setattr(
        "wandb_migrate.runs.gql_download_log_rows_for_run",
        lambda run: [],
    )

    report = RunParityVerifier(api=FakeApi(target_run)).verify(bundle_root=bundle)

    assert report["summary"]["ok"] is False
    assert any("console logs differ" in item for item in report["runs"][0]["mismatches"])


def test_run_parity_verifier_falls_back_to_stored_log_lines(monkeypatch, tmp_path) -> None:
    # logLineCount is a run-metadata counter the backend updates asynchronously;
    # for lines replayed after run completion it can stay 0 even though the
    # lines are stored and render in the UI. The verifier must count the stored
    # logLines rows before reporting a mismatch.
    from wandb_migrate.console_logs import CONSOLE_LOGS_FNAME, write_log_rows_jsonl

    target_run = FakeTargetRun(history=[{"_step": 0, "loss": 1.0}])
    bundle = _write_run_bundle(tmp_path, history=[{"_step": 0, "loss": 1.0}], summary={})
    log_rows = [
        {"number": 0, "timestamp": "t0", "level": "info", "label": None, "line": "a"},
        {"number": 1, "timestamp": "t1", "level": "info", "label": None, "line": "b"},
    ]
    write_log_rows_jsonl(bundle / "runs/r1" / CONSOLE_LOGS_FNAME, log_rows)

    monkeypatch.setattr(
        "wandb_migrate.runs.gql_log_line_count",
        lambda api, run_ref: 0,
    )
    monkeypatch.setattr(
        "wandb_migrate.runs.gql_download_log_rows_for_run",
        lambda run: log_rows,
    )

    report = RunParityVerifier(api=FakeApi(target_run)).verify(bundle_root=bundle)

    assert report["summary"]["ok"] is True


def test_run_export_preserves_user_log_steps(tmp_path) -> None:
    # run.log(..., step=epoch) lands in history as `_step`; export must keep it
    # (while still dropping other internal keys) or import replays rows at
    # auto-incremented steps 0..N-1 and the step axis collapses.
    class SparseStepRun:
        id = "r1"
        name = "train"
        display_name = "train"
        state = "finished"
        created_at = None
        tags: list[str] = []
        notes = None
        group = None
        job_type = None
        url = None
        config: dict[str, Any] = {}
        summary_metrics: dict[str, Any] = {}

        def scan_history(self, page_size: int = 1000):
            yield {"_step": 0, "_runtime": 5, "loss": 1.0}
            yield {"_step": 10, "_runtime": 6, "loss": 0.5}
            yield {"_step": 1000, "_runtime": 7, "loss": 0.1}

    class SingleRunApi:
        def runs(self, path, filters=None, order=None, per_page=100):
            return [SparseStepRun()]

    spec = CloneSpec.default(
        source=ProjectRef.parse("source/project"),
        target=ProjectRef.parse("target/project"),
    )

    bundle = RunBundleExporter(api=SingleRunApi()).export(
        spec=spec, bundle_root=tmp_path, options=RunExportOptions(history_import="native")
    )

    rows = [
        json.loads(line)
        for line in (bundle / "runs" / "r1" / "history.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert [row["_step"] for row in rows] == [0, 10, 1000]
    assert all("_runtime" not in row for row in rows)

    record = json.loads((bundle / "runs/index.jsonl").read_text())
    preparation = record["native_history_preparation"]
    assert 0 <= preparation["history_export_seconds"] <= preparation["source_export_seconds"]
    assert 0 <= preparation["native_snapshot_seconds"] <= preparation["source_export_seconds"]
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert manifest["native_history_eligibility"]["runs"] == 1
    assert manifest["native_history_eligibility"]["source_lineage"] == {"unknown": 1}


def test_run_export_records_used_artifacts(tmp_path) -> None:
    @dataclass
    class UsedArtifact:
        qualified_name: str
        type: str = "model"

    class ConsumerRun:
        id = "r1"
        name = "train"
        display_name = "train"
        state = "finished"
        created_at = None
        tags: list[str] = []
        notes = None
        group = None
        job_type = None
        url = None
        config: dict[str, Any] = {}
        summary_metrics: dict[str, Any] = {}

        def scan_history(self, page_size: int = 1000):
            yield {"_step": 0, "loss": 1.0}

        def used_artifacts(self):
            return [UsedArtifact(qualified_name="source/project/training-snapshot:v3")]

        def logged_artifacts(self):
            return [UsedArtifact(qualified_name="source/project/training-snapshot:v0")]

    class SingleRunApi:
        def runs(self, path, filters=None, order=None, per_page=100):
            return [ConsumerRun()]

    spec = CloneSpec.default(
        source=ProjectRef.parse("source/project"),
        target=ProjectRef.parse("target/project"),
    )

    bundle = RunBundleExporter(api=SingleRunApi()).export(spec=spec, bundle_root=tmp_path)

    metadata = json.loads((bundle / "runs" / "r1" / "metadata.json").read_text())
    assert metadata["used_artifacts"] == [
        {"ref": "source/project/training-snapshot:v3", "type": "model"}
    ]
    assert metadata["logged_artifacts"] == [
        {"ref": "source/project/training-snapshot:v0", "type": "model"}
    ]


def test_run_export_stages_media_column_table_from_artifact(tmp_path) -> None:
    # A wandb.Table with an image column writes only a degraded reference table
    # to the run file (the image cell collapses to "Image"); the real per-cell
    # media lives in the run's run_table artifact. Export must overlay the full
    # artifact table plus its image bytes so import can rebuild working media.
    table_ph = {
        "_type": "table-file",
        "path": "media/table/preds_0_a.table.json",
        "ncols": 2,
        "nrows": 1,
    }

    class FakeFileHandle:
        def __init__(self, path: str) -> None:
            self.name = path

        def download(self, root: str, replace: bool = False) -> None:
            dest = Path(root) / self.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(
                json.dumps({"columns": ["id", "image"], "data": [["0", "Image"]]})
            )

    class FakeManifest:
        entries = {"preds.table.json": object(), "media/images/cell.png": object()}

    class RunTableArtifact:
        type = "run_table"
        name = "run-r1-preds:v0"
        qualified_name = "source/project/run-r1-preds:v0"
        manifest = FakeManifest()

        def download(self, root: str) -> str:
            root_path = Path(root)
            (root_path / "media/images").mkdir(parents=True, exist_ok=True)
            (root_path / "media/images/cell.png").write_bytes(b"png-bytes")
            (root_path / "preds.table.json").write_text(
                json.dumps(
                    {
                        "columns": ["id", "image"],
                        "data": [
                            [
                                "0",
                                {
                                    "_type": "image-file",
                                    "path": "media/images/cell.png",
                                    "format": "png",
                                },
                            ]
                        ],
                    }
                )
            )
            return str(root_path)

    class TableRun:
        id = "r1"
        name = "train"
        display_name = "train"
        state = "finished"
        created_at = None
        tags: list[str] = []
        notes = None
        group = None
        job_type = None
        url = None
        config: dict[str, Any] = {}
        summary_metrics = {"preds": table_ph}

        def scan_history(self, page_size: int = 1000):
            yield {"_step": 0, "preds": table_ph}

        def file(self, path: str) -> FakeFileHandle:
            return FakeFileHandle(path)

        def logged_artifacts(self):
            return [RunTableArtifact()]

        def used_artifacts(self):
            return []

    class SingleRunApi:
        def runs(self, path, filters=None, order=None, per_page=100):
            return [TableRun()]

    spec = CloneSpec.default(
        source=ProjectRef.parse("source/project"),
        target=ProjectRef.parse("target/project"),
    )

    bundle = RunBundleExporter(api=SingleRunApi()).export(spec=spec, bundle_root=tmp_path)

    files_root = bundle / "runs" / "r1" / "files"
    table_json = json.loads(
        (files_root / "media/table/preds_0_a.table.json").read_text()
    )
    # The degraded "Image" cell is overlaid with the artifact's real placeholder.
    assert table_json["data"][0][1] == {
        "_type": "image-file",
        "path": "media/images/cell.png",
        "format": "png",
    }
    # And the image bytes are staged where import resolves them.
    assert (files_root / "media/images/cell.png").read_bytes() == b"png-bytes"


def test_import_run_replays_original_steps(monkeypatch, tmp_path) -> None:
    logged_steps = []

    class FakeSettings:
        def __init__(self, **kwargs) -> None:
            pass

    class FakeRun:
        def __init__(self) -> None:
            self.summary = {}

        def log(self, row, step=None) -> None:
            logged_steps.append(step)

        def finish(self, exit_code=None) -> None:
            pass

    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(init=lambda **kwargs: FakeRun(), Settings=FakeSettings),
    )
    bundle = _write_run_bundle(
        tmp_path,
        history=[
            {"_step": 0, "loss": 1.0},
            {"_step": 10, "loss": 0.5},
            {"_step": 1000, "loss": 0.1},
        ],
        summary={},
    )

    _import_run(bundle, {"id": "r1", "bundle_path": "runs/r1"}, ProjectRef.parse("target/project"))

    assert logged_steps == [0, 10, 1000]
    timing = json.loads((bundle / "timings/runs.jsonl").read_text())
    assert timing["stage"] == "import"
    assert timing["status"] == "success"
    assert timing["phase_calls"]["log_submission"] == 3
    assert timing["phase_calls"]["media_reconstruction"] == 3
    assert timing["phase_calls"]["sdk_finish_drain"] == 1
    assert {"history_read", "sdk_init", "system_events", "console_logs"} <= timing["phases_seconds"].keys()


def test_import_run_streams_filestream_on_a_short_interval(monkeypatch, tmp_path) -> None:
    # The SDK's default transmit interval outlives a short import run, so its
    # whole history would ride in the single final filestream request together
    # with the run-completion marker — the request shape that races the
    # target's on-finish history snapshot. The importer must pin a short
    # interval so history streams out during the replay loop.
    captured: dict[str, Any] = {}

    class FakeSettings:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

    class FakeRun:
        def __init__(self) -> None:
            self.summary = {}

        def log(self, row, step=None) -> None:
            pass

        def finish(self, exit_code=None) -> None:
            pass

    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(init=lambda **kwargs: FakeRun(), Settings=FakeSettings),
    )
    bundle = _write_run_bundle(tmp_path, history=[], summary={})

    _import_run(bundle, {"id": "r1", "bundle_path": "runs/r1"}, ProjectRef.parse("target/project"))

    assert (
        captured["x_file_stream_transmit_interval"]
        == FILE_STREAM_TRANSMIT_INTERVAL_SECONDS
    )
    assert captured["x_disable_stats"] is True
    assert captured["x_application"] == "wandb-migrate"


def test_repair_run_terminal_state_sets_application_and_disables_stats(monkeypatch) -> None:
    from wandb_migrate.runs import _repair_run_terminal_state

    captured: dict[str, Any] = {}
    finished: list[int | None] = []

    class FakeSettings:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

    class FakeRun:
        def finish(self, exit_code=None) -> None:
            finished.append(exit_code)

    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(init=lambda **kwargs: FakeRun(), Settings=FakeSettings),
    )

    _repair_run_terminal_state(ProjectRef.parse("target/project"), "r1", 1)

    assert captured["x_disable_stats"] is True
    assert captured["x_application"] == "wandb-migrate"
    assert finished == [1]


def test_run_parity_verifier_detects_step_axis_mismatch(tmp_path) -> None:
    # Same metric values but auto-incremented steps in the target must fail
    # verification; the step axis is part of run parity.
    target_run = FakeTargetRun(
        history=[
            {"_step": 0, "loss": 1.0},
            {"_step": 1, "loss": 0.5},
            {"_step": 2, "loss": 0.1},
        ],
    )
    bundle = _write_run_bundle(
        tmp_path,
        history=[
            {"_step": 0, "loss": 1.0},
            {"_step": 10, "loss": 0.5},
            {"_step": 1000, "loss": 0.1},
        ],
        summary={},
    )

    report = RunParityVerifier(api=FakeApi(target_run)).verify(bundle_root=bundle)

    assert report["summary"]["ok"] is False
    assert any("history differs" in item for item in report["runs"][0]["mismatches"])


def test_run_parity_verifier_reports_unreplayable_source_state(tmp_path, capsys) -> None:
    # 'crashed' cannot be produced through the SDK finish path, so no repair
    # can ever converge it: the run passes with the state reported as
    # unsupported instead of failing the gate forever.
    target_run = FakeTargetRun(state="finished")
    bundle = _write_run_bundle(tmp_path, history=[], summary={}, state="crashed")

    report = RunParityVerifier(api=FakeApi(target_run)).verify(bundle_root=bundle)

    assert report["summary"]["ok"] is True
    assert report["summary"]["runs_ok"] == 1
    assert report["summary"]["unsupported_state_mismatches"] == 1
    assert report["summary"]["unsupported_state_run_ids"] == ["r1"]
    assert report["runs"][0]["ok"] is True
    assert report["runs"][0]["unsupported"] == ["state:crashed"]
    assert report["runs"][0]["state_replayed_as"] == "finished"
    assert "reported as unsupported, not failed" in capsys.readouterr().err


def test_run_parity_verifier_still_fails_crashed_run_with_real_mismatch(
    monkeypatch, tmp_path
) -> None:
    # The unsupported-state carve-out must not mask genuine mismatches on
    # the same run.
    monkeypatch.setattr("wandb_migrate.runs.time.sleep", lambda *a, **k: None)
    target_run = FakeTargetRun(state="finished", history=[])
    bundle = _write_run_bundle(
        tmp_path, history=[{"_step": 0, "loss": 1.0}], summary={}, state="crashed"
    )

    report = RunParityVerifier(api=FakeApi(target_run)).verify(bundle_root=bundle)

    assert report["summary"]["ok"] is False
    assert report["summary"]["failed_run_ids"] == ["r1"]
    assert report["summary"]["unsupported_state_run_ids"] == ["r1"]
    assert any("history differs" in item for item in report["runs"][0]["mismatches"])


def test_run_parity_verifier_does_not_mark_killed_as_unreplayable(tmp_path) -> None:
    target_run = FakeTargetRun(state="finished")
    bundle = _write_run_bundle(tmp_path, history=[], summary={}, state="killed")

    report = RunParityVerifier(api=FakeApi(target_run)).verify(bundle_root=bundle)

    assert report["summary"]["ok"] is False
    assert report["summary"]["unsupported_state_mismatches"] == 0
    assert report["runs"][0]["unsupported"] == []


def test_import_run_finishes_killed_source_with_exit_code_255(monkeypatch, tmp_path) -> None:
    finish_exit_codes = []

    class FakeSettings:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

    class FakeRun:
        def __init__(self) -> None:
            self.summary = {}

        def log(self, row, step=None) -> None:
            pass

        def finish(self, exit_code=None) -> None:
            finish_exit_codes.append(exit_code)

    fake_run = FakeRun()

    def fake_init(**kwargs):
        assert kwargs["id"] == "r1"
        return fake_run

    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(init=fake_init, Settings=FakeSettings),
    )
    bundle = _write_run_bundle(tmp_path, history=[], summary={}, state="killed")

    target_id = _import_run(
        bundle,
        {
            "id": "r1",
            "bundle_path": "runs/r1",
        },
        ProjectRef.parse("target/project"),
    )

    assert target_id == "r1"
    assert finish_exit_codes == [255]


def test_import_run_passes_mapped_target_sweep_id_to_init(monkeypatch, tmp_path) -> None:
    settings_kwargs: dict[str, Any] = {}

    class FakeSettings:
        def __init__(self, **kwargs) -> None:
            settings_kwargs.update(kwargs)

    class FakeRun:
        def __init__(self) -> None:
            self.summary = {}

        def log(self, row, step=None) -> None:
            pass

        def finish(self, exit_code=None) -> None:
            pass

    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(init=lambda **kwargs: FakeRun(), Settings=FakeSettings),
    )
    bundle = _write_run_bundle(tmp_path, history=[], summary={}, sweep="src-sweep")

    _import_run(
        bundle,
        {"id": "r1", "bundle_path": "runs/r1"},
        ProjectRef.parse("target/project"),
        {"src-sweep": "tgt-sweep"},
    )

    # Runs created with the mapped sweep id become native sweep members.
    assert settings_kwargs["sweep_id"] == "tgt-sweep"


def test_import_run_omits_sweep_id_without_applied_mapping(monkeypatch, tmp_path) -> None:
    settings_kwargs: dict[str, Any] = {}

    class FakeSettings:
        def __init__(self, **kwargs) -> None:
            settings_kwargs.update(kwargs)

    class FakeRun:
        def __init__(self) -> None:
            self.summary = {}

        def log(self, row, step=None) -> None:
            pass

        def finish(self, exit_code=None) -> None:
            pass

    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(init=lambda **kwargs: FakeRun(), Settings=FakeSettings),
    )
    bundle = _write_run_bundle(tmp_path, history=[], summary={}, sweep="src-sweep")

    # Legacy order: no sweep mapping yet, so the run imports without membership.
    _import_run(
        bundle,
        {"id": "r1", "bundle_path": "runs/r1"},
        ProjectRef.parse("target/project"),
        {},
    )

    assert "sweep_id" not in settings_kwargs


def test_run_importer_loads_sweep_mapping_from_bundle(monkeypatch, tmp_path) -> None:
    from wandb_migrate.runs import _target_sweep_ids

    _write_json(
        tmp_path / "target" / "sweep_mapping.json",
        {
            "sweeps": {
                "applied-sweep": {"applied": True, "target_id": "tgt-1"},
                "dry-run-sweep": {"applied": False, "target_id": None},
            }
        },
    )

    assert _target_sweep_ids(tmp_path) == {"applied-sweep": "tgt-1"}
    assert _target_sweep_ids(tmp_path / "missing") == {}


def test_run_state_repairer_repairs_killed_target_run(tmp_path) -> None:
    class MutableApi:
        def __init__(self) -> None:
            self.state = "finished"

        def run(self, path: str) -> FakeTargetRun:
            assert path == "target/project/r1"
            return FakeTargetRun(state=self.state)

    api = MutableApi()
    repaired = []
    bundle = _write_run_bundle(tmp_path, history=[], summary={}, state="killed")
    out = tmp_path / "repair.json"

    def fake_repair(target: ProjectRef, run_id: str) -> None:
        assert target.path == "target/project"
        repaired.append(run_id)
        api.state = "killed"

    report = RunStateRepairer(
        api=api,
        repair_killed_run_state=fake_repair,
    ).repair(bundle_root=bundle, apply=True, out=out)

    assert repaired == ["r1"]
    assert report["summary"]["ok"] is True
    assert report["summary"]["repaired"] == 1
    assert report["repairs"][0]["status"] == "repaired"
    assert json.loads(out.read_text())["summary"]["repaired"] == 1


def test_run_state_repairer_follows_repair_id_renames_from_mapping(tmp_path) -> None:
    # A killed run re-imported by --replace-existing-runs lives under its
    # repair id; repairing the deleted source id would silently do nothing.
    class MutableApi:
        def __init__(self) -> None:
            self.state = "finished"

        def run(self, path: str) -> FakeTargetRun:
            assert path == "target/project/r1-r1"
            return FakeTargetRun(state=self.state)

    api = MutableApi()
    repaired = []
    bundle = _write_run_bundle(tmp_path, history=[], summary={}, state="killed")
    _write_json(
        bundle / "target" / "mapping.json",
        {
            "runs": {
                "r1": {
                    "target_id": "r1-r1",
                    "source_name": "train",
                    "target_project": "target/project",
                }
            }
        },
    )

    def fake_repair(target: ProjectRef, run_id: str) -> None:
        repaired.append(run_id)
        api.state = "killed"

    report = RunStateRepairer(
        api=api,
        repair_killed_run_state=fake_repair,
    ).repair(bundle_root=bundle, apply=True, out=tmp_path / "repair.json")

    assert repaired == ["r1-r1"]
    assert report["summary"]["repaired"] == 1
    assert report["repairs"][0]["id"] == "r1"
    assert report["repairs"][0]["target_id"] == "r1-r1"


def test_run_export_skips_unreadable_run_and_continues(monkeypatch, tmp_path) -> None:
    # The exporter must not abort the whole run when one run is unreadable
    # (e.g. still `running`, whose history the public API rejects).
    monkeypatch.setattr("wandb_migrate.runs.time.sleep", lambda *a, **k: None)

    class FakeSourceRun:
        def __init__(self, run_id: str, state: str = "finished", fail: bool = False) -> None:
            self.id = run_id
            self.name = run_id
            self.display_name = run_id
            self.state = state
            self.created_at = None
            self.tags: list[str] = []
            self.notes = None
            self.group = None
            self.job_type = None
            self.url = None
            self.config: dict[str, Any] = {}
            self.summary_metrics: dict[str, Any] = {}
            self._fail = fail

        def scan_history(self, page_size: int = 1000):
            if self._fail:
                raise ValueError(f"Could not find run <Run {self.id} (running)>")
            yield {"_step": 0, "loss": 1.0}

    class FakeSourceApi:
        def __init__(self, runs: list[FakeSourceRun]) -> None:
            self._runs = runs

        def runs(self, path, filters=None, order=None, per_page=100):
            return list(self._runs)

    runs = [
        FakeSourceRun("ok1"),
        FakeSourceRun("bad", state="running", fail=True),
        FakeSourceRun("ok2"),
    ]
    spec = CloneSpec.default(
        source=ProjectRef.parse("source/project"),
        target=ProjectRef.parse("target/project"),
    )

    bundle = RunBundleExporter(api=FakeSourceApi(runs)).export(spec=spec, bundle_root=tmp_path)

    index = [
        json.loads(line)
        for line in (bundle / "runs" / "index.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert {record["id"] for record in index} == {"ok1", "ok2"}

    manifest = json.loads((bundle / "manifest.json").read_text())
    assert manifest["runs_seen"] == 3
    assert manifest["runs_exported"] == 2
    assert manifest["runs_failed"] == 1
    assert manifest["failed_runs"][0]["id"] == "bad"
    assert manifest["failed_runs"][0]["state"] == "running"
    # the partial directory for the failed run must not linger in the bundle
    assert not (bundle / "runs" / "bad").exists()


class _RetryRun:
    """Source run whose history read fails a fixed number of times first."""

    def __init__(self, run_id: str, *, failures: int, message: str) -> None:
        self.id = run_id
        self.name = run_id
        self.display_name = run_id
        self.state = "finished"
        self.created_at = None
        self.tags: list[str] = []
        self.notes = None
        self.group = None
        self.job_type = None
        self.url = None
        self.config: dict[str, Any] = {}
        self.summary_metrics: dict[str, Any] = {}
        self._remaining = failures
        self._message = message
        self.page_sizes: list[int] = []
        self.attempts = 0

    def scan_history(self, page_size: int = 1000):
        self.attempts += 1
        self.page_sizes.append(page_size)
        if self._remaining > 0:
            self._remaining -= 1
            raise RuntimeError(self._message)
        yield {"_step": 0, "loss": 1.0}


class _RetrySourceApi:
    def __init__(self, runs: list[Any]) -> None:
        # Rebindable so a test can drive two passes through one exporter.
        self.source_runs = runs

    def runs(self, path, filters=None, order=None, per_page=100):
        return list(self.source_runs)


_TIMEOUT_MESSAGE = (
    "net/http: request canceled (Client.Timeout or context cancellation "
    "while reading body)"
)


def test_run_export_retries_a_timed_out_source_read_and_succeeds(
    monkeypatch, tmp_path
) -> None:
    # A source under load refuses a history read that succeeds moments later.
    # Giving up on the first refusal drops a perfectly readable run, and a
    # dropped run fails its partition's strict id check.
    monkeypatch.setenv(EXPORT_RETRY_ENV_VAR, "6")  # schedule [2.0, 4.0]
    run = _RetryRun("r1", failures=2, message=_TIMEOUT_MESSAGE)
    exporter = RunBundleExporter(api=_RetrySourceApi([run]))

    bundle = exporter.export(spec=_default_spec(), bundle_root=tmp_path)

    assert run.attempts == 3
    assert exporter.errors == []
    assert [record["id"] for record in _read_index(bundle)] == ["r1"]


def test_run_export_gives_up_when_the_retry_budget_runs_out(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setenv(EXPORT_RETRY_ENV_VAR, "6")  # schedule [2.0, 4.0]
    run = _RetryRun("r1", failures=99, message=_TIMEOUT_MESSAGE)
    exporter = RunBundleExporter(api=_RetrySourceApi([run]))

    exporter.export(spec=_default_spec(), bundle_root=tmp_path)

    # Initial attempt plus one per scheduled delay, then the run is recorded.
    assert run.attempts == 3
    assert [item["id"] for item in exporter.errors] == ["r1"]
    # Nothing landed, so the rebuilt index was never written at all.
    assert not (tmp_path / "runs" / "index.jsonl").exists()


def test_run_export_does_not_retry_a_permanently_unreadable_run(
    monkeypatch, tmp_path
) -> None:
    # A run the public API cannot find will never be found, so retrying only
    # burns the budget that transient failures need.
    monkeypatch.setenv(EXPORT_RETRY_ENV_VAR, "600")
    run = _RetryRun(
        "r1", failures=99, message="Could not find run <Run r1 (running)>"
    )
    exporter = RunBundleExporter(api=_RetrySourceApi([run]))

    exporter.export(spec=_default_spec(), bundle_root=tmp_path)

    assert run.attempts == 1
    assert [item["id"] for item in exporter.errors] == ["r1"]


def test_run_export_retry_backs_off_between_attempts(monkeypatch, tmp_path) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("wandb_migrate.runs.time.sleep", lambda s: sleeps.append(s))
    monkeypatch.setenv(EXPORT_RETRY_ENV_VAR, "6")  # schedule [2.0, 4.0]
    run = _RetryRun("r1", failures=99, message=_TIMEOUT_MESSAGE)

    RunBundleExporter(api=_RetrySourceApi([run])).export(
        spec=_default_spec(), bundle_root=tmp_path
    )

    # Jitter spreads each delay over its second half, so the waits grow but
    # never collapse to zero and never exceed the scheduled delay.
    assert len(sleeps) == 2
    assert 1.0 <= sleeps[0] <= 2.0
    assert 2.0 <= sleeps[1] <= 4.0


def test_exporter_errors_mirror_the_manifest_and_reset_per_call(
    monkeypatch, tmp_path
) -> None:
    # migrate's export stage branches on this, so it must reflect only the
    # most recent pass.
    monkeypatch.setenv(EXPORT_RETRY_ENV_VAR, "0")
    api = _RetrySourceApi([_RetryRun("r1", failures=99, message=_TIMEOUT_MESSAGE)])
    exporter = RunBundleExporter(api=api)

    exporter.export(spec=_default_spec(), bundle_root=tmp_path)

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert exporter.errors == manifest["failed_runs"]
    assert exporter.errors[0]["error_type"] == "RuntimeError"

    # A clean second pass must not report the first pass's failure.
    api.source_runs = [_RetryRun("r1", failures=0, message=_TIMEOUT_MESSAGE)]
    exporter.export(spec=_default_spec(), bundle_root=tmp_path)

    assert exporter.errors == []
    assert [record["id"] for record in _read_index(tmp_path)] == ["r1"]


def test_run_export_options_page_size_default_is_unchanged() -> None:
    # --history-page-size is a pure addition: an invocation that does not pass
    # it must read exactly as many rows per request as before.
    assert RunExportOptions().page_size == 1000


def test_run_export_forwards_the_configured_page_size(monkeypatch, tmp_path) -> None:
    run = _RetryRun("r1", failures=0, message=_TIMEOUT_MESSAGE)

    RunBundleExporter(api=_RetrySourceApi([run])).export(
        spec=_default_spec(),
        bundle_root=tmp_path,
        options=RunExportOptions(page_size=5000),
    )

    assert run.page_sizes == [5000]


def test_run_parity_verifier_polls_for_late_materializing_history(monkeypatch, tmp_path) -> None:
    # Replayed history is queryable on a backend delay; a short first read must
    # be re-polled, not reported as a mismatch.
    monkeypatch.setattr("wandb_migrate.runs.time.sleep", lambda *a, **k: None)

    class LateRun(FakeTargetRun):
        scans: int = 0

        def scan_history(self, keys=None, page_size: int = 1000):
            self.scans += 1
            if self.scans >= 2:  # history materializes on the second read
                yield {"_step": 0, "a": 1}

    late_run = LateRun()
    bundle = _write_run_bundle(tmp_path, history=[{"_step": 0, "a": 1}], summary={})

    report = RunParityVerifier(api=FakeApi(late_run)).verify(bundle_root=bundle)

    assert report["summary"]["ok"] is True
    assert late_run.scans >= 2


def test_run_import_records_failure_and_continues(monkeypatch, tmp_path) -> None:
    spec = CloneSpec.default(
        source=ProjectRef.parse("source/project"),
        target=ProjectRef.parse("target/project"),
    )
    _write_json(tmp_path / "clone_spec.json", spec.model_dump(mode="json"))
    for rid in ("ok1", "bad", "ok2"):
        _append_jsonl(
            tmp_path / "runs" / "index.jsonl",
            {"id": rid, "name": rid, "state": "finished", "bundle_path": f"runs/{rid}"},
        )

    def fake_import_run(
        bundle_root,
        record,
        target,
        sweep_map=None,
        incremental_tables="replay",
        target_run_id=None,
        target_overridden=False,
        history_import="sdk",
    ):
        if record["id"] == "bad":
            raise RuntimeError("boom")
        return record["id"]

    monkeypatch.setattr("wandb_migrate.runs._import_run", fake_import_run)
    mapping_path = RunBundleImporter().import_bundle(bundle_root=tmp_path, apply=True)
    mapping = json.loads(mapping_path.read_text())["runs"]

    assert mapping["ok1"]["target_id"] == "ok1"
    assert mapping["ok2"]["target_id"] == "ok2"
    assert mapping["bad"]["target_id"] is None
    assert "error" in mapping["bad"]["status"]


def test_partition_import_stops_at_first_server_pressure(
    monkeypatch, tmp_path, capsys
) -> None:
    bundle = _write_multi_run_bundle(tmp_path, {"r1": None, "r2": None})
    attempted: list[str] = []

    def fail(_bundle, record, *_args, **_kwargs):
        attempted.append(record["id"])
        raise _pressure_error(503, "9")

    monkeypatch.setattr("wandb_migrate.runs._import_run", fail)
    importer = RunBundleImporter()

    importer.import_bundle(
        bundle_root=bundle,
        apply=True,
        strict_run_ids=("r1", "r2"),
        stop_on_server_pressure=True,
    )

    assert attempted == ["r1"]
    assert importer.errors[0]["http_status"] == 503
    assert importer.errors[0]["retry_after"] == 9.0
    assert "1 failed, 1 not attempted" in capsys.readouterr().err


def _write_multi_run_bundle(
    bundle_root: Path, runs: dict[str, str | None]
) -> Path:
    """Bundle with one metadata-only record per run id -> source sweep id."""
    spec = CloneSpec.default(
        source=ProjectRef.parse("source/project"),
        target=ProjectRef.parse("target/project"),
    )
    _write_json(bundle_root / "clone_spec.json", spec.model_dump(mode="json"))
    for run_id, sweep in runs.items():
        _append_jsonl(
            bundle_root / "runs" / "index.jsonl",
            {
                "id": run_id,
                "name": run_id,
                "state": "finished",
                "bundle_path": f"runs/{run_id}",
            },
        )
        _write_json(
            bundle_root / "runs" / run_id / "metadata.json",
            {"id": run_id, "name": run_id, "sweep": sweep},
        )
    return bundle_root


def _patch_import_run_recorder(monkeypatch) -> list[str]:
    imported: list[str] = []

    def fake_import_run(
        bundle_root,
        record,
        target,
        sweep_map=None,
        incremental_tables="replay",
        target_run_id=None,
        target_overridden=False,
        history_import="sdk",
    ):
        imported.append(record["id"])
        return target_run_id or record["id"]

    monkeypatch.setattr("wandb_migrate.runs._import_run", fake_import_run)
    return imported


def test_import_refuses_duplicate_bundle_index_before_target_precheck(
    monkeypatch, tmp_path, prechecked_targets
) -> None:
    bundle = _write_multi_run_bundle(tmp_path, {"r1": None})
    _append_jsonl(
        bundle / "runs/index.jsonl",
        {"id": "r1", "bundle_path": "runs/r1", "state": "finished"},
    )
    imported = _patch_import_run_recorder(monkeypatch)
    importer = RunBundleImporter()
    importer.errors = [{"id": "stale", "error": "prior pass"}]

    with pytest.raises(ValueError, match="duplicate run id"):
        importer.import_bundle(bundle_root=bundle, apply=True)

    assert imported == []
    assert importer.errors == []
    assert prechecked_targets == []


def test_import_refuses_sweep_members_without_applied_sweep_mapping(
    monkeypatch, tmp_path
) -> None:
    # A run created before its target sweep exists can never be attached to
    # it (membership is creation-only); the guard fails before any run imports.
    bundle = _write_multi_run_bundle(tmp_path, {"r1": "sw1", "r2": None})
    imported = _patch_import_run_recorder(monkeypatch)

    with pytest.raises(ValueError, match="sw1"):
        RunBundleImporter().import_bundle(bundle_root=bundle, apply=True)

    assert imported == []


def test_import_proceeds_when_sweeps_are_mapped_or_explicitly_allowed(
    monkeypatch, tmp_path
) -> None:
    bundle = _write_multi_run_bundle(tmp_path, {"r1": "sw1", "r2": None})
    imported = _patch_import_run_recorder(monkeypatch)

    # An applied mapping entry for sw1 satisfies the guard.
    _write_json(
        bundle / "target" / "sweep_mapping.json",
        {"sweeps": {"sw1": {"applied": True, "target_id": "tsw-1"}}},
    )
    RunBundleImporter().import_bundle(bundle_root=bundle, apply=True)
    assert imported == ["r1", "r2"]

    # Without the mapping, the escape hatch imports anyway (no membership).
    (bundle / "target" / "sweep_mapping.json").unlink()
    imported.clear()
    RunBundleImporter().import_bundle(
        bundle_root=bundle, apply=True, allow_unmapped_sweeps=True
    )
    assert imported == ["r1", "r2"]


def test_import_guard_is_skipped_on_dry_run(monkeypatch, tmp_path) -> None:
    bundle = _write_multi_run_bundle(tmp_path, {"r1": "sw1"})
    imported = _patch_import_run_recorder(monkeypatch)

    mapping_path = RunBundleImporter().import_bundle(bundle_root=bundle, apply=False)

    assert imported == []
    assert "r1" in json.loads(mapping_path.read_text())["runs"]


def test_import_run_id_selector_scopes_the_pass(monkeypatch, tmp_path) -> None:
    bundle = _write_multi_run_bundle(tmp_path, {"r1": None, "r2": None, "r3": None})
    imported = _patch_import_run_recorder(monkeypatch)

    mapping_path = RunBundleImporter().import_bundle(
        bundle_root=bundle, apply=True, run_ids=("r2",)
    )

    assert imported == ["r2"]
    assert set(json.loads(mapping_path.read_text())["runs"]) == {"r2"}


def test_import_sweep_selector_picks_member_runs(monkeypatch, tmp_path) -> None:
    bundle = _write_multi_run_bundle(
        tmp_path, {"r1": "sw1", "r2": "sw2", "r3": "sw1", "r4": None}
    )
    _write_json(
        bundle / "target" / "sweep_mapping.json",
        {
            "sweeps": {
                "sw1": {"applied": True, "target_id": "tsw-1"},
                "sw2": {"applied": True, "target_id": "tsw-2"},
            }
        },
    )
    imported = _patch_import_run_recorder(monkeypatch)

    RunBundleImporter().import_bundle(bundle_root=bundle, apply=True, sweeps=("sw1",))
    assert imported == ["r1", "r3"]

    # Selectors combine: sw1's members plus an explicit run id.
    imported.clear()
    RunBundleImporter().import_bundle(
        bundle_root=bundle, apply=True, sweeps=("sw1",), run_ids=("r4",)
    )
    assert imported == ["r1", "r3", "r4"]


def test_scoped_import_merges_into_existing_mapping(monkeypatch, tmp_path) -> None:
    bundle = _write_multi_run_bundle(tmp_path, {"r1": None, "r2": None})
    _patch_import_run_recorder(monkeypatch)

    RunBundleImporter().import_bundle(bundle_root=bundle, apply=True)
    mapping_path = RunBundleImporter().import_bundle(
        bundle_root=bundle, apply=True, run_ids=("r1",)
    )

    # The scoped pass must not drop r2's entry from the earlier full pass.
    assert set(json.loads(mapping_path.read_text())["runs"]) == {"r1", "r2"}


# ---------------------------------------------------------------------------
# Partitioned (scoped) export / import / verify
# ---------------------------------------------------------------------------


def _listed_run(run_id: str, loss: float = 1.0) -> Any:
    class ScopedRun:
        id = run_id
        name = f"train-{run_id}"
        display_name = f"train-{run_id}"
        state = "finished"
        created_at = None
        tags: list[str] = []
        notes = None
        group = None
        job_type = None
        url = None
        config: dict[str, Any] = {}
        summary_metrics: dict[str, Any] = {}

        def scan_history(self, page_size: int = 1000):
            yield {"_step": 0, "loss": loss}

    return ScopedRun()


class ScopedSourceApi:
    def __init__(self, runs: list[Any]) -> None:
        self._runs = runs
        self.seen_filters: Any = "unset"

    def runs(self, path, filters=None, order=None, per_page=100):
        self.seen_filters = filters
        return list(self._runs)


def _read_index(bundle_root: Path) -> list[dict[str, Any]]:
    index_path = bundle_root / "runs" / "index.jsonl"
    return [
        json.loads(line)
        for line in index_path.read_text().splitlines()
        if line.strip()
    ]


def _default_spec() -> CloneSpec:
    return CloneSpec.default(
        source=ProjectRef.parse("source/project"),
        target=ProjectRef.parse("target/project"),
    )


def _pressure_error(status: int = 503, retry_after: str = "5") -> RuntimeError:
    error = RuntimeError(f"HTTP {status} Service Unavailable")
    error.response = SimpleNamespace(  # type: ignore[attr-defined]
        status_code=status,
        headers={"Retry-After": retry_after},
    )
    return error


def test_partition_export_stops_at_first_server_pressure(
    monkeypatch, tmp_path
) -> None:
    attempted: list[str] = []

    def fail(run, *_args, **_kwargs):
        attempted.append(run.id)
        raise _pressure_error(429, "7")

    monkeypatch.setattr("wandb_migrate.runs._export_run_with_retry", fail)
    exporter = RunBundleExporter(
        api=ScopedSourceApi([_listed_run("r1"), _listed_run("r2")])
    )

    exporter.export(
        spec=_default_spec(),
        bundle_root=tmp_path,
        options=RunExportOptions(
            run_ids=("r1", "r2"), stop_on_server_pressure=True
        ),
    )

    assert attempted == ["r1"]
    assert exporter.errors[0]["http_status"] == 429
    assert exporter.errors[0]["retry_after"] == 7.0
    last_export = json.loads((tmp_path / "manifest.json").read_text())["last_export"]
    assert last_export["missing_source_runs"] == []
    assert last_export["not_attempted_run_ids"] == ["r2"]


def _fake_history_artifact(rows: list[dict[str, Any]], tmp_path: Path) -> Any:
    """A logged_artifacts entry whose download() drops a real parquet file."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    parquet_path = tmp_path / "history-src.parquet"
    pq.write_table(pa.Table.from_pylist(rows), parquet_path)

    class FakeArtifact:
        type = "wandb-history"
        version_index = 0
        qualified_name = "src/proj/run-r1-history:v0"

        def download(self, root=None):
            dest = Path(root)
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy(parquet_path, dest / "0000.parquet")
            return str(dest)

    return FakeArtifact()


def test_history_source_artifact_reads_parquet(tmp_path) -> None:
    rows = [
        {"_step": 0.0, "loss": 1.5, "_runtime": 2.0},
        {"_step": 1.0, "loss": 2.0, "_runtime": 5.0},
    ]
    artifact = _fake_history_artifact(rows, tmp_path)
    run = _listed_run("r1")
    run.logged_artifacts = lambda: [artifact]
    run.historyLineCount = len(rows)
    run.lastHistoryStep = 1

    RunBundleExporter(api=ScopedSourceApi([run])).export(
        spec=_default_spec(),
        bundle_root=tmp_path,
        options=RunExportOptions(history_source="artifact"),
    )

    history = [
        json.loads(line)
        for line in (tmp_path / "runs" / "r1" / "history.jsonl")
        .read_text()
        .splitlines()
        if line.strip()
    ]
    # Integral floats coerce to the ints scan_history serves; the artifact's
    # internal-only columns drop under the default internal-key filter.
    assert history == [
        {"_step": 0, "loss": 1.5},
        {"_step": 1, "loss": 2.0},
    ]


def test_history_source_artifact_unwraps_multi_type_columns(tmp_path) -> None:
    # The backend exports a key logged with several value types as a struct
    # of `_type_<arrow type>` arms, one populated per row.
    image = {
        "_type": "image-file",
        "path": "media/images/img_0_ab.png",
        "sha256": "ab",
    }
    rows = [
        {
            "_step": 0.0,
            "status": {"_type_float64": 1.0, "_type_utf8": None},
            "nested": {"inner": {"_type_float64": None, "_type_utf8": "x"}},
            "img": image,
        },
        {
            "_step": 1.0,
            "status": {"_type_float64": None, "_type_utf8": "ok"},
            "nested": {"inner": {"_type_float64": 2.5, "_type_utf8": None}},
            "img": None,
        },
        {
            "_step": 2.0,
            "status": {"_type_float64": None, "_type_utf8": None},
            "nested": None,
            "img": None,
        },
    ]
    artifact = _fake_history_artifact(rows, tmp_path)
    run = _listed_run("r1")
    run.logged_artifacts = lambda: [artifact]
    run.historyLineCount = len(rows)
    run.lastHistoryStep = 2

    RunBundleExporter(api=ScopedSourceApi([run])).export(
        spec=_default_spec(),
        bundle_root=tmp_path,
        options=RunExportOptions(history_source="artifact", download_media=False),
    )

    history = [
        json.loads(line)
        for line in (tmp_path / "runs" / "r1" / "history.jsonl")
        .read_text()
        .splitlines()
        if line.strip()
    ]
    # Media dicts keep their `_type` key: only all-`_type_<x>` structs unwrap.
    # An all-null wrapper is a missing value, so step 2 has nothing left to
    # write and is dropped just as the scan path drops a step-only row.
    assert history == [
        {"_step": 0, "status": 1, "nested": {"inner": "x"}, "img": image},
        {"_step": 1, "status": "ok", "nested": {"inner": 2.5}},
    ]


def test_history_source_artifact_downloads_referenced_media(tmp_path) -> None:
    artifact = _fake_history_artifact(
        [
            {
                "_step": 0.0,
                "img": {
                    "_type": "image-file",
                    "path": "media/images/img_0_ab.png",
                    "sha256": "ab",
                },
            }
        ],
        tmp_path,
    )

    class FakeMediaFile:
        name = "media/images/img_0_ab.png"

        def download(self, root: str, replace: bool = False) -> None:
            dest = Path(root) / self.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"png-bytes")

    run = _listed_run("r1")
    run.logged_artifacts = lambda: [artifact]
    run.file = lambda _path: FakeMediaFile()
    run.historyLineCount = 1
    run.lastHistoryStep = 0

    RunBundleExporter(api=ScopedSourceApi([run])).export(
        spec=_default_spec(),
        bundle_root=tmp_path,
        options=RunExportOptions(history_source="artifact"),
    )

    media_path = (
        tmp_path / "runs" / "r1" / "files" / "media/images/img_0_ab.png"
    )
    assert media_path.read_bytes() == b"png-bytes"
    manifest = json.loads(
        (tmp_path / "runs" / "r1" / "media_manifest.json").read_text()
    )
    assert manifest["referenced_paths"] == ["media/images/img_0_ab.png"]
    assert manifest["files"] == [
        {
            "path": "media/images/img_0_ab.png",
            "status": "downloaded",
            "size": 9,
            "sha256": manifest["files"][0]["sha256"],
        }
    ]


def test_history_source_auto_falls_back_to_scan(tmp_path) -> None:
    run = _listed_run("r1", loss=3.25)
    run.logged_artifacts = lambda: []

    RunBundleExporter(api=ScopedSourceApi([run])).export(
        spec=_default_spec(),
        bundle_root=tmp_path,
        options=RunExportOptions(history_source="auto"),
    )

    history = [
        json.loads(line)
        for line in (tmp_path / "runs" / "r1" / "history.jsonl")
        .read_text()
        .splitlines()
        if line.strip()
    ]
    assert history == [{"_step": 0, "loss": 3.25}]


def test_history_source_auto_falls_back_when_artifact_is_incomplete(tmp_path) -> None:
    artifact = _fake_history_artifact(
        [{"_step": 0.0, "loss": 99.0}], tmp_path
    )
    run = _listed_run("r1", loss=3.25)
    run.logged_artifacts = lambda: [artifact]
    run.historyLineCount = 2
    run.lastHistoryStep = 1

    RunBundleExporter(api=ScopedSourceApi([run])).export(
        spec=_default_spec(),
        bundle_root=tmp_path,
        options=RunExportOptions(history_source="auto"),
    )

    history = [
        json.loads(line)
        for line in (tmp_path / "runs" / "r1" / "history.jsonl")
        .read_text()
        .splitlines()
        if line.strip()
    ]
    assert history == [{"_step": 0, "loss": 3.25}]


def test_history_source_artifact_accepts_sparse_steps_despite_line_count(
    tmp_path,
) -> None:
    # Shape seen on wandb/large_runs_demo: a sparsely logged run whose
    # historyLineCount (4999) exceeds the rows scan_history and the parquet
    # both hold (4007 over steps 0..4998). The artifact is complete and must
    # not be rejected on row count.
    rows = [
        {"_step": 0.0, "loss": 1.0},
        {"_step": 3.0, "loss": 2.0},
        {"_step": 4.0, "loss": 3.0},
    ]
    artifact = _fake_history_artifact(rows, tmp_path)
    run = _listed_run("r1", loss=99.0)
    run.logged_artifacts = lambda: [artifact]
    run.historyLineCount = 5
    run.lastHistoryStep = 4
    exporter = RunBundleExporter(api=ScopedSourceApi([run]))

    exporter.export(
        spec=_default_spec(),
        bundle_root=tmp_path,
        options=RunExportOptions(history_source="artifact"),
    )

    assert exporter.errors == []
    history = [
        json.loads(line)
        for line in (tmp_path / "runs" / "r1" / "history.jsonl")
        .read_text()
        .splitlines()
        if line.strip()
    ]
    assert history == [
        {"_step": 0, "loss": 1},
        {"_step": 3, "loss": 2},
        {"_step": 4, "loss": 3},
    ]


def test_history_source_auto_falls_back_without_last_history_step(
    tmp_path,
) -> None:
    artifact = _fake_history_artifact([{"_step": 0.0, "loss": 99.0}], tmp_path)
    run = _listed_run("r1", loss=3.25)
    run.logged_artifacts = lambda: [artifact]
    run.historyLineCount = 1
    run.lastHistoryStep = None

    RunBundleExporter(api=ScopedSourceApi([run])).export(
        spec=_default_spec(),
        bundle_root=tmp_path,
        options=RunExportOptions(history_source="auto"),
    )

    history = [
        json.loads(line)
        for line in (tmp_path / "runs" / "r1" / "history.jsonl")
        .read_text()
        .splitlines()
        if line.strip()
    ]
    assert history == [{"_step": 0, "loss": 3.25}]


def test_history_source_artifact_rejects_stale_max_step(tmp_path) -> None:
    artifact = _fake_history_artifact(
        [{"_step": 0.0, "loss": 1.0}, {"_step": 1.0, "loss": 2.0}],
        tmp_path,
    )
    run = _listed_run("r1")
    run.logged_artifacts = lambda: [artifact]
    run.historyLineCount = 2
    run.lastHistoryStep = 2
    exporter = RunBundleExporter(api=ScopedSourceApi([run]))

    exporter.export(
        spec=_default_spec(),
        bundle_root=tmp_path,
        options=RunExportOptions(history_source="artifact"),
    )

    assert len(exporter.errors) == 1
    assert "lastHistoryStep 2" in exporter.errors[0]["message"]


def test_history_source_artifact_requires_artifact(tmp_path) -> None:
    run = _listed_run("r1")
    run.logged_artifacts = lambda: []
    exporter = RunBundleExporter(api=ScopedSourceApi([run]))

    exporter.export(
        spec=_default_spec(),
        bundle_root=tmp_path,
        options=RunExportOptions(history_source="artifact"),
    )

    assert len(exporter.errors) == 1
    assert "wandb-history artifact" in exporter.errors[0]["message"]


def test_partition_export_does_not_retry_below_the_scheduler(
    monkeypatch, tmp_path
) -> None:
    calls = 0
    sleeps: list[float] = []

    def fail(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        raise _pressure_error(429, "120")

    monkeypatch.setattr("wandb_migrate.runs._export_run", fail)
    monkeypatch.setattr("wandb_migrate.runs.time.sleep", sleeps.append)

    with pytest.raises(RuntimeError, match="HTTP 429"):
        _export_run_with_retry(
            SimpleNamespace(id="r1"),
            tmp_path,
            RunExportOptions(stop_on_server_pressure=True),
        )

    assert calls == 1
    assert sleeps == []


def test_scoped_export_pushes_run_id_filter_server_side(tmp_path) -> None:
    api = ScopedSourceApi([_listed_run("r2")])

    RunBundleExporter(api=api).export(
        spec=_default_spec(),
        bundle_root=tmp_path,
        options=RunExportOptions(run_ids=("r2",)),
    )

    # The default (balanced) spec carries a selector filter, so the run-id
    # filter must combine with it rather than replace it.
    assert api.seen_filters == {
        "$and": [{"state": "finished"}, {"name": {"$in": ["r2"]}}]
    }


def test_unscoped_export_still_rebuilds_the_index(tmp_path) -> None:
    # Baseline freeze: without run scoping, export deletes and rebuilds the
    # whole index exactly as before partitioning existed.
    _append_jsonl(
        tmp_path / "runs" / "index.jsonl",
        {"id": "r-stale", "bundle_path": "runs/r-stale"},
    )

    api = ScopedSourceApi([_listed_run("r1")])
    RunBundleExporter(api=api).export(spec=_default_spec(), bundle_root=tmp_path)

    assert [record["id"] for record in _read_index(tmp_path)] == ["r1"]
    # Only the spec's own selector filter — no run-id filter injected.
    assert api.seen_filters == {"state": "finished"}
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert "last_export" not in manifest
    assert manifest["runs_exported"] == 1


def test_run_export_relists_to_recover_duplicate_pagination(tmp_path) -> None:
    listings = [
        [
            _listed_run("r1"),
            _listed_run("r2"),
            _listed_run("r2"),
            _listed_run("r3"),
        ],
        [
            _listed_run("r1"),
            _listed_run("r2"),
            _listed_run("r3"),
            _listed_run("r4"),
        ],
    ]

    class UnstableSourceApi:
        def runs(self, path, filters=None, order=None, per_page=100):
            return listings.pop(0)

    RunBundleExporter(api=UnstableSourceApi()).export(
        spec=_default_spec(), bundle_root=tmp_path
    )

    assert [record["id"] for record in _read_index(tmp_path)] == [
        "r1",
        "r2",
        "r3",
        "r4",
    ]


def test_run_export_fails_closed_when_duplicate_pagination_persists(tmp_path) -> None:
    stale_index = tmp_path / "runs/index.jsonl"
    _append_jsonl(stale_index, {"id": "prior", "bundle_path": "runs/prior"})
    stale_spec = '{"previous": "spec"}\n'
    stale_manifest = '{"previous": "manifest"}\n'
    (tmp_path / "clone_spec.json").write_text(stale_spec)
    (tmp_path / "manifest.json").write_text(stale_manifest)
    listing = [
        _listed_run("r1"),
        _listed_run("r2"),
        _listed_run("r2"),
        _listed_run("r3"),
    ]

    class UnstableSourceApi:
        def runs(self, path, filters=None, order=None, per_page=100):
            return list(listing)

    with pytest.raises(RuntimeError, match="pagination was unstable"):
        RunBundleExporter(api=UnstableSourceApi()).export(
            spec=_default_spec(), bundle_root=tmp_path
        )

    assert json.loads(stale_index.read_text())["id"] == "prior"
    assert (tmp_path / "clone_spec.json").read_text() == stale_spec
    assert (tmp_path / "manifest.json").read_text() == stale_manifest


def test_run_export_pagination_failure_does_not_create_bundle_metadata(tmp_path) -> None:
    listing = [
        _listed_run("r1"),
        _listed_run("r1"),
    ]

    class UnstableSourceApi:
        def runs(self, path, filters=None, order=None, per_page=100):
            return list(listing)

    with pytest.raises(RuntimeError, match="pagination was unstable"):
        RunBundleExporter(api=UnstableSourceApi()).export(
            spec=_default_spec(), bundle_root=tmp_path
        )

    assert not (tmp_path / "clone_spec.json").exists()
    assert not (tmp_path / "manifest.json").exists()
    assert not (tmp_path / "runs/index.jsonl").exists()


def test_run_export_falls_back_to_unique_id_order(tmp_path) -> None:
    unstable = [
        _listed_run("r1"),
        _listed_run("r2"),
        _listed_run("r2"),
        _listed_run("r3"),
    ]
    stable = [_listed_run(f"r{number}") for number in range(1, 5)]

    class SourceApi:
        def runs(self, path, filters=None, order=None, per_page=100):
            return list(stable if order == "+name" else unstable)

    spec = _default_spec()
    spec.selectors["runs"]["limit"] = None
    RunBundleExporter(api=SourceApi()).export(spec=spec, bundle_root=tmp_path)

    assert [record["id"] for record in _read_index(tmp_path)] == [
        "r1",
        "r2",
        "r3",
        "r4",
    ]


def test_scoped_export_uses_unique_id_order(tmp_path) -> None:
    unstable = [
        _listed_run("r1"),
        _listed_run("r2"),
        _listed_run("r2"),
        _listed_run("r3"),
    ]
    stable = [_listed_run(f"r{number}") for number in range(1, 5)]

    class SourceApi:
        def __init__(self) -> None:
            self.orders: list[str | None] = []

        def runs(self, path, filters=None, order=None, per_page=100):
            self.orders.append(order)
            return list(stable if order == "+name" else unstable)

    api = SourceApi()
    RunBundleExporter(api=api).export(
        spec=_default_spec(),
        bundle_root=tmp_path,
        options=RunExportOptions(run_ids=("r1", "r2", "r3", "r4")),
    )

    assert api.orders == ["+name"]
    assert [record["id"] for record in _read_index(tmp_path)] == [
        "r1",
        "r2",
        "r3",
        "r4",
    ]


def test_scoped_export_flushes_sdk_cache_before_retrying_listing(tmp_path) -> None:
    unstable = [
        _listed_run("r1"),
        _listed_run("r2"),
        _listed_run("r2"),
        _listed_run("r3"),
    ]
    stable = [_listed_run(f"r{number}") for number in range(1, 5)]

    class CachingSourceApi:
        """Model wandb.Api.runs(), which caches by path, filters, and order."""

        def __init__(self) -> None:
            self.cache: dict[tuple[str, str, str | None], list] = {}
            self.listings = [unstable, stable]
            self.server_calls = 0
            self.flush_calls = 0

        def runs(self, path, filters=None, order=None, per_page=100):
            key = (path, repr(filters), order)
            if key not in self.cache:
                self.server_calls += 1
                self.cache[key] = self.listings.pop(0)
            return self.cache[key]

        def flush(self) -> None:
            self.flush_calls += 1
            self.cache.clear()

    api = CachingSourceApi()
    RunBundleExporter(api=api).export(
        spec=_default_spec(),
        bundle_root=tmp_path,
        options=RunExportOptions(run_ids=("r1", "r2", "r3", "r4")),
    )

    assert api.server_calls == 2
    assert api.flush_calls == 1
    assert [record["id"] for record in _read_index(tmp_path)] == [
        "r1",
        "r2",
        "r3",
        "r4",
    ]


def test_scoped_export_fails_closed_on_persistent_duplicate_pagination(
    tmp_path,
) -> None:
    stale_index = tmp_path / "runs/index.jsonl"
    _append_jsonl(stale_index, {"id": "prior", "bundle_path": "runs/prior"})
    stale_spec = '{"previous": "spec"}\n'
    stale_manifest = '{"previous": "manifest"}\n'
    (tmp_path / "clone_spec.json").write_text(stale_spec)
    (tmp_path / "manifest.json").write_text(stale_manifest)
    listing = [
        _listed_run("r1"),
        _listed_run("r2"),
        _listed_run("r2"),
        _listed_run("r3"),
    ]

    class UnstableSourceApi:
        def __init__(self) -> None:
            self.orders: list[str | None] = []

        def runs(self, path, filters=None, order=None, per_page=100):
            self.orders.append(order)
            return list(listing)

    api = UnstableSourceApi()
    with pytest.raises(RuntimeError, match="pagination was unstable"):
        RunBundleExporter(api=api).export(
            spec=_default_spec(),
            bundle_root=tmp_path,
            options=RunExportOptions(run_ids=("r1", "r2", "r3", "r4")),
        )

    assert api.orders == ["+name", "+name", "+name"]
    assert json.loads(stale_index.read_text())["id"] == "prior"
    assert (tmp_path / "clone_spec.json").read_text() == stale_spec
    assert (tmp_path / "manifest.json").read_text() == stale_manifest


def test_scoped_export_merges_index_and_refreshes_selected_records(tmp_path) -> None:
    RunBundleExporter(
        api=ScopedSourceApi([_listed_run("r1", loss=1.0), _listed_run("r2", loss=1.0)])
    ).export(spec=_default_spec(), bundle_root=tmp_path)

    RunBundleExporter(api=ScopedSourceApi([_listed_run("r2", loss=9.9)])).export(
        spec=_default_spec(),
        bundle_root=tmp_path,
        options=RunExportOptions(run_ids=("r2",)),
    )

    assert [record["id"] for record in _read_index(tmp_path)] == ["r1", "r2"]
    r1_history = (tmp_path / "runs" / "r1" / "history.jsonl").read_text()
    r2_history = (tmp_path / "runs" / "r2" / "history.jsonl").read_text()
    assert json.loads(r1_history.splitlines()[0])["loss"] == 1.0
    assert json.loads(r2_history.splitlines()[0])["loss"] == 9.9


def test_scoped_export_merges_manifest_and_clears_prior_failures(tmp_path) -> None:
    RunBundleExporter(api=ScopedSourceApi([_listed_run("r1")])).export(
        spec=_default_spec(), bundle_root=tmp_path
    )
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    # Simulate another surface's keys and a previous failed export of r2.
    manifest["reports_exported"] = 7
    manifest["failed_runs"] = [{"id": "r2", "error_type": "Boom"}]
    manifest["runs_failed"] = 1
    _write_json(manifest_path, manifest)

    RunBundleExporter(api=ScopedSourceApi([_listed_run("r2")])).export(
        spec=_default_spec(),
        bundle_root=tmp_path,
        options=RunExportOptions(run_ids=("r2",)),
    )

    merged = json.loads(manifest_path.read_text())
    assert merged["reports_exported"] == 7
    assert merged["failed_runs"] == []
    assert merged["runs_failed"] == 0
    assert merged["runs_exported"] == 2
    assert merged["runs_seen"] == 2
    assert merged["last_export"]["scoped"] is True
    assert merged["last_export"]["runs_exported"] == 1
    assert merged["last_export"]["missing_source_runs"] == []


def test_scoped_export_fails_before_writing_when_requested_run_is_missing(
    tmp_path,
) -> None:
    with pytest.raises(RuntimeError, match="r-deleted"):
        RunBundleExporter(api=ScopedSourceApi([_listed_run("r1")])).export(
            spec=_default_spec(),
            bundle_root=tmp_path,
            options=RunExportOptions(run_ids=("r1", "r-deleted")),
        )

    assert not (tmp_path / "clone_spec.json").exists()
    assert not (tmp_path / "manifest.json").exists()
    assert not (tmp_path / "runs/index.jsonl").exists()


def test_import_strict_run_ids_missing_from_index_error(tmp_path) -> None:
    bundle = _write_run_bundle(tmp_path, history=[], summary={})

    with pytest.raises(ValueError, match="missing from the bundle index"):
        RunBundleImporter().import_bundle(bundle_root=bundle, strict_run_ids=("r1", "r9"))


def test_import_scoped_dry_run_merges_mapping_without_clobbering(tmp_path) -> None:
    bundle = _write_run_bundle(tmp_path, history=[], summary={})
    _write_json(
        bundle / "target" / "mapping.json",
        {"runs": {"r0": {"target_id": "r0"}}},
    )

    RunBundleImporter().import_bundle(bundle_root=bundle, run_ids=("r1",))

    mapping = json.loads((bundle / "target" / "mapping.json").read_text())
    assert set(mapping["runs"]) == {"r0", "r1"}


def test_import_unscoped_dry_run_preserves_applied_mapping(tmp_path) -> None:
    bundle = _write_run_bundle(tmp_path, history=[], summary={})
    _write_json(
        bundle / "target" / "mapping.json",
        {"runs": {"r0": {"target_id": "r0"}}},
    )

    RunBundleImporter().import_bundle(bundle_root=bundle)

    mapping = json.loads((bundle / "target" / "mapping.json").read_text())
    assert set(mapping["runs"]) == {"r0", "r1"}


def test_import_exposes_per_run_errors_for_the_exit_code(monkeypatch, tmp_path) -> None:
    """A failing run lands in importer.errors; a clean pass resets it.

    The pass itself never raises on a per-run failure — the CLI turns a
    non-empty errors list into exit 1 after every selected run was attempted.
    """
    bundle = _write_run_bundle(tmp_path, history=[], summary={})
    monkeypatch.setattr(
        "wandb_migrate.runs._import_run",
        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("boom")),
    )
    importer = RunBundleImporter()

    importer.import_bundle(bundle_root=bundle, apply=True)

    assert [item["id"] for item in importer.errors] == ["r1"]
    assert "boom" in importer.errors[0]["error"]

    monkeypatch.setattr("wandb_migrate.runs._import_run", lambda *args, **kwargs: "r1")
    importer.import_bundle(bundle_root=bundle, apply=True)

    assert importer.errors == []


def test_import_classifies_pre_init_bundle_failure_as_nondestructive(tmp_path) -> None:
    bundle = _write_run_bundle(tmp_path, history=[], summary={})
    (bundle / "runs" / "r1" / "metadata.json").write_text("not-json")
    importer = RunBundleImporter()

    importer.import_bundle(bundle_root=bundle, apply=True)

    assert importer.errors[0]["destructive_repair_required"] is False


def test_import_classifies_post_init_replay_failure_as_destructive(
    monkeypatch, tmp_path
) -> None:
    bundle = _write_run_bundle(
        tmp_path, history=[{"_step": 0, "loss": 1.0}], summary={}
    )

    class FakeSettings:
        def __init__(self, **_kwargs) -> None:
            pass

    class FakeRun:
        summary: dict[str, Any] = {}

        def log(self, *_args, **_kwargs) -> None:
            raise RuntimeError("replay failed after init")

        def finish(self, exit_code=None) -> None:
            pass

    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(init=lambda **_kwargs: FakeRun(), Settings=FakeSettings),
    )
    importer = RunBundleImporter()

    importer.import_bundle(bundle_root=bundle, apply=True)

    assert importer.errors[0]["destructive_repair_required"] is True


def test_import_replace_existing_runs_deletes_target_and_imports_repair_id(
    monkeypatch, tmp_path
) -> None:
    bundle = _write_run_bundle(tmp_path, history=[], summary={})
    events: list[Any] = []

    class FakeTargetRunHandle:
        def delete(self, delete_artifacts=True):
            events.append(("delete", delete_artifacts))

    class FakeDeleteApi:
        def run(self, path):
            if path == "target/project/r1":
                return FakeTargetRunHandle()
            # Repair-id freeness probe: nothing else exists in the target.
            raise ValueError(f"run not found: {path}")

    def fake_import_run(*args, **kwargs):
        events.append(("import", kwargs["target_run_id"]))
        return kwargs["target_run_id"]

    monkeypatch.setattr("wandb_migrate.runs._import_run", fake_import_run)

    RunBundleImporter(api=FakeDeleteApi()).import_bundle(
        bundle_root=bundle, apply=True, replace_existing=True
    )

    # The deleted id is reserved server-side, so the re-import must land under
    # the first free repair id, and the mapping must record the rename.
    assert events == [("delete", False), ("import", "r1-r1")]
    mapping = json.loads((bundle / "target" / "mapping.json").read_text())
    assert mapping["runs"]["r1"]["target_id"] == "r1-r1"


def test_import_replace_existing_runs_tolerates_missing_target_run(
    monkeypatch, tmp_path
) -> None:
    # A missing target run still imports under a repair id: after an
    # interrupted replace, the source id can be tombstoned (deleted but
    # reserved) even though no run is visible through the API.
    bundle = _write_run_bundle(tmp_path, history=[], summary={})
    events: list[Any] = []

    class MissingRunApi:
        def run(self, path):
            raise ValueError("run not found")

    monkeypatch.setattr(
        "wandb_migrate.runs._import_run",
        lambda *args, **kwargs: events.append(("import", kwargs["target_run_id"]))
        or kwargs["target_run_id"],
    )

    RunBundleImporter(api=MissingRunApi()).import_bundle(
        bundle_root=bundle, apply=True, replace_existing=True
    )

    assert events == [("import", "r1-r1")]


@pytest.mark.parametrize(("found", "destructive"), [(False, False), (True, True)])
def test_import_replace_existing_runs_fails_closed_on_lookup_pressure(
    monkeypatch, tmp_path, found, destructive
) -> None:
    bundle = _write_run_bundle(tmp_path, history=[], summary={})
    pressure = RuntimeError("run not found")
    pressure.response = SimpleNamespace(  # type: ignore[attr-defined]
        status_code=503, headers={}
    )
    imported: list[str] = []

    class PressuredApi:
        def run(self, path):
            if path == "target/project/r1-r1":
                raise ValueError("run not found")
            if found:
                return SimpleNamespace(
                    delete=lambda **_kwargs: (_ for _ in ()).throw(pressure)
                )
            raise pressure

    monkeypatch.setattr(
        "wandb_migrate.runs._import_run",
        lambda *args, **kwargs: imported.append(kwargs["target_run_id"]),
    )
    importer = RunBundleImporter(api=PressuredApi())

    importer.import_bundle(bundle_root=bundle, apply=True, replace_existing=True)

    assert imported == []
    assert importer.errors[0]["http_status"] == 503
    assert importer.errors[0]["destructive_repair_required"] is destructive


def test_import_replace_existing_runs_fails_closed_on_repair_id_probe_pressure(
    monkeypatch, tmp_path
) -> None:
    bundle = _write_run_bundle(tmp_path, history=[], summary={})
    imported: list[str] = []

    class PressuredRepairProbeApi:
        def run(self, path):
            if path == "target/project/r1":
                raise ValueError("run not found")
            error = _pressure_error()
            error.args = ("run not found",)
            raise error

    monkeypatch.setattr(
        "wandb_migrate.runs._import_run",
        lambda *args, **kwargs: imported.append(kwargs["target_run_id"]),
    )
    importer = RunBundleImporter(api=PressuredRepairProbeApi())

    importer.import_bundle(bundle_root=bundle, apply=True, replace_existing=True)

    assert imported == []
    assert importer.errors[0]["http_status"] == 503
    assert importer.errors[0]["destructive_repair_required"] is False


def test_plain_rerun_refuses_a_possibly_partial_replacement(
    monkeypatch, tmp_path
) -> None:
    bundle = _write_run_bundle(tmp_path, history=[], summary={})
    import_attempts: list[str] = []

    class ExistingRun:
        def delete(self, **_kwargs):
            pass

    class ReplaceApi:
        def run(self, path):
            if path == "target/project/r1":
                return ExistingRun()
            raise ValueError("run not found")

    def ambiguous_import(*_args, **kwargs):
        import_attempts.append(kwargs["target_run_id"])
        raise RuntimeError("run r1 not found while updating run")

    monkeypatch.setattr("wandb_migrate.runs._import_run", ambiguous_import)
    importer = RunBundleImporter(api=ReplaceApi())
    importer.import_bundle(bundle_root=bundle, apply=True, replace_existing=True)

    entry = json.loads((bundle / "target" / "mapping.json").read_text())["runs"][
        "r1"
    ]
    assert entry["status"].startswith("replacement repair required")

    importer.import_bundle(bundle_root=bundle, apply=True)

    assert import_attempts == ["r1-r1"]
    assert importer.errors[0]["destructive_repair_required"] is True
    assert "--run-id=r1 --replace-existing-runs --yes" in importer.errors[0]["error"]


def test_plain_rerun_does_not_resume_an_unconfirmed_pending_delete(
    monkeypatch, tmp_path
) -> None:
    bundle = _write_run_bundle(tmp_path, history=[], summary={})
    _write_json(
        bundle / "target" / "mapping.json",
        {
            "runs": {
                "r1": {
                    "target_id": "r1-r1",
                    "prior_target_id": "r1",
                    "target_project": "target/project",
                    "status": "replacement pending: interrupted before delete",
                }
            }
        },
    )
    events: list[str] = []

    class ExistingRun:
        def delete(self, **_kwargs):
            events.append("delete")

    class DeleteApi:
        def run(self, path):
            return ExistingRun()

    def import_run(*_args, **kwargs):
        events.append("import")
        return kwargs["target_run_id"]

    monkeypatch.setattr("wandb_migrate.runs._import_run", import_run)
    importer = RunBundleImporter(api=DeleteApi())

    importer.import_bundle(bundle_root=bundle, apply=True)

    assert events == []
    assert "cannot be resumed by a plain import" in importer.errors[0]["error"]
    assert "--run-id=r1 --replace-existing-runs --yes" in importer.errors[0]["error"]

    importer.import_bundle(bundle_root=bundle, apply=True, replace_existing=True)

    assert events == ["delete", "import"]
    entry = json.loads((bundle / "target" / "mapping.json").read_text())["runs"]["r1"]
    assert entry["target_id"] == "r1-r1"


def test_import_replace_deletes_prior_repair_run_and_advances_the_counter(
    monkeypatch, tmp_path
) -> None:
    # A second replace pass must delete the run the first pass created
    # (r1-r1, per the mapping) and land under the *next* repair id: the
    # just-deleted r1-r1 would probe as free but is tombstoned server-side.
    bundle = _write_run_bundle(tmp_path, history=[], summary={})
    _write_json(
        bundle / "target" / "mapping.json",
        {
            "runs": {
                "r1": {
                    "target_id": "r1-r1",
                    "source_name": "train",
                    "target_project": "target/project",
                }
            }
        },
    )
    events: list[Any] = []

    class FakeTargetRunHandle:
        def delete(self, delete_artifacts=True):
            events.append(("delete", delete_artifacts))

    class PriorRepairApi:
        def run(self, path):
            if path == "target/project/r1-r1":
                return FakeTargetRunHandle()
            raise ValueError(f"run not found: {path}")

    monkeypatch.setattr(
        "wandb_migrate.runs._import_run",
        lambda *args, **kwargs: events.append(("import", kwargs["target_run_id"]))
        or kwargs["target_run_id"],
    )

    RunBundleImporter(api=PriorRepairApi()).import_bundle(
        bundle_root=bundle, apply=True, replace_existing=True
    )

    assert events == [("delete", False), ("import", "r1-r2")]
    mapping = json.loads((bundle / "target" / "mapping.json").read_text())
    assert mapping["runs"]["r1"]["target_id"] == "r1-r2"


def test_dry_run_with_replace_existing_runs_deletes_nothing(monkeypatch, tmp_path) -> None:
    # `--replace-existing-runs --dry-run` is reachable without --yes, so it is
    # exactly the combination that must never touch the target: the preview
    # deletes no run and imports nothing.
    bundle = _write_run_bundle(tmp_path, history=[], summary={})
    calls: list[Any] = []

    class HostileTargetRunHandle:
        def delete(self, delete_artifacts=True):
            calls.append(("delete", delete_artifacts))
            raise AssertionError("dry run must never delete a target run")

    class HostileDeleteApi:
        def run(self, path):
            # Every probe resolves, so nothing but the dry-run branch itself
            # stands between this test and a deletion.
            return HostileTargetRunHandle()

    def refuse_import(*args, **kwargs):
        calls.append(("import", kwargs.get("target_run_id")))
        raise AssertionError("dry run must never import a run")

    monkeypatch.setattr("wandb_migrate.runs._import_run", refuse_import)

    mapping_path = RunBundleImporter(api=HostileDeleteApi()).import_bundle(
        bundle_root=bundle, apply=False, replace_existing=True
    )

    # The importer records per-run exceptions in the mapping and continues, so
    # the raises above cannot fail this test on their own: the recorded calls
    # and a clean (non-error, unrenamed) mapping entry are the real assertions.
    assert calls == []
    entry = json.loads(mapping_path.read_text())["runs"]["r1"]
    assert "status" not in entry
    assert entry["target_id"] == "r1"


def test_import_run_maps_deleted_id_error_to_actionable_message(
    monkeypatch, tmp_path
) -> None:
    # The SDK surfaces the backend's 409 for a tombstoned id only after its
    # silent retry loop times out; the import must translate it into an error
    # that names the repair flag instead of a generic init failure.
    class FakeSettings:
        def __init__(self, **kwargs) -> None:
            pass

    def failing_init(**kwargs):
        raise RuntimeError(
            "run r1 was previously created and deleted; try a new run id"
        )

    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(init=failing_init, Settings=FakeSettings),
    )
    bundle = _write_run_bundle(tmp_path, history=[], summary={})

    with pytest.raises(ValueError, match="--replace-existing-runs"):
        _import_run(
            bundle,
            {"id": "r1", "bundle_path": "runs/r1"},
            ProjectRef.parse("target/project"),
        )


def test_import_run_maps_init_timeout_to_tombstone_guidance(
    monkeypatch, tmp_path
) -> None:
    # Some deployments answer the tombstone 409 without the explicit message:
    # init just retries silently until its timeout. The generic timeout must
    # carry the likely cause and the deterministic repair.
    class FakeSettings:
        def __init__(self, **kwargs) -> None:
            pass

    def timing_out_init(**kwargs):
        raise RuntimeError("Run initialization has timed out after 300.0 sec.")

    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(init=timing_out_init, Settings=FakeSettings),
    )
    bundle = _write_run_bundle(tmp_path, history=[], summary={})

    with pytest.raises(ValueError, match="--replace-existing-runs") as excinfo:
        _import_run(
            bundle,
            {"id": "r1", "bundle_path": "runs/r1"},
            ProjectRef.parse("target/project"),
        )

    assert "timed out" in str(excinfo.value)
    assert "deleted run ids are reserved" in str(excinfo.value)


def test_plain_import_lands_recreate_deleted_runs_under_repair_ids(
    monkeypatch, tmp_path
) -> None:
    # import-sweeps --recreate deleted this run's target counterpart and
    # marked it in the mapping; a plain import (no flag) must mint the next
    # free repair id instead of retrying the tombstoned source id, which
    # would hang wandb.init until its timeout.
    bundle = _write_run_bundle(tmp_path, history=[], summary={})
    _write_json(
        bundle / "target" / "mapping.json",
        {
            "runs": {
                "r1": {
                    "target_id": None,
                    "source_name": "train",
                    "target_project": "target/project",
                    "status": "deleted-by-recreate",
                    "prior_target_id": "r1",
                }
            }
        },
    )
    events: list[Any] = []

    class TombstoneApi:
        def run(self, path):
            events.append(("probe", path))
            raise ValueError(f"run not found: {path}")

    monkeypatch.setattr(
        "wandb_migrate.runs._import_run",
        lambda *args, **kwargs: events.append(("import", kwargs["target_run_id"]))
        or kwargs["target_run_id"],
    )

    RunBundleImporter(api=TombstoneApi()).import_bundle(bundle_root=bundle, apply=True)

    assert events == [("probe", "target/project/r1-r1"), ("import", "r1-r1")]
    mapping = json.loads((bundle / "target" / "mapping.json").read_text())
    entry = mapping["runs"]["r1"]
    assert entry["target_id"] == "r1-r1"
    # The mark cleared with the successful import: a plain rerun is a normal
    # re-import of r1-r1, not another rename.
    assert "prior_target_id" not in entry


def test_plain_import_advances_repair_counter_past_a_recreated_repair_run(
    monkeypatch, tmp_path
) -> None:
    # The deleted member had itself been repaired before (r1-r1); the deleted
    # repair id is tombstoned too and would probe as free, so the counter
    # must start after it.
    bundle = _write_run_bundle(tmp_path, history=[], summary={})
    _write_json(
        bundle / "target" / "mapping.json",
        {
            "runs": {
                "r1": {
                    "target_id": None,
                    "target_project": "target/project",
                    "status": "deleted-by-recreate",
                    "prior_target_id": "r1-r1",
                }
            }
        },
    )
    events: list[Any] = []

    class TombstoneApi:
        def run(self, path):
            events.append(("probe", path))
            raise ValueError(f"run not found: {path}")

    monkeypatch.setattr(
        "wandb_migrate.runs._import_run",
        lambda *args, **kwargs: events.append(("import", kwargs["target_run_id"]))
        or kwargs["target_run_id"],
    )

    RunBundleImporter(api=TombstoneApi()).import_bundle(bundle_root=bundle, apply=True)

    assert events == [("probe", "target/project/r1-r2"), ("import", "r1-r2")]


def test_replace_existing_runs_seeds_repair_counter_from_recreate_marks(
    monkeypatch, tmp_path
) -> None:
    # A recreate deleted a member that was already under a repair id (r1-r1).
    # A --replace-existing-runs pass must start its counter after that
    # tombstoned repair id — probing r1-r1 would find it "free" and hang.
    bundle = _write_run_bundle(tmp_path, history=[], summary={})
    _write_json(
        bundle / "target" / "mapping.json",
        {
            "runs": {
                "r1": {
                    "target_id": None,
                    "target_project": "target/project",
                    "status": "deleted-by-recreate",
                    "prior_target_id": "r1-r1",
                }
            }
        },
    )
    events: list[Any] = []

    class MissingRunApi:
        def run(self, path):
            events.append(("lookup", path))
            raise ValueError(f"run not found: {path}")

    monkeypatch.setattr(
        "wandb_migrate.runs._import_run",
        lambda *args, **kwargs: events.append(("import", kwargs["target_run_id"]))
        or kwargs["target_run_id"],
    )

    RunBundleImporter(api=MissingRunApi()).import_bundle(
        bundle_root=bundle, apply=True, replace_existing=True
    )

    assert events == [
        ("lookup", "target/project/r1-r2"),  # reserve before deleting anything
        ("lookup", "target/project/r1-r1"),  # tolerated-missing delete lookup
        ("import", "r1-r2"),
    ]


def test_recreate_deleted_mark_survives_a_failed_import(monkeypatch, tmp_path) -> None:
    # If the repair import fails, the mark must stay in the mapping so the
    # rerun still lands the run under a repair id instead of retrying the
    # tombstoned source id.
    bundle = _write_run_bundle(tmp_path, history=[], summary={})
    _write_json(
        bundle / "target" / "mapping.json",
        {
            "runs": {
                "r1": {
                    "target_id": None,
                    "target_project": "target/project",
                    "status": "deleted-by-recreate",
                    "prior_target_id": "r1",
                }
            }
        },
    )

    class TombstoneApi:
        def run(self, path):
            raise ValueError(f"run not found: {path}")

    attempted: list[str] = []

    def import_run(*_args, **kwargs):
        target_run_id = kwargs["target_run_id"]
        attempted.append(target_run_id)
        if len(attempted) == 1:
            raise ValueError("boom")
        return target_run_id

    monkeypatch.setattr("wandb_migrate.runs._import_run", import_run)
    importer = RunBundleImporter(api=TombstoneApi())

    importer.import_bundle(bundle_root=bundle, apply=True)

    assert [item["id"] for item in importer.errors] == ["r1"]
    entry = json.loads((bundle / "target" / "mapping.json").read_text())["runs"]["r1"]
    assert entry["target_id"] == "r1-r1"
    assert entry["status"].startswith("replacement pending")
    assert entry["replacement_delete_confirmed"] is True

    importer.import_bundle(bundle_root=bundle, apply=True)
    assert attempted == ["r1-r1", "r1-r1"]


def test_import_run_imports_under_repair_target_run_id(monkeypatch, tmp_path) -> None:
    init_ids: list[str] = []
    replayed_run_ids: list[str] = []

    class FakeSettings:
        def __init__(self, **kwargs) -> None:
            pass

    class FakeRun:
        def __init__(self) -> None:
            self.summary = {}

        def log(self, row, step=None) -> None:
            pass

        def finish(self, exit_code=None) -> None:
            pass

    def fake_init(**kwargs):
        init_ids.append(kwargs["id"])
        return FakeRun()

    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(init=fake_init, Settings=FakeSettings),
    )
    monkeypatch.setattr(
        "wandb_migrate.runs.import_run_system_events",
        lambda bundle_root, record, target, run_id, exitcode=0: replayed_run_ids.append(run_id),
    )
    monkeypatch.setattr(
        "wandb_migrate.runs.import_run_console_logs",
        lambda bundle_root, record, target, run_id, exitcode=0: replayed_run_ids.append(run_id),
    )
    bundle = _write_run_bundle(tmp_path, history=[{"_step": 0, "loss": 1.0}], summary={})

    target_id = _import_run(
        bundle,
        {"id": "r1", "bundle_path": "runs/r1"},
        ProjectRef.parse("target/project"),
        target_run_id="r1-r1",
    )

    # The target run, its events replay, and its console-log replay must all
    # use the repair id, and the returned id feeds the mapping.
    assert target_id == "r1-r1"
    assert init_ids == ["r1-r1"]
    assert replayed_run_ids == ["r1-r1", "r1-r1"]


_INCREMENTAL_HISTORY = [
    {"_step": 0, "tbl": {"_type": "incremental-table-file", "path": "media/table/t0.json"}},
    {"_step": 5, "loss": 1.0},
]


@dataclass
class GuardTargetRun:
    lastHistoryStep: int  # noqa: N815 - mirrors the wandb public API attribute


class GuardApi:
    """Fake api for the partial-incremental guard: r1 exists with a last step."""

    def __init__(self, last_step: int | None) -> None:
        self._last_step = last_step
        self.queried = False

    def run(self, path):
        self.queried = True
        assert path == "target/project/r1"
        if self._last_step is None:
            raise ValueError("run not found")
        return GuardTargetRun(lastHistoryStep=self._last_step)


def _import_with_guard(monkeypatch, bundle, api) -> tuple[list[str], dict[str, Any]]:
    imported: list[str] = []
    monkeypatch.setattr(
        "wandb_migrate.runs._import_run",
        lambda *args, **kwargs: imported.append("r1") or "r1",
    )
    RunBundleImporter(api=api).import_bundle(bundle_root=bundle, apply=True)
    mapping = json.loads((bundle / "target" / "mapping.json").read_text())
    return imported, mapping


def test_import_refuses_partial_incremental_reimport_with_fix_command(
    monkeypatch, tmp_path, capsys
) -> None:
    bundle = _write_run_bundle(tmp_path, history=_INCREMENTAL_HISTORY, summary={})
    api = GuardApi(last_step=0)  # target landed step 0 of 5: half-landed

    imported, mapping = _import_with_guard(monkeypatch, bundle, api)

    assert imported == []
    status = mapping["runs"]["r1"]["status"]
    assert status.startswith("error: ValueError")
    assert "cannot resume across import sessions" in status
    # The message carries a copy-pasteable single-run repair command, and it
    # reaches the console (stderr), not just the ledger and mapping. The exact
    # flag surface of that command is pinned by
    # test_import_guard_fix_command_is_a_valid_cli_invocation.
    fix_command = _fix_command_from(status)
    assert fix_command.startswith("wandb-migrate import-runs --run-id=r1 ")
    assert fix_command.endswith(f"-- {bundle}")
    stderr = capsys.readouterr().err
    assert "run r1 failed to import" in stderr
    assert fix_command in stderr


def test_partial_incremental_guard_requires_destructive_repair(
    monkeypatch, tmp_path
) -> None:
    bundle = _write_run_bundle(tmp_path, history=_INCREMENTAL_HISTORY, summary={})
    monkeypatch.setattr(
        "wandb_migrate.runs._import_run",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("guard must stop import")
        ),
    )
    importer = RunBundleImporter(api=GuardApi(last_step=0))

    importer.import_bundle(bundle_root=bundle, apply=True)

    assert importer.errors[0]["destructive_repair_required"] is True


def _fix_command_from(message: str) -> str:
    """The `wandb-migrate ...` repair command the import guard suggests."""
    marker = "wandb-migrate import-runs"
    assert marker in message, message
    return message[message.index(marker) :].splitlines()[0].strip()


def test_import_guard_fix_command_is_a_valid_cli_invocation(monkeypatch, tmp_path) -> None:
    # The guard's whole value is a command the operator can paste. Under the
    # write-by-default contract that command must parse against the current
    # CLI surface (no --apply), or the repair path is broken.
    bundle = _write_run_bundle(tmp_path, history=_INCREMENTAL_HISTORY, summary={})
    _, mapping = _import_with_guard(monkeypatch, bundle, GuardApi(last_step=0))

    fix_command = _fix_command_from(mapping["runs"]["r1"]["status"])
    argv = shlex.split(fix_command)[1:]  # drop the "wandb-migrate" program name

    args = _build_parser().parse_args(argv)

    assert args.command == "import-runs"
    assert args.replace_existing_runs is True
    assert args.dry_run is False
    # --replace-existing-runs deletes target runs, so the pasted command must
    # also carry the confirmation the guard requires.
    assert args.yes is True


def _run_with_internal_log(log_path: Path) -> SimpleNamespace:
    """The one thing the upload check reads off a finished Run object."""
    return SimpleNamespace(settings=SimpleNamespace(log_internal=str(log_path)))


def _upload_failure_log(tmp_path: Path, names: list[str]) -> Path:
    log_path = tmp_path / "debug-internal.log"
    lines = [json.dumps({"level": "INFO", "msg": "handler: started"})]
    for name in names:
        lines.append(
            json.dumps(
                {
                    "level": "ERROR",
                    "msg": (
                        "file transfer: upload: failed to upload: "
                        "status: 405 Method Not Allowed: body: <error/>"
                    ),
                    "task": (
                        f"DefaultUploadTask{{FileKind: 2, Path: /scratch/{name}, "
                        f"Name: {name}, Url: https://t.example.com/s, Size: 1}}"
                    ),
                }
            )
        )
    log_path.write_text("\n".join(lines) + "\n")
    return log_path


def test_import_run_raises_after_finish_when_uploads_failed(
    monkeypatch, tmp_path
) -> None:
    """The wired-up path: finish succeeds, the log check fails the run.

    The run finishes with its source state first (uploads only settle during
    finish), then the debug-log scan raises — so the failure surfaces as a
    normal per-run import error, and the except handler's finish(exit_code=1)
    is a no-op on the real SDK's already-finished run.
    """
    log_path = _upload_failure_log(tmp_path, ["media/images/step_0.png"])
    finish_calls: list[Any] = []
    events_replayed: list[str] = []

    class FakeSettings:
        def __init__(self, **kwargs) -> None:
            pass

    class FakeRun:
        def __init__(self) -> None:
            self.summary = {}
            self.settings = SimpleNamespace(log_internal=str(log_path))

        def log(self, row, step=None) -> None:
            pass

        def finish(self, exit_code=None) -> None:
            finish_calls.append(exit_code)

    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(init=lambda **kwargs: FakeRun(), Settings=FakeSettings),
    )
    monkeypatch.setattr(
        "wandb_migrate.runs.import_run_system_events",
        lambda *args, **kwargs: events_replayed.append("events"),
    )
    bundle = _write_run_bundle(tmp_path, history=[], summary={})

    with pytest.raises(ValueError, match="run-file upload"):
        _import_run(
            bundle,
            {"id": "r1", "bundle_path": "runs/r1"},
            ProjectRef.parse("target/project"),
        )

    # State finish happened before the check; the check fails fast, so the
    # system-events replay for a run about to be declared failed is skipped.
    assert finish_calls[0] is None
    assert events_replayed == []


def test_import_pressure_does_not_issue_a_second_finish(monkeypatch, tmp_path) -> None:
    finish_calls: list[Any] = []

    class FakeSettings:
        def __init__(self, **kwargs) -> None:
            pass

    class FakeRun:
        def __init__(self) -> None:
            self.summary = {}

        def log(self, row, step=None) -> None:
            pass

        def finish(self, exit_code=None) -> None:
            finish_calls.append(exit_code)
            raise _pressure_error(503, "9")

    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(init=lambda **kwargs: FakeRun(), Settings=FakeSettings),
    )
    bundle = _write_run_bundle(tmp_path, history=[], summary={})

    with pytest.raises(RuntimeError, match="HTTP 503"):
        _import_run(
            bundle,
            {"id": "r1", "bundle_path": "runs/r1"},
            ProjectRef.parse("target/project"),
        )

    assert finish_calls == [None]


def test_masked_import_pressure_keeps_partial_write_warning(
    monkeypatch, tmp_path, capsys
) -> None:
    bundle = _write_run_bundle(tmp_path, history=[], summary={})
    cause = RuntimeError("run r1 not found while updating run")
    error = RuntimeError("SDK request failed")
    error.__cause__ = cause
    error.response = SimpleNamespace(  # type: ignore[attr-defined]
        status_code=503, headers={"Retry-After": "4"}
    )
    monkeypatch.setattr(
        "wandb_migrate.runs._import_run",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(error),
    )
    importer = RunBundleImporter()

    importer.import_bundle(
        bundle_root=bundle, apply=True, stop_on_server_pressure=True
    )

    warning = "target may have partially accepted this run write"
    assert warning in importer.errors[0]["error"]
    assert importer.errors[0]["http_status"] == 503
    assert importer.errors[0]["ambiguous_server_pressure"] is True
    assert warning in capsys.readouterr().err
    mapping = json.loads((bundle / "target" / "mapping.json").read_text())
    assert warning in mapping["runs"]["r1"]["status"]


def test_import_fails_run_when_sdk_recorded_upload_failures(tmp_path) -> None:
    """Failed run-file uploads must fail the run's import, not pass silently.

    run.finish() returns normally even when uploads failed (the pinned SDK
    exposes no signal), so the check scans the run's own debug-internal.log
    and raises — which is what keeps the ledger entry an error instead of a
    success and makes the pass exit nonzero.
    """
    log_path = _upload_failure_log(
        tmp_path, ["media/images/step_0.png", "wandb-summary.json"]
    )

    with pytest.raises(ValueError) as excinfo:
        _raise_on_failed_file_uploads(
            _run_with_internal_log(log_path),
            tmp_path,
            "r1",
            ProjectRef.parse("target/project"),
            False,
        )

    message = str(excinfo.value)
    assert "2 run-file upload(s) failed" in message
    assert "media/images/step_0.png" in message
    assert "405" in message
    assert str(log_path) in message  # points at the full records
    fix_command = _fix_command_from(message)
    assert "--run-id=r1 --replace-existing-runs --yes --" in fix_command
    assert fix_command.endswith(str(tmp_path))
    assert "--target" not in fix_command


def test_upload_failure_fix_command_is_a_valid_cli_invocation(tmp_path) -> None:
    # Same contract as the incremental guard: the pasted repair command must
    # parse against the current CLI surface, and carry --target only when the
    # import overrode the bundle's target.
    log_path = _upload_failure_log(tmp_path, ["media/table.json"])

    with pytest.raises(ValueError) as excinfo:
        _raise_on_failed_file_uploads(
            _run_with_internal_log(log_path),
            Path("--bundle"),
            "--odd",
            ProjectRef.parse("other/project"),
            True,
        )

    fix_command = _fix_command_from(str(excinfo.value))
    args = _build_parser().parse_args(shlex.split(fix_command)[1:])

    assert args.command == "import-runs"
    assert args.bundle == Path("--bundle")
    assert args.target == "other/project"
    assert args.run_id == ["--odd"]
    assert args.replace_existing_runs is True
    assert args.yes is True


def test_clean_upload_log_does_not_fail_the_import(tmp_path) -> None:
    log_path = tmp_path / "debug-internal.log"
    log_path.write_text(
        json.dumps({"level": "INFO", "msg": "default file transfer: uploading file"})
        + "\n"
    )

    _raise_on_failed_file_uploads(
        _run_with_internal_log(log_path),
        tmp_path,
        "r1",
        ProjectRef.parse("target/project"),
        False,
    )


def test_missing_upload_log_does_not_fail_the_import(tmp_path) -> None:
    # Fail-open: if an SDK layout change moves the log, detection degrades
    # but imports must not start failing spuriously.
    _raise_on_failed_file_uploads(
        _run_with_internal_log(tmp_path / "gone.log"),
        tmp_path,
        "r1",
        ProjectRef.parse("target/project"),
        False,
    )


def test_import_allows_fully_landed_incremental_reimport(monkeypatch, tmp_path) -> None:
    bundle = _write_run_bundle(tmp_path, history=_INCREMENTAL_HISTORY, summary={})
    api = GuardApi(last_step=5)  # target last step == bundle max step

    imported, mapping = _import_with_guard(monkeypatch, bundle, api)

    assert imported == ["r1"]
    assert mapping["runs"]["r1"]["target_id"] == "r1"


def test_import_allows_incremental_import_when_target_run_missing(
    monkeypatch, tmp_path
) -> None:
    bundle = _write_run_bundle(tmp_path, history=_INCREMENTAL_HISTORY, summary={})
    api = GuardApi(last_step=None)  # api.run raises: fresh target

    imported, _ = _import_with_guard(monkeypatch, bundle, api)

    assert imported == ["r1"]


def test_import_allows_incremental_reimport_onto_empty_target_history(
    monkeypatch, tmp_path
) -> None:
    # lastHistoryStep is -1 when the target run exists but landed no rows: a
    # resumed replay starts at step 0 and rebuilds a consistent chain.
    bundle = _write_run_bundle(tmp_path, history=_INCREMENTAL_HISTORY, summary={})
    api = GuardApi(last_step=-1)

    imported, _ = _import_with_guard(monkeypatch, bundle, api)

    assert imported == ["r1"]


def test_import_without_incremental_tables_never_queries_target(
    monkeypatch, tmp_path
) -> None:
    bundle = _write_run_bundle(tmp_path, history=[{"_step": 0, "loss": 1.0}], summary={})
    api = GuardApi(last_step=0)

    imported, _ = _import_with_guard(monkeypatch, bundle, api)

    assert imported == ["r1"]
    assert api.queried is False


def test_import_replace_existing_runs_skips_incremental_guard(
    monkeypatch, tmp_path
) -> None:
    # --replace-existing-runs always imports a brand-new target run, so the
    # guard must not fire (and must not block the repair it recommends).
    bundle = _write_run_bundle(tmp_path, history=_INCREMENTAL_HISTORY, summary={})
    events: list[Any] = []

    class ReplaceApi:
        def run(self, path):
            if path != "target/project/r1":
                # Repair-id freeness probe.
                raise ValueError(f"run not found: {path}")

            class Handle:
                def delete(self, delete_artifacts=True):
                    events.append(("delete", delete_artifacts))

            return Handle()

    monkeypatch.setattr(
        "wandb_migrate.runs._import_run",
        lambda *args, **kwargs: events.append("import") or "r1-r1",
    )

    RunBundleImporter(api=ReplaceApi()).import_bundle(
        bundle_root=bundle, apply=True, replace_existing=True
    )

    assert events == [("delete", False), "import"]


def test_verify_scoped_requires_out(tmp_path) -> None:
    bundle = _write_run_bundle(tmp_path, history=[], summary={})

    with pytest.raises(ValueError, match="requires --out"):
        RunParityVerifier(api=FakeApi(FakeTargetRun())).verify(
            bundle_root=bundle, run_ids=("r1",)
        )


def test_verify_scoped_checks_only_selected_runs(tmp_path) -> None:
    bundle = _write_run_bundle(tmp_path, history=[], summary={})
    # A second index record: FakeApi asserts it is only ever asked for r1, so
    # requesting r2 would fail the test.
    _append_jsonl(
        bundle / "runs" / "index.jsonl",
        {"id": "r2", "name": "other", "state": "finished", "bundle_path": "runs/r2"},
    )
    out = tmp_path / "verification_p001.json"

    report = RunParityVerifier(api=FakeApi(FakeTargetRun())).verify(
        bundle_root=bundle, run_ids=("r1",), out=out
    )

    assert report["summary"]["runs_checked"] == 1
    assert report["summary"]["scoped"] is True
    assert report["summary"]["runs_selected"] == 1
    assert out.exists()
    assert not (bundle / "target" / "verification.json").exists()


def test_verify_unscoped_summary_has_no_scoped_keys(tmp_path) -> None:
    # Baseline freeze: unscoped reports stay byte-identical, so the new keys
    # must not appear.
    bundle = _write_run_bundle(tmp_path, history=[], summary={})

    report = RunParityVerifier(api=FakeApi(FakeTargetRun())).verify(bundle_root=bundle)

    assert "scoped" not in report["summary"]
    assert "runs_selected" not in report["summary"]
    assert (bundle / "target" / "verification.json").exists()


def test_verify_strict_run_ids_missing_from_index_error(tmp_path) -> None:
    bundle = _write_run_bundle(tmp_path, history=[], summary={})

    with pytest.raises(ValueError, match="missing from the bundle index"):
        RunParityVerifier(api=FakeApi(FakeTargetRun())).verify(
            bundle_root=bundle,
            strict_run_ids=("r9",),
            out=tmp_path / "verification_p001.json",
        )


def _unreadable_run(run_id: str) -> Any:
    class UnreadableRun:
        id = run_id
        state = "running"

        def scan_history(self, page_size: int = 1000):
            raise RuntimeError("history not readable")

    return UnreadableRun()


def test_scoped_export_failure_drops_stale_index_record(monkeypatch, tmp_path) -> None:
    # A failed scoped re-export has already discarded the run's local dir, so
    # its record from the earlier successful pass must leave the index too;
    # otherwise import and verify would chase files that no longer exist.
    monkeypatch.setattr("wandb_migrate.runs.time.sleep", lambda *a, **k: None)
    RunBundleExporter(api=ScopedSourceApi([_listed_run("r1")])).export(
        spec=_default_spec(), bundle_root=tmp_path
    )
    assert (tmp_path / "runs" / "r1" / "metadata.json").exists()

    RunBundleExporter(api=ScopedSourceApi([_unreadable_run("r1")])).export(
        spec=_default_spec(),
        bundle_root=tmp_path,
        options=RunExportOptions(run_ids=("r1",)),
    )

    assert _read_index(tmp_path) == []
    assert not (tmp_path / "runs" / "r1").exists()
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert [item["id"] for item in manifest["failed_runs"]] == ["r1"]
    assert manifest["runs_exported"] == 0
    assert manifest["runs_seen"] == 1
    # The strict partition contract now reports the correct repair: the
    # partition must be re-exported before it can import.
    with pytest.raises(ValueError, match="export that partition first"):
        RunBundleImporter().import_bundle(bundle_root=tmp_path, strict_run_ids=("r1",))


def test_verify_reports_missing_bundle_run_dir_as_run_failure(tmp_path) -> None:
    # An index record whose run dir is gone must fail that run's verification
    # with a re-export hint, not abort the whole pass with a raw traceback.
    bundle = _write_run_bundle(tmp_path, history=[], summary={})
    shutil.rmtree(bundle / "runs" / "r1")

    report = RunParityVerifier(api=FakeApi(FakeTargetRun())).verify(bundle_root=bundle)

    assert report["summary"]["ok"] is False
    assert report["summary"]["runs_failed"] == 1
    (mismatch,) = report["runs"][0]["mismatches"]
    assert "bundle run dir missing" in mismatch
    assert "re-export" in mismatch


def test_verify_follows_repair_id_renames_from_mapping(tmp_path) -> None:
    # A run re-imported by --replace-existing-runs lives under its repair id;
    # verify must look the target surface up there (nothing it compares
    # encodes the run id, so parity itself is unaffected by the rename).
    target_run = FakeTargetRun(history=[{"_step": 0, "loss": 1.0}])

    class RenamedApi:
        def run(self, path: str) -> FakeTargetRun:
            assert path == "target/project/r1-r1"
            return target_run

    bundle = _write_run_bundle(
        tmp_path, history=[{"_step": 0, "loss": 1.0}], summary={}
    )
    _write_json(
        bundle / "target" / "mapping.json",
        {
            "runs": {
                "r1": {
                    "target_id": "r1-r1",
                    "source_name": "train",
                    "target_project": "target/project",
                }
            }
        },
    )

    report = RunParityVerifier(api=RenamedApi()).verify(bundle_root=bundle)

    assert report["summary"]["ok"] is True
    assert report["runs"][0]["id"] == "r1"
    assert report["runs"][0]["target_id"] == "r1-r1"


def test_verify_ignores_renames_recorded_for_a_different_target(tmp_path) -> None:
    # Renames recorded against another target project (e.g. before a --target
    # override) must not redirect this pass's lookups.
    bundle = _write_run_bundle(tmp_path, history=[], summary={})
    _write_json(
        bundle / "target" / "mapping.json",
        {
            "runs": {
                "r1": {
                    "target_id": "r1-r1",
                    "source_name": "train",
                    "target_project": "other/project",
                }
            }
        },
    )

    report = RunParityVerifier(api=FakeApi(FakeTargetRun())).verify(bundle_root=bundle)

    assert report["summary"]["ok"] is True
    assert report["runs"][0]["target_id"] == "r1"


def test_import_incremental_guard_fails_closed_on_target_query_error(
    monkeypatch, tmp_path
) -> None:
    # A transient target query failure must not silently skip the guard and
    # let a broken-chain re-import proceed: the run's import fails (retryable),
    # carrying the deterministic repair command.
    bundle = _write_run_bundle(tmp_path, history=_INCREMENTAL_HISTORY, summary={})

    class FlakyApi:
        def run(self, path):
            raise ConnectionError("temporary network failure")

    imported, mapping = _import_with_guard(monkeypatch, bundle, FlakyApi())

    assert imported == []
    status = mapping["runs"]["r1"]["status"]
    assert "could not check target run r1" in status
    assert "--replace-existing-runs" in status


def test_import_incremental_guard_treats_not_found_message_as_fresh_import(
    monkeypatch, tmp_path
) -> None:
    # The public API reports a missing run by message, not by a dedicated
    # exception type; the wording used by wandb must be recognized.
    bundle = _write_run_bundle(tmp_path, history=_INCREMENTAL_HISTORY, summary={})

    class MissingRunApi:
        def run(self, path):
            raise ValueError(f"Could not find run {path}")

    imported, _ = _import_with_guard(monkeypatch, bundle, MissingRunApi())

    assert imported == ["r1"]


def test_import_incremental_guard_does_not_treat_missing_project_as_missing_run(
    monkeypatch, tmp_path
) -> None:
    bundle = _write_run_bundle(tmp_path, history=_INCREMENTAL_HISTORY, summary={})

    class MissingProjectApi:
        def run(self, path):
            raise ValueError("target project not found")

    imported, mapping = _import_with_guard(monkeypatch, bundle, MissingProjectApi())

    assert imported == []
    assert "could not check target run r1" in mapping["runs"]["r1"]["status"]


def test_import_guard_ignores_logged_string_mentioning_incremental_type(
    monkeypatch, tmp_path
) -> None:
    # A history *string value* that merely mentions the type name is not an
    # incremental table; the guard must not query the target for it.
    bundle = _write_run_bundle(
        tmp_path,
        history=[{"_step": 0, "note": "incremental-table-file"}],
        summary={},
    )
    api = GuardApi(last_step=0)

    imported, _ = _import_with_guard(monkeypatch, bundle, api)

    assert imported == ["r1"]
    assert api.queried is False


def test_import_guard_fix_command_quotes_bundle_paths_with_spaces(
    monkeypatch, tmp_path
) -> None:
    bundle = _write_run_bundle(
        tmp_path / "bundle dir", history=_INCREMENTAL_HISTORY, summary={}
    )
    api = GuardApi(last_step=0)  # half-landed: guard refuses

    imported, mapping = _import_with_guard(monkeypatch, bundle, api)

    assert imported == []
    status = mapping["runs"]["r1"]["status"]
    assert shlex.quote(str(bundle)) in status
    assert "'" in shlex.quote(str(bundle))  # the space really forced quoting


# ---------------------------------------------------------------------------
# prune-runs (payload pruning) and pruned-bundle behavior
# ---------------------------------------------------------------------------


def test_prune_runs_requires_explicit_selection(tmp_path) -> None:
    bundle = _write_run_bundle(tmp_path, history=[], summary={})

    with pytest.raises(ValueError, match="explicit selection"):
        prune_run_payloads(bundle)


def test_prune_runs_requires_verification_proof(tmp_path) -> None:
    bundle = _write_run_bundle(tmp_path, history=[{"_step": 0, "loss": 1.0}], summary={})

    with pytest.raises(ValueError, match="verification-report"):
        prune_run_payloads(bundle, run_ids=("r1",))

    report_path = tmp_path / "verification_p001.json"
    _write_run_verification_report(report_path, ok=False)
    with pytest.raises(ValueError, match="not verified ok"):
        prune_run_payloads(
            bundle, run_ids=("r1",), verification_reports=(report_path,)
        )

    # Refused prunes must not have touched the bundle.
    assert (bundle / "runs" / "r1" / "history.jsonl").exists()


@pytest.mark.parametrize(
    "defect", ["wrong-target", "truthy-ok", "bad-summary", "mismatches"]
)
def test_prune_runs_rejects_untrusted_or_contradictory_reports(
    tmp_path, defect
) -> None:
    bundle = _write_run_bundle(
        tmp_path, history=[{"_step": 0, "loss": 1.0}], summary={}
    )
    report_path = tmp_path / "verification_p001.json"
    _write_run_verification_report(report_path, ok=True)
    report = json.loads(report_path.read_text())
    if defect == "wrong-target":
        report["target"] = {"entity": "other", "project": "project"}
    elif defect == "truthy-ok":
        report["runs"][0]["ok"] = "yes"
    elif defect == "mismatches":
        report["runs"][0]["mismatches"] = ["history differs"]
    else:
        report["summary"]["runs_checked"] = 2
    report_path.write_text(json.dumps(report))

    with pytest.raises(ValueError, match="matching|malformed|contradictory"):
        prune_run_payloads(
            bundle, run_ids=("r1",), verification_reports=(report_path,)
        )
    assert (bundle / "runs" / "r1" / "history.jsonl").exists()


def test_prune_runs_rejects_report_from_before_sweep_recreate(tmp_path) -> None:
    bundle = _write_run_bundle(
        tmp_path, history=[{"_step": 0, "loss": 1.0}], summary={}
    )
    report_path = tmp_path / "verification_p001.json"
    _write_run_verification_report(report_path, ok=True)
    _write_json(
        bundle / "target" / "mapping.json",
        {
            "runs": {
                "r1": {
                    "target_id": None,
                    "prior_target_id": "r1",
                    "target_project": "target/project",
                    "status": "deleted-by-recreate",
                }
            }
        },
    )

    with pytest.raises(ValueError, match="current bundle payload and run mapping"):
        prune_run_payloads(
            bundle,
            run_ids=("r1",),
            verification_reports=(report_path,),
            dry_run=True,
        )


def test_prune_deletes_bookkeeping_files_payload(tmp_path) -> None:
    from wandb_migrate.runs import _delete_run_payload

    run_dir = tmp_path / "run"
    bookkeeping_dir = run_dir / "bookkeeping_files"
    bookkeeping_dir.mkdir(parents=True)
    payload = bookkeeping_dir / "requirements.txt"
    payload.write_bytes(b"numpy==1.0\n")

    freed = _delete_run_payload(run_dir)

    assert freed == len(b"numpy==1.0\n")
    assert not bookkeeping_dir.exists()


def test_prune_runs_deletes_payloads_keeps_metadata_and_marks_index(tmp_path) -> None:
    bundle = _write_run_bundle(tmp_path, history=[{"_step": 0, "loss": 1.0}], summary={})
    run_dir = bundle / "runs" / "r1"
    (run_dir / EVENTS_FNAME).write_text('{"system.cpu": 1.0}\n')
    (run_dir / "console_logs.jsonl").write_text('{"line": "hello"}\n')
    media_dir = run_dir / "files" / "media" / "images"
    media_dir.mkdir(parents=True)
    (media_dir / "img.png").write_bytes(b"not-a-real-png" * 64)
    # Native table staging payloads prune with the rest of the payload.
    staged = run_dir / "native_artifacts" / "tbl" / "t.parquet"
    staged.parent.mkdir(parents=True)
    staged.write_bytes(b"parquet-bytes" * 32)
    remap = run_dir / "native_history_remap" / "abc" / "0000.parquet"
    remap.parent.mkdir(parents=True)
    remap.write_bytes(b"remap-bytes" * 32)
    report_path = tmp_path / "verification_p001.json"
    _write_run_verification_report(report_path, ok=True)

    summary = prune_run_payloads(
        bundle, strict_run_ids=("r1",), verification_reports=(report_path,)
    )

    assert summary["pruned_runs"] == 1
    assert summary["pruned_run_ids"] == ["r1"]
    assert summary["freed_bytes"] > 0
    # Payloads gone, metadata (all lineage/repair stages need) kept.
    assert not (run_dir / "history.jsonl").exists()
    assert not (run_dir / EVENTS_FNAME).exists()
    assert not (run_dir / "console_logs.jsonl").exists()
    assert not (run_dir / "files").exists()
    assert not (run_dir / "native_artifacts").exists()
    assert not (run_dir / "native_history_remap").exists()
    assert (run_dir / "metadata.json").exists()
    index_rows = [
        json.loads(line)
        for line in (bundle / "runs" / "index.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(index_rows) == 1
    assert index_rows[0]["payload_pruned"] is True

    # Pruning again is a no-op, not an error.
    again = prune_run_payloads(
        bundle, strict_run_ids=("r1",), verification_reports=(report_path,)
    )
    assert again["freed_bytes"] == 0


def test_prune_runs_dry_run_previews_without_deleting(tmp_path) -> None:
    bundle = _write_run_bundle(tmp_path, history=[{"_step": 0, "loss": 1.0}], summary={})
    run_dir = bundle / "runs" / "r1"
    (run_dir / EVENTS_FNAME).write_text('{"system.cpu": 1.0}\n')
    (run_dir / "console_logs.jsonl").write_text('{"line": "hello"}\n')
    media_dir = run_dir / "files" / "media" / "images"
    media_dir.mkdir(parents=True)
    (media_dir / "img.png").write_bytes(b"not-a-real-png" * 64)
    # Native table staging payloads prune with the rest of the payload.
    staged = run_dir / "native_artifacts" / "tbl" / "t.parquet"
    staged.parent.mkdir(parents=True)
    staged.write_bytes(b"parquet-bytes" * 32)
    remap = run_dir / "native_history_remap" / "abc" / "0000.parquet"
    remap.parent.mkdir(parents=True)
    remap.write_bytes(b"remap-bytes" * 32)
    report_path = tmp_path / "verification_p001.json"
    _write_run_verification_report(report_path, ok=True)

    summary = prune_run_payloads(
        bundle,
        strict_run_ids=("r1",),
        verification_reports=(report_path,),
        dry_run=True,
    )

    assert summary["dry_run"] is True
    assert summary["pruned_runs"] == 1
    assert summary["pruned_run_ids"] == ["r1"]
    assert summary["freed_bytes"] > 0
    # Nothing deleted: every payload the real prune would remove is still here.
    assert (run_dir / "history.jsonl").exists()
    assert (run_dir / EVENTS_FNAME).exists()
    assert (run_dir / "console_logs.jsonl").exists()
    assert (media_dir / "img.png").exists()
    assert (run_dir / "metadata.json").exists()
    # ... and no index record is marked, so verify and import keep treating
    # the run as fully exported.
    index_rows = [
        json.loads(line)
        for line in (bundle / "runs" / "index.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(index_rows) == 1
    assert "payload_pruned" not in index_rows[0]

    # The preview measured exactly what the real prune then frees.
    real = prune_run_payloads(
        bundle, strict_run_ids=("r1",), verification_reports=(report_path,)
    )
    assert real["dry_run"] is False
    assert real["freed_bytes"] == summary["freed_bytes"]


def test_prune_runs_dry_run_still_requires_verification_proof(tmp_path) -> None:
    # The preview must be a faithful rehearsal: an invocation that would be
    # refused for lack of proof is refused in the dry run too, rather than
    # printing a preview the real command could never produce.
    bundle = _write_run_bundle(tmp_path, history=[{"_step": 0, "loss": 1.0}], summary={})

    with pytest.raises(ValueError, match="verification-report"):
        prune_run_payloads(bundle, run_ids=("r1",), dry_run=True)

    report_path = tmp_path / "verification_p001.json"
    _write_run_verification_report(report_path, ok=False)
    with pytest.raises(ValueError, match="not verified ok"):
        prune_run_payloads(
            bundle,
            run_ids=("r1",),
            verification_reports=(report_path,),
            dry_run=True,
        )

    assert (bundle / "runs" / "r1" / "history.jsonl").exists()


def test_prune_runs_dry_run_without_proof_still_prunes_with_force(tmp_path) -> None:
    # --force is the documented escape from the proof requirement, and it
    # keeps working under --dry-run (preview only, still nothing deleted).
    bundle = _write_run_bundle(tmp_path, history=[{"_step": 0, "loss": 1.0}], summary={})

    summary = prune_run_payloads(bundle, run_ids=("r1",), force=True, dry_run=True)

    assert summary["dry_run"] is True
    assert summary["pruned_run_ids"] == ["r1"]
    assert (bundle / "runs" / "r1" / "history.jsonl").exists()


def test_import_apply_refuses_pruned_run(monkeypatch, tmp_path) -> None:
    # Replaying a pruned run would create an empty target run that looks like
    # a successful import; the refusal names the repair (re-export).
    bundle = _write_run_bundle(tmp_path, history=[{"_step": 0, "loss": 1.0}], summary={})
    prune_run_payloads(bundle, run_ids=("r1",), force=True)
    imported: list[str] = []
    monkeypatch.setattr(
        "wandb_migrate.runs._import_run",
        lambda *args, **kwargs: imported.append("r1") or "r1",
    )

    RunBundleImporter(api=object()).import_bundle(bundle_root=bundle, apply=True)

    assert imported == []
    mapping = json.loads((bundle / "target" / "mapping.json").read_text())
    status = mapping["runs"]["r1"]["status"]
    assert "pruned" in status
    assert "re-export" in status


def test_verify_pruned_run_checks_row_count_only(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr("wandb_migrate.runs.time.sleep", lambda *a, **k: None)
    bundle = _write_run_bundle(tmp_path, history=[{"_step": 0, "loss": 1.0}], summary={})
    prune_run_payloads(bundle, run_ids=("r1",), force=True)
    target_run = FakeTargetRun(history=[{"_step": 0, "loss": 1.0}])

    report = RunParityVerifier(api=FakeApi(target_run)).verify(bundle_root=bundle)

    assert report["summary"]["ok"] is True
    assert report["summary"]["payload_pruned_runs"] == 1
    assert report["summary"]["payload_pruned_run_ids"] == ["r1"]
    assert report["runs"][0]["payload_pruned"] is True


def test_verify_pruned_run_flags_row_count_mismatch(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr("wandb_migrate.runs.time.sleep", lambda *a, **k: None)
    bundle = _write_run_bundle(tmp_path, history=[{"_step": 0, "loss": 1.0}], summary={})
    prune_run_payloads(bundle, run_ids=("r1",), force=True)
    target_run = FakeTargetRun(history=[])  # target landed nothing

    report = RunParityVerifier(api=FakeApi(target_run)).verify(bundle_root=bundle)

    assert report["summary"]["ok"] is False
    (mismatch,) = report["runs"][0]["mismatches"]
    assert "history row count differs" in mismatch
    assert "payload pruned" in mismatch


def test_repair_run_states_reports_unreadable_bundle_record(tmp_path, capsys) -> None:
    # A record whose run dir is gone entirely (manual deletion) must become a
    # per-run failure, not a crash of the whole scan.
    bundle = _write_run_bundle(tmp_path, history=[], summary={}, state="killed")
    shutil.rmtree(bundle / "runs" / "r1")

    report = RunStateRepairer(api=object()).repair(bundle_root=bundle)

    assert report["summary"]["ok"] is False
    (repair,) = report["repairs"]
    assert repair["status"] == "unreadable-bundle-record"
    assert "re-export" in repair["message"]
    assert "unreadable" in capsys.readouterr().err


def test_verify_polls_for_summary_keys_still_materializing(monkeypatch, tmp_path) -> None:
    # A just-imported run's summary can briefly miss keys the bundle expects
    # (backend materialization lag). Verify must re-read within the settle
    # window instead of reporting a false mismatch.
    sleeps: list[float] = []
    monkeypatch.setattr("wandb_migrate.runs.time.sleep", lambda s: sleeps.append(s))
    stale = FakeTargetRun(summary_metrics={"a": 3}, history=[{"_step": 0, "a": 1}])
    fresh = FakeTargetRun(
        summary_metrics={"a": 3, "b": 4}, history=[{"_step": 0, "a": 1}]
    )

    class SettlingApi:
        def __init__(self) -> None:
            self.calls = 0

        def run(self, path: str) -> FakeTargetRun:
            assert path == "target/project/r1"
            self.calls += 1
            return stale if self.calls == 1 else fresh

    bundle = _write_run_bundle(
        tmp_path, history=[{"_step": 0, "a": 1}], summary={"a": 3, "b": 4}
    )

    report = RunParityVerifier(api=SettlingApi()).verify(bundle_root=bundle)

    assert report["summary"]["ok"] is True
    assert sleeps  # it waited rather than passing on the first stale read


def test_verify_summary_poll_flushes_memoized_api_cache(monkeypatch, tmp_path) -> None:
    # Real wandb.Api.run() memoizes Run objects by path until api.flush() is
    # called; without flushing, the settle loop keeps re-reading the first
    # stale empty summary for the entire settle window.
    monkeypatch.setattr("wandb_migrate.runs.time.sleep", lambda _s: None)
    stale = FakeTargetRun(summary_metrics={}, history=[{"_step": 0, "a": 1}])
    fresh = FakeTargetRun(
        summary_metrics={"a": 3, "b": 4}, history=[{"_step": 0, "a": 1}]
    )

    class CachingApi:
        def __init__(self) -> None:
            self._runs: dict[str, FakeTargetRun] = {}
            self.server_reads = 0

        def flush(self) -> None:
            self._runs.clear()

        def run(self, path: str) -> FakeTargetRun:
            if path not in self._runs:
                self.server_reads += 1
                self._runs[path] = stale if self.server_reads == 1 else fresh
            return self._runs[path]

    bundle = _write_run_bundle(
        tmp_path, history=[{"_step": 0, "a": 1}], summary={"a": 3, "b": 4}
    )

    api = CachingApi()
    report = RunParityVerifier(api=api).verify(bundle_root=bundle)

    assert report["summary"]["ok"] is True
    assert api.server_reads == 2


def test_verify_polls_for_summary_keys_still_none(monkeypatch, tmp_path) -> None:
    # A lagging backend can return expected keys as null rather than omitting
    # them; that is the same still-landing shape as a missing key, not a
    # present-value mismatch, so verify must poll within the settle window.
    sleeps: list[float] = []
    monkeypatch.setattr("wandb_migrate.runs.time.sleep", lambda s: sleeps.append(s))
    stale = FakeTargetRun(
        summary_metrics={"a": None, "b": None},
        history=[{"_step": 0, "a": 1}],
    )
    fresh = FakeTargetRun(
        summary_metrics={"a": 3, "b": 4},
        history=[{"_step": 0, "a": 1}],
    )

    class SettlingApi:
        def __init__(self) -> None:
            self.calls = 0

        def run(self, path: str) -> FakeTargetRun:
            assert path == "target/project/r1"
            self.calls += 1
            return stale if self.calls == 1 else fresh

    bundle = _write_run_bundle(
        tmp_path, history=[{"_step": 0, "a": 1}], summary={"a": 3, "b": 4}
    )

    report = RunParityVerifier(api=SettlingApi()).verify(bundle_root=bundle)

    assert report["summary"]["ok"] is True
    assert sleeps  # it waited rather than failing on the first None read


def test_verify_summary_none_that_never_lands_still_fails(monkeypatch, tmp_path) -> None:
    # Polling None is not a free pass: after the settle window the compare
    # still fails if the value never appears.
    sleeps: list[float] = []
    monkeypatch.setattr("wandb_migrate.runs.time.sleep", lambda s: sleeps.append(s))
    target_run = FakeTargetRun(
        summary_metrics={"a": None}, history=[{"_step": 0, "a": 1}]
    )
    bundle = _write_run_bundle(
        tmp_path, history=[{"_step": 0, "a": 1}], summary={"a": 3}
    )

    report = RunParityVerifier(api=FakeApi(target_run)).verify(bundle_root=bundle)

    assert report["summary"]["ok"] is False
    assert "summary['a']" in report["runs"][0]["mismatches"][0]
    assert "got None" in report["runs"][0]["mismatches"][0]
    assert sleeps


def test_verify_summary_value_mismatch_is_never_retried(monkeypatch, tmp_path) -> None:
    # The settle poll only fires for *missing* keys; two present values that
    # differ are real drift and must fail immediately, with no waiting.
    sleeps: list[float] = []
    monkeypatch.setattr("wandb_migrate.runs.time.sleep", lambda s: sleeps.append(s))
    target_run = FakeTargetRun(
        summary_metrics={"a": 999}, history=[{"_step": 0, "a": 1}]
    )
    bundle = _write_run_bundle(
        tmp_path, history=[{"_step": 0, "a": 1}], summary={"a": 3}
    )

    report = RunParityVerifier(api=FakeApi(target_run)).verify(bundle_root=bundle)

    assert report["summary"]["ok"] is False
    assert "summary['a']" in report["runs"][0]["mismatches"][0]
    assert sleeps == []


def test_export_notes_crashed_state_runs(tmp_path, capsys) -> None:
    class CrashedRun:
        id = "r1"
        name = "train"
        display_name = "train"
        state = "crashed"
        created_at = None
        tags: list[str] = []
        notes = None
        group = None
        job_type = None
        url = None
        config: dict[str, Any] = {}
        summary_metrics: dict[str, Any] = {}

        def scan_history(self, page_size: int = 1000):
            yield {"_step": 0, "loss": 1.0}

    class SingleRunApi:
        def runs(self, path, filters=None, order=None, per_page=100):
            return [CrashedRun()]

    spec = CloneSpec.default(
        source=ProjectRef.parse("source/project"),
        target=ProjectRef.parse("target/project"),
    )

    RunBundleExporter(api=SingleRunApi()).export(spec=spec, bundle_root=tmp_path)

    err = capsys.readouterr().err
    assert "'crashed'" in err
    assert "r1" in err
    assert "server_enforced" in err
    assert "docs/limitations.md" in err


def test_import_notes_crashed_state_runs(tmp_path, capsys) -> None:
    bundle = _write_run_bundle(
        tmp_path, history=[{"_step": 0, "a": 1}], summary={}, state="crashed"
    )

    RunBundleImporter().import_bundle(bundle_root=bundle, apply=False)

    err = capsys.readouterr().err
    assert "'crashed'" in err
    assert "r1" in err
    assert "server_enforced" in err


def _write_run_bundle(
    bundle_root: Path,
    *,
    history: list[dict[str, Any]],
    summary: dict[str, Any],
    state: str = "finished",
    sweep: str | None = None,
    metadata_overrides: dict[str, Any] | None = None,
) -> Path:
    spec = CloneSpec.default(
        source=ProjectRef.parse("source/project"),
        target=ProjectRef.parse("target/project"),
    )
    _write_json(bundle_root / "clone_spec.json", spec.model_dump(mode="json"))
    _append_jsonl(
        bundle_root / "runs" / "index.jsonl",
        {
            "id": "r1",
            "name": "train",
            "state": state,
            "bundle_path": "runs/r1",
            "history_rows": len(history),
            "history_digest": "test",
            "metadata_digest": "test",
        },
    )
    metadata = {
        "id": "r1",
        "name": "train",
        "display_name": "train",
        "state": state,
        "created_at": None,
        "tags": [],
        "notes": None,
        "group": None,
        "job_type": None,
        "sweep": sweep,
        "url": None,
        "config": {},
        "summary": summary,
    }
    if metadata_overrides:
        metadata.update(metadata_overrides)
    _write_json(bundle_root / "runs" / "r1" / "metadata.json", metadata)
    for row in history:
        _append_jsonl(bundle_root / "runs" / "r1" / "history.jsonl", row)
    return bundle_root



def _mark_native_index_record(bundle: Path) -> None:
    index = bundle / "runs" / "index.jsonl"
    record = json.loads(index.read_text().splitlines()[0])
    record["native_history_spec_digest"] = "x"
    index.write_text(json.dumps(record) + "\n")

def _write_run_verification_report(path: Path, *, ok: bool) -> None:
    verification_input = run_verification_inputs(
        path.parent, ProjectRef.parse("target/project"), ("r1",)
    )["r1"]
    _write_json(
        path,
        {
            "surface": "runs",
            "source": {
                "entity": "source",
                "project": "project",
                "path": "source/project",
            },
            "target": {
                "entity": "target",
                "project": "project",
                "path": "target/project",
            },
            "runs": [
                {
                    "id": "r1",
                    **verification_input,
                    "ok": ok,
                    "mismatches": [] if ok else ["simulated mismatch"],
                }
            ],
            "summary": {
                "ok": ok,
                "scoped": True,
                "runs_checked": 1,
                "runs_selected": 1,
                "runs_ok": int(ok),
                "runs_failed": int(not ok),
                "failed_run_ids": [] if ok else ["r1"],
            },
        },
    )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True))
        handle.write("\n")


def test_import_replaces_step_guard_flood_with_one_summary_line(
    monkeypatch, tmp_path
) -> None:
    """The SDK's per-row warnings are swallowed; one count is reported instead.

    Re-importing onto a target that already holds some history makes the SDK
    refuse each already-landed row with an identical warning. Thousands of
    those lines bury the progress output, so the importer suppresses them and
    reports a single count per run.
    """
    bundle = _write_run_bundle(tmp_path, history=[{"_step": 0, "loss": 1.0}], summary={})

    def _fake_import_run(*args, **kwargs):
        # Stand in for wandb-core, which inherits and writes to this
        # process's stderr descriptor rather than through sys.stderr.
        for step in range(3):
            os.write(
                sys.stderr.fileno(),
                (
                    f"wandb: WARNING Tried to log to step {step} that is less "
                    f"than the current step {step + 1}. Steps must be "
                    "monotonically increasing, so this data will be ignored.\n"
                ).encode(),
            )
        return "r1"

    monkeypatch.setattr("wandb_migrate.runs._import_run", _fake_import_run)

    captured = tmp_path / "stderr.txt"
    with open(captured, "w", encoding="utf-8") as fake_stderr:
        monkeypatch.setattr(sys, "stderr", fake_stderr)
        RunBundleImporter().import_bundle(bundle_root=bundle, apply=True)
    text = captured.read_text()

    assert "monotonically increasing" not in text
    assert "3 history row(s) already present on the target" in text
    assert "dropped by the SDK step guard (expected on re-import)" in text
    # Ordinary progress output is untouched by the filter.
    assert "importing run 1/1 (100%): r1" in text


# ---------------------------------------------------------------------------
# Timing and retry visibility on stderr and in the JSON side files.
# ---------------------------------------------------------------------------


def test_run_export_announces_every_retry_with_its_cause(
    monkeypatch, tmp_path, capsys
) -> None:
    monkeypatch.setattr("wandb_migrate.runs.time.sleep", lambda s: None)
    monkeypatch.setenv(EXPORT_RETRY_ENV_VAR, "6")  # schedule [2.0, 4.0]
    run = _RetryRun("r1", failures=99, message=_TIMEOUT_MESSAGE)

    RunBundleExporter(api=_RetrySourceApi([run])).export(
        spec=_default_spec(), bundle_root=tmp_path
    )

    err = capsys.readouterr().err
    # A run that spends minutes in backoff must never read as a hang: each
    # retry names the attempt, the error, the wait, and the budget left.
    assert "run r1: export attempt 1 failed (" in err
    assert "retry 1/2 in " in err
    assert "of retry budget left" in err
    assert "run r1: export attempt 2 failed (" in err
    assert "retry 2/2 in " in err
    # And the final outcome carries the reason, not just the id.
    assert "run r1 export failed after " in err
    assert "skipped 1 unreadable run(s): r1(" in err
    timing = json.loads((tmp_path / "timings/runs.jsonl").read_text())
    assert timing["stage"] == "export"
    assert timing["status"] == "error"
    assert timing["phase_calls"]["retry_backoff"] == 2
    assert timing["phase_calls"]["metadata_and_lineage"] == 3
    assert "history_fetch" in timing["phases_seconds"]


def test_run_export_says_when_it_will_not_retry(monkeypatch, tmp_path, capsys) -> None:
    monkeypatch.setenv(EXPORT_RETRY_ENV_VAR, "600")
    run = _RetryRun("r1", failures=99, message="Could not find run <Run r1 (running)>")

    RunBundleExporter(api=_RetrySourceApi([run])).export(
        spec=_default_spec(), bundle_root=tmp_path
    )

    err = capsys.readouterr().err
    assert "run r1: export failed with a non-retryable error (" in err
    assert "not retrying" in err
    assert "retry 1/" not in err


def test_run_export_reports_per_run_and_pass_durations(tmp_path, capsys) -> None:
    api = ScopedSourceApi([_listed_run("r1")])

    RunBundleExporter(api=api).export(spec=_default_spec(), bundle_root=tmp_path)

    err = capsys.readouterr().err
    exported_line = next(line for line in err.splitlines() if "exported r1 (" in line)
    assert re.search(r"media files\) in \d+\.\ds", exported_line), exported_line
    complete_line = next(line for line in err.splitlines() if "export complete (" in line)
    assert re.search(r"runs exported\) in \d+\.\ds$", complete_line), complete_line
    # Every line carries the timestamp prefix.
    assert all(
        re.match(r"\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", line)
        for line in err.splitlines()
        if line.startswith("[")
    )


def test_unscoped_export_records_its_timing_without_a_last_export_marker(
    tmp_path,
) -> None:
    api = ScopedSourceApi([_listed_run("r1")])
    RunBundleExporter(api=api).export(spec=_default_spec(), bundle_root=tmp_path)

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    # `last_export` remains the scoped-pass marker; the clock lives beside it.
    assert "last_export" not in manifest
    timing = manifest["export_timing"]
    assert set(timing) == {"started_at", "finished_at", "duration_seconds"}
    assert timing["duration_seconds"] >= 0


def test_scoped_export_records_pass_timing_under_last_export(tmp_path) -> None:
    api = ScopedSourceApi([_listed_run("r1")])
    RunBundleExporter(api=api).export(
        spec=_default_spec(),
        bundle_root=tmp_path,
        options=RunExportOptions(run_ids=("r1",)),
    )

    last_export = json.loads((tmp_path / "manifest.json").read_text())["last_export"]
    assert last_export["scoped"] is True
    assert set(last_export["timing"]) == {"started_at", "finished_at", "duration_seconds"}


def test_import_reports_per_run_durations_and_records_last_import(
    monkeypatch, tmp_path, capsys, prechecked_targets
) -> None:
    bundle = _write_multi_run_bundle(tmp_path, {"r1": None})
    _patch_import_run_recorder(monkeypatch)

    RunBundleImporter().import_bundle(bundle_root=bundle, apply=True)

    err = capsys.readouterr().err
    imported_line = next(line for line in err.splitlines() if "imported r1 in " in line)
    assert re.search(r"imported r1 in \d+\.\ds \(\d+ history rows", imported_line)
    complete_line = next(line for line in err.splitlines() if "run import complete" in line)
    assert re.search(r"imported\) in \d+\.\ds$", complete_line), complete_line

    mapping = json.loads((bundle / "target" / "mapping.json").read_text())
    last_import = mapping["last_import"]
    assert last_import["runs_selected"] == 1
    assert last_import["runs_imported"] == 1
    assert last_import["runs_failed"] == 0
    assert set(last_import["timing"]) == {"started_at", "finished_at", "duration_seconds"}
    # The run mapping itself is unchanged in shape.
    assert mapping["runs"]["r1"]["target_id"] == "r1"


def test_dry_run_import_does_not_write_last_import(
    monkeypatch, tmp_path, prechecked_targets
) -> None:
    bundle = _write_multi_run_bundle(tmp_path, {"r1": None})
    _patch_import_run_recorder(monkeypatch)

    RunBundleImporter().import_bundle(bundle_root=bundle, apply=False)

    mapping = json.loads((bundle / "target" / "mapping.json").read_text())
    assert "last_import" not in mapping


def test_export_run_captures_overlay_singletons(tmp_path) -> None:
    from wandb_migrate.runs import _export_run, RunExportOptions

    class FakeExportRun:
        id = "r1"
        name = "run-1"
        display_name = "run-1"
        state = "finished"
        created_at = "2026-09-01T00:00:00Z"
        tags = []
        notes = None
        group = None
        job_type = None
        sweep_name = None
        url = "http://test"
        config = {
            "learning_rate": 0.01,
            "_wandb": {
                "python_version": "3.11",
                "mask/class_labels": {
                    "pred_wandb_delimeter_ground_truth": {
                        "type": "mask/class_labels",
                        "key": "pred_wandb_delimeter_ground_truth",
                        "value": {"0": "bg", "1": "fg"},
                    }
                },
                "bounding_box/class_labels": {
                    "bbox_wandb_delimeter_preds": {
                        "type": "bounding_box/class_labels",
                        "key": "bbox_wandb_delimeter_preds",
                        "value": {"1": "car"},
                    }
                },
            },
        }
        summary_metrics = {}

        def scan_history(self, **kwargs):
            return []

        def logged_artifacts(self):
            return []

        def used_artifacts(self):
            return []

    _export_run(FakeExportRun(), tmp_path, RunExportOptions())

    metadata = json.loads((tmp_path / "runs/r1/metadata.json").read_text())
    assert "_wandb" not in metadata["config"]
    assert metadata["config"] == {"learning_rate": 0.01}
    assert "mask/class_labels" in metadata["overlay_singletons"]
    assert "bounding_box/class_labels" in metadata["overlay_singletons"]
    assert metadata["overlay_singletons"]["mask/class_labels"]["pred_wandb_delimeter_ground_truth"]["value"] == {"0": "bg", "1": "fg"}
    assert metadata["overlay_singletons"]["bounding_box/class_labels"]["bbox_wandb_delimeter_preds"]["value"] == {"1": "car"}


@pytest.mark.parametrize("original", [None, "https://source.example/team/project/runs/r1"])
def test_import_preserves_existing_migration_provenance(monkeypatch, tmp_path, original):
    summary = {"loss": 1.0}
    if original is not None:
        summary["wandb_migrate_source_project"] = original
    stored = {}
    fake_run = SimpleNamespace(
        summary=stored,
        log=lambda *args, **kwargs: None,
        finish=lambda **kwargs: None,
    )
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(
        init=lambda **kwargs: fake_run, Settings=lambda **kwargs: None,
    ))
    source_url = "https://intermediate.example/team/project/runs/r1"
    bundle = _write_run_bundle(tmp_path, history=[], summary=summary,
                               metadata_overrides={"url": source_url})

    _import_run(bundle, {"id": "r1", "bundle_path": "runs/r1"},
                ProjectRef.parse("target/project"))

    assert stored == {"loss": 1.0, "wandb_migrate_source_project": original or source_url}


def test_import_run_restores_overlay_singletons(monkeypatch, tmp_path) -> None:
    from wandb_migrate.runs import _import_run

    singletons_added: list[tuple[str, str, Any]] = []

    class FakeSettings:
        def __init__(self, **kwargs) -> None:
            pass

    class FakeRun:
        def __init__(self) -> None:
            self.summary = {}
            self.config = {}

        def _add_singleton(self, data_type, key, value):
            singletons_added.append((data_type, key, value))

        def log(self, row, step=None) -> None:
            pass

        def finish(self, exit_code=None) -> None:
            pass

    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(init=lambda **kwargs: FakeRun(), Settings=FakeSettings),
    )
    bundle = _write_run_bundle(
        tmp_path,
        history=[],
        summary={},
        metadata_overrides={
            "overlay_singletons": {
                "mask/class_labels": {
                    "pred_wandb_delimeter_mask": {
                        "type": "mask/class_labels",
                        "key": "pred_wandb_delimeter_mask",
                        "value": {"0": "background", "1": "tissue"},
                    }
                }
            }
        },
    )

    _import_run(
        bundle,
        {"id": "r1", "bundle_path": "runs/r1"},
        ProjectRef.parse("target/project"),
    )

    assert singletons_added == [
        ("mask/class_labels", "pred_wandb_delimeter_mask", {"0": "background", "1": "tissue"})
    ]


def test_import_run_logs_image_and_warns_when_overlay_bytes_missing(
    monkeypatch, tmp_path, capsys
) -> None:
    """A mask whose bytes never staged must not cost the image itself."""
    logged: list[dict[str, Any]] = []

    class FakeSettings:
        def __init__(self, **kwargs) -> None:
            pass

    class FakeRun:
        def __init__(self) -> None:
            self.summary = {}

        def log(self, row, step=None) -> None:
            logged.append(row)

        def finish(self, exit_code=None) -> None:
            pass

    class FakeImage:
        def __init__(self, *args, **kwargs) -> None:
            self.args = args
            self.kwargs = kwargs

    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(
            init=lambda **kwargs: FakeRun(), Settings=FakeSettings, Image=FakeImage
        ),
    )
    bundle = _write_run_bundle(
        tmp_path,
        history=[
            {
                "_step": 0,
                "pred": {
                    "_type": "image-file",
                    "path": "media/images/img.png",
                    "masks": {
                        "gt": {"_type": "mask", "path": "media/images/mask/gone.mask.png"}
                    },
                },
            }
        ],
        summary={},
    )
    image_path = tmp_path / "runs/r1/files/media/images/img.png"
    image_path.parent.mkdir(parents=True)
    image_path.write_bytes(b"png")

    _import_run(
        bundle,
        {"id": "r1", "bundle_path": "runs/r1"},
        ProjectRef.parse("target/project"),
    )

    assert len(logged) == 1
    img = logged[0]["pred"]
    assert isinstance(img, FakeImage)
    assert img.args == (str(image_path),)
    assert "masks" not in img.kwargs
    err = capsys.readouterr().err
    assert "1 image overlay(s) dropped" in err
    assert "mask[gt]:media/images/mask/gone.mask.png (no local bytes)" in err
    assert "replayed as raw placeholders" not in err


def test_verify_runs_summary_tolerates_stub_batch_image_placeholder(tmp_path) -> None:
    from wandb_migrate.runs import _verify_run

    # Expected summary (from old source) only has stub _type: images/separated
    bundle = _write_run_bundle(
        tmp_path,
        history=[],
        summary={"predictions": {"_type": "images/separated"}},
    )

    # Actual target run has full batch metadata populated by SDK during re-log
    class FakeTargetRun:
        id = "r1"
        name = "train"
        state = "finished"
        group = None
        job_type = None
        tags = []
        config = {}
        summary_metrics = {
            "predictions": {
                "_type": "images/separated",
                "width": 768,
                "height": 512,
                "format": "png",
                "count": 6,
                "captions": ["img1.png", "img2.png"],
                "filenames": ["media/images/img1.png", "media/images/img2.png"],
            }
        }

        def scan_history(self, **kwargs):
            return []

    class FakeApi:
        def run(self, path):
            return FakeTargetRun()

    result = _verify_run(
        FakeApi(),
        bundle,
        {"id": "r1", "bundle_path": "runs/r1"},
        ProjectRef.parse("target/project"),
        include_internal_keys=False,
    )

    assert result["ok"] is True
    assert result["mismatches"] == []


def test_collect_table_placeholders_preserves_step_order_and_deduplicates() -> None:
    from wandb_migrate.runs import _collect_table_placeholders

    out: dict[str, list[str]] = {}
    row1 = {"table": {"_type": "table-file", "path": "media/table/t_30.table.json"}}
    row2 = {"table": {"_type": "table-file", "path": "media/table/t_62.table.json"}}
    row3 = {"table": {"_type": "table-file", "path": "media/table/t_62.table.json"}}
    row4 = {"table": {"_type": "table-file", "path": "media/table/t_94.table.json"}}
    row5 = {"other": 123}

    for row in (row1, row2, row3, row4, row5):
        _collect_table_placeholders(row, out)

    assert out == {
        "table": [
            "media/table/t_30.table.json",
            "media/table/t_62.table.json",
            "media/table/t_94.table.json",
        ]
    }


def test_table_artifact_refs_collected_from_history_and_summary() -> None:
    """Run-file path -> placeholder artifact_path recorded on both paths."""
    from wandb_migrate.runs import (
        _collect_table_placeholders,
        _process_history_row,
    )

    def _row(path, ref):
        return {"t": {"_type": "table-file", "path": path, "artifact_path": ref}}

    refs: dict[str, str] = {}
    _collect_table_placeholders(_row("media/table/a.json", "wandb-client-artifact://c1/t"), {}, refs)
    _process_history_row(_row("media/table/b.json", "wandb-client-artifact://c2/t"), False, refs)
    assert refs == {
        "media/table/a.json": "wandb-client-artifact://c1/t",
        "media/table/b.json": "wandb-client-artifact://c2/t",
    }


def test_extract_overlay_singletons_from_rawconfig() -> None:
    from wandb_migrate.runs import _extract_overlay_singletons

    class FakeRun:
        config = {"lr": 0.01}  # public api run.config has internal keys stripped
        rawconfig = {
            "lr": 0.01,
            "_wandb": {
                "mask/class_labels": {
                    "seg_wandb_delimeter_gt": {"value": {"0": "background", "1": "foreground"}}
                },
                "other_field": 123,
            },
        }

    singletons = _extract_overlay_singletons(FakeRun(), FakeRun.config)
    assert "mask/class_labels" in singletons
    assert singletons["mask/class_labels"] == {
        "seg_wandb_delimeter_gt": {"value": {"0": "background", "1": "foreground"}}
    }


def test_restore_overlay_singletons_passes_values() -> None:
    from wandb_migrate.runs import _restore_overlay_singletons

    published: list[tuple[str, str, dict]] = []

    class FakeTargetRun:
        def _add_singleton(self, data_type: str, key: str, value: dict) -> None:
            published.append((data_type, key, value))

    singletons = {
        "mask/class_labels": {
            "seg_wandb_delimeter_gt": {"value": {"0": "bg", "1": "fg"}}
        }
    }
    _restore_overlay_singletons(FakeTargetRun(), singletons)
    assert published == [
        ("mask/class_labels", "seg_wandb_delimeter_gt", {"0": "bg", "1": "fg"})
    ]




# --- run files are compared by content (bug: digest was always None) --------


def test_run_file_same_size_content_change_is_caught() -> None:
    from wandb_migrate.runs import _run_file_mismatches

    expected = [{"name": "notes.txt", "size": 4, "md5": "AAAA"}]
    assert _run_file_mismatches(expected, {"notes.txt": {"size": 4, "md5": "AAAA"}}) == []
    diffs = _run_file_mismatches(expected, {"notes.txt": {"size": 4, "md5": "BBBB"}})
    assert diffs and "content differs" in diffs[0]
    assert "missing" in _run_file_mismatches(expected, {})[0]


def test_target_without_md5_falls_back_to_size() -> None:
    from wandb_migrate.runs import _run_file_mismatches

    expected = [{"name": "a", "size": 4, "md5": "AAAA"}]
    assert not _run_file_mismatches(expected, {"a": {"size": 4, "md5": None}})
    assert _run_file_mismatches(expected, {"a": {"size": 5, "md5": None}})


@pytest.mark.parametrize("size,md5,present", [
    (0, None, True),
    (4, None, True),
    (4, "", True),
    (None, "jXd/OF09/siBXSD3SWAm3A==", True),
    (5, "jXd/OF09/siBXSD3SWAm3A==", True),
    (4, "different", True),
    (4, "jXd/OF09/siBXSD3SWAm3A==", False),
])
def test_native_media_metadata_fails_verify_until_repaired(tmp_path, monkeypatch, size, md5, present):
    bundle = _write_run_bundle(tmp_path, history=[{"x": 1}], summary={})
    _mark_native_index_record(bundle)
    run_dir = bundle / "runs/r1"
    (run_dir / "bookkeeping_files_manifest.json").write_text(
        json.dumps({"downloaded": 0, "errors": 0, "files": []})
    )
    (run_dir / "native_history_spec.json").write_text(json.dumps({"references": {"files": [{
        "path": "media/audio/clip.wav", "size": 4,
        "md5": "8d777f385d3dfec8815d20f7496026dc",
    }]}}))
    # A native-eligible export can still be replayed through the SDK. Only
    # the recorded destination protocol requires this exact metadata.
    protocol = {"history_import_path": "direct_copy"}
    monkeypatch.setattr("wandb_migrate.runs.native_submission_info", lambda *args: protocol)
    target = FakeTargetRun(history=[{"x": 1}])
    target_file = SimpleNamespace(name="media/audio/clip.wav", size=size, md5=md5)
    files = [target_file] if present else []
    target.files = lambda: iter(files)
    verifier = RunParityVerifier(api=FakeApi(target))
    report = verifier.verify(bundle_root=bundle)
    assert report["summary"]["ok"] is False
    assert any("native media" in m for m in report["runs"][0]["mismatches"])

    protocol["history_import_path"] = "sdk_replay"
    assert verifier.verify(bundle_root=bundle)["summary"]["ok"] is True

    protocol["history_import_path"] = "direct_copy"
    target_file.size = 4
    target_file.md5 = "jXd/OF09/siBXSD3SWAm3A=="
    files[:] = [target_file, SimpleNamespace(name="unrelated.txt", size=0, md5=None)]
    assert verifier.verify(bundle_root=bundle)["summary"]["ok"] is True


@pytest.mark.parametrize("spec_state", ["no_references", "missing", "pruned"])
def test_native_media_verification_reports_missing_or_pruned_spec(tmp_path, monkeypatch, spec_state):
    bundle = _write_run_bundle(tmp_path, history=[{"x": 1}], summary={})
    _mark_native_index_record(bundle)
    (bundle / "runs/r1/bookkeeping_files_manifest.json").write_text(
        json.dumps({"downloaded": 0, "errors": 0, "files": []})
    )
    monkeypatch.setattr("wandb_migrate.runs.native_submission_info",
                        lambda *args: {"history_import_path": "direct_copy"})
    if spec_state == "no_references":
        (bundle / "runs/r1/native_history_spec.json").write_text("{}")
    elif spec_state == "pruned":
        index = bundle / "runs/index.jsonl"
        record = json.loads(index.read_text())
        record["payload_pruned"] = True
        index.write_text(json.dumps(record) + "\n")
    report = RunParityVerifier(api=FakeApi(FakeTargetRun(history=[{"x": 1}]))).verify(bundle_root=bundle)
    assert report["summary"]["ok"] is (spec_state != "missing")
    if spec_state == "missing":
        assert "native spec missing" in report["runs"][0]["mismatches"][0]
    elif spec_state == "pruned":
        assert "payload pruned" in report["runs"][0]["native_media_metadata_skipped"]


def test_legacy_bundle_without_md5_still_checks_size() -> None:
    from wandb_migrate.runs import _run_file_mismatches

    legacy = [{"name": "a", "size": 4, "digest": None}]
    assert _run_file_mismatches(legacy, {"a": {"size": 5, "md5": "x"}})


def test_file_md5_matches_wandb_base64_format(tmp_path) -> None:  # FIPS-safe SDK helper
    import base64
    import hashlib

    from wandb_migrate.runs import _file_md5

    path = tmp_path / "f"
    path.write_bytes(b"hello")
    assert _file_md5(path) == base64.b64encode(hashlib.md5(b"hello").digest()).decode()


def test_run_file_download_checks_source_md5_and_never_keeps_partial_bytes(tmp_path) -> None:
    # A truncated download used to be uploaded silently: verify only knew the
    # files that exported cleanly and compared target md5 to the same bytes.
    import base64
    import hashlib
    from types import SimpleNamespace

    from wandb_migrate.runs import RunExportOptions, _export_run_files

    good = b"print('ok')\n"

    def file(name, payload, md5_of):
        def download(root, replace=True):
            path = Path(root) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)

        return SimpleNamespace(
            name=name, download=download, md5=base64.b64encode(hashlib.md5(md5_of).digest()).decode()
        )

    run = SimpleNamespace(files=lambda *a, **k: [file("code/a.py", good, good), file("code/b.py", b"trunc", good)])
    _export_run_files(run, tmp_path, RunExportOptions(run_files="code"))
    manifest = json.loads((tmp_path / "run_files_manifest.json").read_text())
    assert [f["name"] for f in manifest["files"]] == ["code/a.py"]
    assert manifest["errors"] == 1 and manifest["error_details"][0]["name"] == "code/b.py"
    assert not (tmp_path / "run_files" / "code" / "b.py").exists()


def test_run_file_names_cannot_escape_the_bundle(tmp_path) -> None:
    from types import SimpleNamespace

    from wandb_migrate.runs import RunExportOptions, _export_run_files

    downloads = []
    evil = SimpleNamespace(name="code/../../escape.txt", md5=None, download=lambda **k: downloads.append(k))
    run = SimpleNamespace(files=lambda *a, **k: [evil])
    _export_run_files(run, tmp_path, RunExportOptions(run_files="all"))
    manifest = json.loads((tmp_path / "run_files_manifest.json").read_text())
    assert downloads == [] and manifest["errors"] == 1
    assert not (tmp_path.parent / "escape.txt").exists()


def _verify_run_with_stored_rows(
    tmp_path,
    *,
    stored_rows: int | None,
    expected_nrows: int,
    target_nrows: int,
) -> dict[str, Any]:
    """Verify a run whose bundle stores an over-cap table placeholder."""
    from wandb_migrate.runs import _verify_run

    table_path = "media/table/t_0_x.table.json"
    expected = {"_type": "table-file", "path": table_path, "ncols": 1,
                "nrows": expected_nrows}
    target = {"_type": "table-file", "path": "media/table/t_0_y.table.json",
              "ncols": 1, "nrows": target_nrows}
    bundle = _write_run_bundle(
        tmp_path,
        history=[{"_step": 0, "t": expected}],
        summary={"t": expected},
    )
    entry = {"path": table_path, "status": "downloaded",
             "source": "run_table_artifact"}
    if stored_rows is not None:
        entry["rows"] = stored_rows
    _write_json(bundle / "runs" / "r1" / "media_manifest.json", {"files": [entry]})

    target_run = FakeTargetRun(
        summary_metrics={"t": target}, history=[{"_step": 0, "t": target}]
    )
    return _verify_run(
        FakeApi(target_run),
        bundle,
        {"id": "r1", "bundle_path": "runs/r1"},
        ProjectRef.parse("target/project"),
        include_internal_keys=False,
    )


def test_verify_absorbs_source_artifact_row_cap(monkeypatch, tmp_path) -> None:
    """Source artifact stored fewer rows than logged: not a mismatch."""
    monkeypatch.setattr(
        "wandb_migrate.media.SOURCE_TABLE_ARTIFACT_ROW_LIMIT", 50
    )
    result = _verify_run_with_stored_rows(
        tmp_path, stored_rows=50, expected_nrows=1000, target_nrows=50
    )
    assert result["ok"] is True
    assert result["mismatches"] == []
    assert result["tables_capped_on_source"] == [
        {"path": "media/table/t_0_x.table.json", "nrows": 1000, "stored": 50}
    ]


def test_verify_flags_target_rows_below_stored(monkeypatch, tmp_path) -> None:
    """Stored 50 on source but only 10 on target still fails."""
    monkeypatch.setattr(
        "wandb_migrate.media.SOURCE_TABLE_ARTIFACT_ROW_LIMIT", 50
    )
    result = _verify_run_with_stored_rows(
        tmp_path, stored_rows=50, expected_nrows=1000, target_nrows=10
    )
    assert result["ok"] is False
    assert result["mismatches"]


def test_verify_flags_uncapped_table_without_recorded_rows(
    monkeypatch, tmp_path
) -> None:
    """Old bundle with no ``rows`` recorded keeps the strict comparison."""
    monkeypatch.setattr(
        "wandb_migrate.media.SOURCE_TABLE_ARTIFACT_ROW_LIMIT", 50
    )
    result = _verify_run_with_stored_rows(
        tmp_path, stored_rows=None, expected_nrows=1000, target_nrows=50
    )
    assert result["ok"] is False
    assert result["mismatches"]


def test_verify_flags_stored_below_artifact_cap(monkeypatch, tmp_path) -> None:
    """A stored count under the cap cannot explain the difference."""
    monkeypatch.setattr(
        "wandb_migrate.media.SOURCE_TABLE_ARTIFACT_ROW_LIMIT", 50
    )
    result = _verify_run_with_stored_rows(
        tmp_path, stored_rows=40, expected_nrows=1000, target_nrows=40
    )
    assert result["ok"] is False
    assert result["mismatches"]


def _comparable_digest(row):
    import hashlib

    from wandb_migrate.runs import _comparable_row, _digest_update_row

    digest = hashlib.sha256()
    _digest_update_row(digest, _comparable_row(row))
    return digest.hexdigest()


def test_comparable_row_matches_integral_float_in_media_placeholder() -> None:
    # The backend returns integral media sizes as float64 with a .0 suffix
    # while the bundle records ints — the same stored value spelled twice.
    expected = {"m": {"_type": "object3D-file", "sha256": "820d", "size": 4863104}}
    actual = {"m": {"_type": "object3D-file", "sha256": "820d", "size": 4863104.0}}
    assert _comparable_digest(expected) == _comparable_digest(actual)


def test_comparable_row_decodes_union_scalars() -> None:
    assert _comparable_digest({"m": {"_type_float64": 1}}) == _comparable_digest({"m": 1})
    assert _comparable_digest({"m": {"_type_utf8": "N1"}}) == _comparable_digest({"m": "N1"})


def test_comparable_row_decodes_union_list_and_struct() -> None:
    unioned = {
        "m": {
            "_type_list": [
                {
                    "_type_list": [
                        {"_type_utf8": "another"},
                        {"_type_float64": 1},
                        {"_type_utf8": "bites"},
                    ]
                },
                {"_type_struct": {"the": "dust"}},
            ]
        }
    }
    assert _comparable_digest(unioned) == _comparable_digest(
        {"m": [["another", 1, "bites"], {"the": "dust"}]}
    )


def test_comparable_row_decodes_union_with_null_members() -> None:
    keyed = {"m": {"_type_float64": 1, "_type_list": None, "_type_utf8": None}}
    assert _comparable_digest(keyed) == _comparable_digest({"m": 1})
    all_null = {"m": {"_type_float64": None, "_type_utf8": None}}
    assert _comparable_digest(all_null) == _comparable_digest({"m": None})


def test_comparable_row_leaves_real_media_placeholder_untouched() -> None:
    # `_type` (no trailing name) is a media placeholder, not a union cell.
    row = {"m": {"_type": "image-file", "path": "media/images/a.png"}}
    from wandb_migrate.runs import _comparable_row

    assert _comparable_row(row)["m"]["_type"] == "image-file"


def test_comparable_row_keeps_bool_and_nonintegral_float() -> None:
    from wandb_migrate.runs import _comparable_row

    out = _comparable_row({"b": True, "f": 0.5, "n": None})
    assert out["b"] is True
    assert out["f"] == 0.5 and isinstance(out["f"], float)
    assert _comparable_digest({"b": True}) != _comparable_digest({"b": 1})
    assert _comparable_digest({"f": 0.5}) != _comparable_digest({"f": 0})


def test_comparable_row_tolerates_float64_last_digit_drift_only() -> None:
    # Arrow round-trips large-magnitude float64s with 16th-digit drift; 15
    # significant digits absorbs it while real drift still fails.
    assert _comparable_digest({"f": 1.4531604246021382e39}) == _comparable_digest(
        {"f": 1.453160424602138e39}
    )
    assert _comparable_digest({"f": 1.45316042462e39}) != _comparable_digest(
        {"f": 1.45316042463e39}
    )
    assert _comparable_digest({"f": 0.5}) != _comparable_digest({"f": 0.500001})


def test_comparable_row_matches_nonfinite_spellings() -> None:
    assert _comparable_digest({"f": "NaN"}) == _comparable_digest({"f": float("nan")})
    assert _comparable_digest({"f": "Infinity"}) == _comparable_digest({"f": float("inf")})
    assert _comparable_digest({"f": "-Infinity"}) == _comparable_digest({"f": float("-inf")})


def test_verify_run_accepts_union_encoded_and_integral_float_history(tmp_path) -> None:
    from wandb_migrate.runs import _verify_run

    bundle = _write_run_bundle(
        tmp_path,
        history=[
            {
                "_step": 0,
                "m": {"_type": "object3D-file", "sha256": "820d", "size": 4863104},
                "mixed": 1,
            },
            {"_step": 1, "mixed": "N1"},
            {"_step": 2, "mixed": [["another", 1, "bites"], {"the": "dust"}]},
        ],
        summary={},
    )
    target_run = FakeTargetRun(
        summary_metrics={},
        history=[
            {
                "_step": 0,
                "m": {"_type": "object3D-file", "sha256": "820d", "size": 4863104.0},
                "mixed": {"_type_float64": 1, "_type_list": None, "_type_utf8": None},
            },
            {"_step": 1, "mixed": {"_type_utf8": "N1"}},
            {
                "_step": 2,
                "mixed": {
                    "_type_list": [
                        {
                            "_type_list": [
                                {"_type_utf8": "another"},
                                {"_type_float64": 1},
                                {"_type_utf8": "bites"},
                            ]
                        },
                        {"_type_struct": {"the": "dust"}},
                    ]
                },
            },
        ],
    )
    result = _verify_run(
        FakeApi(target_run),
        bundle,
        {"id": "r1", "bundle_path": "runs/r1"},
        ProjectRef.parse("target/project"),
        include_internal_keys=False,
    )

    assert result["ok"] is True
    assert result["mismatches"] == []


def test_comparable_row_does_not_collapse_small_nonzero_to_zero() -> None:
    # Rounding to 6dp turns 4e-7 into 0.0; it must stay a float digest so a
    # target that stored integer 0 does not compare equal.
    assert _comparable_digest({"f": 0.0000004}) != _comparable_digest({"f": 0})
    assert _comparable_digest({"f": 0.0}) == _comparable_digest({"f": 0})


def test_comparable_row_distinguishes_utf8_union_nonfinite_token() -> None:
    # A union _type_utf8 arm carrying "NaN" is a literal string; the same
    # spelling in a float arm or a plain cell is the numeric value.
    assert _comparable_digest({"m": {"_type_utf8": "NaN"}}) != _comparable_digest(
        {"m": float("nan")}
    )
    assert _comparable_digest({"m": {"_type_utf8": "NaN"}}) != _comparable_digest(
        {"m": "NaN"}
    )
    assert _comparable_digest({"m": {"_type_utf8": "NaN"}}) == _comparable_digest(
        {"m": {"_type_utf8": "NaN", "_type_float64": None}}
    )


def test_verify_run_decodes_union_rows_before_deep_media(tmp_path, monkeypatch) -> None:
    # Union-encoded history cells must reach verify_media_content decoded, or
    # a mixed-type column's media placeholder reads as "missing" and skips.
    import wandb_migrate.runs as runs_module
    from wandb_migrate.runs import _verify_run

    captured = {}

    def fake_verify_media_content(**kwargs):
        captured.update(kwargs)
        return [], []

    monkeypatch.setattr(runs_module, "verify_media_content", fake_verify_media_content)
    bundle = _write_run_bundle(
        tmp_path,
        history=[{"_step": 0, "m": 1}],
        summary={},
    )
    target_run = FakeTargetRun(
        summary_metrics={},
        history=[{"_step": 0, "m": {"_type_float64": 1, "_type_utf8": None}}],
    )
    _verify_run(
        FakeApi(target_run),
        bundle,
        {"id": "r1", "bundle_path": "runs/r1"},
        ProjectRef.parse("target/project"),
        include_internal_keys=False,
        deep_media=True,
    )
    assert captured["actual_history"][0]["m"] == 1
    assert captured["expected_history"][0]["m"] == 1
@pytest.mark.parametrize("branch_point", [{"step": 7}, None])
def test_export_run_warns_on_reported_fork_or_rewind(tmp_path, capsys, branch_point) -> None:
    from wandb_migrate.runs import _export_run, RunExportOptions

    class FakeExportRun:
        id = "r1"
        name = "run-1"
        display_name = "run-1"
        state = "finished"
        created_at = "2026-09-01T00:00:00Z"
        tags = []
        notes = None
        group = None
        job_type = None
        sweep_name = None
        url = "http://test"
        config = {"lr": 0.01}
        summary_metrics = {}
        _attrs = {"branchPoint": branch_point}

        def scan_history(self, **kwargs):
            return []

        def logged_artifacts(self):
            return []

        def used_artifacts(self):
            return []

    record = _export_run(FakeExportRun(), tmp_path, RunExportOptions(history_import="native"))

    err = capsys.readouterr().err
    if branch_point:
        assert record["native_history_eligibility"]["reason"] == "branch_point_reported"
        assert record["native_history_eligibility"]["category"] == "fork_or_rewind"
        assert "r1 reports a fork/rewind branch point" in err
    else:
        # Fork status that cannot be confirmed counts as forked (scenario 1).
        assert record["native_history_eligibility"]["source_lineage"] == "unknown"
        assert record["native_history_eligibility"]["reason"] == "fork_status_unknown"
        assert "fork/rewind" not in err



def test_export_run_skips_native_snapshots_by_default(monkeypatch, tmp_path) -> None:
    from wandb_migrate import runs as runs_module
    from wandb_migrate.runs import _export_run

    def unexpected(*args, **kwargs):
        raise AssertionError("SDK history import must not stage native snapshots")

    monkeypatch.setattr(runs_module, "stage_native_snapshot", unexpected)

    class FakeExportRun:
        id = "r1"
        name = "run-1"
        display_name = "run-1"
        state = "finished"
        created_at = "2026-09-01T00:00:00Z"
        tags = []
        notes = None
        group = None
        job_type = None
        sweep_name = None
        url = "http://test"
        config = {"lr": 0.01}
        summary_metrics = {}
        _attrs = {}

        def scan_history(self, **kwargs):
            return []

        def logged_artifacts(self):
            return []

        def used_artifacts(self):
            return []

    record = _export_run(
        FakeExportRun(), tmp_path, RunExportOptions(run_files="none")
    )

    assert record["native_history_eligibility"] == {
        "status": "sdk_required",
        "reason": "sdk_selected",
        "category": "native_unavailable",
    }
    assert "native_history_snapshot_id" not in record
    assert record["native_history_preparation"]["native_snapshot_seconds"] == 0



def test_adapt_parquet_value_matches_scan_history_encoding() -> None:
    """Parquet cells must read exactly as the server's history JSON does.

    Verified against a live server: integral float64 comes back as an int,
    and non-finite values come back as the strings ``"NaN"``,
    ``"Infinity"`` and ``"-Infinity"``. Without this, a run whose history
    holds a NaN digests differently from its own target readback and
    verify-runs reports a false mismatch.
    """
    from wandb_migrate.runs import _adapt_parquet_value

    assert _adapt_parquet_value(1.0) == 1 and isinstance(_adapt_parquet_value(1.0), int)
    assert _adapt_parquet_value(1.5) == 1.5
    # Go keeps the ".0" from 2^53 up, so the bundle must too.
    assert _adapt_parquet_value(float(2**53 - 1)) == 2**53 - 1
    big = _adapt_parquet_value(float(2**53))
    assert big == 2**53 and isinstance(big, float)
    # Non-finite values stay numeric: history.jsonl feeds SDK replay, which
    # must re-log the float, not the API's string spelling. The digest's
    # canonical form still matches the API's "NaN"/"Infinity" strings.
    import math

    assert math.isnan(_adapt_parquet_value(float("nan")))
    assert _adapt_parquet_value(float("inf")) == float("inf")
    assert _adapt_parquet_value(float("-inf")) == float("-inf")
    mixed = _adapt_parquet_value({"a": [float("nan"), 2.0, "s"]})
    assert math.isnan(mixed["a"][0]) and mixed["a"][1:] == [2, "s"]
    assert _adapt_parquet_value({"_type_float64": float("inf"), "_type_utf8": None}) == float("inf")
    assert _comparable_digest({"f": _adapt_parquet_value(float("nan"))}) == _comparable_digest(
        {"f": "NaN"}
    )




def test_succeeded_native_import_can_be_pruned_and_re_exported(monkeypatch, tmp_path) -> None:
    from wandb_migrate import native_history_adapter as adapter
    from wandb_migrate.runs import _export_run

    monkeypatch.setenv("WANDB_BASE_URL", "https://target.example.com")
    bundle = _write_run_bundle(tmp_path, history=[{"_step": 0, "loss": 1.0}], summary={})
    run_dir = bundle / "runs" / "r1"
    # The run's native snapshot was imported and its job succeeded.
    (run_dir / "native_history").mkdir()
    (run_dir / "native_history" / "part.parquet").write_bytes(b"PAR1fixturePAR1")
    (run_dir / "native_history_spec.json").write_text("{}")
    ledger_path = bundle / "target" / adapter.LEDGER_FILE
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    identity = adapter._identity("target/project", "r1")
    entry = {
        "mode": "NATIVE",
        "state": "SUCCEEDED",
        "source_id": "r1",
        "target_run_id": "r1",
        "target_project": "target/project",
        "job_id": 17,
    }
    ledger_path.write_text(json.dumps({"imports": {identity: entry}}))

    # Verification passed, so the payload (including the native files) is pruned.
    report_path = tmp_path / "verification_p001.json"
    _write_run_verification_report(report_path, ok=True)
    prune_run_payloads(bundle, strict_run_ids=("r1",), verification_reports=(report_path,))
    assert not (run_dir / "native_history_spec.json").exists()
    assert not (run_dir / "native_history").exists()

    class SourceRun:
        id = "r1"
        name = "train"
        display_name = "train"
        state = "finished"
        created_at = "2026-09-01T00:00:00Z"
        tags = []
        notes = None
        group = None
        job_type = None
        sweep_name = None
        url = "http://test"
        config = {}
        summary_metrics = {}
        _attrs = {}

        def scan_history(self, **kwargs):
            return [{"_step": 0, "loss": 1.0}]

        def logged_artifacts(self):
            return []

        def used_artifacts(self):
            return []

    # Re-exporting restores the payload instead of refusing on the pruned sidecar.
    record = _export_run(SourceRun(), bundle, RunExportOptions())
    assert record["history_rows"] == 1
    assert (run_dir / "history.jsonl").exists()
    # The destination identity is kept.
    assert json.loads(ledger_path.read_text())["imports"][identity] == entry

    # Importing it again is a no-op in either mode: the run already landed.
    def unreachable(_project):
        raise AssertionError("an imported native run must not contact the target again")

    for native_enabled in (False, True):
        assert (
            adapter.try_native_import(
                bundle, run_dir, record, "target/project", "r1",
                native_enabled=native_enabled, client_factory=unreachable,
            )
            == "r1"
        )
    assert json.loads(ledger_path.read_text())["imports"][identity] == entry


def test_import_reports_each_run_history_import_path(
    monkeypatch, tmp_path, capsys, prechecked_targets
) -> None:
    from wandb_migrate import native_history_adapter as adapter

    bundle = _write_multi_run_bundle(tmp_path, {"r1": None, "r2": None})
    _patch_import_run_recorder(monkeypatch)
    ledger = bundle / "target" / adapter.LEDGER_FILE
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_text(
        json.dumps(
            {
                "imports": {
                    adapter._identity("target/project", "r1"): {
                        "mode": "NATIVE",
                        "state": "SUCCEEDED",
                        "job_id": 7,
                    },
                    adapter._identity("target/project", "r2"): {
                        "mode": "SDK",
                        "reason": "branch_point_reported",
                    },
                }
            }
        )
    )

    RunBundleImporter().import_bundle(
        bundle_root=bundle, apply=True, history_import="native"
    )

    err = capsys.readouterr().err
    assert "imported r1 in" in err and ", direct copy" in err
    assert ", sdk replay (branch_point_reported)" in err


def test_export_refuses_pinned_source_without_its_snapshot(tmp_path) -> None:
    from wandb_migrate import native_history_adapter as adapter
    from wandb_migrate.runs import RunExportOptions, _export_run

    bundle = tmp_path
    ledger = bundle / "target" / adapter.LEDGER_FILE
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_text(
        json.dumps(
            {
                "imports": {
                    adapter._identity("target/project", "r1"): {
                        "mode": "NATIVE",
                        "state": "INTENT",
                        "source_id": "r1",
                    }
                }
            }
        )
    )

    class SourceRun:
        id = "r1"
        name = "train"
        display_name = "train"
        state = "finished"
        created_at = "2026-09-01T00:00:00Z"
        tags = []
        notes = None
        group = None
        job_type = None
        sweep_name = None
        url = "http://test"
        config = {}
        summary_metrics = {}
        _attrs = {}

        def scan_history(self, **kwargs):
            return [{"_step": 0}]

        def logged_artifacts(self):
            return []

        def used_artifacts(self):
            return []

    with pytest.raises(ValueError, match="original bundle index"):
        _export_run(SourceRun(), bundle, RunExportOptions())

    _append_jsonl(
        bundle / "runs" / "index.jsonl",
        {"id": "r1", "bundle_path": "runs/r1", "native_history_spec_digest": "x"},
    )
    run_dir = bundle / "runs" / "r1"
    run_dir.mkdir(parents=True)
    (run_dir / "native_history_spec.json").write_text("{}")
    with pytest.raises(ValueError, match="original sidecar"):
        _export_run(SourceRun(), bundle, RunExportOptions())


def test_export_stages_bookkeeping_files_separately_and_retries_source_reads(
    monkeypatch, tmp_path
) -> None:
    import hashlib

    from wandb_migrate.runs import _export_run

    monkeypatch.setenv(EXPORT_RETRY_ENV_VAR, "2")
    monkeypatch.setattr("wandb_migrate.runs.time.sleep", lambda *_args: None)
    payloads = {
        "config.yaml": b"config",
        "requirements.txt": b"requirements",
        "wandb-metadata.json": b'{"metadata":true}',
        "wandb-summary.json": b'{"summary":true}',
    }

    class SourceFile:
        def __init__(self, name: str, payload: bytes) -> None:
            self.name = name
            self.payload = payload
            self.attempts = 0
            self.size = len(payload)

        def download(self, root: str, replace: bool = True) -> None:
            self.attempts += 1
            if self.name == "requirements.txt" and self.attempts == 1:
                raise TimeoutError("temporary source read failure")
            path = Path(root) / self.name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(self.payload)

    files = [SourceFile(name, payload) for name, payload in payloads.items()]

    class FakeExportRun:
        id = "r1"
        name = "run-1"
        display_name = "run-1"
        state = "finished"
        created_at = "2026-09-01T00:00:00Z"
        tags = []
        notes = None
        group = None
        job_type = None
        sweep_name = None
        url = "http://test"
        config = {}
        summary_metrics = {}
        _attrs = {}

        def scan_history(self, **kwargs):
            return []

        def logged_artifacts(self):
            return []

        def used_artifacts(self):
            return []

        def files(self):
            return files

    record = _export_run(FakeExportRun(), tmp_path, RunExportOptions())
    run_dir = tmp_path / "runs" / "r1"
    manifest = json.loads((run_dir / "bookkeeping_files_manifest.json").read_text())

    assert record["run_files"] == 0
    assert record["run_files_errors"] == 0
    assert manifest["errors"] == 0
    assert manifest["downloaded"] == 4
    assert {item["name"]: item for item in manifest["files"]} == {
        name: {
            "name": name,
            "size": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
        for name, payload in payloads.items()
    }
    assert all(
        (run_dir / "bookkeeping_files" / name).read_bytes() == payload
        for name, payload in payloads.items()
    )
    assert next(file for file in files if file.name == "requirements.txt").attempts == 2



def test_record_history_import_paths_merges_into_manifest(tmp_path) -> None:
    from wandb_migrate import native_history_adapter as adapter
    from wandb_migrate import runs

    ledger = tmp_path / "target" / adapter.LEDGER_FILE
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_text(
        json.dumps(
            {
                "imports": {
                    adapter._identity("t/p", "r1"): {
                        "mode": "NATIVE",
                        "state": "SUCCEEDED",
                        "target_project": "t/p",
                    },
                    adapter._identity("t/p", "r2"): {
                        "mode": "SDK",
                        "reason": "fork_status_unknown",
                        "target_project": "t/p",
                    },
                }
            }
        )
    )
    _write_json(tmp_path / "manifest.json", {"tool": "wandb-migrate"})

    summary = runs.record_history_import_paths(tmp_path, "t/p")
    assert summary["direct_copy"] == 1 and summary["sdk_replay"] == 1
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["native_history_import"]["target"] == "t/p"
    assert manifest["native_history_import"]["direct_copy"] == 1

    (tmp_path / "manifest.json").unlink()
    assert runs.record_history_import_paths(tmp_path, "t/p")["sdk_replay"] == 1


def test_discard_partial_run_dir_never_removes_a_pinned_source(tmp_path) -> None:
    from wandb_migrate import native_history_adapter as adapter
    from wandb_migrate import runs

    ledger = tmp_path / "target" / adapter.LEDGER_FILE
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_text(
        json.dumps(
            {
                "imports": {
                    adapter._identity("t/p", "r1"): {
                        "mode": "NATIVE",
                        "state": "INTENT",
                        "source_id": "r1",
                    }
                }
            }
        )
    )
    run_dir = tmp_path / "runs" / "r1"
    run_dir.mkdir(parents=True)
    runs._discard_partial_run_dir(tmp_path, "r1")
    assert run_dir.exists()

    loose = tmp_path / "runs" / "r2"
    loose.mkdir()
    runs._discard_partial_run_dir(tmp_path, "r2")
    assert not loose.exists()


def test_import_run_replays_events_and_logs_after_native_commit(monkeypatch, tmp_path) -> None:
    from wandb_migrate import runs

    bundle = _write_run_bundle(tmp_path, history=[{"_step": 0}], summary={})
    calls: list[tuple[str, object]] = []
    monkeypatch.setattr(runs, "try_native_import", lambda *args, **kwargs: "r1")
    monkeypatch.setattr(
        runs,
        "import_run_system_events",
        lambda *args, **kwargs: calls.append(("events", kwargs.get("exitcode"))),
    )
    monkeypatch.setattr(
        runs,
        "import_run_console_logs",
        lambda *args, **kwargs: calls.append(("logs", kwargs.get("exitcode"))),
    )

    result = runs._import_run(
        bundle,
        {"id": "r1", "bundle_path": "runs/r1"},
        ProjectRef.parse("target/project"),
        history_import="native",
    )
    assert result == "r1"
    assert calls == [("events", 0), ("logs", 0)]


def test_prune_runs_refuses_pending_native_even_with_force(tmp_path) -> None:
    bundle = _write_run_bundle(tmp_path, history=[{"_step": 0, "loss": 1.0}], summary={})
    (bundle / "target").mkdir(exist_ok=True)
    (bundle / "target" / "native_history_imports.json").write_text(
        json.dumps(
            {
                "imports": {
                    "target/project:train": {
                        "mode": "NATIVE",
                        "source_id": "r1",
                        "target_run_id": "train",
                        "target_project": "target/project",
                        "state": "STAGING",
                    }
                }
            }
        )
    )
    for kwargs in ({"force": True}, {"force": True, "dry_run": True}):
        with pytest.raises(ValueError, match="pending native import"):
            prune_run_payloads(bundle, run_ids=("r1",), **kwargs)


def test_prune_runs_allows_terminal_native_entry(tmp_path) -> None:
    bundle = _write_run_bundle(tmp_path, history=[{"_step": 0, "loss": 1.0}], summary={})
    (bundle / "target").mkdir(exist_ok=True)
    (bundle / "target" / "native_history_imports.json").write_text(
        json.dumps(
            {
                "imports": {
                    "target/project:train": {
                        "mode": "NATIVE",
                        "source_id": "r1",
                        "target_run_id": "train",
                        "target_project": "target/project",
                        "state": "FAILED",
                    }
                }
            }
        )
    )
    summary = prune_run_payloads(bundle, run_ids=("r1",), force=True)
    assert summary["pruned_run_ids"] == ["r1"]


def test_unscoped_export_preserves_index_for_pinned_native(tmp_path) -> None:
    # A pending native submission pins the source snapshot; the unscoped
    # exporter renames the live index aside, so the pin check must still find
    # the run's original record there.
    import hashlib
    from types import SimpleNamespace

    bundle = _write_run_bundle(tmp_path, history=[{"_step": 0, "loss": 1.0}], summary={})
    run_dir = bundle / "runs" / "r1"
    native = run_dir / "native_history"
    native.mkdir(parents=True)
    data = b"PAR1fixturePAR1"
    (native / "part.parquet").write_bytes(data)
    keys_info = json.dumps({"keys": {"_step": {}}, "lastStep": 7}).encode()
    (native / "keys_info.json").write_bytes(keys_info)
    spec = {
        "run_name": "r1",
        "keys_info": {"size": len(keys_info), "sha256": hashlib.sha256(keys_info).hexdigest()},
        "snapshot": {
            "partitions": [
                {
                    "name": "part.parquet",
                    "size": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "md5": hashlib.md5(data).hexdigest(),
                }
            ]
        },
    }
    raw = json.dumps(spec).encode()
    (run_dir / "native_history_spec.json").write_bytes(raw)
    record = {
        "id": "r1",
        "name": "train",
        "state": "finished",
        "bundle_path": "runs/r1",
        "history_rows": 1,
        "history_digest": "test",
        "metadata_digest": "test",
        "native_history_spec_digest": hashlib.sha256(raw).hexdigest(),
    }
    (bundle / "runs" / "index.jsonl").write_text(json.dumps(record) + "\n")
    (bundle / "target").mkdir(exist_ok=True)
    (bundle / "target" / "native_history_imports.json").write_text(
        json.dumps(
            {
                "imports": {
                    "target/project:r1": {
                        "mode": "NATIVE",
                        "source_id": "r1",
                        "target_run_id": "r1",
                        "target_project": "target/project",
                        "state": "STAGING",
                    }
                }
            }
        )
    )
    class SingleRunApi:
        def runs(self, path, filters=None, order=None, per_page=100):
            return [SimpleNamespace(id="r1", name="train")]

    spec_obj = CloneSpec.default(
        source=ProjectRef.parse("source/project"),
        target=ProjectRef.parse("target/project"),
    )
    out = RunBundleExporter(api=SingleRunApi()).export(
        spec=spec_obj, bundle_root=bundle
    )
    [written] = [
        json.loads(line)
        for line in (out / "runs" / "index.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert written["id"] == "r1"
    assert written["native_history_spec_digest"] == record["native_history_spec_digest"]
    assert not (out / "runs" / "index.previous.jsonl").exists()


def test_bookkeeping_export_errors_are_recorded_without_aborting(
    monkeypatch, tmp_path
) -> None:
    from wandb_migrate.runs import _export_run

    monkeypatch.setenv(EXPORT_RETRY_ENV_VAR, "0")

    class SourceFile:
        name = "wandb-summary.json"

        def download(self, root: str, replace: bool = True) -> None:
            raise TimeoutError("source read unavailable")

    class FakeExportRun:
        id = "r1"
        name = "run-1"
        display_name = "run-1"
        state = "finished"
        created_at = "2026-09-01T00:00:00Z"
        tags = []
        notes = None
        group = None
        job_type = None
        sweep_name = None
        url = "http://test"
        config = {}
        summary_metrics = {}

        def scan_history(self, **kwargs):
            return []

        def logged_artifacts(self):
            return []

        def used_artifacts(self):
            return []

        def files(self):
            return [SourceFile()]

    record = _export_run(FakeExportRun(), tmp_path, RunExportOptions())
    manifest = json.loads(
        (tmp_path / "runs" / "r1" / "bookkeeping_files_manifest.json").read_text()
    )

    assert record["id"] == "r1"
    assert manifest["errors"] == 1
    assert manifest["error_details"] == [
        {"name": "wandb-summary.json", "error": "source read unavailable"}
    ]


def test_bookkeeping_file_listing_errors_are_recorded_without_aborting(
    monkeypatch, tmp_path
) -> None:
    from wandb_migrate.runs import _export_run

    monkeypatch.setenv(EXPORT_RETRY_ENV_VAR, "0")

    class FakeExportRun:
        id = "r1"
        name = "run-1"
        display_name = "run-1"
        state = "finished"
        created_at = "2026-09-01T00:00:00Z"
        tags = []
        notes = None
        group = None
        job_type = None
        sweep_name = None
        url = "http://test"
        config = {}
        summary_metrics = {}

        def scan_history(self, **kwargs):
            return []

        def logged_artifacts(self):
            return []

        def used_artifacts(self):
            return []

        def files(self):
            raise TimeoutError("source listing unavailable")

    record = _export_run(
        FakeExportRun(), tmp_path, RunExportOptions(run_files="none")
    )
    manifest = json.loads(
        (tmp_path / "runs" / "r1" / "bookkeeping_files_manifest.json").read_text()
    )

    assert record["run_files_errors"] == 0
    assert manifest["errors"] == 1
    assert manifest["error_details"] == [
        {"name": "<file listing>", "error": "source listing unavailable"}
    ]


@pytest.mark.parametrize(
    ("target_payload", "target_present", "expected_ok", "expected_message"),
    [
        (b"source", True, True, None),
        (None, False, False, "bookkeeping file missing"),
        (b"target", True, False, "bookkeeping file SHA-256 differs"),
        (b"longer target", True, False, "bookkeeping file size differs"),
    ],
)
def test_verify_native_bookkeeping_files_checks_target_bytes(
    monkeypatch,
    tmp_path,
    target_payload,
    target_present,
    expected_ok,
    expected_message,
) -> None:
    import hashlib

    bundle = _write_run_bundle(tmp_path, history=[], summary={})
    run_dir = bundle / "runs" / "r1"
    (run_dir / "native_history_spec.json").write_text("{}")
    bookkeeping_dir = run_dir / "bookkeeping_files"
    bookkeeping_dir.mkdir()
    source_payload = b"source"
    (bookkeeping_dir / "requirements.txt").write_bytes(source_payload)
    (run_dir / "bookkeeping_files_manifest.json").write_text(
        json.dumps(
            {
                "downloaded": 1,
                "errors": 0,
                "files": [
                    {
                        "name": "requirements.txt",
                        "size": len(source_payload),
                        "sha256": hashlib.sha256(source_payload).hexdigest(),
                    }
                ],
            }
        )
    )
    monkeypatch.setattr(
        "wandb_migrate.runs.native_submission_info",
        lambda *args: {"history_import_path": "direct_copy"},
    )

    target_run = FakeTargetRun()
    if target_present:
        payload = target_payload

        class TargetFile:
            name = "requirements.txt"
            size = len(payload)

            def download(self, root: str, replace: bool = True) -> None:
                path = Path(root) / self.name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)

        target_files = [TargetFile()]
    else:
        target_files = []
    target_run.files = lambda: target_files

    report = RunParityVerifier(api=FakeApi(target_run)).verify(bundle_root=bundle)

    assert report["summary"]["ok"] is expected_ok
    if expected_message:
        assert any(expected_message in item for item in report["runs"][0]["mismatches"])


def test_verify_native_bookkeeping_export_errors_fail_verification(
    monkeypatch, tmp_path
) -> None:
    bundle = _write_run_bundle(tmp_path, history=[], summary={})
    run_dir = bundle / "runs" / "r1"
    (run_dir / "native_history_spec.json").write_text("{}")
    (run_dir / "bookkeeping_files_manifest.json").write_text(
        json.dumps(
            {
                "downloaded": 0,
                "errors": 1,
                "files": [],
                "error_details": [
                    {"name": "requirements.txt", "error": "source read unavailable"}
                ],
            }
        )
    )
    monkeypatch.setattr(
        "wandb_migrate.runs.native_submission_info",
        lambda *args: {"history_import_path": "direct_copy"},
    )

    report = RunParityVerifier(api=FakeApi(FakeTargetRun())).verify(bundle_root=bundle)

    assert report["summary"]["ok"] is False
    assert any(
        "bookkeeping file failed to export" in item
        for item in report["runs"][0]["mismatches"]
    )


def test_verify_sdk_replay_does_not_check_bookkeeping_files(monkeypatch, tmp_path) -> None:
    bundle = _write_run_bundle(tmp_path, history=[], summary={})
    run_dir = bundle / "runs" / "r1"
    (run_dir / "bookkeeping_files_manifest.json").write_text(
        json.dumps(
            {
                "downloaded": 1,
                "errors": 0,
                "files": [{"name": "requirements.txt", "size": 6, "sha256": "bad"}],
            }
        )
    )
    monkeypatch.setattr(
        "wandb_migrate.runs.native_submission_info",
        lambda *args: {"history_import_path": "sdk_replay"},
    )

    report = RunParityVerifier(api=FakeApi(FakeTargetRun())).verify(bundle_root=bundle)

    assert report["summary"]["ok"] is True


def test_verify_native_bookkeeping_files_uses_manifest_when_payload_is_pruned(
    tmp_path,
) -> None:
    import hashlib

    from wandb_migrate.run_bookkeeping import verify_native_bookkeeping_files

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    payload = b"source"
    (run_dir / "bookkeeping_files_manifest.json").write_text(
        json.dumps(
            {
                "downloaded": 1,
                "errors": 0,
                "files": [
                    {
                        "name": "requirements.txt",
                        "size": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                    }
                ],
            }
        )
    )

    class TargetFile:
        name = "requirements.txt"

        def download(self, root: str, replace: bool = True) -> None:
            (Path(root) / self.name).write_bytes(payload)

    class TargetRun:
        def files(self):
            return [TargetFile()]

    mismatches = verify_native_bookkeeping_files(run_dir, TargetRun())

    assert mismatches == []


def test_verify_native_bookkeeping_files_fails_without_manifest(tmp_path) -> None:
    from wandb_migrate.run_bookkeeping import verify_native_bookkeeping_files

    mismatches = verify_native_bookkeeping_files(tmp_path, object())

    assert mismatches == ["bookkeeping files manifest is missing; re-export this run"]


def test_upload_bookkeeping_files_fails_without_manifest(tmp_path) -> None:
    from wandb_migrate.run_bookkeeping import upload_bookkeeping_files

    with pytest.raises(ValueError, match="manifest is missing"):
        upload_bookkeeping_files(tmp_path, "team/project", "run")


@pytest.mark.parametrize(
    ("manifest", "payload", "expected_error"),
    [
        ([], None, "manifest is invalid"),
        ({"files": None}, None, "no files list"),
        ({"files": [None]}, None, "invalid entry"),
        (
            {"files": [{"name": [], "size": 0, "sha256": "0" * 64}]},
            None,
            "invalid name",
        ),
        (
            {"files": [{"name": "config.yaml", "size": True, "sha256": "0" * 64}]},
            None,
            "invalid size",
        ),
        (
            {"files": [{"name": "config.yaml", "size": 0, "sha256": "invalid"}]},
            None,
            "invalid SHA-256",
        ),
        (
            {"files": [{"name": "config.yaml", "size": 1, "sha256": "0" * 64}]},
            None,
            "missing or not a regular file",
        ),
        (
            {"files": [{"name": "config.yaml", "size": 1, "sha256": "0" * 64}]},
            b"x",
            "does not match its manifest",
        ),
    ],
)
def test_upload_bookkeeping_files_rejects_invalid_bundle_data(
    tmp_path, manifest, payload, expected_error
) -> None:
    from wandb_migrate.run_bookkeeping import upload_bookkeeping_files

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "bookkeeping_files_manifest.json").write_text(json.dumps(manifest))
    if payload is not None:
        bookkeeping_dir = run_dir / "bookkeeping_files"
        bookkeeping_dir.mkdir()
        (bookkeeping_dir / "config.yaml").write_bytes(payload)

    with pytest.raises(ValueError, match=expected_error):
        upload_bookkeeping_files(run_dir, "team/project", "run")


def test_upload_bookkeeping_files_skips_empty_manifests(tmp_path, monkeypatch) -> None:
    from types import SimpleNamespace

    from wandb_migrate.run_bookkeeping import upload_bookkeeping_files

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "bookkeeping_files_manifest.json").write_text(
        json.dumps({"files": []})
    )
    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(Api=lambda: pytest.fail("empty manifest should not upload")),
    )

    upload_bookkeeping_files(run_dir, "team/project", "run")


def test_upload_bookkeeping_files_rejects_symlinked_directory(tmp_path) -> None:
    from wandb_migrate.run_bookkeeping import upload_bookkeeping_files

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    external_dir = tmp_path / "external"
    external_dir.mkdir()
    (run_dir / "bookkeeping_files").symlink_to(external_dir, target_is_directory=True)
    (run_dir / "bookkeeping_files_manifest.json").write_text(
        json.dumps({"files": []})
    )

    with pytest.raises(ValueError, match="directory must not be a symlink"):
        upload_bookkeeping_files(run_dir, "team/project", "run")


def test_upload_bookkeeping_files_rejects_symlinked_file(tmp_path) -> None:
    import hashlib

    from wandb_migrate.run_bookkeeping import upload_bookkeeping_files

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    bookkeeping_dir = run_dir / "bookkeeping_files"
    bookkeeping_dir.mkdir()
    payload = b"config"
    staged_file = bookkeeping_dir / "staged-config.yaml"
    staged_file.write_bytes(payload)
    (bookkeeping_dir / "config.yaml").symlink_to(staged_file)
    (run_dir / "bookkeeping_files_manifest.json").write_text(
        json.dumps(
            {
                "files": [
                    {
                        "name": "config.yaml",
                        "size": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                    }
                ]
            }
        )
    )
    with pytest.raises(ValueError, match="missing or not a regular file"):
        upload_bookkeeping_files(run_dir, "team/project", "run")


def _stage_bookkeeping_run(run_dir: Path, files: dict[str, bytes]) -> None:
    import hashlib

    run_dir.mkdir(parents=True)
    bookkeeping_dir = run_dir / "bookkeeping_files"
    bookkeeping_dir.mkdir()
    entries = []
    for name, payload in files.items():
        (bookkeeping_dir / name).write_bytes(payload)
        entries.append(
            {
                "name": name,
                "size": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    (run_dir / "bookkeeping_files_manifest.json").write_text(
        json.dumps({"downloaded": len(entries), "errors": 0, "files": entries})
    )


def _bookkeeping_api(events: list, execute):
    class DestinationRun:
        entity = "team"
        project = "project"
        id = "run"

        def upload_file(self, upload_path, root):
            events.append(("upload", upload_path))

    return SimpleNamespace(
        run=lambda path: DestinationRun()
        if path == "team/project/run"
        else pytest.fail(f"unexpected target run {path}"),
        client=SimpleNamespace(execute=execute),
    )


def test_upload_bookkeeping_files_marks_staged_names_uploaded_after_uploads(
    tmp_path, monkeypatch
) -> None:
    from wandb_migrate.run_bookkeeping import upload_bookkeeping_files

    run_dir = tmp_path / "run"
    _stage_bookkeeping_run(
        run_dir,
        {"config.yaml": b"a: 1\n", "requirements.txt": b"numpy==1.0\n"},
    )
    events: list = []

    def execute(query, variable_values=None):
        assert "markRunFilesUploaded" in str(query)
        events.append(("mutation", variable_values))
        return {"markRunFilesUploaded": {"success": True}}

    api = _bookkeeping_api(events, execute)
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(Api=lambda: api))

    upload_bookkeeping_files(run_dir, "team/project", "run")

    assert events[-1] == (
        "mutation",
        {
            "entityName": "team",
            "projectName": "project",
            "runName": "run",
            "files": ["config.yaml", "requirements.txt"],
        },
    )
    uploads = [event for event in events if event[0] == "upload"]
    assert len(uploads) == 2
    assert events.index(uploads[-1]) < len(events) - 1


def test_bookkeeping_upload_notification_retries_429(tmp_path, monkeypatch) -> None:
    from wandb_migrate.run_bookkeeping import upload_bookkeeping_files

    run_dir = tmp_path / "run"
    _stage_bookkeeping_run(run_dir, {"config.yaml": b"a: 1\n"})
    events: list = []

    class RateLimited(Exception):
        response = SimpleNamespace(status_code=429, headers={"Retry-After": "0"})

    def execute(query, variable_values=None):
        events.append(("mutation", variable_values))
        if sum(1 for event in events if event[0] == "mutation") == 1:
            raise RateLimited("rate limited")
        return {"markRunFilesUploaded": {"success": True}}

    api = _bookkeeping_api(events, execute)
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(Api=lambda: api))

    upload_bookkeeping_files(run_dir, "team/project", "run")

    assert [event[0] for event in events] == ["upload", "mutation", "mutation"]


def test_bookkeeping_upload_notification_propagates_other_errors(
    tmp_path, monkeypatch
) -> None:
    from wandb_migrate.run_bookkeeping import upload_bookkeeping_files

    run_dir = tmp_path / "run"
    _stage_bookkeeping_run(run_dir, {"config.yaml": b"a: 1\n"})
    events: list = []

    def execute(query, variable_values=None):
        events.append(("mutation", variable_values))
        raise RuntimeError("HTTP 500: target exploded")

    api = _bookkeeping_api(events, execute)
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(Api=lambda: api))

    with pytest.raises(RuntimeError, match="HTTP 500"):
        upload_bookkeeping_files(run_dir, "team/project", "run")

    assert [event[0] for event in events] == ["upload", "mutation"]


def test_bookkeeping_upload_notification_unknown_field_is_a_warning(
    tmp_path, monkeypatch, capsys
) -> None:
    from wandb_migrate.run_bookkeeping import upload_bookkeeping_files

    run_dir = tmp_path / "run"
    _stage_bookkeeping_run(run_dir, {"config.yaml": b"a: 1\n"})
    events: list = []

    def execute(query, variable_values=None):
        events.append(("mutation", variable_values))
        raise RuntimeError(
            'Cannot query field "markRunFilesUploaded" on type "Mutation".'
        )

    api = _bookkeeping_api(events, execute)
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(Api=lambda: api))

    upload_bookkeeping_files(run_dir, "team/project", "run")

    assert "markRunFilesUploaded" in capsys.readouterr().err


@pytest.mark.parametrize("retry_wait_value", [None, 1.0])
def test_bookkeeping_upload_stops_when_429_retry_budget_is_spent(
    monkeypatch, retry_wait_value
) -> None:
    from wandb_migrate import run_bookkeeping

    monkeypatch.setattr(run_bookkeeping, "export_retry_seconds", lambda: 0.0)
    monkeypatch.setattr(run_bookkeeping, "export_retry_delays", lambda _budget: [1.0])
    monkeypatch.setattr(
        run_bookkeeping, "retry_wait", lambda *_args: retry_wait_value
    )
    monkeypatch.setattr(run_bookkeeping.time, "monotonic", lambda: 10.0)
    monkeypatch.setattr(
        run_bookkeeping.time,
        "sleep",
        lambda *_args: pytest.fail("expired upload retry budget must not sleep"),
    )

    class RateLimited(Exception):
        response = SimpleNamespace(status_code=429, headers={})

    attempts = 0

    def write():
        nonlocal attempts
        attempts += 1
        raise RateLimited("rate limited")

    with pytest.raises(RateLimited):
        run_bookkeeping._retry_429_write(write)

    assert attempts == 1


def test_bookkeeping_upload_does_not_retry_non_pressure_errors() -> None:
    from wandb_migrate.run_bookkeeping import _retry_429_write

    attempts = 0

    def write():
        nonlocal attempts
        attempts += 1
        raise RuntimeError("upload failed")

    with pytest.raises(RuntimeError, match="upload failed"):
        _retry_429_write(write)

    assert attempts == 1


def _stage_bookkeeping_run(run_dir: Path, files: dict[str, bytes]) -> None:
    import hashlib

    run_dir.mkdir(parents=True)
    bookkeeping_dir = run_dir / "bookkeeping_files"
    bookkeeping_dir.mkdir()
    entries = []
    for name, payload in files.items():
        (bookkeeping_dir / name).write_bytes(payload)
        entries.append(
            {
                "name": name,
                "size": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    (run_dir / "bookkeeping_files_manifest.json").write_text(
        json.dumps({"downloaded": len(entries), "errors": 0, "files": entries})
    )


def test_bookkeeping_uploads_run_concurrently_and_marks_once(tmp_path, monkeypatch) -> None:
    import threading

    from wandb_migrate.run_bookkeeping import upload_bookkeeping_files

    run_dir = tmp_path / "run"
    _stage_bookkeeping_run(
        run_dir,
        {
            "config.yaml": b"a: 1\n",
            "requirements.txt": b"numpy==1.0\n",
            "wandb-metadata.json": b"{}\n",
            "wandb-summary.json": b"{}\n",
        },
    )
    barrier = threading.Barrier(2, timeout=10)
    events: list = []

    class DestinationRun:
        entity = "team"
        project = "project"
        id = "run"

        def upload_file(self, upload_path, root):
            events.append(("upload", upload_path))
            # Sequential uploads can never release this barrier, so a
            # non-concurrent implementation fails here rather than passing.
            barrier.wait()

    def execute(query, variable_values=None):
        events.append(("mutation", variable_values))
        return {"markRunFilesUploaded": {"success": True}}

    api = SimpleNamespace(
        run=lambda path: DestinationRun(),
        client=SimpleNamespace(execute=execute),
    )
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(Api=lambda: api))

    upload_bookkeeping_files(run_dir, "team/project", "run")

    uploads = [name for kind, name in events if kind == "upload"]
    assert len(uploads) == 4
    mutations = [values for kind, values in events if kind == "mutation"]
    assert len(mutations) == 1
    assert set(mutations[0]["files"]) == {
        "config.yaml",
        "requirements.txt",
        "wandb-metadata.json",
        "wandb-summary.json",
    }


def test_bookkeeping_upload_failure_propagates_and_skips_notification(
    tmp_path, monkeypatch
) -> None:
    from wandb_migrate.run_bookkeeping import upload_bookkeeping_files

    run_dir = tmp_path / "run"
    _stage_bookkeeping_run(
        run_dir,
        {"config.yaml": b"a: 1\n", "requirements.txt": b"numpy==1.0\n"},
    )
    events: list = []
    uploads = 0

    class DestinationRun:
        entity = "team"
        project = "project"
        id = "run"

        def upload_file(self, upload_path, root):
            nonlocal uploads
            uploads += 1
            if uploads == 2:
                raise RuntimeError("upload denied")

    def execute(query, variable_values=None):
        events.append(("mutation", variable_values))
        return {"markRunFilesUploaded": {"success": True}}

    api = SimpleNamespace(
        run=lambda path: DestinationRun(),
        client=SimpleNamespace(execute=execute),
    )
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(Api=lambda: api))

    with pytest.raises(RuntimeError, match="upload denied"):
        upload_bookkeeping_files(run_dir, "team/project", "run")

    assert events == []


def test_cached_target_api_is_scoped_to_credentials(monkeypatch) -> None:
    from wandb_migrate import run_bookkeeping

    apis = []
    wandb_module = SimpleNamespace(Api=lambda: apis.append(SimpleNamespace()) or apis[-1])
    monkeypatch.setenv("WANDB_BASE_URL", "https://api.example.com")
    monkeypatch.setenv("WANDB_API_KEY", "key-one")

    first = run_bookkeeping._cached_target_api(wandb_module)
    assert run_bookkeeping._cached_target_api(wandb_module) is first

    monkeypatch.setenv("WANDB_API_KEY", "key-two")
    second = run_bookkeeping._cached_target_api(wandb_module)
    assert second is not first

    monkeypatch.setenv("WANDB_BASE_URL", "https://other.example.com")
    third = run_bookkeeping._cached_target_api(wandb_module)
    assert third is not first and third is not second


@pytest.mark.parametrize(
    ("manifest_text", "expected_error"),
    [
        ("{", "manifest is unreadable"),
        (json.dumps([]), "manifest is invalid"),
        (
            json.dumps({"errors": 1, "error_details": [None], "files": []}),
            "invalid error detail",
        ),
        (
            json.dumps({"errors": 1, "files": []}),
            "failed to export",
        ),
        (json.dumps({"files": "invalid"}), "invalid files list"),
        (json.dumps({"files": [None]}), "invalid entry"),
        (
            json.dumps({"files": [{"name": [], "size": 0, "sha256": "0" * 64}]}),
            "invalid name",
        ),
        (
            json.dumps(
                {"files": [{"name": "config.yaml", "size": True, "sha256": "0" * 64}]}
            ),
            "invalid size",
        ),
        (
            json.dumps({"files": [{"name": "config.yaml", "size": 0, "sha256": "bad"}]}),
            "invalid SHA-256",
        ),
    ],
)
def test_verify_native_bookkeeping_files_rejects_invalid_manifest_data(
    tmp_path, manifest_text, expected_error
) -> None:
    from wandb_migrate.run_bookkeeping import verify_native_bookkeeping_files

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "bookkeeping_files_manifest.json").write_text(manifest_text)

    class TargetRun:
        def files(self):
            return []

    mismatches = verify_native_bookkeeping_files(run_dir, TargetRun())

    assert any(expected_error in mismatch for mismatch in mismatches)


@pytest.mark.parametrize(
    ("list_error", "expect_raise"),
    [
        (RuntimeError("listing failed"), False),
        (RuntimeError("HTTP 503: target unavailable"), True),
    ],
)
def test_verify_native_bookkeeping_files_handles_target_listing_errors(
    tmp_path, list_error, expect_raise
) -> None:
    from wandb_migrate.run_bookkeeping import verify_native_bookkeeping_files

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "bookkeeping_files_manifest.json").write_text(
        json.dumps(
            {
                "files": [
                    {"name": "config.yaml", "size": 0, "sha256": "0" * 64}
                ]
            }
        )
    )

    class TargetRun:
        def files(self):
            raise list_error

    if expect_raise:
        with pytest.raises(RuntimeError, match="HTTP 503"):
            verify_native_bookkeeping_files(run_dir, TargetRun())
        return

    mismatches = verify_native_bookkeeping_files(run_dir, TargetRun())

    assert any("bookkeeping files could not be listed" in item for item in mismatches)


@pytest.mark.parametrize(
    ("download_behavior", "expected_error", "expect_raise"),
    [
        ("failure", "could not be downloaded", False),
        ("http_pressure", "HTTP 503", True),
        ("no_file", "missing on target", False),
    ],
)
def test_verify_native_bookkeeping_files_handles_target_download_errors(
    tmp_path, download_behavior, expected_error, expect_raise
) -> None:
    from wandb_migrate.run_bookkeeping import verify_native_bookkeeping_files

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "bookkeeping_files_manifest.json").write_text(
        json.dumps(
            {
                "files": [
                    {"name": "config.yaml", "size": 0, "sha256": "0" * 64}
                ]
            }
        )
    )

    class TargetFile:
        name = "config.yaml"

        def download(self, root: str, replace: bool = True) -> None:
            if download_behavior == "failure":
                raise RuntimeError("download unavailable")
            if download_behavior == "http_pressure":
                raise RuntimeError("HTTP 503: target unavailable")

    class TargetRun:
        def files(self):
            return [TargetFile()]

    if expect_raise:
        with pytest.raises(RuntimeError, match=expected_error):
            verify_native_bookkeeping_files(run_dir, TargetRun())
        return

    mismatches = verify_native_bookkeeping_files(run_dir, TargetRun())

    assert any(expected_error in item for item in mismatches)


def test_export_run_files_error_details_scrub_signed_urls() -> None:
    # Download errors can embed signed URLs carrying credentials; manifests
    # must never persist them.
    from wandb_migrate import runs as runs_mod

    assert (
        runs_mod._scrub_url_text("GET https://signed.example/x?sig=SECRET failed")
        == "GET [redacted-url] failed"
    )
    assert runs_mod._scrub_url_text("no url") == "no url"
