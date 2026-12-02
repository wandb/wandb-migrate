"""Source creation time is user-visible provenance, not a new run's timestamp."""

import json
import re
import shlex
import sys
from types import SimpleNamespace

import pytest

from wandb_migrate.models import CloneSpec, ProjectRef
from wandb_migrate.runs import RunParityVerifier, _import_run, _verify_run


FIELD = "wandb_migrate_source_created_at"
ORIGINAL = "2026-09-01T12:34:56.123456Z"
INTERMEDIATE = "2026-11-01T00:00:00Z"
MISSING = f"config.{FIELD} missing"


def make_bundle(root, config, created_at, run_id="r1"):
    spec = CloneSpec.default(
        source=ProjectRef.parse("source/project"),
        target=ProjectRef.parse("target/project"),
    )
    (root / "clone_spec.json").write_text(spec.model_dump_json())
    run_dir = root / "runs" / run_id
    run_dir.mkdir(parents=True)
    metadata = dict(
        id=run_id,
        name="train",
        state="finished",
        tags=[],
        notes=None,
        group=None,
        job_type=None,
        config=config,
        summary={},
        created_at=created_at,
    )
    (run_dir / "metadata.json").write_text(json.dumps(metadata))
    (run_dir / "history.jsonl").write_text("")
    return {"id": run_id, "bundle_path": f"runs/{run_id}", "history_rows": 0}


@pytest.mark.parametrize(
    "config,created_at,expected",
    [
        ({"lr": 0.1}, ORIGINAL, {"lr": 0.1, FIELD: ORIGINAL}),
        ({FIELD: ORIGINAL}, INTERMEDIATE, {FIELD: ORIGINAL}),
        ({FIELD: "customer-value"}, ORIGINAL, {FIELD: "customer-value"}),
        ({FIELD: None}, ORIGINAL, {FIELD: None}),
        ({"lr": 0.1}, None, {"lr": 0.1}),
        ({}, None, {}),
    ],
)
def test_sdk_import_preserves_source_created_at(
    monkeypatch, tmp_path, config, created_at, expected
):
    record = make_bundle(tmp_path, config, created_at)
    metadata_path = tmp_path / "runs/r1/metadata.json"
    original_bytes = metadata_path.read_bytes()
    captured = {}

    def init(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            summary={}, log=lambda *a, **k: None, finish=lambda **k: None
        )

    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(
            init=init,
            Settings=lambda **kwargs: kwargs,
        ),
    )
    _import_run(tmp_path, record, ProjectRef.parse("target/project"))

    assert (captured["config"] or {}) == expected
    assert "created_at" not in captured and "start_time" not in captured["settings"]
    assert metadata_path.read_bytes() == original_bytes


@pytest.mark.parametrize(
    "actual,mismatches",
    [
        ({"lr": 0.1, FIELD: ORIGINAL}, []),
        ({"lr": 0.1}, [MISSING]),
        ({"lr": 0.1, FIELD: INTERMEDIATE}, ["config differs"]),
        ({"lr": 0.2, FIELD: ORIGINAL}, ["config differs"]),
        ({"lr": 0.2}, [MISSING, "config differs"]),
    ],
)
def test_verifier_checks_source_created_at(tmp_path, actual, mismatches):
    record = make_bundle(tmp_path, {"lr": 0.1}, ORIGINAL)
    target_run = SimpleNamespace(
        name="train",
        state="finished",
        tags=[],
        group=None,
        job_type=None,
        config=actual,
        summary_metrics={},
        scan_history=lambda **kwargs: iter([]),
    )
    api = SimpleNamespace(run=lambda path: target_run)
    original_config = dict(actual)
    report = _verify_run(
        api, tmp_path, record, ProjectRef.parse("target/project"), False
    )
    assert report["mismatches"] == mismatches
    assert report["ok"] is (not mismatches)
    assert actual == original_config, "verification must not backfill config"
    if MISSING in mismatches:
        assert report["expected_source_created_at"] == ORIGINAL


def test_verifier_keeps_original_date_after_repeat_migration(tmp_path):
    config = {FIELD: ORIGINAL}
    record = make_bundle(tmp_path, config, INTERMEDIATE)
    target_run = SimpleNamespace(
        name="train",
        state="finished",
        tags=[],
        group=None,
        job_type=None,
        config=dict(config),
        summary_metrics={},
        scan_history=lambda **kwargs: iter([]),
    )
    api = SimpleNamespace(run=lambda path: target_run)
    result = _verify_run(
        api, tmp_path, record, ProjectRef.parse("target/project"), False
    )
    assert result["ok"], result
    target_run.config[FIELD] = INTERMEDIATE
    result = _verify_run(
        api, tmp_path, record, ProjectRef.parse("target/project"), False
    )
    assert not result["ok"] and "config differs" in result["mismatches"]
    target_run.config.pop(FIELD)
    result = _verify_run(
        api, tmp_path, record, ProjectRef.parse("target/project"), False
    )
    assert result["mismatches"] == [MISSING]
    assert result["expected_source_created_at"] == ORIGINAL


@pytest.mark.parametrize("scoped", [False, True])
@pytest.mark.parametrize("other", [None, "config", "history", "missing-and-config"])
def test_migrate_verification_protects_provenance_only_runs(
    monkeypatch, tmp_path, scoped, other
):
    """Feed real verifier output to migrate, including mixed-failure controls."""
    import wandb_migrate.migrate as migrate

    monkeypatch.setenv("WANDB_DST_BASE_URL", "https://target.example.com")
    monkeypatch.setenv("WANDB_DST_API_KEY", "test-key")
    records = [
        make_bundle(tmp_path, {"lr": 0.1}, ORIGINAL, run_id) for run_id in ("r1", "r2")
    ]
    (tmp_path / "runs/index.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records)
    )
    targets = {
        run_id: SimpleNamespace(
            name="train",
            state="finished",
            tags=[],
            group=None,
            job_type=None,
            config={"lr": 0.1},
            summary_metrics={},
            scan_history=lambda **kwargs: iter([]),
        )
        for run_id in ("r1", "r2")
    }
    if other in ("config", "missing-and-config"):
        targets["r2"].config["lr"] = 0.2
    if other in ("config", "history"):
        targets["r2"].config[FIELD] = ORIGINAL
    if other == "history":
        targets["r2"].scan_history = lambda **kwargs: iter([{"_step": 0, "loss": 1}])
    api = SimpleNamespace(run=lambda path: targets[path.rsplit("/", 1)[1]])
    monkeypatch.setattr(
        migrate, "RunParityVerifier", lambda: RunParityVerifier(api=api)
    )
    options = migrate.MigrateOptions(
        source="source/project", target="target/project", bundle=tmp_path
    )
    kwargs = {}
    report_path = tmp_path / "target/verification.json"
    if scoped:
        partition = tmp_path / "partition_001.txt"
        partition.write_text("r1\nr2\n")
        report_path = tmp_path / "target/verification_p001.json"
        kwargs = {"run_ids_file": partition, "out": report_path}

    with pytest.raises(migrate.StageFailure) as caught:
        migrate._verify_runs_stage(options, **kwargs)
    report = json.loads(report_path.read_text())
    assert report["summary"]["ok"] is False
    assert report["runs"][0]["mismatches"] == [MISSING]
    assert report["runs"][0]["expected_source_created_at"] == ORIGINAL
    repair = caught.value.repair
    assert "do not delete" in repair
    assert FIELD in repair and "No automatic backfill" in repair
    assert FIELD not in targets["r1"].config
    commands = re.findall(r"`(uv run wandb-migrate import-runs[^`]+)`", repair)
    if other is None:
        assert not commands and "--replace-existing-runs" not in repair
        # Simulate an operator's metadata-only update: re-verification succeeds
        # without an import, run deletion, or identity change.
        for target in targets.values():
            target.config[FIELD] = ORIGINAL
        migrate._verify_runs_stage(options, **kwargs)
        assert json.loads(report_path.read_text())["summary"]["ok"] is True
    else:
        assert len(commands) == 1
        args = shlex.split(commands[0])
        assert "--run-id=r2" in args and "--run-id=r1" not in args
        assert "--replace-existing-runs" in args and "--yes" in args


@pytest.mark.parametrize("data_failures", [1, 101])
def test_migrate_checks_failures_beyond_the_summary_preview(
    monkeypatch, tmp_path, data_failures
):
    import wandb_migrate.migrate as migrate

    monkeypatch.setenv("WANDB_DST_BASE_URL", "https://target.example.com")
    monkeypatch.setenv("WANDB_DST_API_KEY", "test-key")
    metadata_ids = [f"metadata-{index}" for index in range(100)]
    data_ids = [f"history-{index}" for index in range(data_failures)]
    report = {
        "summary": {
            "ok": False,
            "failed_run_ids": metadata_ids,
            "runs_failed": 100 + data_failures,
        },
        "runs": [
            {"id": run_id, "ok": False, "mismatches": [MISSING]}
            for run_id in metadata_ids
        ]
        + [
            {"id": run_id, "ok": False, "mismatches": ["history differs"]}
            for run_id in data_ids
        ],
    }
    monkeypatch.setattr(
        migrate,
        "RunParityVerifier",
        lambda: SimpleNamespace(verify=lambda **kwargs: report),
    )
    options = migrate.MigrateOptions(
        source="source/project", target="target/project", bundle=tmp_path
    )
    with pytest.raises(migrate.StageFailure) as caught:
        migrate._verify_runs_stage(options)
    commands = re.findall(
        r"`(uv run wandb-migrate import-runs[^`]+)`", caught.value.repair
    )
    assert len(commands) == 1
    args = shlex.split(commands[0])
    assert [arg for arg in args if arg.startswith("--run-id=")] == [
        f"--run-id={run_id}" for run_id in data_ids[:100]
    ]
    assert ("first 100 runs with other mismatches" in caught.value.repair) is (
        data_failures > 100
    )
