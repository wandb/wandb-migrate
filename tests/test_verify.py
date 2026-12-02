"""Tests for the ``verify-project`` and ``verify-batch`` commands."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from wandb_migrate.cli import main
from wandb_migrate.models import CloneSpec, ProjectRef, ProductArea, Resolution

DST_ENV = ("https://target.example.com", "dst-key")


@pytest.fixture(autouse=True)
def _verify_env(monkeypatch):
    monkeypatch.setenv("WANDB_BASE_URL", DST_ENV[0])
    monkeypatch.setenv("WANDB_API_KEY", DST_ENV[1])


def _create_bundle(
    bundle_root: Path,
    *,
    source: str = "acme/widgets",
    target: str = "beta/widgets-copy",
    runs: int = 1,
    artifacts: int = 1,
    reports: int = 1,
    sweeps: int = 1,
) -> Path:
    bundle_root.mkdir(parents=True, exist_ok=True)
    spec = CloneSpec.default(
        source=ProjectRef.parse(source),
        target=ProjectRef.parse(target),
        resolution=Resolution.FORENSIC,
        areas=[ProductArea.RUNS, ProductArea.ARTIFACTS, ProductArea.REPORTS, ProductArea.SWEEPS],
    )
    (bundle_root / "clone_spec.json").write_text(spec.model_dump_json(), encoding="utf-8")

    if runs:
        runs_dir = bundle_root / "runs"
        runs_dir.mkdir(parents=True, exist_ok=True)
        (runs_dir / "index.jsonl").write_text(
            "".join(json.dumps({"id": f"run-{i}"}) + "\n" for i in range(runs)),
            encoding="utf-8",
        )

    if artifacts:
        artifacts_dir = bundle_root / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        (artifacts_dir / "index.jsonl").write_text(
            "".join(json.dumps({"type": "model", "name": f"art-{i}"}) + "\n" for i in range(artifacts)),
            encoding="utf-8",
        )

    if reports:
        reports_dir = bundle_root / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "reports.jsonl").write_text(
            "".join(json.dumps({"id": f"rep-{i}", "name": f"Report {i}"}) + "\n" for i in range(reports)),
            encoding="utf-8",
        )

    if sweeps:
        sweeps_dir = bundle_root / "sweeps"
        sweeps_dir.mkdir(parents=True, exist_ok=True)
        (sweeps_dir / "index.jsonl").write_text(
            "".join(json.dumps({"id": f"sw-{i}"}) + "\n" for i in range(sweeps)),
            encoding="utf-8",
        )

    return bundle_root


class FakeVerifier:
    def __init__(self, calls: list[dict], name: str, *, ok: bool = True):
        self._calls = calls
        self._name = name
        self._ok = ok

    def verify(self, **kwargs):
        self._calls.append({"verifier": self._name, "kwargs": kwargs})
        return {"summary": {"ok": self._ok, "verifier": self._name}}


def _patch_verifiers(monkeypatch, *, ok: bool = True, audit_exact: bool = True, blockers: list | None = None):
    calls: list[dict] = []
    monkeypatch.setattr(
        "wandb_migrate.verify.RunParityVerifier",
        lambda: FakeVerifier(calls, "runs", ok=ok),
    )
    monkeypatch.setattr(
        "wandb_migrate.verify.ArtifactParityVerifier",
        lambda: FakeVerifier(calls, "artifacts", ok=ok),
    )
    monkeypatch.setattr(
        "wandb_migrate.verify.ArtifactLineageVerifier",
        lambda: FakeVerifier(calls, "lineage", ok=ok),
    )
    monkeypatch.setattr(
        "wandb_migrate.verify.ReportParityVerifier",
        lambda: FakeVerifier(calls, "reports", ok=ok),
    )
    monkeypatch.setattr(
        "wandb_migrate.verify.SweepParityVerifier",
        lambda: FakeVerifier(calls, "sweeps", ok=ok),
    )

    def _fake_audit(bundle_root, out=None, **kwargs):
        calls.append({"verifier": "audit", "bundle_root": bundle_root, "out": out})
        return {
            "exact": audit_exact,
            "summary": {"exact": audit_exact, "blockers_total": len(blockers or [])},
            "blockers": blockers or [],
        }

    monkeypatch.setattr("wandb_migrate.verify.audit_exact_parity_files", _fake_audit)
    return calls


def test_verify_project_missing_bundle_fails_fast(tmp_path, capsys) -> None:
    status = main(["verify-project", str(tmp_path / "absent_bundle")])
    err = capsys.readouterr().err
    assert status == 2
    assert "does not exist" in err


def test_verify_project_missing_clone_spec_fails_fast(tmp_path, capsys) -> None:
    empty_dir = tmp_path / "empty_bundle"
    empty_dir.mkdir()
    status = main(["verify-project", str(empty_dir)])
    err = capsys.readouterr().err
    assert status == 2
    assert "has no clone_spec.json" in err


def test_verify_project_runs_all_present_surfaces_and_audits(monkeypatch, tmp_path, capsys) -> None:
    bundle = _create_bundle(tmp_path / "bundle")
    calls = _patch_verifiers(monkeypatch, audit_exact=True)

    status = main(["verify-project", str(bundle)])
    assert status == 0
    err = capsys.readouterr().err
    assert "verification complete: audit proves exact parity" in err

    verifier_names = [call["verifier"] for call in calls]
    assert verifier_names == ["runs", "artifacts", "lineage", "reports", "sweeps", "audit"]


def test_verify_project_reports_blockers_and_exits_1(monkeypatch, tmp_path, capsys) -> None:
    bundle = _create_bundle(tmp_path / "bundle")
    blockers = [
        {"remediation": {"status": "pipeline_actionable"}},
        {"remediation": {"status": "server_enforced"}},
    ]
    _patch_verifiers(monkeypatch, audit_exact=False, blockers=blockers)

    status = main(["verify-project", str(bundle)])
    assert status == 1
    err = capsys.readouterr().err
    assert "audit found 2 blocker(s): 1 pipeline-actionable, 1 server-enforced" in err


def test_verify_project_forward_flags(monkeypatch, tmp_path) -> None:
    bundle = _create_bundle(tmp_path / "bundle")
    calls = _patch_verifiers(monkeypatch, audit_exact=True)

    status = main(
        [
            "verify-project",
            str(bundle),
            "--target",
            "custom/target-project",
            "--include-comments",
            "--deep-media",
            "--include-internal-keys",
            "--include-internal-artifact-types",
        ]
    )
    assert status == 0
    runs_call = next(c for c in calls if c["verifier"] == "runs")
    assert runs_call["kwargs"]["deep_media"] is True
    assert runs_call["kwargs"]["include_internal_keys"] is True
    assert runs_call["kwargs"]["target"].path == "custom/target-project"

    reports_call = next(c for c in calls if c["verifier"] == "reports")
    assert reports_call["kwargs"]["include_comments"] is True

    artifacts_call = next(c for c in calls if c["verifier"] == "artifacts")
    assert artifacts_call["kwargs"]["include_internal_types"] is True


def test_verify_project_falls_back_to_dst_credentials(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("WANDB_BASE_URL", raising=False)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setenv("WANDB_DST_BASE_URL", "https://dst.example.com")
    monkeypatch.setenv("WANDB_DST_API_KEY", "dst-api-key")

    bundle = _create_bundle(tmp_path / "bundle")
    _patch_verifiers(monkeypatch, audit_exact=True)

    status = main(["verify-project", str(bundle)])
    assert status == 0


def test_verify_batch_verifies_imported_pairs_and_updates_report(monkeypatch, tmp_path, capsys) -> None:
    bundles_root = tmp_path / "bundles"
    monkeypatch.setattr("wandb_migrate.batch.BUNDLES_ROOT", bundles_root)

    pairs_file = tmp_path / "pairs.txt"
    pairs_file.write_text("acme/widgets beta/widgets\nacme/gadgets beta/gadgets\n", encoding="utf-8")
    report_file = tmp_path / "pairs.txt.report.json"
    report_file.write_text(
        json.dumps(
            {
                "pairs_file": str(pairs_file),
                "projects": {
                    "acme/widgets -> beta/widgets": {"status": "imported", "exit_code": 0},
                    "acme/gadgets -> beta/gadgets": {"status": "ok", "exit_code": 0},
                },
            }
        ),
        encoding="utf-8",
    )

    bundle_widgets = bundles_root / "acme_widgets_to_beta_widgets"
    _create_bundle(bundle_widgets, source="acme/widgets", target="beta/widgets")

    _patch_verifiers(monkeypatch, audit_exact=True)

    status = main(["verify-batch", str(pairs_file)])
    assert status == 0

    updated_report = json.loads(report_file.read_text(encoding="utf-8"))
    assert updated_report["projects"]["acme/widgets -> beta/widgets"]["status"] == "ok"
    assert updated_report["projects"]["acme/gadgets -> beta/gadgets"]["status"] == "ok"


def test_verify_batch_missing_bundle_marks_failed(monkeypatch, tmp_path, capsys) -> None:
    bundles_root = tmp_path / "bundles"
    monkeypatch.setattr("wandb_migrate.batch.BUNDLES_ROOT", bundles_root)

    pairs_file = tmp_path / "pairs.txt"
    pairs_file.write_text("acme/nonexistent beta/nonexistent\n", encoding="utf-8")

    status = main(["verify-batch", str(pairs_file)])
    assert status == 1

    report_file = tmp_path / "pairs.txt.report.json"
    report = json.loads(report_file.read_text(encoding="utf-8"))
    entry = report["projects"]["acme/nonexistent -> beta/nonexistent"]
    assert entry["status"] == "failed"
    assert "does not exist" in entry["error"]


def test_verify_project_concurrency_validation(tmp_path, capsys) -> None:
    bundle = _create_bundle(tmp_path / "bundle")
    status = main(["verify-project", str(bundle), "--concurrency", "0"])
    err = capsys.readouterr().err
    assert status == 2
    assert "--concurrency must be >= 1" in err


def test_verify_batch_concurrency_validation(tmp_path, capsys) -> None:
    pairs_file = tmp_path / "pairs.txt"
    pairs_file.write_text("acme/widgets beta/widgets\n", encoding="utf-8")
    status = main(["verify-batch", str(pairs_file), "--concurrency", "0"])
    err = capsys.readouterr().err
    assert status == 2
    assert "--concurrency must be >= 1" in err


def test_verify_project_with_partition_plan_and_concurrency(monkeypatch, tmp_path, capsys) -> None:
    bundle = _create_bundle(tmp_path / "bundle", runs=2)
    plan_dir = bundle / "run_partitions"
    plan_dir.mkdir()
    (plan_dir / "partition_001.txt").write_text("run-0\n", encoding="utf-8")
    (plan_dir / "partition_002.txt").write_text("run-1\n", encoding="utf-8")
    (plan_dir / "partitions.json").write_text(
        json.dumps(
            {
                "source": {"entity": "acme", "project": "widgets"},
                "partition_size": 1,
                "partition_count": 2,
                "total_runs": 2,
                "partitions": [
                    {"file": "partition_001.txt", "runs": 1},
                    {"file": "partition_002.txt", "runs": 1},
                ],
            }
        ),
        encoding="utf-8",
    )

    _patch_verifiers(monkeypatch, audit_exact=True)

    status = main(["verify-project", str(bundle), "--concurrency", "2"])
    assert status == 0
    err = capsys.readouterr().err
    assert "verifying 2 partition(s)" in err


def test_target_history_stats_uses_the_requested_page_size() -> None:
    # verify-runs reads full target history back through the same
    # rebuild-per-page server path as export, so the page-size knob must
    # reach scan_history — an untuned verify of a 1M-row run costs 10x the
    # migration itself.
    from wandb_migrate.runs import _target_history_stats

    captured: dict = {}

    class _Run:
        def scan_history(self, page_size):
            captured["page_size"] = page_size
            return iter(())

    count, _ = _target_history_stats(_Run(), include_internal_keys=False, page_size=10000)
    assert count == 0
    assert captured["page_size"] == 10000


def test_verify_runs_rejects_a_nonpositive_page_size(capsys) -> None:
    from wandb_migrate.cli import main

    assert main(["verify-runs", "some-bundle", "--history-page-size", "0"]) == 2
    assert "--history-page-size must be >= 1" in capsys.readouterr().err


def test_run_file_scope_policy() -> None:
    from wandb_migrate.runs import _run_file_in_scope as scope

    # never copied, any mode: other surfaces or the replayer own these
    for name in (
        "media/images/x.png",
        "artifact/1/wandb_manifest.json",
        "config.yaml",
        "requirements.txt",
        "wandb-metadata.json",
        "wandb-summary.json",
        "output.log",
    ):
        assert not scope(name, "all"), name
    # mode none copies nothing
    assert not scope("code/train.py", "none")
    # mode code: source snapshot only
    assert scope("code/train.py", "code")
    assert scope("diff.patch", "code")
    assert not scope("custom-notes.txt", "code")
    # mode all: user files included
    assert scope("custom-notes.txt", "all")
    assert scope("code/train.py", "all")


def test_server_trimmed_histogram_predicate() -> None:
    from wandb_migrate.runs import _server_trimmed_histogram as trimmed

    full = {"_type": "histogram", "values": [1, 2], "bins": [0, 1, 2]}
    stripped = {"_type": "histogram"}
    stripped_none = {"_type": "histogram", "values": None, "bins": None}
    assert trimmed(full, stripped)
    assert trimmed(full, stripped_none)
    # a real content difference between two full histograms must still fail
    other = {"_type": "histogram", "values": [9], "bins": [0, 9]}
    assert not trimmed(full, other)
    # an empty source histogram is not evidence of server trimming
    assert not trimmed(stripped, stripped_none)
    assert not trimmed({"a": 1}, stripped)


def test_server_trimmed_histogram_matches_untyped_legacy_source() -> None:
    # Older self-managed sources store the summary histogram WITHOUT a
    # _type key; that is the shape in the bundle for every such project.
    from wandb_migrate.runs import _server_trimmed_histogram as trimmed

    legacy = {"bins": [0.2, 0.5, 0.8], "values": [11, 16]}
    legacy_packed = {"packedBins": {"min": 0.0, "size": 0.5, "count": 2}, "values": [3, 4]}
    stripped = {"_type": "histogram", "values": None, "bins": None}
    assert trimmed(legacy, stripped)
    assert trimmed(legacy, {"_type": "histogram"})
    assert trimmed(legacy_packed, stripped)
    # an ordinary dict that merely has a values list is not a histogram
    assert not trimmed({"values": [1, 2], "label": "x"}, stripped)
    # a real difference between two full histograms still fails
    assert not trimmed(legacy, {"_type": "histogram", "values": [9], "bins": [0, 9]})


def test_event_points_equal_across_row_repacking() -> None:
    from wandb_migrate.runs import _event_points

    packed_early = [
        {"_timestamp": 1.0, "cpu": 5},
        {"_timestamp": 1.0, "mem": 7},
        {"_timestamp": 2.0, "cpu": 6, "mem": 8},
    ]
    packed_late = [
        {"_timestamp": 1.0, "cpu": 5, "mem": 7},
        {"_timestamp": 2.0, "cpu": 6},
        {"_timestamp": 2.0, "mem": 8},
    ]
    assert _event_points(packed_early) == _event_points(packed_late)
    # compacted reads densify rows with explicit nulls; those are absences
    densified = [
        {"_timestamp": 1.0, "cpu": 5, "mem": 7, "gpu": None},
        {"_timestamp": 2.0, "cpu": 6, "mem": 8, "gpu": None},
    ]
    assert _event_points(packed_early) == _event_points(densified)
    # a changed value is still a real difference
    changed = [{"_timestamp": 1.0, "cpu": 5, "mem": 7}, {"_timestamp": 2.0, "cpu": 6, "mem": 9}]
    assert _event_points(packed_early) != _event_points(changed)
