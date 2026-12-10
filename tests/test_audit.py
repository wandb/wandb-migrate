from __future__ import annotations

import json

from wandb_migrate.cli import main
from wandb_migrate.audit import audit_exact_parity


def test_audit_passes_when_run_and_artifact_reports_pass() -> None:
    audit = audit_exact_parity(
        run_report={"summary": {"ok": True, "runs_checked": 2, "runs_ok": 2}},
        artifact_report={
            "summary": {
                "ok": True,
                "artifacts_checked": 3,
                "artifacts_ok": 3,
            }
        },
    )

    assert audit["exact"] is True
    assert audit["summary"]["blocker_count"] == 0


def test_audit_reports_run_state_and_artifact_blockers() -> None:
    # Run verify no longer fails runs whose only divergence is an
    # unreplayable state, so its report is ok — the exact audit must still
    # surface those states as server-enforced blockers.
    audit = audit_exact_parity(
        run_report={
            "summary": {
                "ok": True,
                "runs_checked": 155,
                "runs_ok": 155,
                "runs_failed": 0,
                "failed_run_ids": [],
                "unsupported_state_mismatches": 12,
                "unsupported_state_run_ids": ["a", "b"],
            }
        },
        artifact_report={
            "summary": {
                "ok": False,
                "artifacts_checked": 121,
                "artifacts_ok": 88,
                "artifacts_failed": 33,
                "per_type": {
                    "wandb-history": {
                        "failed": 33,
                        "missing": 0,
                        "unsupported": 33,
                        "blockers": {
                            "reserved_internal_type": 33,
                            "target_artifact_mismatch": 33,
                        },
                    }
                },
            }
        },
    )

    assert audit["exact"] is False
    assert audit["summary"]["blocker_count"] == 2
    assert audit["summary"]["server_enforced_blocker_count"] == 2
    assert audit["summary"]["pipeline_actionable_blocker_count"] == 0
    assert audit["blockers"][0]["kind"] == "unsupported_run_state"
    assert audit["blockers"][0]["failed_run_ids"] == ["a", "b"]
    assert audit["blockers"][0]["remediation"]["status"] == "server_enforced"
    assert audit["blockers"][1]["artifact_type"] == "wandb-history"
    assert audit["blockers"][1]["remediation"]["status"] == "server_enforced"


def test_audit_splits_real_mismatches_from_unsupported_states() -> None:
    # A report with both genuine mismatches and unreplayable states yields
    # two distinct runs blockers with their own remediation classes.
    audit = audit_exact_parity(
        run_report={
            "summary": {
                "ok": False,
                "runs_checked": 3,
                "runs_ok": 1,
                "runs_failed": 2,
                "failed_run_ids": ["bad1", "bad2"],
                "unsupported_state_mismatches": 1,
                "unsupported_state_run_ids": ["crashed1"],
            }
        },
    )

    assert audit["exact"] is False
    assert audit["summary"]["blocker_count"] == 2
    kinds = {blocker["kind"]: blocker for blocker in audit["blockers"]}
    assert kinds["run_mismatch"]["failed_run_ids"] == ["bad1", "bad2"]
    assert kinds["run_mismatch"]["remediation"]["status"] == "pipeline_actionable"
    assert kinds["unsupported_run_state"]["failed_run_ids"] == ["crashed1"]
    assert kinds["unsupported_run_state"]["remediation"]["status"] == "server_enforced"


def test_audit_marks_unknown_mismatches_pipeline_actionable() -> None:
    audit = audit_exact_parity(
        run_report={
            "summary": {
                "ok": False,
                "runs_checked": 1,
                "runs_ok": 0,
                "runs_failed": 1,
                "failed_run_ids": ["r1"],
                "unsupported_state_mismatches": 0,
            }
        },
        artifact_report={"summary": {"ok": True, "artifacts_checked": 0, "artifacts_ok": 0}},
    )

    assert audit["summary"]["server_enforced_blocker_count"] == 0
    assert audit["summary"]["pipeline_actionable_blocker_count"] == 1
    assert audit["blockers"][0]["remediation"]["status"] == "pipeline_actionable"


def test_audit_supports_sweeps_only_bundle() -> None:
    # A bundle whose only verifier report covers a non-run surface must still
    # audit cleanly: absent reports stay None instead of failing the gate.
    passing = audit_exact_parity(
        sweeps_report={"summary": {"ok": True, "sweeps_checked": 4, "sweeps_ok": 4}}
    )
    assert passing["exact"] is True
    assert passing["summary"]["run_report_ok"] is None
    assert passing["summary"]["sweeps_ok"] == 4

    failing = audit_exact_parity(
        sweeps_report={
            "summary": {
                "ok": False,
                "sweeps_checked": 3,
                "sweeps_ok": 2,
                "sweeps_failed": 1,
                "failed_sweep_ids": ["swp1"],
            }
        }
    )
    assert failing["exact"] is False
    assert failing["blockers"][0]["surface"] == "sweeps"
    assert failing["blockers"][0]["kind"] == "sweep_mismatch"
    assert failing["blockers"][0]["failed_sweep_ids"] == ["swp1"]
    assert failing["blockers"][0]["remediation"]["status"] == "pipeline_actionable"


def test_audit_reports_lineage_blockers() -> None:
    passing = audit_exact_parity(
        lineage_report={"summary": {"ok": True, "runs_checked": 3, "runs_ok": 3}}
    )
    assert passing["exact"] is True
    assert passing["summary"]["lineage_report_ok"] is True
    assert passing["summary"]["lineage_runs_checked"] == 3

    failing = audit_exact_parity(
        run_report={"summary": {"ok": True, "runs_checked": 2, "runs_ok": 2}},
        lineage_report={
            "summary": {"ok": False, "runs_checked": 2, "runs_ok": 1, "runs_failed": 1},
            "runs": [
                {"id": "r1", "ok": True},
                {"id": "r2", "ok": False, "missing_used": ["target/project/dataset:v0"]},
            ],
        },
    )
    assert failing["exact"] is False
    assert failing["summary"]["lineage_report_ok"] is False
    assert failing["blockers"][0]["surface"] == "artifact_lineage"
    assert failing["blockers"][0]["kind"] == "lineage_edge_missing"
    assert failing["blockers"][0]["failed_run_ids"] == ["r2"]
    assert failing["blockers"][0]["remediation"]["status"] == "pipeline_actionable"


def test_audit_reports_report_blockers() -> None:
    passing = audit_exact_parity(
        reports_report={"summary": {"ok": True, "reports_checked": 2, "reports_ok": 2}}
    )
    assert passing["exact"] is True
    assert passing["summary"]["reports_report_ok"] is True
    assert passing["summary"]["reports_checked"] == 2

    failing = audit_exact_parity(
        run_report={"summary": {"ok": True, "runs_checked": 2, "runs_ok": 2}},
        reports_report={
            "summary": {
                "ok": False,
                "reports_checked": 2,
                "reports_ok": 1,
                "reports_failed": 1,
                "failed_report_ids": ["view-abc"],
            }
        },
    )
    assert failing["exact"] is False
    assert failing["summary"]["reports_report_ok"] is False
    assert failing["blockers"][0]["surface"] == "reports"
    assert failing["blockers"][0]["kind"] == "report_mismatch"
    assert failing["blockers"][0]["failed_report_ids"] == ["view-abc"]
    assert failing["blockers"][0]["remediation"]["status"] == "pipeline_actionable"


def test_audit_command_reads_default_report_verification(tmp_path, capsys) -> None:
    bundle = tmp_path / "bundle"
    target = bundle / "target"
    target.mkdir(parents=True)
    (target / "verification.json").write_text(
        json.dumps({"summary": {"ok": True, "runs_checked": 1, "runs_ok": 1}})
    )
    (target / "report_verification.json").write_text(
        json.dumps(
            {
                "summary": {
                    "ok": False,
                    "reports_checked": 1,
                    "reports_ok": 0,
                    "reports_failed": 1,
                    "failed_report_ids": ["view-1"],
                }
            }
        )
    )

    status = main(["audit", str(bundle)])
    printed = json.loads(capsys.readouterr().out)

    assert status == 1
    assert printed["exact"] is False
    assert printed["reports_failed"] == 1


def test_audit_command_reads_default_bundle_reports(tmp_path, capsys) -> None:
    bundle = tmp_path / "bundle"
    target = bundle / "target"
    target.mkdir(parents=True)
    (target / "verification.json").write_text(
        json.dumps({"summary": {"ok": True, "runs_checked": 1, "runs_ok": 1}})
    )
    (target / "artifact_verification.json").write_text(
        json.dumps({"summary": {"ok": True, "artifacts_checked": 1, "artifacts_ok": 1}})
    )
    out = target / "exact_audit.json"

    status = main(["audit", str(bundle), "--out", str(out)])
    printed = json.loads(capsys.readouterr().out)
    written = json.loads(out.read_text())

    assert status == 0
    assert printed["exact"] is True
    assert written["exact"] is True


def test_audit_command_reads_default_lineage_report(tmp_path, capsys) -> None:
    bundle = tmp_path / "bundle"
    target = bundle / "target"
    target.mkdir(parents=True)
    (target / "verification.json").write_text(
        json.dumps({"summary": {"ok": True, "runs_checked": 1, "runs_ok": 1}})
    )
    (target / "artifact_lineage_verification.json").write_text(
        json.dumps(
            {
                "summary": {"ok": False, "runs_checked": 1, "runs_ok": 0, "runs_failed": 1},
                "runs": [{"id": "r1", "ok": False}],
            }
        )
    )

    status = main(["audit", str(bundle)])
    printed = json.loads(capsys.readouterr().out)

    assert status == 1
    assert printed["exact"] is False
    assert printed["lineage_runs_failed"] == 1


def test_audit_blocks_on_unfinished_native_history_import() -> None:
    ledger = {
        "imports": {
            "a": {"mode": "NATIVE", "state": "SUCCEEDED", "target_run_id": "ok1"},
            "b": {"mode": "SDK", "state": "INTENT", "target_run_id": "sdk1"},
            "c": {
                "mode": "NATIVE",
                "state": "FAILED",
                "target_run_id": "bad1",
                "error_code": "snapshot_mismatch",
                "error_message": "partition 0000.parquet row count 19 != KeysInfo 20",
            },
            "d": {"mode": "NATIVE", "state": "STAGING", "target_run_id": "stuck1"},
        }
    }
    audit = audit_exact_parity(
        run_report={"summary": {"ok": True, "runs_checked": 4, "runs_ok": 4}},
        native_history_ledger=ledger,
    )

    assert audit["exact"] is False
    [blocker] = audit["blockers"]
    assert blocker["kind"] == "native_history_import_unfinished"
    assert blocker["count"] == 2
    assert blocker["remediation"]["status"] == "pipeline_actionable"
    by_run = {entry["run"]: entry for entry in blocker["imports"]}
    assert by_run["bad1"]["error_code"] == "snapshot_mismatch"
    assert "row count 19" in by_run["bad1"]["error_message"]
    assert by_run["stuck1"]["state"] == "STAGING"
    assert "ok1" not in by_run and "sdk1" not in by_run


def test_audit_passes_when_every_native_import_succeeded() -> None:
    audit = audit_exact_parity(
        run_report={"summary": {"ok": True, "runs_checked": 1, "runs_ok": 1}},
        native_history_ledger={
            "imports": {"a": {"mode": "NATIVE", "state": "SUCCEEDED", "target_run_id": "ok1"}}
        },
    )
    assert audit["exact"] is True


def test_audit_command_reads_native_history_ledger(tmp_path, capsys) -> None:
    bundle = tmp_path / "bundle"
    target = bundle / "target"
    target.mkdir(parents=True)
    (target / "verification.json").write_text(
        json.dumps({"summary": {"ok": True, "runs_checked": 1, "runs_ok": 1}})
    )
    (target / "native_history_imports.json").write_text(
        json.dumps(
            {
                "imports": {
                    "x": {
                        "mode": "NATIVE",
                        "state": "FAILED",
                        "target_run_id": "r1",
                        "error_code": "footer_mismatch",
                    }
                }
            }
        )
    )

    status = main(["audit", str(bundle)])
    printed = json.loads(capsys.readouterr().out)

    assert status == 1
    assert printed["exact"] is False
    assert printed["native_history_imports_unfinished"] == 1
    assert printed["pipeline_actionable_blocker_count"] == 1


def test_audit_ignores_native_jobs_outside_active_mappings() -> None:
    # A failed job repaired under a fresh id, and a job for a different
    # target project, must not block the audit.
    ledger = {
        "imports": {
            "team/project:train": {
                "mode": "NATIVE",
                "state": "FAILED",
                "target_project": "team/project",
                "target_run_id": "train",
            },
            "team/other:train": {
                "mode": "NATIVE",
                "state": "FAILED",
                "target_project": "team/other",
                "target_run_id": "train",
            },
            "team/project:train-r1": {
                "mode": "NATIVE",
                "state": "SUCCEEDED",
                "target_project": "team/project",
                "target_run_id": "train-r1",
            },
        }
    }
    audit = audit_exact_parity(
        run_report={"summary": {"ok": True}},
        native_history_ledger=ledger,
        active_run_ids={"train-r1"},
        target_projects={"team/project"},
    )
    assert not any(
        blocker["kind"] == "native_history_import_unfinished"
        for blocker in audit["blockers"]
    )


def test_audit_reports_unfinished_native_job_for_active_mapping() -> None:
    ledger = {
        "imports": {
            "team/project:train": {
                "mode": "NATIVE",
                "state": "FAILED",
                "target_project": "team/project",
                "target_run_id": "train",
            }
        }
    }
    audit = audit_exact_parity(
        run_report={"summary": {"ok": True}},
        native_history_ledger=ledger,
        active_run_ids={"train"},
        target_projects={"team/project"},
    )
    assert any(
        blocker["kind"] == "native_history_import_unfinished"
        for blocker in audit["blockers"]
    )
