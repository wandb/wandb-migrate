from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from wandb_migrate.models import utc_now_iso


CRASHED_RUN_STATE_REMEDIATION = {
    "status": "server_enforced",
    "reason": "W&B does not expose a confirmed current-credential path to set public run state crashed.",
    "tested_paths": [
        "SDK finish exit codes",
        "upsertBucket(state=crashed)",
        "updateRunState(..., state=crashed)",
        "direct filestream close payloads",
    ],
    "required_capability": "W&B admin/internal support for crashed run state replay or server-side project clone/move access.",
}

SYSTEM_HISTORY_REMEDIATION = {
    "status": "server_enforced",
    "reason": "Existing system-managed wandb-history sequences cannot be deleted or replaced through confirmed current-credential APIs.",
    "tested_paths": [
        "artifact.delete()",
        "artifact.collection.delete()",
        "run.delete(delete_artifacts=True)",
        "importer replay over existing generated history",
    ],
    "required_capability": "Clean target replay before generated history exists, or W&B admin/internal support for system history replacement.",
}



# Exit code for "every migratable surface verified; only server-enforced
# platform limitations remain" (for example crashed-state runs). Distinct
# from 1 so automation can tell a complete migration from a broken one
# without parsing log text; 2 stays reserved for usage/credential errors.
EXIT_SERVER_ENFORCED_ONLY = 3

VERDICT_EXACT = "exact"
VERDICT_SERVER_ENFORCED_ONLY = "server_enforced_only"
VERDICT_ACTIONABLE = "actionable"


def audit_verdict(exact: bool, pipeline_actionable_count: int, server_enforced_count: int) -> str:
    if exact:
        return VERDICT_EXACT
    if pipeline_actionable_count == 0 and server_enforced_count > 0:
        return VERDICT_SERVER_ENFORCED_ONLY
    return VERDICT_ACTIONABLE


def audit_exit_code(audit: dict) -> int:
    """0 exact parity, 3 server-enforced limitations only, 1 anything actionable."""
    summary = audit.get("summary") or {}
    verdict = summary.get("verdict") or audit_verdict(
        bool(audit.get("exact")),
        int(summary.get("pipeline_actionable_blocker_count") or 0),
        int(summary.get("server_enforced_blocker_count") or 0),
    )
    if verdict == VERDICT_EXACT:
        return 0
    if verdict == VERDICT_SERVER_ENFORCED_ONLY:
        return EXIT_SERVER_ENFORCED_ONLY
    return 1

def audit_exact_parity(
    *,
    run_report: dict[str, Any] | None = None,
    artifact_report: dict[str, Any] | None = None,
    lineage_report: dict[str, Any] | None = None,
    reports_report: dict[str, Any] | None = None,
    sweeps_report: dict[str, Any] | None = None,
    native_history_ledger: dict[str, Any] | None = None,
    active_run_ids: set[str] | None = None,
    target_projects: set[str] | None = None,
) -> dict[str, Any]:
    run_summary = (run_report or {}).get("summary") or {}
    artifact_summary = (artifact_report or {}).get("summary") or {}
    lineage_summary = (lineage_report or {}).get("summary") or {}
    reports_summary = (reports_report or {}).get("summary") or {}
    sweeps_summary = (sweeps_report or {}).get("summary") or {}
    blockers = []

    # A scoped verify covers a selection, not the project. Its report proves
    # nothing about the surfaces it did not look at, so it can never stand in
    # as the project-wide gate — an ok:true from a one-artifact or
    # one-partition pass would otherwise read here as full parity.
    for surface, summary in (
        ("runs", run_summary),
        ("artifacts", artifact_summary),
        ("lineage", lineage_summary),
        ("reports", reports_summary),
        ("sweeps", sweeps_summary),
    ):
        if summary.get("scoped"):
            blockers.append(
                {
                    "surface": surface,
                    "kind": "scoped_report_not_project_wide",
                    "count": 1,
                    "detail": (
                        f"the {surface} report was produced by a scoped verify pass; "
                        "re-run the unscoped verify for this surface before auditing"
                    ),
                }
            )

    if run_report is not None:
        if not run_summary.get("ok"):
            failed_ids = list(run_summary.get("failed_run_ids") or [])
            blockers.append(
                {
                    "surface": "runs",
                    "kind": "run_mismatch",
                    "count": int(run_summary.get("runs_failed") or len(failed_ids)),
                    "unsupported_count": 0,
                    "failed_run_ids": failed_ids,
                }
            )
        # Run verify reports unreplayable states (crashed) as unsupported
        # without failing its own gate; exact parity is stricter — the state
        # field genuinely differs on the target — so they stay blockers here
        # even when the run report is ok.
        unsupported_count = int(run_summary.get("unsupported_state_mismatches") or 0)
        if unsupported_count:
            blockers.append(
                {
                    "surface": "runs",
                    "kind": "unsupported_run_state",
                    "count": unsupported_count,
                    "unsupported_count": unsupported_count,
                    "failed_run_ids": list(
                        run_summary.get("unsupported_state_run_ids") or []
                    ),
                }
            )

    if artifact_report is not None:
        # Same shape as unsupported run states: verify-artifacts does not fail
        # its own gate for an instance-local reference, because the target
        # manifest genuinely matches the bundle. Exact parity is stricter --
        # the ref still names a source-instance artifact id or a path on the
        # machine that logged it, so the target entry does not resolve.
        instance_local = int(artifact_summary.get("instance_local_reference_artifacts") or 0)
        if instance_local:
            blockers.append(
                {
                    "surface": "artifacts",
                    "kind": "instance_local_reference",
                    "count": instance_local,
                    "unsupported_count": instance_local,
                    "failed_artifact_refs": list(
                        artifact_summary.get("instance_local_reference_refs") or []
                    ),
                }
            )

    if artifact_report is not None and not artifact_summary.get("ok"):
        per_type = artifact_summary.get("per_type") or {}
        for type_name, type_summary in sorted(per_type.items()):
            failed = int(type_summary.get("failed") or 0)
            if not failed:
                continue
            blockers.append(
                {
                    "surface": "artifacts",
                    "kind": "artifact_mismatch",
                    "artifact_type": type_name,
                    "count": failed,
                    "missing": int(type_summary.get("missing") or 0),
                    "unsupported": int(type_summary.get("unsupported") or 0),
                    "blockers": dict(sorted((type_summary.get("blockers") or {}).items())),
                }
            )

    if lineage_report is not None and not lineage_summary.get("ok"):
        failed_ids = [
            run.get("id")
            for run in (lineage_report or {}).get("runs") or []
            if not run.get("ok")
        ]
        blockers.append(
            {
                "surface": "artifact_lineage",
                "kind": "lineage_edge_missing",
                "count": int(lineage_summary.get("runs_failed") or len(failed_ids)),
                "failed_run_ids": failed_ids[:100],
            }
        )

    if reports_report is not None and not reports_summary.get("ok"):
        failed_ids = list(reports_summary.get("failed_report_ids") or [])
        blockers.append(
            {
                "surface": "reports",
                "kind": "report_mismatch",
                "count": int(reports_summary.get("reports_failed") or len(failed_ids)),
                "failed_report_ids": failed_ids,
            }
        )

    if sweeps_report is not None and not sweeps_summary.get("ok"):
        failed_ids = list(sweeps_summary.get("failed_sweep_ids") or [])
        blockers.append(
            {
                "surface": "sweeps",
                "kind": "sweep_mismatch",
                "count": int(sweeps_summary.get("sweeps_failed") or len(failed_ids)),
                "failed_sweep_ids": failed_ids,
            }
        )

    # A native (direct-copy) import that never reached SUCCEEDED left the
    # destination run with a reserved identity and no history. The run
    # verifier reads history back and will fail the row count, but the
    # server's error code says why, so surface it here.
    unfinished = [
        {
            "run": entry.get("target_run_id") or identity,
            "state": entry.get("state"),
            "error_code": entry.get("error_code"),
            "error_message": entry.get("error_message"),
        }
        for identity, entry in ((native_history_ledger or {}).get("imports") or {}).items()
        if entry.get("mode") == "NATIVE"
        and entry.get("state") != "SUCCEEDED"
        # Historical jobs stay in the ledger for diagnosis; only jobs whose
        # destination is the run currently mapped for this bundle's target
        # gate the audit. A failed job repaired under a fresh id must not
        # block once its replacement verifies.
        and (
            active_run_ids is None
            or (entry.get("target_run_id") or identity) in active_run_ids
        )
        and (
            target_projects is None
            or entry.get("target_project") in target_projects
        )
    ]
    if unfinished:
        blockers.append(
            {
                "surface": "runs",
                "kind": "native_history_import_unfinished",
                "count": len(unfinished),
                "imports": unfinished[:100],
            }
        )

    blockers = [_classify_blocker(blocker) for blocker in blockers]
    exact = not blockers
    server_enforced_count = sum(
        blocker.get("remediation", {}).get("status") == "server_enforced"
        for blocker in blockers
    )
    pipeline_actionable_count = sum(
        blocker.get("remediation", {}).get("status") == "pipeline_actionable"
        for blocker in blockers
    )
    return {
        "generated_at": utc_now_iso(),
        "surface": "exact-parity",
        "exact": exact,
        "source": _first_present(
            "source", run_report, artifact_report, reports_report, sweeps_report
        ),
        "target": _first_present(
            "target", run_report, artifact_report, reports_report, sweeps_report
        ),
        "summary": {
            "exact": exact,
            "run_report_ok": bool(run_summary.get("ok")) if run_report is not None else None,
            "artifact_report_ok": bool(artifact_summary.get("ok")) if artifact_report is not None else None,
            "lineage_report_ok": bool(lineage_summary.get("ok")) if lineage_report is not None else None,
            "reports_report_ok": bool(reports_summary.get("ok")) if reports_report is not None else None,
            "sweeps_report_ok": bool(sweeps_summary.get("ok")) if sweeps_report is not None else None,
            "runs_checked": int(run_summary.get("runs_checked") or 0),
            "runs_ok": int(run_summary.get("runs_ok") or 0),
            "runs_failed": int(run_summary.get("runs_failed") or 0),
            "artifacts_checked": int(artifact_summary.get("artifacts_checked") or 0),
            "artifacts_ok": int(artifact_summary.get("artifacts_ok") or 0),
            "artifacts_failed": int(artifact_summary.get("artifacts_failed") or 0),
            "lineage_runs_checked": int(lineage_summary.get("runs_checked") or 0),
            "lineage_runs_ok": int(lineage_summary.get("runs_ok") or 0),
            "lineage_runs_failed": int(lineage_summary.get("runs_failed") or 0),
            "reports_checked": int(reports_summary.get("reports_checked") or 0),
            "reports_ok": int(reports_summary.get("reports_ok") or 0),
            "reports_failed": int(reports_summary.get("reports_failed") or 0),
            "sweeps_checked": int(sweeps_summary.get("sweeps_checked") or 0),
            "sweeps_ok": int(sweeps_summary.get("sweeps_ok") or 0),
            "sweeps_failed": int(sweeps_summary.get("sweeps_failed") or 0),
            "native_history_imports_unfinished": len(unfinished),
            "blocker_count": len(blockers),
            "server_enforced_blocker_count": server_enforced_count,
            "pipeline_actionable_blocker_count": pipeline_actionable_count,
            "verdict": audit_verdict(exact, pipeline_actionable_count, server_enforced_count),
        },
        "blockers": blockers,
    }


def _first_present(key: str, *reports: dict[str, Any] | None) -> Any:
    for report in reports:
        if report and report.get(key):
            return report.get(key)
    return None


SCOPED_REPORT_REMEDIATION = {
    "status": "pipeline_actionable",
    "reason": "A scoped verify pass covers only its selection, so its report cannot stand as project-wide parity evidence.",
    "required_capability": "Re-run the unscoped verify for this surface (no --run-id/--run-ids-file/--artifact-ref/--artifact-type) and re-audit.",
}


INSTANCE_LOCAL_REFERENCE_REMEDIATION = {
    "status": "server_enforced",
    "reason": "An artifact reference entry names a source-instance artifact id (wandb-artifact://) or a path on the machine that logged it (file://); neither identifier exists on the target instance, and resolving one would mean looking a source-chosen id up under target credentials.",
    "required_capability": "Cross-instance rewriting of artifact reference targets, or re-logging the referenced content as a file-backed artifact on the source before migrating.",
}


def _classify_blocker(blocker: dict[str, Any]) -> dict[str, Any]:
    classified = dict(blocker)
    if blocker.get("kind") == "instance_local_reference":
        classified["remediation"] = dict(INSTANCE_LOCAL_REFERENCE_REMEDIATION)
        return classified

    if blocker.get("kind") == "scoped_report_not_project_wide":
        classified["remediation"] = dict(SCOPED_REPORT_REMEDIATION)
        return classified

    if (
        blocker.get("surface") == "runs"
        and blocker.get("kind") == "unsupported_run_state"
        and int(blocker.get("unsupported_count") or 0) > 0
    ):
        classified["remediation"] = dict(CRASHED_RUN_STATE_REMEDIATION)
        return classified

    if (
        blocker.get("surface") == "artifacts"
        and blocker.get("artifact_type") == "wandb-history"
        and int(blocker.get("count") or 0) > 0
    ):
        classified["remediation"] = dict(SYSTEM_HISTORY_REMEDIATION)
        return classified

    classified["remediation"] = {
        "status": "pipeline_actionable",
        "reason": "No server-enforced blocker classification is known for this verifier failure.",
        "required_capability": "Extend deterministic export, import, or verify logic for this surface.",
    }
    return classified


def audit_exact_parity_files(
    *,
    bundle_root: Path,
    run_report_path: Path | None = None,
    artifact_report_path: Path | None = None,
    lineage_report_path: Path | None = None,
    reports_report_path: Path | None = None,
    sweeps_report_path: Path | None = None,
    out: Path | None = None,
) -> dict[str, Any]:
    run_report_path = run_report_path or bundle_root / "target" / "verification.json"
    artifact_report_path = artifact_report_path or bundle_root / "target" / "artifact_verification.json"
    lineage_report_path = (
        lineage_report_path or bundle_root / "target" / "artifact_lineage_verification.json"
    )
    reports_report_path = reports_report_path or bundle_root / "target" / "report_verification.json"
    sweeps_report_path = sweeps_report_path or bundle_root / "target" / "sweep_verification.json"
    run_report = _read_json(run_report_path) if run_report_path.exists() else None
    artifact_report = _read_json(artifact_report_path) if artifact_report_path.exists() else None
    lineage_report = _read_json(lineage_report_path) if lineage_report_path.exists() else None
    reports_report = _read_json(reports_report_path) if reports_report_path.exists() else None
    sweeps_report = _read_json(sweeps_report_path) if sweeps_report_path.exists() else None
    ledger_path = bundle_root / "target" / "native_history_imports.json"
    native_history_ledger = _read_json(ledger_path) if ledger_path.exists() else None
    mapping_path = bundle_root / "target" / "mapping.json"
    mapping = _read_json(mapping_path) if mapping_path.exists() else {}
    run_mappings = list((mapping.get("runs") or {}).values())
    active_run_ids = {
        m.get("target_id") for m in run_mappings if m.get("target_id")
    } or None
    target_projects = {
        m.get("target_project") for m in run_mappings if m.get("target_project")
    } or None
    audit = audit_exact_parity(
        run_report=run_report,
        artifact_report=artifact_report,
        lineage_report=lineage_report,
        reports_report=reports_report,
        sweeps_report=sweeps_report,
        native_history_ledger=native_history_ledger,
        active_run_ids=active_run_ids,
        target_projects=target_projects,
    )
    if out:
        _write_json(out, audit)
    return audit


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
