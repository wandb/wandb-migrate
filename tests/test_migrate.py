"""Tests for the one-step ``migrate`` command and its orchestrator.

Every stage class the orchestrator dispatches to is replaced with a fake
that records the call — including the WANDB_BASE_URL / WANDB_API_KEY pair
visible in the environment *at call time*, which is how the credential-swap
contract is asserted — and simulates the bundle files the real stage would
write (index files for surface detection, partition plans, verify reports).
The partition files, verify reports, and the proof/skip logic built on them
are exercised for real; only the network-touching stage classes are faked.
"""

from __future__ import annotations

import json
import os
import pickle
import re
import signal
import time
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import pytest

import wandb_migrate.migrate as migrate
from wandb_migrate.cli import main
from wandb_migrate.migrate import (
    BundleSurfaces,
    MigrateOptions,
    MigrateOrchestrator,
    read_bundle_surfaces,
    stage_timing_summary,
)
from wandb_migrate.partitions import run_ids_digest

SRC_ENV = ("https://source.example.com", "src-key")
DST_ENV = ("https://target.example.com", "dst-key")


@pytest.fixture(autouse=True)
def _migrate_env(monkeypatch):
    """migrate reads a dedicated four-variable set, never the plain pair."""
    monkeypatch.setenv("WANDB_SRC_BASE_URL", SRC_ENV[0])
    monkeypatch.setenv("WANDB_SRC_API_KEY", SRC_ENV[1])
    monkeypatch.setenv("WANDB_DST_BASE_URL", DST_ENV[0])
    monkeypatch.setenv("WANDB_DST_API_KEY", DST_ENV[1])
    monkeypatch.delenv("WANDB_BASE_URL", raising=False)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)


class FakeStages:
    """Installs a recording fake for every stage class migrate dispatches to."""

    def __init__(
        self,
        monkeypatch,
        *,
        runs: int = 2,
        artifacts: int = 1,
        reports: int = 1,
        sweeps: int = 1,
        raise_in: dict | None = None,
        run_export_failed_ids: tuple[str, ...] = (),
        run_import_failed_ids: tuple[str, ...] = (),
        artifact_import_failed_refs: tuple[str, ...] = (),
        verify_runs_failed_ids: tuple[str, ...] = (),
        verify_sweeps_failed_ids: tuple[str, ...] = (),
        audit_exact: bool = True,
        audit_blockers: list | None = None,
    ) -> None:
        self.calls: list[dict] = []
        self.runs = runs
        self.artifacts = artifacts
        self.reports = reports
        self.sweeps = sweeps
        self.raise_in = raise_in or {}
        self.run_export_failed_ids = run_export_failed_ids
        self.run_import_failed_ids = run_import_failed_ids
        self.artifact_import_failed_refs = artifact_import_failed_refs
        self.verify_runs_failed_ids = set(verify_runs_failed_ids)
        self.verify_sweeps_failed_ids = verify_sweeps_failed_ids
        self.audit_exact = audit_exact
        self.audit_blockers = audit_blockers or []
        self._install(monkeypatch)

    # -- recording ----------------------------------------------------------

    def _record(self, stage: str, **kwargs) -> None:
        self.calls.append(
            {
                "stage": stage,
                "base_url": os.environ.get("WANDB_BASE_URL"),
                "api_key": os.environ.get("WANDB_API_KEY"),
                "kwargs": kwargs,
            }
        )
        error = self.raise_in.get(stage)
        if error is not None:
            raise error

    def stages(self) -> list[str]:
        return [call["stage"] for call in self.calls]

    def calls_for(self, stage: str) -> list[dict]:
        return [call for call in self.calls if call["stage"] == stage]

    # -- fakes ----------------------------------------------------------------

    def _install(self, monkeypatch) -> None:
        harness = self

        def _write_index(path: Path, ids: list[str]) -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                "".join(json.dumps({"id": item}) + "\n" for item in ids),
                encoding="utf-8",
            )

        class FakeRunExporter:
            def __init__(self):
                self.errors: list[dict] = []

            def export(self, *, spec, bundle_root, options):
                harness._record(
                    "export-runs", spec=spec, bundle_root=bundle_root, options=options
                )
                selected = options.run_ids or ()
                failed = [
                    run_id
                    for run_id in harness.run_export_failed_ids
                    if not selected or run_id in selected
                ]
                self.errors = [{"id": run_id} for run_id in failed]
                index = bundle_root / "runs" / "index.jsonl"
                if options.run_ids:
                    existing: list[str] = []
                    if index.exists():
                        existing = [
                            json.loads(line)["id"]
                            for line in index.read_text().splitlines()
                            if line.strip()
                        ]
                    merged = existing + [
                        run_id
                        for run_id in options.run_ids
                        if run_id not in existing and run_id not in failed
                    ]
                    _write_index(index, merged)
                else:
                    _write_index(
                        index,
                        [
                            f"run-{i}"
                            for i in range(1, harness.runs + 1)
                            if f"run-{i}" not in failed
                        ],
                    )
                return bundle_root

        class FakeArtifactExporter:
            def export(self, *, spec, bundle_root, options):
                harness._record(
                    "export-artifacts",
                    spec=spec,
                    bundle_root=bundle_root,
                    options=options,
                )
                _write_index(
                    bundle_root / "artifacts" / "index.jsonl",
                    [f"artifact-{i}" for i in range(1, harness.artifacts + 1)],
                )
                return bundle_root

        class FakeReportExporter:
            def export(self, *, spec, bundle_root, options):
                harness._record(
                    "export-reports",
                    spec=spec,
                    bundle_root=bundle_root,
                    options=options,
                )
                _write_index(
                    bundle_root / "reports" / "reports.jsonl",
                    [f"report-{i}" for i in range(1, harness.reports + 1)],
                )
                return bundle_root

        class FakeSweepExporter:
            def export(self, *, spec, bundle_root, options):
                harness._record(
                    "export-sweeps",
                    spec=spec,
                    bundle_root=bundle_root,
                    options=options,
                )
                _write_index(
                    bundle_root / "sweeps" / "index.jsonl",
                    [f"sweep-{i}" for i in range(1, harness.sweeps + 1)],
                )
                return bundle_root

        class FakeRunImporter:
            def __init__(self):
                self.errors: list[dict] = []

            def import_bundle(self, **kwargs):
                harness._record("import-runs", **kwargs)
                selected = kwargs.get("strict_run_ids") or ()
                failed = [
                    run_id
                    for run_id in harness.run_import_failed_ids
                    if not selected or run_id in selected
                ]
                self.errors = [
                    {"id": run_id, "destructive_repair_required": True}
                    for run_id in failed
                ]
                return kwargs["bundle_root"] / "target" / "mapping.json"

        class FakeArtifactImporter:
            def __init__(self):
                self.errors: list[dict] = []

            def import_bundle(self, **kwargs):
                harness._record("import-artifacts", **kwargs)
                self.errors = [
                    {"source_ref": ref, "error": "CommError"}
                    for ref in harness.artifact_import_failed_refs
                ]
                return kwargs["bundle_root"] / "target" / "artifact_mapping.json"

        class FakeLineageImporter:
            def import_bundle(self, **kwargs):
                harness._record("import-lineage", **kwargs)
                return {"summary": {"ok": True}}

        class FakeReportImporter:
            def import_bundle(self, **kwargs):
                harness._record("import-reports", **kwargs)
                return kwargs["bundle_root"] / "target" / "report_mapping.json"

        class FakeSweepImporter:
            def import_bundle(self, **kwargs):
                harness._record("import-sweeps", **kwargs)
                return kwargs["bundle_root"] / "target" / "sweep_mapping.json"

        class FakeRunVerifier:
            def verify(self, **kwargs):
                harness._record("verify-runs", **kwargs)
                strict = tuple(kwargs.get("strict_run_ids") or ())
                if strict:
                    ids = list(strict)
                else:
                    index = kwargs["bundle_root"] / "runs" / "index.jsonl"
                    ids = [
                        json.loads(line)["id"]
                        for line in index.read_text().splitlines()
                        if line.strip()
                    ] if index.exists() else []
                failed = [
                    run_id for run_id in ids if run_id in harness.verify_runs_failed_ids
                ]
                inputs = migrate.run_verification_inputs(
                    kwargs["bundle_root"], kwargs["target"], ids
                )
                report = {
                    "surface": "runs",
                    "source": {
                        "entity": "acme",
                        "project": "widgets",
                        "path": "acme/widgets",
                    },
                    "target": {
                        "entity": "beta",
                        "project": "widgets-copy",
                        "path": "beta/widgets-copy",
                    },
                    "summary": {
                        "ok": not failed,
                        "failed_run_ids": failed,
                        "runs_checked": len(ids),
                        "runs_selected": len(ids),
                        "runs_ok": len(ids) - len(failed),
                        "runs_failed": len(failed),
                    },
                    "runs": [
                        {
                            "id": run_id,
                            **inputs[run_id],
                            "ok": run_id not in failed,
                            "mismatches": []
                            if run_id not in failed
                            else ["simulated mismatch"],
                        }
                        for run_id in ids
                    ],
                }
                if strict:
                    report["summary"]["scoped"] = True
                out = kwargs.get("out") or (
                    kwargs["bundle_root"] / "target" / "verification.json"
                )
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(report), encoding="utf-8")
                return report

        class FakeArtifactVerifier:
            def verify(self, **kwargs):
                harness._record("verify-artifacts", **kwargs)
                return {"summary": {"ok": True}}

        class FakeLineageVerifier:
            def verify(self, **kwargs):
                harness._record("verify-lineage", **kwargs)
                return {"summary": {"ok": True}}

        class FakeReportVerifier:
            def verify(self, **kwargs):
                harness._record("verify-reports", **kwargs)
                return {"summary": {"ok": True, "failed_report_ids": []}}

        class FakeSweepVerifier:
            def verify(self, **kwargs):
                harness._record("verify-sweeps", **kwargs)
                failed = list(harness.verify_sweeps_failed_ids)
                return {"summary": {"ok": not failed, "failed_sweep_ids": failed}}

        class FakeRepairer:
            def repair(self, **kwargs):
                harness._record("repair-run-states", **kwargs)
                return {"summary": {"ok": True}}

        class FakePlanner:
            def plan(self, *, source, out_dir, options):
                harness._record(
                    "plan-run-partitions",
                    source=source,
                    out_dir=out_dir,
                    options=options,
                )
                ids = [f"run-{i}" for i in range(1, harness.runs + 1)]
                size = options.partition_size
                chunks = [ids[i : i + size] for i in range(0, len(ids), size)]
                out_dir.mkdir(parents=True, exist_ok=True)
                partitions = []
                for number, chunk in enumerate(chunks, start=1):
                    name = f"partition_{number:03d}.txt"
                    (out_dir / name).write_text(
                        "".join(f"{run_id}\n" for run_id in chunk), encoding="utf-8"
                    )
                    partitions.append(
                        {
                            "file": name,
                            "runs": len(chunk),
                            "run_ids_sha256": run_ids_digest(chunk),
                        }
                    )
                manifest = {
                    "source": {"entity": source.entity, "project": source.project},
                    "partition_size": size,
                    "partition_count": len(chunks),
                    "total_runs": len(ids),
                    "partitions": partitions,
                }
                (out_dir / "partitions.json").write_text(
                    json.dumps(manifest), encoding="utf-8"
                )
                return out_dir / "partitions.json"

        def fake_prune(bundle_root, **kwargs):
            harness._record("prune-runs", bundle_root=bundle_root, **kwargs)
            return {
                "pruned_runs": len(kwargs.get("strict_run_ids") or ()),
                "freed_bytes": 123,
            }

        def fake_audit(**kwargs):
            harness._record("audit", **kwargs)
            return {
                "exact": harness.audit_exact,
                "summary": {"exact": harness.audit_exact},
                "blockers": harness.audit_blockers,
            }

        patches = {
            "RunBundleExporter": FakeRunExporter,
            "ArtifactBundleExporter": FakeArtifactExporter,
            "ReportBundleExporter": FakeReportExporter,
            "SweepBundleExporter": FakeSweepExporter,
            "RunBundleImporter": FakeRunImporter,
            "ArtifactBundleImporter": FakeArtifactImporter,
            "ArtifactLineageImporter": FakeLineageImporter,
            "ReportBundleImporter": FakeReportImporter,
            "SweepBundleImporter": FakeSweepImporter,
            "RunParityVerifier": FakeRunVerifier,
            "ArtifactParityVerifier": FakeArtifactVerifier,
            "ArtifactLineageVerifier": FakeLineageVerifier,
            "ReportParityVerifier": FakeReportVerifier,
            "SweepParityVerifier": FakeSweepVerifier,
            "RunStateRepairer": FakeRepairer,
            "RunPartitionPlanner": FakePlanner,
            "prune_run_payloads": fake_prune,
            "audit_exact_parity_files": fake_audit,
        }
        for name, value in patches.items():
            monkeypatch.setattr(f"wandb_migrate.migrate.{name}", value)


def _options(tmp_path: Path, **overrides) -> MigrateOptions:
    values = {
        "source": "acme/widgets",
        "target": "beta/widgets-copy",
        "bundle": tmp_path / "bundle",
        "verify": True,
    }
    values.update(overrides)
    return MigrateOptions(**values)


def _write_partition_plan(
    options: MigrateOptions,
    files: dict[str, str],
    *,
    entries: list[dict] | None = None,
    **updates,
) -> Path:
    plan_dir = options.bundle / "run_partitions"
    plan_dir.mkdir(parents=True)
    for name, contents in files.items():
        (plan_dir / name).write_text(contents)
    entries = entries or [
        {
            "file": name,
            "runs": len(contents.splitlines()),
            "run_ids_sha256": run_ids_digest(tuple(contents.splitlines())),
        }
        for name, contents in files.items()
    ]
    manifest = {
        "source": {"entity": "acme", "project": "widgets"},
        "partition_size": 2,
        "partition_count": len(entries),
        "total_runs": sum(entry["runs"] for entry in entries),
        "partitions": entries,
    }
    manifest.update(updates)
    (plan_dir / "partitions.json").write_text(json.dumps(manifest))
    return plan_dir


def _run(options: MigrateOptions) -> int:
    return MigrateOrchestrator(options).run()


# ---------------------------------------------------------------------------
# Unpartitioned flow.
# ---------------------------------------------------------------------------


def test_full_project_runs_canonical_stage_order(monkeypatch, tmp_path) -> None:
    stages = FakeStages(monkeypatch)

    status = _run(_options(tmp_path, verify=True))

    assert status == 0
    assert stages.stages() == [
        "export-runs",
        "export-artifacts",
        "export-reports",
        "export-sweeps",
        "import-sweeps",  # first pass: create sweeps
        "import-runs",
        "import-artifacts",
        "import-lineage",
        "import-reports",
        "import-sweeps",  # second pass: finalize sweep states
        "repair-run-states",
        "verify-runs",
        "verify-artifacts",
        "verify-lineage",
        "verify-reports",
        "verify-sweeps",
        "audit",
    ]


def test_migrate_skips_verification_by_default_and_prints_instructions(
    monkeypatch, tmp_path, capsys
) -> None:
    stages = FakeStages(monkeypatch)

    status = _run(_options(tmp_path, verify=False))

    assert status == 0
    assert stages.stages() == [
        "export-runs",
        "export-artifacts",
        "export-reports",
        "export-sweeps",
        "import-sweeps",
        "import-runs",
        "import-artifacts",
        "import-lineage",
        "import-reports",
        "import-sweeps",
        "repair-run-states",
    ]
    err = capsys.readouterr().err
    assert "verification skipped" in err
    assert f"wandb-migrate verify-project {tmp_path / 'bundle'}\n" in err


def test_migrate_skips_verification_and_suggests_include_comments(
    monkeypatch, tmp_path, capsys
) -> None:
    FakeStages(monkeypatch)

    status = _run(_options(tmp_path, verify=False, include_comments=True))

    assert status == 0
    err = capsys.readouterr().err
    assert "verification skipped" in err
    assert (
        f"wandb-migrate verify-project {tmp_path / 'bundle'} --include-comments"
        in err
    )


def test_migrate_skips_verification_and_suggests_concurrency(
    monkeypatch, tmp_path, capsys
) -> None:
    FakeStages(monkeypatch)

    status = _run(_options(tmp_path, verify=False, concurrency=3))

    assert status == 0
    err = capsys.readouterr().err
    assert "verification skipped" in err
    assert f"wandb-migrate verify-project {tmp_path / 'bundle'} --concurrency 3" in err


def test_stage_credentials_follow_the_source_target_split(
    monkeypatch, tmp_path
) -> None:
    stages = FakeStages(monkeypatch)

    status = _run(_options(tmp_path))

    assert status == 0
    for call in stages.calls:
        if call["stage"].startswith("export-") or call["stage"] == "plan-run-partitions":
            assert (call["base_url"], call["api_key"]) == SRC_ENV, call["stage"]
        elif call["stage"] in ("prune-runs", "audit"):
            # Local-only stages run without any credentials in scope.
            assert call["base_url"] is None and call["api_key"] is None, call["stage"]
        else:
            assert (call["base_url"], call["api_key"]) == DST_ENV, call["stage"]
    # The swap is scoped to each stage: the plain pair is restored afterwards.
    assert "WANDB_BASE_URL" not in os.environ
    assert "WANDB_API_KEY" not in os.environ


def test_runs_only_project_skips_absent_surfaces(monkeypatch, tmp_path) -> None:
    stages = FakeStages(monkeypatch, artifacts=0, reports=0, sweeps=0)

    status = _run(_options(tmp_path))

    assert status == 0
    assert stages.stages() == [
        "export-runs",
        "export-artifacts",
        "export-reports",
        "export-sweeps",
        "import-runs",
        "repair-run-states",
        "verify-runs",
        "audit",
    ]


def test_artifacts_without_runs_skips_lineage_and_run_stages(
    monkeypatch, tmp_path
) -> None:
    stages = FakeStages(monkeypatch, runs=0, reports=0, sweeps=0)

    status = _run(_options(tmp_path))

    assert status == 0
    assert stages.stages() == [
        "export-runs",
        "export-artifacts",
        "export-reports",
        "export-sweeps",
        "import-artifacts",
        "verify-artifacts",
        "audit",
    ]


def test_runs_and_artifacts_project_includes_lineage(monkeypatch, tmp_path) -> None:
    stages = FakeStages(monkeypatch, reports=0, sweeps=0)

    status = _run(_options(tmp_path))

    assert status == 0
    imports = [name for name in stages.stages() if name.startswith("import-")]
    assert imports == ["import-runs", "import-artifacts", "import-lineage"]
    verifies = [name for name in stages.stages() if name.startswith("verify-")]
    assert verifies == ["verify-runs", "verify-artifacts", "verify-lineage"]


def test_runs_and_sweeps_project_uses_two_pass_sweep_sandwich(
    monkeypatch, tmp_path
) -> None:
    stages = FakeStages(monkeypatch, artifacts=0, reports=0)

    status = _run(_options(tmp_path))

    assert status == 0
    names = stages.stages()
    first_sweeps = names.index("import-sweeps")
    second_sweeps = names.index("import-sweeps", first_sweeps + 1)
    assert first_sweeps < names.index("import-runs") < second_sweeps
    # Both sweep passes write; the second finalizes states after members exist.
    for call in stages.calls_for("import-sweeps"):
        assert call["kwargs"]["apply"] is True


def test_options_forward_resolution_and_comments(monkeypatch, tmp_path) -> None:
    stages = FakeStages(monkeypatch)

    status = _run(
        _options(tmp_path, resolution="minimal", include_comments=True)
    )

    assert status == 0
    (run_export,) = stages.calls_for("export-runs")
    assert run_export["kwargs"]["spec"].resolution.value == "minimal"
    (report_import,) = stages.calls_for("import-reports")
    assert report_import["kwargs"]["include_comments"] is True
    (report_verify,) = stages.calls_for("verify-reports")
    assert report_verify["kwargs"]["include_comments"] is True


@pytest.mark.parametrize("history_import", ["relog", "parquet"])
def test_options_forward_history_import_to_run_export_and_import(
    monkeypatch, tmp_path, history_import
) -> None:
    stages = FakeStages(monkeypatch)

    assert _run(_options(tmp_path, history_import=history_import)) == 0

    (run_export,) = stages.calls_for("export-runs")
    assert run_export["kwargs"]["options"].history_import == history_import
    (run_import,) = stages.calls_for("import-runs")
    assert run_import["kwargs"]["history_import"] == history_import



def test_history_import_defaults_to_sdk() -> None:
    assert MigrateOptions(source="a/b", target="c/d", bundle=Path("x")).history_import == "relog"


def test_options_forward_report_and_artifact_escape_hatches(
    monkeypatch, tmp_path
) -> None:
    stages = FakeStages(monkeypatch)

    status = _run(
        _options(
            tmp_path,
            clear_time_filters=True,
            skip_errors=True,
            allow_ephemeral_import_run=True,
        )
    )

    assert status == 0
    (report_import,) = stages.calls_for("import-reports")
    assert report_import["kwargs"]["clear_time_filters"] is True
    (artifact_export,) = stages.calls_for("export-artifacts")
    assert artifact_export["kwargs"]["options"].skip_errors is True
    (artifact_import,) = stages.calls_for("import-artifacts")
    assert artifact_import["kwargs"]["options"].allow_ephemeral_import_run is True


def test_report_and_artifact_escape_hatches_default_off(
    monkeypatch, tmp_path
) -> None:
    stages = FakeStages(monkeypatch)

    status = _run(_options(tmp_path))

    assert status == 0
    (report_import,) = stages.calls_for("import-reports")
    assert report_import["kwargs"]["clear_time_filters"] is False
    (artifact_export,) = stages.calls_for("export-artifacts")
    assert artifact_export["kwargs"]["options"].skip_errors is False
    (artifact_import,) = stages.calls_for("import-artifacts")
    assert artifact_import["kwargs"]["options"].allow_ephemeral_import_run is False


def test_migrate_never_emits_destructive_or_force_options(
    monkeypatch, tmp_path
) -> None:
    stages = FakeStages(monkeypatch)

    status = _run(_options(tmp_path))

    assert status == 0
    for call in stages.calls:
        kwargs = call["kwargs"]
        assert not kwargs.get("replace_existing")
        assert not kwargs.get("recreate")
        assert not kwargs.get("force")
        options = kwargs.get("options")
        if options is not None:
            assert not getattr(options, "replace_target_sequence", False)


# ---------------------------------------------------------------------------
# Failures halt with repair guidance.
# ---------------------------------------------------------------------------


def test_stage_failure_halts_immediately_with_repair_guidance(
    monkeypatch, tmp_path, capsys
) -> None:
    stages = FakeStages(
        monkeypatch, raise_in={"export-artifacts": RuntimeError("source exploded")}
    )

    status = _run(_options(tmp_path))
    err = capsys.readouterr().err

    assert status == 1
    assert stages.stages() == ["export-runs", "export-artifacts"]
    assert "stage export-artifacts failed: source exploded" in err
    assert "repair:" in err
    assert "re-run" in err


def test_import_runs_partial_failure_names_the_replace_repair(
    monkeypatch, tmp_path, capsys
) -> None:
    stages = FakeStages(monkeypatch, run_import_failed_ids=("run-2",))

    status = _run(_options(tmp_path))
    err = capsys.readouterr().err

    assert status == 1
    # Halted right after import-runs: nothing else was imported or verified.
    assert stages.stages()[-1] == "import-runs"
    assert "run-2" in err
    assert "--replace-existing-runs --yes" in err


def test_import_artifacts_partial_failure_halts_migrate(
    monkeypatch, tmp_path, capsys
) -> None:
    # import-artifacts used to exit 0 with failed versions, so migrate went on
    # to lineage and verify past a known gap (field report: skipped versions after gaps).
    stages = FakeStages(monkeypatch, artifact_import_failed_refs=("s/p/ckpt:v8",))

    status = _run(_options(tmp_path))
    err = capsys.readouterr().err

    assert status == 1
    assert stages.stages()[-1] == "import-artifacts"
    assert "s/p/ckpt:v8" in err and "1 artifact version(s) failed" in err


def test_partial_run_export_halts_at_export_runs(
    monkeypatch, tmp_path, capsys
) -> None:
    # A partial export leaves the failed runs out of the bundle index, so
    # handing the bundle to import-runs would only resurface the gap as a
    # strict --run-ids-file mismatch one stage later.
    stages = FakeStages(monkeypatch, run_export_failed_ids=("run-2",))

    status = _run(_options(tmp_path))
    err = capsys.readouterr().err

    assert status == 1
    assert stages.stages()[-1] == "export-runs"
    assert "import-runs" not in stages.stages()
    assert "run-2" in err
    assert "1 run(s) failed to export" in err


def test_partial_run_export_names_the_re_export_repair_not_the_replace_repair(
    monkeypatch, tmp_path, capsys
) -> None:
    # The pre-fix behavior surfaced this as an import failure and told the
    # operator to run `import-runs --replace-existing-runs --yes`, which
    # deletes target runs and cannot recover a source read.
    FakeStages(monkeypatch, run_export_failed_ids=("run-2",))

    _run(_options(tmp_path))
    err = capsys.readouterr().err

    # The one pasteable command is a re-export ...
    (command,) = re.findall(r"`uv run wandb-migrate ([^`]+)`", err)
    assert command.startswith("export-runs ")
    # ... and the destructive repair is never offered in runnable form, only
    # named to steer the operator away from reaching for it out of habit.
    assert "--replace-existing-runs --yes" not in err
    assert "never --replace-existing-runs" in err


def test_verify_sweeps_failure_names_the_recreate_cycle(
    monkeypatch, tmp_path, capsys
) -> None:
    stages = FakeStages(monkeypatch, verify_sweeps_failed_ids=("sweep-1",))

    status = _run(_options(tmp_path))
    err = capsys.readouterr().err

    assert status == 1
    assert stages.stages()[-1] == "verify-sweeps"
    assert "audit" not in stages.stages()
    assert "--recreate --yes" in err


def test_audit_blockers_are_classified_on_exit(monkeypatch, tmp_path, capsys) -> None:
    FakeStages(
        monkeypatch,
        audit_exact=False,
        audit_blockers=[
            {"remediation": {"status": "pipeline_actionable"}},
            {"remediation": {"status": "server_enforced"}},
        ],
    )

    status = _run(_options(tmp_path))
    err = capsys.readouterr().err

    assert status == 1
    assert "1 pipeline-actionable" in err
    assert "1 server-enforced" in err
    assert "cannot be fixed by the pipeline" in err
    # Actionable blockers remain, so the run must not read as complete.
    assert "nothing further to repair" not in err


def test_only_server_enforced_blockers_read_as_complete(
    monkeypatch, tmp_path, capsys
) -> None:
    # A migration whose only audit blockers are server-enforced (for example
    # crashed-state runs) landed and verified everything migratable. It exits
    # 3, distinct from 1, so automation and migrate-batch can tell a complete
    # migration from a broken one without parsing log text.
    from wandb_migrate.audit import EXIT_SERVER_ENFORCED_ONLY

    FakeStages(
        monkeypatch,
        audit_exact=False,
        audit_blockers=[{"remediation": {"status": "server_enforced"}}],
    )

    status = _run(_options(tmp_path))
    err = capsys.readouterr().err

    assert status == EXIT_SERVER_ENFORCED_ONLY
    assert "migration complete" in err
    assert "nothing further to repair" in err


def test_missing_env_fails_before_any_stage(monkeypatch, tmp_path) -> None:
    stages = FakeStages(monkeypatch)
    monkeypatch.delenv("WANDB_DST_API_KEY")

    status = _run(_options(tmp_path))

    assert status == 2
    assert stages.calls == []


# ---------------------------------------------------------------------------
# Dry run.
# ---------------------------------------------------------------------------


def test_dry_run_exports_for_real_and_previews_imports(
    monkeypatch, tmp_path, capsys
) -> None:
    stages = FakeStages(monkeypatch)

    status = _run(_options(tmp_path, dry_run=True))
    err = capsys.readouterr().err

    assert status == 0
    assert stages.stages() == [
        "export-runs",
        "export-artifacts",
        "export-reports",
        "export-sweeps",
        "import-sweeps",
        "import-runs",
        "import-artifacts",
        "import-lineage",
        "import-reports",
    ]
    for call in stages.calls:
        if call["stage"].startswith("import-"):
            assert call["kwargs"]["apply"] is False, call["stage"]
    assert "dry run complete" in err


# ---------------------------------------------------------------------------
# Partitioned flow.
# ---------------------------------------------------------------------------


def test_partitioned_flow_stage_order(monkeypatch, tmp_path) -> None:
    stages = FakeStages(monkeypatch, runs=4)
    options = _options(tmp_path, partition_size=2)

    status = _run(options)

    assert status == 0
    assert stages.stages() == [
        "export-artifacts",
        "export-reports",
        "export-sweeps",
        "plan-run-partitions",
        "import-sweeps",  # create sweeps before any partition import
        "export-runs",
        "import-runs",
        "verify-runs",
        "export-runs",
        "import-runs",
        "verify-runs",
        "import-artifacts",
        "import-lineage",
        "import-reports",
        "import-sweeps",  # finalize sweep states
        "repair-run-states",
        "verify-runs",  # final unscoped project-wide gate for audit
        "verify-artifacts",
        "verify-lineage",
        "verify-reports",
        "verify-sweeps",
        "audit",
    ]

    (planner_call,) = stages.calls_for("plan-run-partitions")
    assert planner_call["kwargs"]["options"].run_order == "+name"

    scoped = stages.calls_for("verify-runs")[:2]
    assert scoped[0]["kwargs"]["strict_run_ids"] == ("run-1", "run-2")
    assert scoped[0]["kwargs"]["out"] == options.bundle / "target" / "verification_p001.json"
    assert scoped[1]["kwargs"]["strict_run_ids"] == ("run-3", "run-4")
    final = stages.calls_for("verify-runs")[-1]
    assert final["kwargs"]["strict_run_ids"] == ()
    assert final["kwargs"]["out"] is None

    partition_exports = stages.calls_for("export-runs")
    assert partition_exports[0]["kwargs"]["options"].run_ids == ("run-1", "run-2")
    assert partition_exports[1]["kwargs"]["options"].run_ids == ("run-3", "run-4")


def test_partitioned_prune_verified_prunes_each_partition(
    monkeypatch, tmp_path
) -> None:
    stages = FakeStages(monkeypatch, runs=4, artifacts=0, reports=0, sweeps=0)
    options = _options(tmp_path, partition_size=2, prune_verified=True)

    status = _run(options)

    assert status == 0
    prunes = stages.calls_for("prune-runs")
    assert len(prunes) == 2
    assert prunes[0]["kwargs"]["strict_run_ids"] == ("run-1", "run-2")
    assert prunes[0]["kwargs"]["verification_reports"] == (
        options.bundle / "target" / "verification_p001.json",
    )
    # The proof report exists and covers the pruned ids before prune runs.
    report = json.loads(prunes[0]["kwargs"]["verification_reports"][0].read_text())
    assert {entry["id"] for entry in report["runs"]} == {"run-1", "run-2"}
    names = stages.stages()
    assert names.index("prune-runs") == names.index("verify-runs") + 1


def test_partitioned_reuses_existing_plan(monkeypatch, tmp_path, capsys) -> None:
    stages = FakeStages(monkeypatch, runs=3, artifacts=0, reports=0, sweeps=0)
    options = _options(tmp_path, partition_size=2)
    plan_dir = options.bundle / "run_partitions"
    plan_dir.mkdir(parents=True)
    (plan_dir / "partition_001.txt").write_text("run-1\nrun-2\nrun-3\n")
    (plan_dir / "partitions.json").write_text(
        json.dumps(
            {
                "source": {"entity": "acme", "project": "widgets"},
                "partition_size": 3,
                "partition_count": 1,
                "total_runs": 3,
                "partitions": [{"file": "partition_001.txt", "runs": 3}],
            }
        )
    )

    status = _run(options)
    err = capsys.readouterr().err

    assert status == 0
    assert "plan-run-partitions" not in stages.stages()
    assert "reusing the existing partition plan" in err
    assert "partition size 3 overrides --partition-size 2" in err
    (partition_import,) = stages.calls_for("import-runs")
    assert partition_import["kwargs"]["strict_run_ids"] == ("run-1", "run-2", "run-3")


def test_read_only_legacy_plan_runs_from_validated_snapshot(
    monkeypatch, tmp_path, capsys
) -> None:
    stages = FakeStages(monkeypatch, runs=1, artifacts=0, reports=0, sweeps=0)
    options = _options(tmp_path, partition_size=1)
    _write_partition_plan(
        options,
        {"partition_001.txt": "run-1\n"},
        entries=[{"file": "partition_001.txt", "runs": 1}],
    )
    monkeypatch.setattr(
        migrate,
        "atomic_write_json",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            PermissionError("read-only bundle")
        ),
    )

    assert _run(options) == 0
    assert "validated for this run but could not be sealed" in capsys.readouterr().err
    (partition_import,) = stages.calls_for("import-runs")
    assert partition_import["kwargs"]["strict_run_ids"] == ("run-1",)


def test_partitioned_plan_for_a_different_source_is_a_hard_error(
    monkeypatch, tmp_path, capsys
) -> None:
    stages = FakeStages(monkeypatch)
    options = _options(tmp_path, partition_size=2)
    plan_dir = options.bundle / "run_partitions"
    plan_dir.mkdir(parents=True)
    (plan_dir / "partitions.json").write_text(
        json.dumps(
            {
                "source": {"entity": "other", "project": "project"},
                "partition_size": 2,
                "partitions": [],
                "total_runs": 0,
            }
        )
    )

    status = _run(options)
    err = capsys.readouterr().err

    assert status == 1
    assert "was planned for other/project" in err
    assert "fresh --out" in err
    assert "export-runs" not in stages.stages()


def test_partitioned_plan_for_different_run_filters_is_a_hard_error(
    monkeypatch, tmp_path, capsys
) -> None:
    stages = FakeStages(monkeypatch, artifacts=0, reports=0, sweeps=0)
    options = _options(
        tmp_path,
        partition_size=2,
        run_filters={"state": "running"},
    )
    _write_partition_plan(
        options,
        {"partition_001.txt": "run-1\n"},
        run_filters={"state": "finished"},
    )

    assert _run(options) == 1
    assert "not the requested" in capsys.readouterr().err
    assert "export-runs" not in stages.stages()


@pytest.mark.parametrize(
    ("files", "entries", "message"),
    [
        (
            {"partition_001.txt": "run-1\nchanged\n"},
            [
                {
                    "file": "partition_001.txt",
                    "runs": 2,
                    "run_ids_sha256": run_ids_digest(("run-1", "run-2")),
                }
            ],
            "run-id digest does not match",
        ),
        (
            {
                "partition_001.txt": "same-run\n",
                "partition_002.txt": "same-run\n",
            },
            None,
            "appears in both",
        ),
        (
            {"same.txt": "run-1\n", "same.csv": "run-2\n"},
            None,
            "both map to verification report",
        ),
    ],
)
def test_partitioned_plan_rejects_changed_or_ambiguous_membership(
    monkeypatch, tmp_path, capsys, files, entries, message
) -> None:
    stages = FakeStages(monkeypatch, artifacts=0, reports=0, sweeps=0)
    options = _options(tmp_path, partition_size=2)
    _write_partition_plan(options, files, entries=entries)

    assert _run(options) == 1
    assert message in capsys.readouterr().err
    assert "export-runs" not in stages.stages()


def test_validated_partition_snapshot_survives_a_later_file_edit(
    monkeypatch, tmp_path
) -> None:
    stages = FakeStages(monkeypatch, runs=2, artifacts=0, reports=0, sweeps=0)
    options = _options(tmp_path, partition_size=2)
    run_partitions = MigrateOrchestrator._run_partitions

    def edit_after_validation(self, partitions):
        partitions[0].path.write_text("run-1\nchanged\n")
        return run_partitions(self, partitions)

    monkeypatch.setattr(MigrateOrchestrator, "_run_partitions", edit_after_validation)

    assert _run(options) == 0
    assert stages.calls_for("export-runs")[0]["kwargs"]["options"].run_ids == (
        "run-1",
        "run-2",
    )
    assert stages.calls_for("import-runs")[0]["kwargs"]["strict_run_ids"] == (
        "run-1",
        "run-2",
    )


def test_partition_plan_with_zero_runs_skips_run_stages(
    monkeypatch, tmp_path
) -> None:
    stages = FakeStages(monkeypatch, runs=0, sweeps=0)

    status = _run(_options(tmp_path, partition_size=5))

    assert status == 0
    names = stages.stages()
    assert "export-runs" not in names
    assert "import-runs" not in names
    assert "verify-runs" not in names
    assert "repair-run-states" not in names
    assert "import-artifacts" in names
    # Runs are absent, so lineage is skipped too.
    assert "import-lineage" not in names


def test_partitioned_dry_run_previews_partition_imports_only(
    monkeypatch, tmp_path
) -> None:
    stages = FakeStages(monkeypatch, runs=4)

    status = _run(_options(tmp_path, partition_size=2, dry_run=True))

    assert status == 0
    assert stages.stages() == [
        "export-artifacts",
        "export-reports",
        "export-sweeps",
        "plan-run-partitions",
        "import-sweeps",
        "export-runs",
        "import-runs",
        "export-runs",
        "import-runs",
        "import-artifacts",
        "import-lineage",
        "import-reports",
    ]
    for call in stages.calls:
        if call["stage"].startswith("import-"):
            assert call["kwargs"]["apply"] is False


def test_partition_verified_by_a_prior_pass_is_skipped_on_rerun(
    monkeypatch, tmp_path, capsys
) -> None:
    stages = FakeStages(monkeypatch, runs=4, artifacts=0, reports=0, sweeps=0)
    options = _options(tmp_path, partition_size=2)

    assert _run(options) == 0
    first_pass = stages.stages()
    assert first_pass.count("export-runs") == 2
    stages.calls.clear()

    assert _run(options) == 0
    err = capsys.readouterr().err

    rerun = stages.stages()
    assert "export-runs" not in rerun  # both partitions proven by their reports
    assert "import-runs" not in rerun
    assert rerun.count("verify-runs") == 1  # only the final unscoped gate
    assert "already verified ok" in err


def test_partition_imported_by_a_prior_pass_is_skipped_on_rerun_without_verify(
    monkeypatch, tmp_path, capsys
) -> None:
    stages = FakeStages(monkeypatch, runs=4, artifacts=0, reports=0, sweeps=0)
    options = _options(tmp_path, partition_size=2, verify=False)

    assert _run(options) == 0
    first_pass = stages.stages()
    assert first_pass.count("export-runs") == 2
    assert first_pass.count("import-runs") == 2
    assert "verify-runs" not in first_pass
    assert (options.bundle / "target" / "imported_p001.json").exists()
    assert (options.bundle / "target" / "imported_p002.json").exists()
    stages.calls.clear()

    assert _run(options) == 0
    err = capsys.readouterr().err

    rerun = stages.stages()
    assert "export-runs" not in rerun
    assert "import-runs" not in rerun
    assert "verify-runs" not in rerun
    assert "already imported" in err


def test_imported_marker_for_another_target_does_not_skip_partition(
    monkeypatch, tmp_path
) -> None:
    stages = FakeStages(monkeypatch, runs=1, artifacts=0, reports=0, sweeps=0)
    options = _options(tmp_path, partition_size=1, verify=False)
    assert _run(options) == 0
    marker_path = options.bundle / "target" / "imported_p001.json"
    payload = json.loads(marker_path.read_text())
    payload["target"] = {
        "entity": "other",
        "project": "target",
        "path": "other/target",
    }
    marker_path.write_text(json.dumps(payload))
    stages.calls.clear()

    assert _run(options) == 0
    assert len(stages.calls_for("export-runs")) == 1
    assert len(stages.calls_for("import-runs")) == 1


def test_verified_partition_still_runs_requested_prune(monkeypatch, tmp_path) -> None:
    stages = FakeStages(monkeypatch, runs=2, artifacts=0, reports=0, sweeps=0)
    assert _run(_options(tmp_path, partition_size=2)) == 0
    stages.calls.clear()

    assert _run(_options(tmp_path, partition_size=2, prune_verified=True)) == 0
    assert "export-runs" not in stages.stages()
    assert len(stages.calls_for("prune-runs")) == 1


def test_report_for_another_target_does_not_skip_partition(monkeypatch, tmp_path) -> None:
    stages = FakeStages(monkeypatch, runs=1, artifacts=0, reports=0, sweeps=0)
    options = _options(tmp_path, partition_size=1)
    assert _run(options) == 0
    report_path = options.bundle / "target" / "verification_p001.json"
    report = json.loads(report_path.read_text())
    report["target"] = {
        "entity": "other",
        "project": "target",
        "path": "other/target",
    }
    report_path.write_text(json.dumps(report))
    stages.calls.clear()

    assert _run(options) == 0
    assert len(stages.calls_for("export-runs")) == 1
    assert len(stages.calls_for("import-runs")) == 1


@pytest.mark.parametrize(
    "change", ["bundle-record", "target-mapping", "recreate-marker", "mismatches"]
)
def test_stale_partition_report_does_not_skip_changed_inputs(
    monkeypatch, tmp_path, change
) -> None:
    stages = FakeStages(monkeypatch, runs=1, artifacts=0, reports=0, sweeps=0)
    options = _options(tmp_path, partition_size=1)
    assert _run(options) == 0

    if change == "bundle-record":
        index_path = options.bundle / "runs" / "index.jsonl"
        record = json.loads(index_path.read_text())
        record["history_digest"] = "new-export-digest"
        index_path.write_text(json.dumps(record) + "\n")
    elif change in {"target-mapping", "recreate-marker"}:
        mapping_path = options.bundle / "target" / "mapping.json"
        entry = {
            "target_id": "run-1-r1",
            "target_project": "beta/widgets-copy",
        }
        if change == "recreate-marker":
            entry.update(
                {
                    "target_id": None,
                    "prior_target_id": "run-1",
                    "status": "deleted-by-recreate",
                }
            )
        mapping_path.write_text(
            json.dumps({"runs": {"run-1": entry}})
        )
    else:
        report_path = options.bundle / "target" / "verification_p001.json"
        report = json.loads(report_path.read_text())
        report["runs"][0]["mismatches"] = ["history differs"]
        report_path.write_text(json.dumps(report))
    stages.calls.clear()

    assert _run(options) == 0
    assert len(stages.calls_for("export-runs")) == 1
    assert len(stages.calls_for("import-runs")) == 1


def test_sequential_partition_verify_failure_still_runs_remaining_partitions(
    monkeypatch, tmp_path, capsys
) -> None:
    stages = FakeStages(monkeypatch, runs=4, verify_runs_failed_ids=("run-1",))

    status = _run(_options(tmp_path, partition_size=2))
    err = capsys.readouterr().err

    assert status == 1
    names = stages.stages()
    # Partition 1 fails at its scoped verify; remaining partitions still run.
    # Shared import/verify stages wait until every partition has been
    # attempted, then the failed partition still blocks them.
    assert names.count("export-runs") == 2
    assert names.count("import-runs") == 2
    assert names.count("verify-runs") == 2
    assert "import-artifacts" not in names
    assert "not attempted:" not in err
    assert "target backend materialization may still be in flight: re-verify with `uv run wandb-migrate verify-runs" in err
    assert "--run-ids-file=" in err
    assert "--replace-existing-runs --yes" in err
    assert "--run-id=run-1" in err
    assert "<failed-id>" not in err


# ---------------------------------------------------------------------------
# Concurrency.
# ---------------------------------------------------------------------------


class _InlineExecutor:
    """Process-pool stand-in that runs submitted partitions immediately."""

    def __init__(self, submissions: list[str]) -> None:
        self.submissions = submissions

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def submit(self, fn, *args):
        item = args[1]
        self.submissions.append(Path(item).name)
        future = Future()
        try:
            future.set_result(fn(*args))
        except BaseException as exc:  # pragma: no cover - Future contract
            future.set_exception(exc)
        return future


def _install_inline_executor(monkeypatch):
    submissions: list[str] = []
    worker_counts: list[int] = []

    def _factory(workers):
        worker_counts.append(workers)
        return _InlineExecutor(submissions)

    monkeypatch.setattr(migrate, "_new_partition_executor", _factory)
    return submissions, worker_counts


@pytest.mark.parametrize(("runs", "concurrency", "workers"), [(9, 2, 2), (2, 8, 2)])
def test_concurrency_dynamically_assigns_and_caps_partitions(
    monkeypatch, tmp_path, capsys, runs, concurrency, workers
) -> None:
    stages = FakeStages(monkeypatch, runs=runs, artifacts=0, reports=0, sweeps=0)
    submissions, worker_counts = _install_inline_executor(monkeypatch)
    monkeypatch.setattr(migrate.target_precheck, "ensure_target_project", lambda _target: None)

    status = _run(_options(tmp_path, partition_size=1, concurrency=concurrency))
    err = capsys.readouterr().err

    assert status == 0
    assert worker_counts == [workers]
    assert sorted(submissions) == [
        f"partition_{index:03d}.txt" for index in range(1, runs + 1)
    ]
    assert len(stages.calls_for("export-runs")) == runs
    assert len(stages.calls_for("verify-runs")) == runs + 1
    if concurrency > workers:
        assert f"capping --concurrency {concurrency} at {workers}" in err


@pytest.mark.parametrize(
    ("concurrency", "dry_run", "expected_calls"),
    [(2, False, 1), (2, True, 0), (1, False, 0)],
)
def test_parent_prechecks_fresh_target_before_concurrent_workers(
    monkeypatch, tmp_path, concurrency, dry_run, expected_calls
) -> None:
    FakeStages(monkeypatch, runs=2, artifacts=0, reports=0, sweeps=0)
    _install_inline_executor(monkeypatch)
    calls = []
    monkeypatch.setattr(
        migrate.target_precheck,
        "ensure_target_project",
        lambda target: calls.append(target.path),
    )

    status = _run(
        _options(
            tmp_path,
            partition_size=1,
            concurrency=concurrency,
            dry_run=dry_run,
        )
    )

    assert status == 0
    assert calls == ["beta/widgets-copy"] * expected_calls


def test_terminal_failure_stops_new_submissions_after_inflight_partitions(
    monkeypatch, tmp_path, capsys
) -> None:
    stages = FakeStages(
        monkeypatch,
        runs=4,
        artifacts=1,
        reports=0,
        sweeps=0,
        run_import_failed_ids=("run-1",),
    )
    submissions, _ = _install_inline_executor(monkeypatch)
    monkeypatch.setattr(migrate.target_precheck, "ensure_target_project", lambda _target: None)

    status = _run(_options(tmp_path, partition_size=1, concurrency=2))
    err = capsys.readouterr().err

    assert status == 1
    imported = [
        call["kwargs"]["strict_run_ids"] for call in stages.calls_for("import-runs")
    ]
    assert ("run-1",) in imported
    assert ("run-2",) in imported  # already in flight when run-1 failed
    assert ("run-3",) not in imported and ("run-4",) not in imported
    assert submissions == ["partition_001.txt", "partition_002.txt"]
    assert "import-artifacts" not in stages.stages()
    assert "not attempted: partition_003.txt, partition_004.txt" in err


def test_worker_arguments_are_picklable_for_spawn(tmp_path) -> None:
    options = _options(
        tmp_path, partition_size=2, concurrency=2, run_filters={"state": "finished"}
    )
    assert pickle.loads(pickle.dumps(options)) == options
    assert pickle.loads(pickle.dumps(migrate._partition_worker)) is migrate._partition_worker


class _FakePartitionProcess:
    def __init__(self, *, exitcode=None) -> None:
        self.alive = True
        self.terminated = False
        self.exitcode = exitcode

    def is_alive(self):
        return self.alive

    def terminate(self):
        self.terminated = True
        self.alive = False

    def join(self, _timeout=None):
        return None


class _CancellableExecutor:
    def __init__(self) -> None:
        self._processes = {number: _FakePartitionProcess() for number in (1, 2)}
        self.futures: list[Future] = []
        self.shutdown_args = None

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        raise AssertionError("cancellation must not use blocking context shutdown")

    def submit(self, *_args):
        future = Future()
        self.futures.append(future)
        return future

    def shutdown(self, *, wait, cancel_futures):
        self.shutdown_args = (wait, cancel_futures)


def test_concurrent_partition_cancellation_aborts_workers(
    monkeypatch, tmp_path
) -> None:
    pool = _CancellableExecutor()
    monkeypatch.setattr(migrate, "_new_partition_executor", lambda _workers: pool)
    monkeypatch.setattr(
        migrate,
        "wait",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(KeyboardInterrupt()),
    )
    partitions = [tmp_path / "partition_001.txt", tmp_path / "partition_002.txt"]

    with pytest.raises(KeyboardInterrupt):
        migrate._run_partition_queue(_options(tmp_path), partitions, workers=2)

    assert pool.shutdown_args == (False, True)
    assert all(future.cancelled() for future in pool.futures)
    assert all(process.terminated for process in pool._processes.values())


def test_executor_shutdown_interruption_also_aborts_workers(
    monkeypatch, tmp_path
) -> None:
    pool = _CancellableExecutor()

    def submit(*_args):
        future = Future()
        future.set_result({"failed": None})
        return future

    pool.submit = submit
    monkeypatch.setattr(migrate, "_new_partition_executor", lambda _workers: pool)
    partitions = [tmp_path / "partition_001.txt"]

    with pytest.raises(AssertionError, match="blocking context shutdown"):
        migrate._run_partition_queue(_options(tmp_path), partitions, workers=1)

    assert pool.shutdown_args == (False, True)
    assert all(process.terminated for process in pool._processes.values())


def test_sigkill_worker_failure_mentions_possible_oom() -> None:
    pool = type(
        "Pool",
        (),
        {"_processes": {1: _FakePartitionProcess(exitcode=-signal.SIGKILL)}},
    )()

    detail = migrate._partition_worker_failure_detail(
        BrokenProcessPool("worker stopped abruptly"), pool
    )

    assert "SIGKILL" in detail
    assert "out-of-memory" in detail
    assert "lower --concurrency" in detail


def _pressure_failure(
    partition: str,
    *,
    stage: str = "export-runs",
    status: int = 429,
    retry_after: float | None = 0.0,
    automatic_retry_safe: bool = True,
) -> dict:
    return {
        "partition": partition,
        "stage": stage,
        "detail": f"HTTP {status} pressure",
        "repair": "rerun",
        "http_status": status,
        "retry_after": retry_after,
        "automatic_retry_safe": automatic_retry_safe,
    }


def test_stage_failure_preserves_response_pressure_metadata() -> None:
    error = RuntimeError("request failed")
    error.response = type(  # type: ignore[attr-defined]
        "Response",
        (),
        {"status_code": 502, "headers": {"Retry-After": "3"}},
    )()

    with pytest.raises(migrate.StageFailure) as raised:
        migrate._run_stage(
            name="verify-runs",
            role=None,
            repair="rerun",
            fn=lambda: (_ for _ in ()).throw(error),
            automatic_retry_safe=True,
        )

    assert raised.value.http_status == 502
    assert raised.value.retry_after == 3.0
    assert raised.value.automatic_retry_safe is True


def test_unpartitioned_export_and_verify_retry_safe_pressure(
    monkeypatch, tmp_path
) -> None:
    FakeStages(monkeypatch)
    export_stage = migrate._export_runs_stage
    export_artifacts_stage = migrate._export_artifacts_stage
    verify_stage = migrate._verify_runs_stage
    verify_artifacts_stage = migrate._verify_artifacts_stage
    attempts = {
        "export-runs": 0,
        "export-artifacts": 0,
        "verify-runs": 0,
        "verify-artifacts": 0,
    }

    def pressure_once(name, fn, *args, **kwargs):
        attempts[name] += 1
        if attempts[name] == 1:
            raise migrate.StageFailure(
                stage=name,
                detail="HTTP 503 pressure",
                repair="rerun",
                http_status=503,
                retry_after=0.0,
                automatic_retry_safe=True,
            )
        return fn(*args, **kwargs)

    monkeypatch.setattr(
        migrate,
        "_export_runs_stage",
        lambda *args, **kwargs: pressure_once(
            "export-runs", export_stage, *args, **kwargs
        ),
    )
    monkeypatch.setattr(
        migrate,
        "_export_artifacts_stage",
        lambda *args, **kwargs: pressure_once(
            "export-artifacts", export_artifacts_stage, *args, **kwargs
        ),
    )
    monkeypatch.setattr(
        migrate,
        "_verify_runs_stage",
        lambda *args, **kwargs: pressure_once(
            "verify-runs", verify_stage, *args, **kwargs
        ),
    )
    monkeypatch.setattr(
        migrate,
        "_verify_artifacts_stage",
        lambda *args, **kwargs: pressure_once(
            "verify-artifacts", verify_artifacts_stage, *args, **kwargs
        ),
    )

    assert _run(_options(tmp_path)) == 0
    assert attempts == {
        "export-runs": 2,
        "export-artifacts": 2,
        "verify-runs": 2,
        "verify-artifacts": 2,
    }
    runs_retry = (
        tmp_path / "bundle" / "ledgers" / "runs" / "retry.jsonl"
    ).read_text().splitlines()
    artifact_retry = (
        tmp_path / "bundle" / "ledgers" / "artifacts" / "retry.jsonl"
    ).read_text().splitlines()
    assert [json.loads(row)["payload"]["partition_stage"] for row in runs_retry] == [
        "export-runs",
        "verify-runs",
    ]
    assert [
        json.loads(row)["payload"]["partition_stage"] for row in artifact_retry
    ] == ["export-artifacts", "verify-artifacts"]


def test_import_stage_surfaces_masked_partial_write_risk(monkeypatch, tmp_path) -> None:
    class AmbiguousImporter:
        def __init__(self) -> None:
            self.errors = [
                {
                    "id": "r1",
                    "error": "SDK request failed",
                    "ambiguous_server_pressure": True,
                }
            ]

        def import_bundle(self, **kwargs):
            return kwargs["bundle_root"] / "target" / "mapping.json"

    monkeypatch.setattr(migrate, "RunBundleImporter", AmbiguousImporter)
    partition = tmp_path / "partition_001.txt"
    partition.write_text("r1\n")

    with pytest.raises(migrate.StageFailure) as raised:
        migrate._import_runs_stage(_options(tmp_path), run_ids_file=partition)

    assert "may have partially accepted" in raised.value.detail
    assert raised.value.http_status is None
    assert raised.value.automatic_retry_safe is False


def test_partitioned_dry_run_import_pressure_is_retry_safe(
    monkeypatch, tmp_path
) -> None:
    class PressuredPreviewImporter:
        def __init__(self) -> None:
            self.errors = [{"id": "r1", "http_status": 503}]

        def import_bundle(self, **kwargs):
            assert kwargs["apply"] is False
            return kwargs["bundle_root"] / "target" / "mapping.json"

    monkeypatch.setattr(migrate, "RunBundleImporter", PressuredPreviewImporter)
    partition = tmp_path / "partition_001.txt"
    partition.write_text("r1\n")

    with pytest.raises(migrate.StageFailure) as raised:
        migrate._import_runs_stage(
            _options(tmp_path, dry_run=True), run_ids_file=partition
        )

    assert raised.value.http_status == 503
    assert raised.value.automatic_retry_safe is True


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, delay: float) -> None:
        self.sleeps.append(delay)
        self.now += delay


class _ScriptedExecutor:
    def __init__(self, outcome, submissions, clock) -> None:
        self.outcome = outcome
        self.submissions = submissions
        self.clock = clock

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def submit(self, _fn, _options, item, attempt, _resume_from):
        name = Path(item).name
        self.submissions.append((name, attempt, self.clock.now))
        failure = self.outcome(name, attempt)
        future = Future()
        future.set_result(
            {
                "partition": name,
                "attempt": attempt,
                "completed": failure is None,
                "pressure_recovery_eligible": failure is None,
                "failed": failure,
            }
        )
        return future


def _run_scripted_queue(monkeypatch, tmp_path, outcome, *, count=1, workers=1):
    clock = _Clock()
    submissions: list[tuple[str, int, float]] = []
    monkeypatch.setattr(migrate.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(migrate.time, "sleep", clock.sleep)
    monkeypatch.setattr(
        migrate,
        "_new_partition_executor",
        lambda _workers: _ScriptedExecutor(outcome, submissions, clock),
    )
    files = [tmp_path / f"partition_{index:03d}.txt" for index in range(1, count + 1)]
    result = migrate._run_partition_queue(_options(tmp_path), files, workers)
    return result, submissions, clock, files


def test_pressure_pauses_queue_halves_limit_and_recovers(
    monkeypatch, tmp_path, capsys
) -> None:
    def outcome(name, attempt):
        if name == "partition_001.txt" and attempt == 1:
            return _pressure_failure(name, retry_after=7.0)
        return None

    result, submissions, clock, files = _run_scripted_queue(
        monkeypatch, tmp_path, outcome, count=5, workers=4
    )
    err = capsys.readouterr().err

    assert set(result["completed"]) == {path.name for path in files}
    assert result["failures"] == []
    retry_submission = next(
        submitted_at
        for name, attempt, submitted_at in submissions
        if name == "partition_001.txt" and attempt == 2
    )
    assert retry_submission >= 7.0
    assert clock.sleeps == [7.0]
    assert "reducing active concurrency 4->2" in err
    assert "increasing active concurrency to 3" in err
    assert "raising its rate limit may restore throughput faster" in err
    assert "automatic backoff and safe-stop handling remain active" in err
    retry_rows = (
        tmp_path / "bundle" / "ledgers" / "runs" / "retry.jsonl"
    ).read_text().splitlines()
    assert json.loads(retry_rows[0])["payload"]["retry_after"] == 7.0


def test_non_rate_limit_pressure_does_not_suggest_raising_limits(
    monkeypatch, tmp_path, capsys
) -> None:
    result, _submissions, _clock, _files = _run_scripted_queue(
        monkeypatch,
        tmp_path,
        lambda name, attempt: (
            _pressure_failure(name, status=503) if attempt == 1 else None
        ),
    )

    assert result["failures"] == []
    assert "raising its rate limit" not in capsys.readouterr().err


def test_rate_limit_hint_is_preserved_when_an_import_stops() -> None:
    failure = migrate.StageFailure(
        stage="import-runs",
        detail="HTTP 429 pressure",
        repair="inspect before rerunning",
        http_status=429,
        automatic_retry_safe=False,
    )

    assert "raising its rate limit may restore throughput faster" in failure.detail
    assert "automatic backoff and safe-stop handling remain active" in str(failure)


def test_verify_pressure_retry_does_not_repeat_import(monkeypatch, tmp_path) -> None:
    calls: list[str] = []
    verify_attempts = 0
    monkeypatch.setattr(
        migrate,
        "_export_runs_stage",
        lambda *_args, **_kwargs: calls.append("export-runs"),
    )
    monkeypatch.setattr(
        migrate,
        "_import_runs_stage",
        lambda *_args, **_kwargs: calls.append("import-runs"),
    )

    def verify(*_args, **_kwargs):
        nonlocal verify_attempts
        verify_attempts += 1
        calls.append("verify-runs")
        if verify_attempts == 1:
            raise migrate.StageFailure(
                stage="verify-runs",
                detail="HTTP 503 Service Unavailable",
                repair="rerun verify",
                partition="partition_001.txt",
                http_status=503,
                retry_after=0.0,
                automatic_retry_safe=True,
            )

    monkeypatch.setattr(migrate, "_verify_runs_stage", verify)
    result = migrate._run_partition_queue(
        _options(tmp_path), [tmp_path / "partition_001.txt"], workers=1
    )

    assert result["failures"] == []
    assert calls == ["export-runs", "import-runs", "verify-runs", "verify-runs"]


@pytest.mark.parametrize(
    ("automatic_retry_safe", "attempts", "detail"),
    [
        (True, [1, 2, 3, 4], "persisted after 3 automatic retries"),
        (False, [1], "may have partially written target state"),
    ],
)
def test_pressure_retry_boundary(
    monkeypatch, tmp_path, automatic_retry_safe, attempts, detail
) -> None:
    def outcome(name, _attempt):
        return _pressure_failure(
            name,
            stage="import-runs" if not automatic_retry_safe else "export-runs",
            status=503,
            retry_after=0.0,
            automatic_retry_safe=automatic_retry_safe,
        )

    result, submissions, clock, _ = _run_scripted_queue(
        monkeypatch, tmp_path, outcome
    )

    assert [attempt for _, attempt, _ in submissions] == attempts
    assert clock.sleeps == []
    assert len(result["failures"]) == 1
    assert detail in result["failures"][0]["detail"]


def test_partition_pressure_delay_uses_bounded_header_or_fallback() -> None:
    assert migrate._partition_pressure_delay(
        _pressure_failure("p", retry_after=12.5), 1
    ) == 12.5
    assert migrate._partition_pressure_delay(
        _pressure_failure("p", retry_after=999.0), 1
    ) == migrate.PARTITION_PRESSURE_MAX_DELAY_SECONDS
    assert migrate._partition_pressure_delay(
        _pressure_failure("p", retry_after=None), 4
    ) == 8.0


def test_retry_ledger_failure_does_not_abort_the_retry(
    monkeypatch, tmp_path, capsys
) -> None:
    monkeypatch.setattr(
        migrate.JsonlLedger,
        "append",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("ledger full")),
    )

    result, submissions, _clock, _ = _run_scripted_queue(
        monkeypatch,
        tmp_path,
        lambda name, attempt: (
            _pressure_failure(name) if attempt == 1 else None
        ),
    )

    assert result["failures"] == []
    assert [attempt for _name, attempt, _submitted_at in submissions] == [1, 2]
    assert "could not record retry" in capsys.readouterr().err


def test_process_pool_start_failure_is_reported_as_a_stage_failure(
    monkeypatch, tmp_path, capsys
) -> None:
    stages = FakeStages(monkeypatch, runs=2, artifacts=1, reports=0, sweeps=0)
    monkeypatch.setattr(migrate.target_precheck, "ensure_target_project", lambda _target: None)
    monkeypatch.setattr(
        migrate,
        "_new_partition_executor",
        lambda _workers: (_ for _ in ()).throw(RuntimeError("process pool unavailable")),
    )

    status = _run(_options(tmp_path, partition_size=1, concurrency=2))
    err = capsys.readouterr().err

    assert status == 1
    assert "stage run partitions failed: process pool unavailable" in err
    assert "import-artifacts" not in stages.stages()


def _blocking_spawn_worker(marker_path: str) -> None:
    Path(marker_path).write_text("started")
    time.sleep(60)


def test_real_spawn_cancellation_terminates_workers(tmp_path) -> None:
    marker = tmp_path / "worker-started"
    pool = migrate._new_partition_executor(2)
    future = pool.submit(_blocking_spawn_worker, str(marker))
    processes = tuple(pool._processes.values())
    deadline = time.monotonic() + 10
    try:
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert marker.exists()

        started = time.monotonic()
        migrate._abort_partition_executor(pool, (future,))

        assert time.monotonic() - started < 3
        assert all(not process.is_alive() for process in processes)
    finally:
        if any(process.is_alive() for process in processes):
            migrate._abort_partition_executor(pool, (future,))


def test_real_spawn_workers_round_trip_results(tmp_path) -> None:
    """Partition arguments and results cross real spawned-process boundaries."""
    bundle = tmp_path / "bundle"
    plan_dir = bundle / "run_partitions"
    plan_dir.mkdir(parents=True)
    target_dir = bundle / "target"
    target_dir.mkdir(parents=True)
    options = _options(tmp_path, partition_size=1, concurrency=2)
    runs_dir = bundle / "runs"
    runs_dir.mkdir(parents=True)
    (runs_dir / "index.jsonl").write_text(
        "".join(json.dumps({"id": f"run-{number}"}) + "\n" for number in (1, 2))
    )
    verification_inputs = migrate.run_verification_inputs(
        bundle, migrate._target_ref(options)
    )
    partition_files = []
    for number in (1, 2):
        name = f"partition_{number:03d}.txt"
        run_id = f"run-{number}"
        partition_file = plan_dir / name
        partition_file.write_text(f"{run_id}\n")
        (target_dir / f"verification_p{number:03d}.json").write_text(
            json.dumps(
                {
                    "surface": "runs",
                    "source": {
                        "entity": "acme",
                        "project": "widgets",
                        "path": "acme/widgets",
                    },
                    "target": {
                        "entity": "beta",
                        "project": "widgets-copy",
                        "path": "beta/widgets-copy",
                    },
                    "summary": {
                        "ok": True,
                        "scoped": True,
                        "runs_checked": 1,
                        "runs_selected": 1,
                        "runs_ok": 1,
                        "runs_failed": 0,
                        "failed_run_ids": [],
                    },
                    "runs": [
                        {
                            "id": run_id,
                            **verification_inputs[run_id],
                            "ok": True,
                            "mismatches": [],
                        }
                    ],
                }
            )
        )
        partition_files.append(partition_file)

    result = migrate._run_partition_queue(
        options,
        partition_files,
        workers=2,
    )

    assert set(result["completed"]) == {
        "partition_001.txt",
        "partition_002.txt",
    }
    assert result["failures"] == []
    assert result["not_attempted"] == []


# ---------------------------------------------------------------------------
# Surface detection.
# ---------------------------------------------------------------------------


def test_read_bundle_surfaces_counts_records_and_missing_files(tmp_path) -> None:
    bundle = tmp_path / "bundle"
    (bundle / "runs").mkdir(parents=True)
    (bundle / "runs" / "index.jsonl").write_text('{"id": "a"}\n\n{"id": "b"}\n')
    (bundle / "sweeps").mkdir(parents=True)
    (bundle / "sweeps" / "index.jsonl").write_text("")

    surfaces = read_bundle_surfaces(bundle)

    assert surfaces == BundleSurfaces(runs=2, artifacts=0, reports=0, sweeps=0)
    assert surfaces.lineage is False


def test_read_bundle_surfaces_runs_override_for_partitioned_mode(tmp_path) -> None:
    bundle = tmp_path / "bundle"
    (bundle / "artifacts").mkdir(parents=True)
    (bundle / "artifacts" / "index.jsonl").write_text('{"id": "x"}\n')

    surfaces = read_bundle_surfaces(bundle, runs_override=7)

    assert surfaces.runs == 7
    assert surfaces.lineage is True


# ---------------------------------------------------------------------------
# CLI integration.
# ---------------------------------------------------------------------------


def _record_orchestrator(monkeypatch, status: int = 0) -> list[MigrateOptions]:
    received: list[MigrateOptions] = []

    class FakeOrchestrator:
        def __init__(self, options):
            received.append(options)

        def run(self):
            return status

    monkeypatch.setattr("wandb_migrate.cli.MigrateOrchestrator", FakeOrchestrator)
    return received


def test_cli_migrate_passes_options_to_orchestrator(monkeypatch, tmp_path) -> None:
    received = _record_orchestrator(monkeypatch)

    status = main(
        [
            "migrate",
            "acme/widgets",
            "beta/widgets-copy",
            "--out",
            str(tmp_path / "bundle"),
            "--resolution",
            "high",
            "--partition-size",
            "50",
            "--concurrency",
            "3",
            "--prune-verified",
            "--include-comments",
            "--clear-time-filters",
            "--skip-errors",
            "--allow-ephemeral-import-run",
            "--run-filter-json",
            '{"state": "finished"}',
            "--verify",
            "--dry-run",
        ]
    )

    assert status == 0
    (options,) = received
    assert options == MigrateOptions(
        source="acme/widgets",
        target="beta/widgets-copy",
        bundle=tmp_path / "bundle",
        resolution="high",
        partition_size=50,
        concurrency=3,
        prune_verified=True,
        include_comments=True,
        clear_time_filters=True,
        skip_errors=True,
        allow_ephemeral_import_run=True,
        run_filters={"state": "finished"},
        verify=True,
        dry_run=True,
    )


def test_cli_migrate_defaults_bundle_under_the_conventional_location(
    monkeypatch,
) -> None:
    received = _record_orchestrator(monkeypatch)

    status = main(["migrate", "acme/widgets", "beta/widgets-copy"])

    assert status == 0
    (options,) = received
    assert options.bundle == Path(".wandb-migrate") / "bundles" / "acme_widgets_to_beta_widgets-copy"
    assert options.partition_size is None
    assert options.concurrency == 1
    assert options.dry_run is False
    assert options.verify is False


def test_orchestrator_run_prints_bundle_directory(monkeypatch, tmp_path, capsys) -> None:
    FakeStages(monkeypatch, runs=0, artifacts=0, reports=0, sweeps=0)
    options = _options(tmp_path)
    
    status = _run(options)
    err = capsys.readouterr().err

    assert status == 0
    assert f"bundle directory: {options.bundle}" in err


def test_cli_migrate_requires_all_four_env_vars(monkeypatch, capsys) -> None:
    received = _record_orchestrator(monkeypatch)
    monkeypatch.delenv("WANDB_SRC_API_KEY")
    monkeypatch.delenv("WANDB_DST_BASE_URL")

    status = main(["migrate", "acme/widgets", "beta/widgets-copy"])
    err = capsys.readouterr().err

    assert status == 2
    assert received == []
    assert "WANDB_SRC_API_KEY" in err
    assert "WANDB_DST_BASE_URL" in err
    assert "WANDB_SRC_BASE_URL" not in err.split("for example")[0]


def test_cli_migrate_ignores_the_plain_credential_pair(monkeypatch, capsys) -> None:
    received = _record_orchestrator(monkeypatch)
    monkeypatch.setenv("WANDB_BASE_URL", "https://api.wandb.ai")
    monkeypatch.setenv("WANDB_API_KEY", "plain-key")
    monkeypatch.delenv("WANDB_SRC_BASE_URL")
    monkeypatch.delenv("WANDB_SRC_API_KEY")
    monkeypatch.delenv("WANDB_DST_BASE_URL")
    monkeypatch.delenv("WANDB_DST_API_KEY")

    status = main(["migrate", "acme/widgets", "beta/widgets-copy"])
    err = capsys.readouterr().err

    assert status == 2
    assert received == []
    assert "not consulted by migrate" in err


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--concurrency", "2"], "--concurrency"),
        (["--prune-verified"], "--prune-verified"),
        (["--run-filter-json", "{}"], "--run-filter-json"),
        (
            ["--partition-size", "2", "--prune-verified"],
            "--prune-verified requires --verify",
        ),
        (["--verify-settle-seconds", "-1"], "--verify-settle-seconds must be >= 0"),
        (["--partition-size", "0"], "--partition-size must be >= 1"),
        (["--partition-size", "2", "--concurrency", "0"], "--concurrency must be >= 1"),
        (
            ["--partition-size", "2", "--run-filter-json", "not json"],
            "must decode to a JSON object",
        ),
        (
            ["--partition-size", "2", "--run-filter-json", "[1]"],
            "must decode to a JSON object",
        ),
    ],
)
def test_cli_migrate_rejects_invalid_flag_combinations(
    monkeypatch, capsys, argv, message
) -> None:
    received = _record_orchestrator(monkeypatch)

    status = main(["migrate", "acme/widgets", "beta/widgets-copy", *argv])
    err = capsys.readouterr().err

    assert status == 2
    assert received == []
    assert message in err


def test_cli_migrate_exports_verify_settle_window_to_env(monkeypatch) -> None:
    # The window travels as an environment variable so migrate's spawned
    # partition workers (which inherit the environment, not parsed args)
    # apply the same settle window in their scoped verifies.
    received = _record_orchestrator(monkeypatch)
    monkeypatch.delenv("WANDB_MIGRATE_VERIFY_SETTLE_SECONDS", raising=False)

    status = main(
        [
            "migrate",
            "acme/widgets",
            "beta/widgets-copy",
            "--verify-settle-seconds",
            "120",
        ]
    )

    assert status == 0
    assert len(received) == 1
    assert os.environ["WANDB_MIGRATE_VERIFY_SETTLE_SECONDS"] == "120.0"


def test_cli_migrate_rejects_malformed_project_refs(monkeypatch, capsys) -> None:
    received = _record_orchestrator(monkeypatch)

    status = main(["migrate", "not-a-ref", "beta/widgets-copy"])
    err = capsys.readouterr().err

    assert status == 2
    assert received == []
    assert "entity/project" in err


def test_repair_verify_runs_guidance_for_partition(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    opts = migrate.MigrateOptions(
        source="src/p",
        target="tgt/p",
        bundle=bundle,
    )
    repair = migrate._repair_verify_runs(
        opts,
        partition="partition_002.txt",
        failed_ids=("run-1", "run-2"),
    )
    assert "target backend materialization may still be in flight" in repair
    assert f"`uv run wandb-migrate verify-runs --run-ids-file={bundle}/run_partitions/partition_002.txt --out={bundle}/target/verification_p002.json -- {bundle}`" in repair
    assert "--verify-settle-seconds" in repair
    assert f"`uv run wandb-migrate import-runs --run-id=run-1 --run-id=run-2 --replace-existing-runs --yes -- {bundle}`" in repair
    assert "the repaired partition re-verifies on the next pass" in repair


def test_repair_verify_runs_guidance_unpartitioned(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    opts = migrate.MigrateOptions(
        source="src/p",
        target="tgt/p",
        bundle=bundle,
    )
    repair = migrate._repair_verify_runs(
        opts,
        partition=None,
        failed_ids=("run-1",),
    )
    assert "target backend materialization may still be in flight" in repair
    assert f"`uv run wandb-migrate verify-runs -- {bundle}`" in repair
    assert f"`uv run wandb-migrate import-runs --run-id=run-1 --replace-existing-runs --yes -- {bundle}`" in repair
    assert "the repaired partition re-verifies" not in repair


def test_repair_verify_runs_guidance_without_failed_ids(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    opts = migrate.MigrateOptions(
        source="src/p",
        target="tgt/p",
        bundle=bundle,
    )
    repair = migrate._repair_verify_runs(
        opts,
        partition="partition_001.txt",
        failed_ids=(),
    )
    assert "target backend materialization may still be in flight" in repair
    assert f"`uv run wandb-migrate verify-runs --run-ids-file={bundle}/run_partitions/partition_001.txt --out={bundle}/target/verification_p001.json -- {bundle}`" in repair
    assert "inspect the verification report for the failed run ids" in repair



# ---------------------------------------------------------------------------
# Timing: stage banners, partition completion lines, side-file durations.
# ---------------------------------------------------------------------------


def test_partitioned_migrate_reports_stage_and_partition_durations(
    monkeypatch, tmp_path, capsys
) -> None:
    FakeStages(monkeypatch, runs=2, artifacts=0, reports=0, sweeps=0)
    options = _options(tmp_path, partition_size=1, verify=False)

    assert _run(options) == 0

    err = capsys.readouterr().err
    lines = err.splitlines()
    # Every stage closes with its duration ...
    assert any("=== export-runs" in line and " done in " in line for line in lines), err
    assert any("=== import-runs" in line and " done in " in line for line in lines), err
    # ... lines emitted inside a partition carry that partition as scope ...
    scoped = [line for line in lines if "[partition_001]" in line]
    assert scoped, err
    assert all("wandb-migrate:" in line for line in scoped)
    # ... each finished partition reports its breakdown and queue progress ...
    complete = [line for line in lines if "partition complete in " in line]
    assert len(complete) == 2, err
    assert "export-runs " in complete[0] and "import-runs " in complete[0]
    assert "1/2 partition(s) done" in complete[0]
    assert "2/2 partition(s) done" in complete[1]
    # ... and the run closes with a per-stage roll-up and the total.
    assert any(
        line.endswith("across 2 partition(s)") and "stage time: export-runs " in line
        for line in lines
    ), err
    assert any("migrate finished in " in line for line in lines), err


def test_imported_marker_records_partition_stage_seconds(monkeypatch, tmp_path) -> None:
    FakeStages(monkeypatch, runs=1, artifacts=0, reports=0, sweeps=0)
    options = _options(tmp_path, partition_size=1, verify=False)

    assert _run(options) == 0

    payload = json.loads((options.bundle / "target" / "imported_p001.json").read_text())
    assert set(payload["stage_seconds"]) == {"export-runs", "import-runs"}
    assert all(value >= 0 for value in payload["stage_seconds"].values())
    assert "completed_at" in payload
    # The resume check still recognises the marker with the extra keys.
    assert _run(options) == 0


def test_stage_timing_summary_aggregates_by_stage() -> None:
    rows = stage_timing_summary(
        [
            ("export-runs", "partition_001.txt", 10.0),
            ("export-runs", "partition_002.txt", 5.0),
            ("import-runs", "partition_001.txt", 1.0),
            ("audit", None, 0.5),
        ]
    )
    assert rows == [
        {"stage": "export-runs", "runs": 2, "partitions": 2, "seconds": 15.0},
        {"stage": "import-runs", "runs": 1, "partitions": 1, "seconds": 1.0},
        {"stage": "audit", "runs": 1, "partitions": 0, "seconds": 0.5},
    ]


def test_audit_verdict_and_exit_code_mapping() -> None:
    from wandb_migrate.audit import (
        EXIT_SERVER_ENFORCED_ONLY,
        audit_exit_code,
        audit_verdict,
    )

    assert audit_verdict(True, 0, 0) == "exact"
    assert audit_verdict(False, 0, 2) == "server_enforced_only"
    # any actionable blocker wins, even alongside server-enforced ones
    assert audit_verdict(False, 1, 2) == "actionable"
    assert audit_exit_code({"exact": True, "summary": {"verdict": "exact"}}) == 0
    assert (
        audit_exit_code({"exact": False, "summary": {"verdict": "server_enforced_only"}})
        == EXIT_SERVER_ENFORCED_ONLY
    )
    assert audit_exit_code({"exact": False, "summary": {"verdict": "actionable"}}) == 1
    # reports written before the verdict field existed still map correctly
    legacy = {"exact": False, "summary": {"pipeline_actionable_blocker_count": 0,
                                           "server_enforced_blocker_count": 1}}
    assert audit_exit_code(legacy) == EXIT_SERVER_ENFORCED_ONLY


def test_batch_pair_status_mapping() -> None:
    from wandb_migrate.audit import EXIT_SERVER_ENFORCED_ONLY
    from wandb_migrate.batch import _pair_status

    assert _pair_status(0, "ok") == "ok"
    assert _pair_status(0, "imported") == "imported"
    assert _pair_status(EXIT_SERVER_ENFORCED_ONLY, "ok") == "complete_with_limitations"
    assert _pair_status(1, "ok") == "failed"
    assert _pair_status(2, "ok") == "failed"


def test_abort_waits_for_a_killed_worker_to_be_reaped() -> None:
    # A worker that ignores SIGTERM is killed; abort used to return right
    # after sending SIGKILL, while the process could still be alive (flaked
    # on a loaded CI runner). It must join the killed process before returning.
    events = []

    class Stubborn:
        def __init__(self):
            self.alive = True

        def is_alive(self):
            return self.alive

        def terminate(self):
            events.append("terminate")  # ignored, like a busy worker

        def kill(self):
            events.append("kill")

        def join(self, timeout=None):
            events.append(("join", events.count("kill")))
            if "kill" in events:
                self.alive = False  # reaped only once we wait after the kill

    from types import SimpleNamespace

    process = Stubborn()
    pool = SimpleNamespace(_processes={1: process}, shutdown=lambda **kwargs: None)
    migrate._abort_partition_executor(pool, ())
    assert events[-1] == ("join", 1), events
    assert not process.is_alive()


def test_abort_waits_and_reaps_after_terminate_workers() -> None:
    # Python 3.14's ProcessPoolExecutor.terminate_workers() clears _processes
    # and sends SIGTERM without waiting or escalating to SIGKILL. Abort must
    # still wait for exit, kill a stubborn worker, and reap it before returning.
    events = []

    class Stubborn:
        def __init__(self):
            self.alive = True

        def is_alive(self):
            return self.alive

        def terminate(self):
            events.append("terminate")  # ignored, like a busy worker

        def kill(self):
            events.append("kill")

        def join(self, timeout=None):
            events.append(("join", events.count("kill")))
            if "kill" in events:
                self.alive = False

    class Fake314Pool:
        def __init__(self, process):
            self._processes = {1: process}

        def terminate_workers(self):
            processes = self._processes
            self._processes = None  # CPython 3.14 shutdown(wait=False) clears this
            for proc in processes.values():
                proc.terminate()

    process = Stubborn()
    pool = Fake314Pool(process)
    migrate._abort_partition_executor(pool, ())
    assert events == ["terminate", ("join", 0), "kill", ("join", 1)]
    assert not process.is_alive()


def test_abort_joins_executor_manager_thread_after_reap_race() -> None:
    # Simulate CPython's Popen.poll() race: _ExecutorManagerThread wins
    # os.waitpid() and has not yet written returncode, so the main thread sees
    # join() return immediately, is_alive() == True, and kill() raise
    # ProcessLookupError. Abort must still join the manager thread before
    # returning so the worker reports not alive.
    reap_complete = False
    joined_timeouts: list[float | None] = []

    class RacedProcess:
        def is_alive(self):
            return not reap_complete

        def terminate(self):
            return None

        def join(self, timeout=None):
            return None  # mimics ECHILD -> Popen.poll() returning None

        def kill(self):
            raise ProcessLookupError("already reaped by manager thread")

    class FakeManagerThread:
        def is_alive(self):
            return not reap_complete

        def join(self, timeout=None):
            nonlocal reap_complete
            joined_timeouts.append(timeout)
            reap_complete = True

    class RacedPool:
        def __init__(self, process, thread):
            self._processes = {1: process}
            self._executor_manager_thread = thread

        def shutdown(self, **kwargs):
            self._processes = None
            self._executor_manager_thread = None

    process = RacedProcess()
    manager = FakeManagerThread()
    pool = RacedPool(process, manager)
    migrate._abort_partition_executor(pool, ())
    assert joined_timeouts == [migrate._KILL_REAP_SECONDS]
    assert not process.is_alive()
    assert not manager.is_alive()


def test_abort_falls_back_to_exit_and_ignores_closed_worker_on_terminate() -> None:
    # In-process executors expose __exit__ (not shutdown), and a worker that
    # already exited/closed can raise ValueError on is_alive()/terminate();
    # abort must still exit the pool and finish terminating remaining workers.
    exited = False
    terminated = []

    class ClosedProcess:
        def is_alive(self):
            raise ValueError("process object is closed")

        def join(self, timeout=None):
            raise ValueError("process object is closed")

    class LiveProcess:
        def __init__(self):
            self.alive = True

        def is_alive(self):
            return self.alive

        def terminate(self):
            terminated.append("terminate")
            self.alive = False

        def join(self, timeout=None):
            return None

    class ExitOnlyPool:
        def __init__(self, processes):
            self._processes = processes

        def __exit__(self, exc_type, exc, tb):
            nonlocal exited
            exited = True

    live = LiveProcess()
    pool = ExitOnlyPool({1: ClosedProcess(), 2: live})
    migrate._abort_partition_executor(pool, ())
    assert exited is True
    assert terminated == ["terminate"]
    assert not live.is_alive()
