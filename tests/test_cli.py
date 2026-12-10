from __future__ import annotations

import json
import re

import pytest

from wandb_migrate.cli import main
from wandb_migrate.models import ProjectInventory


@pytest.fixture(autouse=True)
def _wandb_env(monkeypatch):
    """Server-facing commands require credentials in the environment."""
    monkeypatch.setenv("WANDB_BASE_URL", "https://api.wandb.ai")
    monkeypatch.setenv("WANDB_API_KEY", "test-key")


def _record_import_bundle(monkeypatch, cli_attr, result):
    """Install a fake importer for ``cli_attr``; return the calls it records.

    The importers all expose ``import_bundle(**kwargs)``, so one recorder
    covers runs, artifacts, sweeps, reports, and lineage. An empty call list
    after an invocation proves the CLI refused *before* touching W&B.
    """
    calls: list[dict] = []

    class FakeImporter:
        # The run importer exposes per-run failures here after import_bundle;
        # the CLI reads it to decide the exit code.
        errors: list[dict] = []

        def import_bundle(self, **kwargs):
            calls.append(kwargs)
            return result

    monkeypatch.setattr(f"wandb_migrate.cli.{cli_attr}", lambda: FakeImporter())
    return calls


def test_plan_command_writes_clone_spec(tmp_path) -> None:
    out = tmp_path / "clone_spec.json"

    status = main(
        [
            "plan",
            "source/source-project",
            "target/target-project",
            "--resolution",
            "minimal",
            "--area",
            "runs",
            "--out",
            str(out),
        ]
    )

    payload = json.loads(out.read_text())
    assert status == 0
    assert payload["source"]["entity"] == "source"
    assert payload["target"]["project"] == "target-project"
    assert payload["resolution"] == "minimal"
    assert payload["areas"] == ["runs"]


def test_inventory_command_uses_collector(monkeypatch, capsys) -> None:
    class FakeCollector:
        def collect(self, source, options):
            assert source.path == "source/source-project"
            assert options.runs_limit == 3
            return ProjectInventory(source=source, project={"ok": True})

    monkeypatch.setattr("wandb_migrate.cli.WandbInventoryCollector", lambda: FakeCollector())

    status = main(["inventory", "source/source-project", "--runs-limit", "3"])
    payload = json.loads(capsys.readouterr().out)

    assert status == 0
    assert payload["source"]["path"] == "source/source-project"
    assert payload["project"] == {"ok": True}


@pytest.mark.parametrize("has_error", [False, True])
def test_inventory_size_output_and_error_status(monkeypatch, capsys, tmp_path, has_error):
    from wandb_migrate.models import ProjectSizeInventory, SizeBucket

    class FakeCollector:
        def collect(self, source, options):
            assert options.sizes_only
            return ProjectInventory(source=source, sizes=ProjectSizeInventory(
                runs_total=100, runs_scanned=10,
                run_files={"media": SizeBucket(known_bytes=1024, items=1)},
                known_logical_bytes=1024,
                errors=["listing failed"] if has_error else [],
            ))

    monkeypatch.setattr("wandb_migrate.cli.WandbInventoryCollector", lambda: FakeCollector())
    path = tmp_path / "inventory.json"
    status = main([
        "inventory", "source/source-project", "--sizes-only",
        "--out", str(path),
    ])
    captured = capsys.readouterr()
    assert status == (1 if has_error else 0)
    assert json.loads(path.read_text())["sizes"]["known_logical_bytes"] == 1024
    assert "1.00 KiB" in captured.err
    assert "PARTIAL" in captured.err


def test_missing_env_fails_fast_without_calling_endpoints(monkeypatch, capsys) -> None:
    monkeypatch.delenv("WANDB_BASE_URL", raising=False)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)

    class ExplodingCollector:
        def collect(self, source, options):
            raise AssertionError("handler must not run when credentials are missing")

    monkeypatch.setattr("wandb_migrate.cli.WandbInventoryCollector", lambda: ExplodingCollector())

    status = main(["inventory", "source/source-project"])
    err = capsys.readouterr().err

    assert status == 2
    assert "WANDB_BASE_URL and WANDB_API_KEY" in err


def test_missing_env_error_names_only_the_unset_variable(monkeypatch, capsys) -> None:
    monkeypatch.delenv("WANDB_API_KEY", raising=False)

    status = main(["inventory", "source/source-project"])
    err = capsys.readouterr().err

    assert status == 2
    assert "WANDB_API_KEY" in err
    assert "WANDB_BASE_URL and" not in err


def test_credential_flags_are_rejected(capsys) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(
            [
                "inventory",
                "source/source-project",
                "--base-url",
                "https://target.example.com",
                "--api-key",
                "test-key",
            ]
        )
    capsys.readouterr()

    assert excinfo.value.code == 2


def test_local_only_plan_command_does_not_require_env(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("WANDB_BASE_URL", raising=False)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    out = tmp_path / "clone_spec.json"

    status = main(
        ["plan", "source/source-project", "target/target-project", "--out", str(out)]
    )

    assert status == 0
    assert out.exists()


def test_import_lineage_command_uses_lineage_importer(monkeypatch, tmp_path, capsys) -> None:
    class FakeLineageImporter:
        def import_bundle(self, *, bundle_root, target, apply):
            assert bundle_root == tmp_path
            assert target.path == "target/project"
            assert apply is True
            return {"summary": {"ok": True, "runs_with_lineage": 2, "use_edges": 3}}

    monkeypatch.setattr("wandb_migrate.cli.ArtifactLineageImporter", lambda: FakeLineageImporter())

    status = main(
        [
            "import-lineage",
            str(tmp_path),
            "--target",
            "target/project",
        ]
    )
    payload = json.loads(capsys.readouterr().out)

    assert status == 0
    assert payload["ok"] is True
    assert payload["runs_with_lineage"] == 2


def test_import_lineage_command_writes_by_default(monkeypatch, tmp_path, capsys) -> None:
    class FakeLineageImporter:
        def import_bundle(self, *, bundle_root, target, apply):
            assert apply is True
            assert target is None
            return {"summary": {"ok": True, "runs_with_lineage": 0}}

    monkeypatch.setattr("wandb_migrate.cli.ArtifactLineageImporter", lambda: FakeLineageImporter())

    status = main(["import-lineage", str(tmp_path)])
    capsys.readouterr()

    assert status == 0


def test_import_lineage_command_dry_run_flag_previews(monkeypatch, tmp_path, capsys) -> None:
    class FakeLineageImporter:
        def import_bundle(self, *, bundle_root, target, apply):
            assert apply is False
            assert target is None
            return {"summary": {"ok": True, "runs_with_lineage": 0}}

    monkeypatch.setattr("wandb_migrate.cli.ArtifactLineageImporter", lambda: FakeLineageImporter())

    status = main(["import-lineage", str(tmp_path), "--dry-run"])
    capsys.readouterr()

    assert status == 0


def test_verify_command_passes_deep_media(monkeypatch, tmp_path, capsys) -> None:
    captured: dict[str, object] = {}

    class FakeRunVerifier:
        def verify(
            self,
            *,
            bundle_root,
            target,
            include_internal_keys,
            deep_media,
            out,
            run_ids=(),
            strict_run_ids=(),
            history_page_size=None,
        ):
            captured["deep_media"] = deep_media
            captured["include_internal_keys"] = include_internal_keys
            captured["run_ids"] = run_ids
            captured["strict_run_ids"] = strict_run_ids
            captured["history_page_size"] = history_page_size
            return {"summary": {"ok": True}}

    monkeypatch.setattr("wandb_migrate.cli.RunParityVerifier", lambda: FakeRunVerifier())

    status = main(["verify-runs", str(tmp_path), "--deep-media"])
    payload = json.loads(capsys.readouterr().out)

    assert status == 0
    assert payload == {"ok": True}
    assert captured["deep_media"] is True
    assert captured["include_internal_keys"] is False
    assert captured["run_ids"] == ()
    assert captured["strict_run_ids"] == ()


def test_export_command_passes_scoped_run_ids(monkeypatch, tmp_path, capsys) -> None:
    captured: dict[str, object] = {}

    class FakeExporter:
        def export(self, *, spec, bundle_root, options):
            captured["run_ids"] = options.run_ids
            return bundle_root

    monkeypatch.setattr("wandb_migrate.cli.RunBundleExporter", lambda: FakeExporter())
    ids_file = tmp_path / "partition_001.txt"
    ids_file.write_text("# partition 1\nr2\nr3\n")

    status = main(
        [
            "export-runs",
            "source/project",
            "target/project",
            "--out",
            str(tmp_path / "bundle"),
            "--run-id",
            "r1",
            "--run-ids-file",
            str(ids_file),
        ]
    )

    assert status == 0
    assert captured["run_ids"] == ("r1", "r2", "r3")


def test_import_command_passes_partition_flags(monkeypatch, tmp_path, capsys) -> None:
    captured: dict[str, object] = {}

    class FakeImporter:
        errors: list[dict] = []

        def import_bundle(self, **kwargs):
            captured.update(kwargs)
            return tmp_path / "target" / "mapping.json"

    monkeypatch.setattr("wandb_migrate.cli.RunBundleImporter", lambda: FakeImporter())
    ids_file = tmp_path / "partition_001.txt"
    ids_file.write_text("r1\nr2\n")

    status = main(
        [
            "import-runs",
            str(tmp_path),
            "--run-ids-file",
            str(ids_file),
            "--replace-existing-runs",
            "--yes",
        ]
    )

    assert status == 0
    assert captured["strict_run_ids"] == ("r1", "r2")
    assert captured["replace_existing"] is True
    assert captured["run_ids"] == ()
    assert captured["apply"] is True


def test_verify_command_passes_scoped_run_ids(monkeypatch, tmp_path, capsys) -> None:
    captured: dict[str, object] = {}

    class FakeVerifier:
        def verify(self, **kwargs):
            captured.update(kwargs)
            return {"summary": {"ok": True}}

    monkeypatch.setattr("wandb_migrate.cli.RunParityVerifier", lambda: FakeVerifier())
    ids_file = tmp_path / "partition_001.txt"
    ids_file.write_text("r1\n")

    status = main(
        [
            "verify-runs",
            str(tmp_path),
            "--run-ids-file",
            str(ids_file),
            "--out",
            str(tmp_path / "verification_p001.json"),
        ]
    )

    assert status == 0
    assert captured["strict_run_ids"] == ("r1",)
    assert captured["run_ids"] == ()


def test_verify_settle_seconds_flag_reaches_the_verifier_via_env(
    monkeypatch, tmp_path, capsys
) -> None:
    import os

    monkeypatch.delenv("WANDB_MIGRATE_VERIFY_SETTLE_SECONDS", raising=False)
    seen: dict[str, object] = {}

    class FakeVerifier:
        def verify(self, **kwargs):
            # The window is carried by the environment, not a verify() kwarg.
            seen["window"] = os.environ.get("WANDB_MIGRATE_VERIFY_SETTLE_SECONDS")
            return {"summary": {"ok": True}}

    monkeypatch.setattr("wandb_migrate.cli.RunParityVerifier", lambda: FakeVerifier())

    status = main(["verify-runs", str(tmp_path), "--verify-settle-seconds", "120"])

    assert status == 0
    assert seen["window"] == "120.0"


@pytest.mark.parametrize(
    "command",
    ["verify-runs", "verify-artifacts", "verify-lineage", "verify-sweeps"],
)
def test_verify_settle_seconds_rejects_negative_values(
    monkeypatch, tmp_path, capsys, command
) -> None:
    monkeypatch.delenv("WANDB_MIGRATE_VERIFY_SETTLE_SECONDS", raising=False)

    class ExplodingVerifier:
        def verify(self, **kwargs):
            raise AssertionError("verifier must not run on invalid flags")

    for attr in (
        "RunParityVerifier",
        "ArtifactParityVerifier",
        "ArtifactLineageVerifier",
        "SweepParityVerifier",
    ):
        monkeypatch.setattr(f"wandb_migrate.cli.{attr}", lambda: ExplodingVerifier())

    status = main([command, str(tmp_path), "--verify-settle-seconds", "-1"])
    err = capsys.readouterr().err

    assert status == 2
    assert "--verify-settle-seconds must be >= 0" in err


def _fake_run_exporter(monkeypatch, seen: dict[str, object]):
    """Install an export-runs exporter that records what the CLI handed it."""

    class FakeExporter:
        def __init__(self) -> None:
            self.errors: list[dict] = []

        def export(self, *, spec, bundle_root, options):
            import os

            seen["page_size"] = options.page_size
            seen["http_timeout"] = os.environ.get("WANDB_HTTP_TIMEOUT")
            seen["retry_budget"] = os.environ.get("WANDB_MIGRATE_EXPORT_RETRY_SECONDS")
            seen["history_import"] = options.history_import
            return bundle_root

    monkeypatch.setattr("wandb_migrate.cli.RunBundleExporter", FakeExporter)


def test_export_runs_publishes_the_default_source_http_timeout(
    monkeypatch, tmp_path, capsys
) -> None:
    # The deadline is carried by the environment, not an export() kwarg: it
    # has to reach the SDK's settings singleton and migrate's spawned
    # partition workers.
    seen: dict[str, object] = {}
    _fake_run_exporter(monkeypatch, seen)

    status = main(["export-runs", "a/b", "c/d", "--out", str(tmp_path)])

    assert status == 0
    assert seen["http_timeout"] == "50"


def test_export_runs_leaves_an_operator_set_http_timeout_alone(
    monkeypatch, tmp_path, capsys
) -> None:
    monkeypatch.setenv("WANDB_HTTP_TIMEOUT", "7")
    seen: dict[str, object] = {}
    _fake_run_exporter(monkeypatch, seen)

    main(["export-runs", "a/b", "c/d", "--out", str(tmp_path)])

    assert seen["http_timeout"] == "7"


def test_source_http_timeout_flag_overrides_the_default(
    monkeypatch, tmp_path, capsys
) -> None:
    seen: dict[str, object] = {}
    _fake_run_exporter(monkeypatch, seen)

    main(
        [
            "export-runs",
            "a/b",
            "c/d",
            "--out",
            str(tmp_path),
            "--source-http-timeout",
            "30",
        ]
    )

    assert seen["http_timeout"] == "30"


def test_export_retry_seconds_flag_reaches_the_exporter_via_env(
    monkeypatch, tmp_path, capsys
) -> None:
    seen: dict[str, object] = {}
    _fake_run_exporter(monkeypatch, seen)

    main(
        [
            "export-runs",
            "a/b",
            "c/d",
            "--out",
            str(tmp_path),
            "--export-retry-seconds",
            "120",
        ]
    )

    assert seen["retry_budget"] == "120.0"


def test_export_runs_history_page_size_defaults_to_the_exporter_value(
    monkeypatch, tmp_path, capsys
) -> None:
    # --history-page-size is a pure addition; omitting it must read exactly as
    # many rows per request as before the flag existed.
    seen: dict[str, object] = {}
    _fake_run_exporter(monkeypatch, seen)

    main(["export-runs", "a/b", "c/d", "--out", str(tmp_path)])

    assert seen["page_size"] == 1000


def test_export_runs_forwards_history_page_size(monkeypatch, tmp_path, capsys) -> None:
    seen: dict[str, object] = {}
    _fake_run_exporter(monkeypatch, seen)

    main(
        [
            "export-runs",
            "a/b",
            "c/d",
            "--out",
            str(tmp_path),
            "--history-page-size",
            "5000",
        ]
    )

    assert seen["page_size"] == 5000


@pytest.mark.parametrize(
    ("flag", "value", "message"),
    [
        ("--source-http-timeout", "0", "--source-http-timeout must be > 0"),
        ("--export-retry-seconds", "-1", "--export-retry-seconds must be >= 0"),
        ("--history-page-size", "0", "--history-page-size must be >= 1"),
        # argparse type=float happily produces inf/nan. inf would make the
        # backoff schedule unbounded; nan passes a "< 0" bound and then clamps
        # to zero, silently disabling retrying.
        (
            "--export-retry-seconds",
            "inf",
            "--export-retry-seconds must be a finite number of seconds",
        ),
        (
            "--export-retry-seconds",
            "1e400",
            "--export-retry-seconds must be a finite number of seconds",
        ),
        (
            "--export-retry-seconds",
            "nan",
            "--export-retry-seconds must be a finite number of seconds",
        ),
    ],
)
def test_export_runs_rejects_invalid_source_read_flags(
    monkeypatch, tmp_path, capsys, flag, value, message
) -> None:
    class ExplodingExporter:
        def __init__(self) -> None:
            self.errors: list[dict] = []

        def export(self, **kwargs):
            raise AssertionError("exporter must not run on invalid flags")

    monkeypatch.setattr("wandb_migrate.cli.RunBundleExporter", ExplodingExporter)

    status = main(
        ["export-runs", "a/b", "c/d", "--out", str(tmp_path), flag, value]
    )
    err = capsys.readouterr().err

    assert status == 2
    assert message in err


def test_source_http_timeout_flag_beats_an_existing_env_value(
    monkeypatch, tmp_path, capsys
) -> None:
    # Documented precedence is flag > env > default: the default is applied
    # with setdefault so an operator's own value survives an invocation that
    # omits the flag, but passing the flag overrides it (same rule as
    # --verify-settle-seconds).
    monkeypatch.setenv("WANDB_HTTP_TIMEOUT", "7")
    seen: dict[str, object] = {}
    _fake_run_exporter(monkeypatch, seen)

    main(
        [
            "export-runs",
            "a/b",
            "c/d",
            "--out",
            str(tmp_path),
            "--source-http-timeout",
            "30",
        ]
    )

    assert seen["http_timeout"] == "30"


def test_migrate_forwards_history_page_size(monkeypatch, tmp_path) -> None:
    captured: dict[str, object] = {}

    class FakeOrchestrator:
        def __init__(self, options):
            captured["options"] = options

        def run(self) -> int:
            return 0

    monkeypatch.setattr("wandb_migrate.cli.MigrateOrchestrator", FakeOrchestrator)
    for name in (
        "WANDB_SRC_BASE_URL",
        "WANDB_SRC_API_KEY",
        "WANDB_DST_BASE_URL",
        "WANDB_DST_API_KEY",
    ):
        monkeypatch.setenv(name, "set")

    status = main(
        [
            "migrate",
            "a/b",
            "c/d",
            "--out",
            str(tmp_path),
            "--history-page-size",
            "4000",
        ]
    )

    assert status == 0
    assert captured["options"].history_page_size == 4000


def test_plan_run_partitions_command_uses_planner(monkeypatch, tmp_path, capsys) -> None:
    captured: dict[str, object] = {}

    class FakePlanner:
        def plan(self, *, source, out_dir, options):
            captured["source"] = source.path
            captured["partition_size"] = options.partition_size
            captured["run_filters"] = options.run_filters
            captured["run_order"] = options.run_order
            return out_dir / "partitions.json"

    monkeypatch.setattr("wandb_migrate.cli.RunPartitionPlanner", lambda: FakePlanner())

    status = main(
        [
            "plan-run-partitions",
            "source/project",
            "--partition-size",
            "200",
            "--out",
            str(tmp_path),
            "--run-filter-json",
            '{"state": "finished"}',
        ]
    )

    assert status == 0
    assert captured["source"] == "source/project"
    assert captured["partition_size"] == 200
    assert captured["run_filters"] == {"state": "finished"}
    assert captured["run_order"] == "+name"
    assert capsys.readouterr().out.strip().endswith("partitions.json")


def test_plan_run_partitions_requires_wandb_env(monkeypatch, capsys, tmp_path) -> None:
    monkeypatch.delenv("WANDB_BASE_URL", raising=False)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)

    status = main(
        [
            "plan-run-partitions",
            "source/project",
            "--partition-size",
            "10",
            "--out",
            str(tmp_path),
        ]
    )

    assert status == 2
    assert "WANDB_BASE_URL" in capsys.readouterr().err


def test_verify_lineage_command_uses_lineage_verifier(monkeypatch, tmp_path, capsys) -> None:
    out = tmp_path / "lineage_verification.json"

    class FakeLineageVerifier:
        def verify(self, *, bundle_root, target, out):
            assert bundle_root == tmp_path
            assert target is None
            assert out == out_path
            return {"summary": {"ok": False, "runs_checked": 3, "runs_failed": 1}}

    out_path = out
    monkeypatch.setattr("wandb_migrate.cli.ArtifactLineageVerifier", lambda: FakeLineageVerifier())

    status = main(["verify-lineage", str(tmp_path), "--out", str(out)])
    payload = json.loads(capsys.readouterr().out)

    assert status == 1
    assert payload["ok"] is False
    assert payload["runs_failed"] == 1


def test_export_artifacts_command_passes_exclude_types_and_skip_errors(
    monkeypatch, tmp_path, capsys
) -> None:
    captured: dict[str, object] = {}

    class FakeArtifactExporter:
        def export(self, *, spec, bundle_root, options):
            captured["options"] = options
            return bundle_root

    monkeypatch.setattr("wandb_migrate.cli.ArtifactBundleExporter", lambda: FakeArtifactExporter())

    status = main(
        [
            "export-artifacts",
            "source/project",
            "target/project",
            "--out",
            str(tmp_path),
            "--exclude-artifact-type",
            "wandb-history",
            "--skip-errors",
        ]
    )
    capsys.readouterr()

    assert status == 0
    options = captured["options"]
    assert options.exclude_types == ("wandb-history",)
    assert options.skip_errors is True
    assert options.include_internal_types is False
    assert options.download == "all"


def test_export_artifacts_command_can_include_internal_types(
    monkeypatch, tmp_path, capsys
) -> None:
    captured: dict[str, object] = {}

    class FakeArtifactExporter:
        def export(self, *, spec, bundle_root, options):
            captured["options"] = options
            return bundle_root

    monkeypatch.setattr("wandb_migrate.cli.ArtifactBundleExporter", lambda: FakeArtifactExporter())

    status = main(
        [
            "export-artifacts",
            "source/project",
            "target/project",
            "--out",
            str(tmp_path),
            "--include-internal-artifact-types",
        ]
    )
    capsys.readouterr()

    assert status == 0
    assert captured["options"].include_internal_types is True


def test_verify_artifacts_command_passes_exclude_types(monkeypatch, tmp_path, capsys) -> None:
    captured: dict[str, object] = {}

    class FakeArtifactVerifier:
        def verify(
            self,
            *,
            bundle_root,
            target,
            out,
            artifact_types,
            exclude_types,
            artifact_refs,
            include_internal_types,
        ):
            captured["exclude_types"] = exclude_types
            captured["include_internal_types"] = include_internal_types
            return {"summary": {"ok": True}}

    monkeypatch.setattr("wandb_migrate.cli.ArtifactParityVerifier", lambda: FakeArtifactVerifier())

    status = main(
        [
            "verify-artifacts",
            str(tmp_path),
            "--exclude-artifact-type",
            "run_table",
        ]
    )
    capsys.readouterr()

    assert status == 0
    assert captured["exclude_types"] == ("run_table",)
    assert captured["include_internal_types"] is False


def test_repair_run_states_command_uses_repairer(monkeypatch, tmp_path, capsys) -> None:
    out = tmp_path / "repair.json"

    class FakeRepairer:
        def repair(self, *, bundle_root, target, apply, out):
            assert bundle_root == tmp_path
            assert target.path == "target/project"
            assert apply is True
            assert out == out_path
            return {"summary": {"ok": True, "repaired": 1}}

    out_path = out
    monkeypatch.setattr("wandb_migrate.cli.RunStateRepairer", lambda: FakeRepairer())

    status = main(
        [
            "repair-run-states",
            str(tmp_path),
            "--target",
            "target/project",
            "--out",
            str(out),
        ]
    )
    payload = json.loads(capsys.readouterr().out)

    assert status == 0
    assert payload["ok"] is True
    assert payload["repaired"] == 1


def test_repair_run_states_command_dry_run_flag_previews(
    monkeypatch, tmp_path, capsys
) -> None:
    class FakeRepairer:
        def repair(self, *, bundle_root, target, apply, out):
            assert apply is False
            return {"summary": {"ok": True, "repaired": 0}}

    monkeypatch.setattr("wandb_migrate.cli.RunStateRepairer", lambda: FakeRepairer())

    status = main(["repair-run-states", str(tmp_path), "--dry-run"])
    capsys.readouterr()

    assert status == 0


def test_export_reports_command_passes_selection_options(monkeypatch, tmp_path, capsys) -> None:
    captured: dict[str, object] = {}

    class FakeReportExporter:
        def export(self, *, spec, bundle_root, options):
            captured["spec"] = spec
            captured["options"] = options
            return bundle_root

    monkeypatch.setattr("wandb_migrate.cli.ReportBundleExporter", lambda: FakeReportExporter())

    status = main(
        [
            "export-reports",
            "source/project",
            "target/project",
            "--out",
            str(tmp_path),
            "--report-id",
            "view-1",
            "--report-limit",
            "5",
        ]
    )
    capsys.readouterr()

    assert status == 0
    assert captured["spec"].source.path == "source/project"
    assert captured["options"].report_ids == ("view-1",)
    assert captured["options"].report_limit == 5


def test_import_reports_command_writes_by_default(monkeypatch, tmp_path, capsys) -> None:
    class FakeReportImporter:
        def import_bundle(self, *, bundle_root, target, apply, include_comments, clear_time_filters=False):
            assert bundle_root == tmp_path
            assert target is None
            assert apply is True
            assert include_comments is False
            assert clear_time_filters is False
            return tmp_path / "target" / "report_mapping.json"

    monkeypatch.setattr("wandb_migrate.cli.ReportBundleImporter", lambda: FakeReportImporter())

    status = main(["import-reports", str(tmp_path)])
    capsys.readouterr()

    assert status == 0


def test_import_reports_command_dry_run_flag_previews(monkeypatch, tmp_path, capsys) -> None:
    class FakeReportImporter:
        def import_bundle(self, *, bundle_root, target, apply, include_comments, clear_time_filters=False):
            assert apply is False
            assert include_comments is False
            assert clear_time_filters is False
            return tmp_path / "target" / "report_mapping.json"

    monkeypatch.setattr("wandb_migrate.cli.ReportBundleImporter", lambda: FakeReportImporter())

    status = main(["import-reports", str(tmp_path), "--dry-run"])
    capsys.readouterr()

    assert status == 0


def test_import_reports_command_include_comments_flag(monkeypatch, tmp_path, capsys) -> None:
    class FakeReportImporter:
        def import_bundle(self, *, bundle_root, target, apply, include_comments, clear_time_filters=False):
            assert include_comments is True
            assert clear_time_filters is False
            return tmp_path / "target" / "report_mapping.json"

    monkeypatch.setattr("wandb_migrate.cli.ReportBundleImporter", lambda: FakeReportImporter())

    status = main(["import-reports", str(tmp_path), "--include-comments"])
    capsys.readouterr()

    assert status == 0


def test_import_reports_command_clear_time_filters_flag(monkeypatch, tmp_path, capsys) -> None:
    class FakeReportImporter:
        def import_bundle(self, *, bundle_root, target, apply, include_comments, clear_time_filters=False):
            assert clear_time_filters is True
            return tmp_path / "target" / "report_mapping.json"

    monkeypatch.setattr("wandb_migrate.cli.ReportBundleImporter", lambda: FakeReportImporter())

    status = main(["import-reports", str(tmp_path), "--clear-time-filters"])
    capsys.readouterr()

    assert status == 0


def test_verify_reports_command_uses_verifier(monkeypatch, tmp_path, capsys) -> None:
    out_path = tmp_path / "report_verification.json"

    class FakeReportVerifier:
        def verify(self, *, bundle_root, target, out, include_comments, strict):
            assert bundle_root == tmp_path
            assert target.path == "target/project"
            assert out == out_path
            assert include_comments is False
            assert strict is True
            return {"summary": {"ok": False, "reports_checked": 2, "reports_failed": 1}}

    monkeypatch.setattr("wandb_migrate.cli.ReportParityVerifier", lambda: FakeReportVerifier())

    status = main(
        [
            "verify-reports",
            str(tmp_path),
            "--target",
            "target/project",
            "--out",
            str(out_path),
        ]
    )
    payload = json.loads(capsys.readouterr().out)

    assert status == 1
    assert payload["ok"] is False
    assert payload["reports_failed"] == 1


def test_verify_reports_command_no_strict_flag(monkeypatch, tmp_path, capsys) -> None:
    class FakeReportVerifier:
        def verify(self, *, bundle_root, target, out, include_comments, strict):
            assert strict is False
            return {"summary": {"ok": True, "reports_checked": 1, "reports_failed": 0}}

    monkeypatch.setattr("wandb_migrate.cli.ReportParityVerifier", lambda: FakeReportVerifier())

    status = main(["verify-reports", str(tmp_path), "--no-strict"])
    capsys.readouterr()

    assert status == 0


def test_export_sweeps_command_passes_selection_options(monkeypatch, tmp_path, capsys) -> None:
    captured: dict[str, object] = {}

    class FakeSweepExporter:
        def export(self, *, spec, bundle_root, options):
            captured["spec"] = spec
            captured["options"] = options
            return bundle_root

    monkeypatch.setattr("wandb_migrate.cli.SweepBundleExporter", lambda: FakeSweepExporter())

    status = main(
        [
            "export-sweeps",
            "source/project",
            "target/project",
            "--out",
            str(tmp_path),
            "--sweep-id",
            "sw1",
            "--sweep-limit",
            "5",
        ]
    )
    capsys.readouterr()

    assert status == 0
    assert captured["spec"].source.path == "source/project"
    assert captured["options"].sweep_ids == ("sw1",)
    assert captured["options"].sweep_limit == 5


def test_import_sweeps_command_writes_by_default(monkeypatch, tmp_path, capsys) -> None:
    class FakeSweepImporter:
        def import_bundle(self, *, bundle_root, target, apply, recreate, sweep_ids):
            assert bundle_root == tmp_path
            assert target is None
            assert apply is True
            assert recreate is False
            assert sweep_ids == ()
            return tmp_path / "target" / "sweep_mapping.json"

    monkeypatch.setattr("wandb_migrate.cli.SweepBundleImporter", lambda: FakeSweepImporter())

    status = main(["import-sweeps", str(tmp_path)])
    capsys.readouterr()

    assert status == 0


def test_import_sweeps_command_dry_run_flag_previews(monkeypatch, tmp_path, capsys) -> None:
    class FakeSweepImporter:
        def import_bundle(self, *, bundle_root, target, apply, recreate, sweep_ids):
            assert apply is False
            assert recreate is False
            return tmp_path / "target" / "sweep_mapping.json"

    monkeypatch.setattr("wandb_migrate.cli.SweepBundleImporter", lambda: FakeSweepImporter())

    # -n is the documented short form of --dry-run.
    status = main(["import-sweeps", str(tmp_path), "-n"])
    capsys.readouterr()

    assert status == 0


def test_verify_sweeps_command_uses_verifier(monkeypatch, tmp_path, capsys) -> None:
    out_path = tmp_path / "sweep_verification.json"

    class FakeSweepVerifier:
        def verify(self, *, bundle_root, target, out):
            assert bundle_root == tmp_path
            assert target.path == "target/project"
            assert out == out_path
            return {"summary": {"ok": False, "sweeps_checked": 2, "sweeps_failed": 1}}

    monkeypatch.setattr("wandb_migrate.cli.SweepParityVerifier", lambda: FakeSweepVerifier())

    status = main(
        [
            "verify-sweeps",
            str(tmp_path),
            "--target",
            "target/project",
            "--out",
            str(out_path),
        ]
    )
    payload = json.loads(capsys.readouterr().out)

    assert status == 1
    assert payload["ok"] is False
    assert payload["sweeps_failed"] == 1


# ---------------------------------------------------------------------------
# write-by-default contract: the removed --apply, and the --yes guard on the
# three destructive repair flags
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "command",
    [
        "import-runs",
        "import-artifacts",
        "import-lineage",
        "import-reports",
        "import-sweeps",
        "repair-run-states",
    ],
)
def test_removed_apply_flag_is_rejected(monkeypatch, tmp_path, capsys, command) -> None:
    # --apply is gone, not deprecated: a stale script must fail loudly rather
    # than silently writing (or silently previewing).
    def _explode(*args, **kwargs):
        raise AssertionError("handler must not run for a rejected invocation")

    for attr in (
        "RunBundleImporter",
        "ArtifactBundleImporter",
        "ArtifactLineageImporter",
        "ReportBundleImporter",
        "SweepBundleImporter",
        "RunStateRepairer",
    ):
        monkeypatch.setattr(f"wandb_migrate.cli.{attr}", _explode)

    with pytest.raises(SystemExit) as excinfo:
        main([command, str(tmp_path), "--apply"])
    err = capsys.readouterr().err

    assert excinfo.value.code == 2
    assert "unrecognized arguments: --apply" in err


@pytest.mark.parametrize(
    "command", ["import-lineage", "import-reports", "repair-run-states"]
)
def test_yes_is_only_offered_where_something_gets_deleted(
    monkeypatch, tmp_path, capsys, command
) -> None:
    # --yes belongs to the three commands that own a destructive flag. The
    # commands that only write (or mutate run states) must not grow a
    # confirmation flag that implies they delete something.
    for attr in ("ArtifactLineageImporter", "ReportBundleImporter", "RunStateRepairer"):
        monkeypatch.setattr(f"wandb_migrate.cli.{attr}", lambda: None)

    with pytest.raises(SystemExit) as excinfo:
        main([command, str(tmp_path), "--yes"])
    err = capsys.readouterr().err

    assert excinfo.value.code == 2
    assert "unrecognized arguments: --yes" in err


def test_import_runs_replace_existing_requires_yes(monkeypatch, tmp_path, capsys) -> None:
    calls = _record_import_bundle(
        monkeypatch, "RunBundleImporter", tmp_path / "target" / "mapping.json"
    )

    with pytest.raises(SystemExit) as excinfo:
        main(["import-runs", str(tmp_path), "--replace-existing-runs"])
    err = capsys.readouterr().err

    assert excinfo.value.code == 2
    assert calls == []  # refused before any W&B work
    assert "--replace-existing-runs" in err
    assert "deletes the selected target runs" in err
    assert "repair ids" in err
    assert "--dry-run to preview" in err
    assert "--yes to proceed" in err


def test_import_runs_replace_existing_proceeds_with_yes(monkeypatch, tmp_path, capsys) -> None:
    calls = _record_import_bundle(
        monkeypatch, "RunBundleImporter", tmp_path / "target" / "mapping.json"
    )

    status = main(["import-runs", str(tmp_path), "--replace-existing-runs", "--yes"])
    capsys.readouterr()

    assert status == 0
    assert len(calls) == 1
    assert calls[0]["apply"] is True
    assert calls[0]["replace_existing"] is True


def test_import_runs_replace_existing_dry_run_needs_no_yes(monkeypatch, tmp_path, capsys) -> None:
    calls = _record_import_bundle(
        monkeypatch, "RunBundleImporter", tmp_path / "target" / "mapping.json"
    )

    status = main(["import-runs", str(tmp_path), "--replace-existing-runs", "--dry-run"])
    capsys.readouterr()

    assert status == 0
    assert len(calls) == 1
    assert calls[0]["apply"] is False
    assert calls[0]["replace_existing"] is True


def test_import_runs_exits_nonzero_when_any_run_fails(monkeypatch, tmp_path, capsys) -> None:
    """A pass that completes with per-run errors exits 1, not 0.

    The import still attempts every selected run (the errors are accumulated,
    never raised), so the nonzero exit is the only machine-readable signal a
    chained workflow gets that some runs did not land.
    """

    class FailingImporter:
        def import_bundle(self, **kwargs):
            self.errors = [{"id": "r1", "error": "ValueError: boom"}]
            return tmp_path / "target" / "mapping.json"

    monkeypatch.setattr("wandb_migrate.cli.RunBundleImporter", lambda: FailingImporter())

    status = main(["import-runs", str(tmp_path)])
    capsys.readouterr()

    assert status == 1


def test_import_artifacts_replace_target_sequence_requires_yes(
    monkeypatch, tmp_path, capsys
) -> None:
    calls = _record_import_bundle(
        monkeypatch, "ArtifactBundleImporter", tmp_path / "target" / "artifact_mapping.json"
    )

    with pytest.raises(SystemExit) as excinfo:
        main(["import-artifacts", str(tmp_path), "--replace-target-sequence"])
    err = capsys.readouterr().err

    assert excinfo.value.code == 2
    assert calls == []
    assert "--replace-target-sequence" in err
    assert "deletes the target artifact collection" in err
    assert "--dry-run to preview" in err
    assert "--yes to proceed" in err


def test_import_artifacts_replace_target_sequence_proceeds_with_yes(
    monkeypatch, tmp_path, capsys
) -> None:
    calls = _record_import_bundle(
        monkeypatch, "ArtifactBundleImporter", tmp_path / "target" / "artifact_mapping.json"
    )

    status = main(["import-artifacts", str(tmp_path), "--replace-target-sequence", "--yes"])
    capsys.readouterr()

    assert status == 0
    assert len(calls) == 1
    assert calls[0]["apply"] is True
    assert calls[0]["options"].replace_target_sequence is True


def test_import_artifacts_replace_target_sequence_dry_run_needs_no_yes(
    monkeypatch, tmp_path, capsys
) -> None:
    calls = _record_import_bundle(
        monkeypatch, "ArtifactBundleImporter", tmp_path / "target" / "artifact_mapping.json"
    )

    status = main(["import-artifacts", str(tmp_path), "--replace-target-sequence", "--dry-run"])
    capsys.readouterr()

    assert status == 0
    assert len(calls) == 1
    assert calls[0]["apply"] is False
    assert calls[0]["options"].replace_target_sequence is True


def test_import_sweeps_recreate_requires_yes(monkeypatch, tmp_path, capsys) -> None:
    calls = _record_import_bundle(
        monkeypatch, "SweepBundleImporter", tmp_path / "target" / "sweep_mapping.json"
    )

    with pytest.raises(SystemExit) as excinfo:
        main(["import-sweeps", str(tmp_path), "--recreate"])
    err = capsys.readouterr().err

    assert excinfo.value.code == 2
    assert calls == []
    assert (
        "wandb-migrate: --recreate deletes the mapped target sweeps and their "
        "member runs. Re-run with --dry-run to preview, or add --yes to proceed."
        in err
    )


def test_import_sweeps_recreate_proceeds_with_yes(monkeypatch, tmp_path, capsys) -> None:
    calls = _record_import_bundle(
        monkeypatch, "SweepBundleImporter", tmp_path / "target" / "sweep_mapping.json"
    )

    status = main(["import-sweeps", str(tmp_path), "--recreate", "--yes"])
    capsys.readouterr()

    assert status == 0
    assert len(calls) == 1
    assert calls[0]["apply"] is True
    assert calls[0]["recreate"] is True


def test_import_sweeps_recreate_dry_run_needs_no_yes(monkeypatch, tmp_path, capsys) -> None:
    calls = _record_import_bundle(
        monkeypatch, "SweepBundleImporter", tmp_path / "target" / "sweep_mapping.json"
    )

    status = main(["import-sweeps", str(tmp_path), "--recreate", "--dry-run"])
    capsys.readouterr()

    assert status == 0
    assert len(calls) == 1
    assert calls[0]["apply"] is False
    assert calls[0]["recreate"] is True


def test_yes_without_a_destructive_flag_is_harmless(monkeypatch, tmp_path, capsys) -> None:
    calls = _record_import_bundle(
        monkeypatch, "RunBundleImporter", tmp_path / "target" / "mapping.json"
    )

    status = main(["import-runs", str(tmp_path), "--yes"])
    capsys.readouterr()

    assert status == 0
    assert len(calls) == 1
    assert calls[0]["apply"] is True
    assert calls[0]["replace_existing"] is False


def test_prune_runs_command_prunes_by_default(monkeypatch, tmp_path, capsys) -> None:
    captured: dict[str, object] = {}

    def fake_prune(bundle_root, **kwargs):
        captured.update(kwargs)
        captured["bundle_root"] = bundle_root
        return {"pruned_runs": 1, "dry_run": kwargs["dry_run"]}

    monkeypatch.setattr("wandb_migrate.cli.prune_run_payloads", fake_prune)

    status = main(["prune-runs", str(tmp_path), "--run-id", "r1", "--force"])
    payload = json.loads(capsys.readouterr().out)

    assert status == 0
    assert captured["dry_run"] is False
    assert captured["run_ids"] == ("r1",)
    assert payload["dry_run"] is False


def test_prune_runs_command_passes_dry_run(monkeypatch, tmp_path, capsys) -> None:
    captured: dict[str, object] = {}

    def fake_prune(bundle_root, **kwargs):
        captured.update(kwargs)
        return {"pruned_runs": 1, "dry_run": kwargs["dry_run"]}

    monkeypatch.setattr("wandb_migrate.cli.prune_run_payloads", fake_prune)

    status = main(["prune-runs", str(tmp_path), "--run-id", "r1", "--force", "-n"])
    payload = json.loads(capsys.readouterr().out)

    assert status == 0
    assert captured["dry_run"] is True
    assert payload["dry_run"] is True


def test_replay_system_events_from_file(monkeypatch, tmp_path, capsys) -> None:
    events = tmp_path / "wandb-events.jsonl"
    events.write_text('{"system.cpu":1.0,"_wandb":true}\n')

    monkeypatch.setenv("WANDB_BASE_URL", "https://api.wandb.ai")
    monkeypatch.setenv("WANDB_API_KEY", "dest-key")

    class FakeReplayer:
        def replay(self, **kwargs):
            assert kwargs["lines"] == ['{"system.cpu":1.0,"_wandb":true}']
            assert kwargs["dest"].path == "entity/project"
            assert kwargs["dest_base_url"] == "https://api.wandb.ai"
            assert kwargs["dest_api_key"] == "dest-key"
            return {"destination": "entity/project/run1", "uploaded": 1, "verified": 1}

    monkeypatch.setattr("wandb_migrate.cli.SystemEventsReplayer", lambda **_: FakeReplayer())

    status = main(
        [
            "replay-system-events",
            "--events-file",
            str(events),
            "--dest",
            "entity/project",
        ]
    )
    payload = json.loads(capsys.readouterr().out)

    assert status == 0
    assert payload["uploaded"] == 1


def test_replay_console_logs_from_file(monkeypatch, tmp_path, capsys) -> None:
    logs = tmp_path / "console_logs.jsonl"
    logs.write_text(
        '{"label":"rank_0","level":"info","line":"step 1","number":0,"timestamp":"t0"}\n'
    )

    monkeypatch.setenv("WANDB_BASE_URL", "https://api.wandb.ai")
    monkeypatch.setenv("WANDB_API_KEY", "dest-key")

    class FakeReplayer:
        def replay(self, **kwargs):
            assert kwargs["rows"] == [
                {
                    "label": "rank_0",
                    "level": "info",
                    "line": "step 1",
                    "number": 0,
                    "timestamp": "t0",
                }
            ]
            assert kwargs["dest"].path == "entity/project"
            assert kwargs["dest_base_url"] == "https://api.wandb.ai"
            assert kwargs["dest_api_key"] == "dest-key"
            return {"destination": "entity/project/run1", "uploaded": 1, "verified": 1}

    monkeypatch.setattr("wandb_migrate.cli.ConsoleLogsReplayer", lambda **_: FakeReplayer())

    status = main(
        [
            "replay-console-logs",
            "--logs-file",
            str(logs),
            "--dest",
            "entity/project",
        ]
    )
    payload = json.loads(capsys.readouterr().out)

    assert status == 0
    assert payload["uploaded"] == 1


def test_verify_project_cli_passes_concurrency_and_options(monkeypatch, tmp_path) -> None:
    recorded_options = []

    class FakeProjectVerifier:
        def __init__(self, options) -> None:
            recorded_options.append(options)

        def verify(self) -> int:
            return 0

    monkeypatch.setattr("wandb_migrate.cli.ProjectVerifier", FakeProjectVerifier)

    status = main([
        "verify-project",
        str(tmp_path / "bundle"),
        "--target",
        "custom/target",
        "--concurrency",
        "4",
        "--include-comments",
        "--deep-media",
    ])

    assert status == 0
    assert len(recorded_options) == 1
    opts = recorded_options[0]
    assert opts.concurrency == 4
    assert opts.target == "custom/target"
    assert opts.include_comments is True
    assert opts.deep_media is True


def test_verify_batch_cli_passes_concurrency_and_options(monkeypatch, tmp_path) -> None:
    recorded_options = []

    class FakeBatchVerifier:
        def __init__(self, options) -> None:
            recorded_options.append(options)

        def run(self) -> int:
            return 0

    monkeypatch.setattr("wandb_migrate.cli.BatchVerifyOrchestrator", FakeBatchVerifier)

    pairs_file = tmp_path / "pairs.txt"
    pairs_file.write_text("acme/widgets beta/widgets\n")

    status = main([
        "verify-batch",
        str(pairs_file),
        "--concurrency",
        "3",
        "--include-comments",
        "--deep-media",
    ])

    assert status == 0
    assert len(recorded_options) == 1
    opts = recorded_options[0]
    assert opts.concurrency == 3
    assert opts.include_comments is True
    assert opts.deep_media is True



# ---------------------------------------------------------------------------
# Every invocation closes with its wall-clock time; partition passes are scoped.
# ---------------------------------------------------------------------------


def test_every_command_reports_its_total_duration(tmp_path, capsys) -> None:
    status = main(["plan", "src-e/src-p", "tgt-e/tgt-p", "--out", str(tmp_path / "spec.json")])

    err = capsys.readouterr().err
    assert status == 0
    last = err.strip().splitlines()[-1]
    assert re.fullmatch(
        r"\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}[^\]]*\] wandb-migrate: plan finished in "
        r"\d+\.\ds \(exit 0\)",
        last,
    ), last


def test_run_ids_file_scopes_every_line_with_the_partition_name(tmp_path, capsys) -> None:
    # prune-runs is local-only, so the strict id check fails against an empty
    # bundle — which is enough to see the scope on both the error and the
    # closing duration line, and that it does not leak past the command.
    partition = tmp_path / "partition_009.txt"
    partition.write_text("r1\n")
    (tmp_path / "bundle").mkdir()

    status = main(
        ["prune-runs", str(tmp_path / "bundle"), "--run-ids-file", str(partition), "--dry-run"]
    )

    err = capsys.readouterr().err
    assert status == 1
    lines = [line for line in err.splitlines() if "wandb-migrate:" in line]
    assert lines and all("[partition_009] wandb-migrate:" in line for line in lines), err
    assert "prune-runs finished in " in lines[-1] and "(exit 1)" in lines[-1]

    main(["plan", "a/b", "c/d", "--out", str(tmp_path / "spec.json")])
    assert "[partition_009]" not in capsys.readouterr().err


def test_version_flag_reports_the_single_sourced_release(capsys) -> None:
    import tomllib
    from pathlib import Path

    import pytest

    import wandb_migrate
    from wandb_migrate.cli import main

    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    expected = tomllib.loads(pyproject.read_text())["project"]["version"]
    assert wandb_migrate.__version__ == expected  # one source of truth
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    assert out.startswith(f"wandb-migrate {expected} (wandb ") and "python" in out


def test_import_runs_forwards_target_and_run_id_to_the_importer(tmp_path, monkeypatch) -> None:
    # --target and --run-id were only ever parsed, never dispatched, by tests.
    from wandb_migrate import cli
    from wandb_migrate.cli import main

    monkeypatch.setenv("WANDB_BASE_URL", "https://api.wandb.ai")
    monkeypatch.setenv("WANDB_API_KEY", "x" * 40)
    seen = {}

    class Importer:
        errors: list = []

        def import_bundle(self, **kwargs):
            seen.update(kwargs)
            return tmp_path / "target" / "mapping.json"

    monkeypatch.setattr(cli, "RunBundleImporter", Importer)
    status = main(["import-runs", str(tmp_path), "--target", "e/p", "--run-id", "r1", "--run-id", "r2", "-n"])

    assert status == 0
    assert seen["target"].path == "e/p"
    assert seen["run_ids"] == ("r1", "r2")
    assert seen["apply"] is False


def test_cli_sets_default_wandb_application_and_preserves_override(
    tmp_path, monkeypatch
) -> None:
    import os

    from wandb_migrate.cli import main
    from wandb_migrate.sdk_settings import WANDB_APPLICATION, WANDB_APPLICATION_ENV_VAR

    monkeypatch.delenv(WANDB_APPLICATION_ENV_VAR, raising=False)
    out = tmp_path / "spec1.json"
    assert main(["plan", "s/p", "t/p", "--out", str(out)]) == 0
    assert os.environ[WANDB_APPLICATION_ENV_VAR] == WANDB_APPLICATION

    monkeypatch.setenv(WANDB_APPLICATION_ENV_VAR, "   ")
    out2 = tmp_path / "spec2.json"
    assert main(["plan", "s/p", "t/p", "--out", str(out2)]) == 0
    assert os.environ[WANDB_APPLICATION_ENV_VAR] == WANDB_APPLICATION

    monkeypatch.setenv(WANDB_APPLICATION_ENV_VAR, "custom-wrapper")
    out3 = tmp_path / "spec3.json"
    assert main(["plan", "s/p", "t/p", "--out", str(out3)]) == 0
    assert os.environ[WANDB_APPLICATION_ENV_VAR] == "custom-wrapper"


@pytest.mark.parametrize("old_mode", ["sdk", "native"])
def test_history_import_rejects_old_mode_names(old_mode, capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["export-runs", "a/b", "c/d", "--history-import", old_mode])
    assert exc.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


@pytest.mark.parametrize(("argv", "expected"), [([], "relog"), (["--history-import", "relog"], "relog"), (["--history-import", "parquet"], "parquet")])
def test_export_runs_forwards_history_import(monkeypatch, tmp_path, capsys, argv, expected) -> None:
    seen: dict[str, object] = {}
    _fake_run_exporter(monkeypatch, seen)

    main(["export-runs", "a/b", "c/d", "--out", str(tmp_path), *argv])

    assert seen["history_import"] == expected


@pytest.mark.parametrize(("argv", "expected"), [([], "relog"), (["--history-import", "relog"], "relog"), (["--history-import", "parquet"], "parquet")])
def test_import_runs_forwards_history_import(monkeypatch, tmp_path, capsys, argv, expected) -> None:
    calls = _record_import_bundle(
        monkeypatch, "RunBundleImporter", tmp_path / "target" / "mapping.json"
    )
    assert main(["import-runs", str(tmp_path), *argv]) == 0
    capsys.readouterr()
    assert calls[0]["history_import"] == expected


@pytest.mark.parametrize("command", ["migrate", "migrate-batch"])
@pytest.mark.parametrize(("argv", "expected"), [([], "relog"), (["--history-import", "relog"], "relog"), (["--history-import", "parquet"], "parquet")])
def test_pipeline_commands_forward_history_import(monkeypatch, tmp_path, command, argv, expected) -> None:
    captured: dict[str, object] = {}

    class FakeOrchestrator:
        def __init__(self, options):
            captured["options"] = options

        def run(self) -> int:
            return 0

    monkeypatch.setattr("wandb_migrate.cli.MigrateOrchestrator", FakeOrchestrator)
    monkeypatch.setattr("wandb_migrate.cli.BatchMigrateOrchestrator", FakeOrchestrator)
    for name in ("WANDB_SRC_BASE_URL", "WANDB_SRC_API_KEY", "WANDB_DST_BASE_URL", "WANDB_DST_API_KEY"):
        monkeypatch.setenv(name, "set")
    if command == "migrate":
        args = ["migrate", "a/b", "c/d", "--out", str(tmp_path)]
    else:
        pairs = tmp_path / "pairs.txt"
        pairs.write_text("a/b c/d\n")
        args = ["migrate-batch", str(pairs)]
    assert main([*args, *argv]) == 0
    assert captured["options"].history_import == expected
