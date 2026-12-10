"""Tests for the ``migrate-batch`` command and its orchestrator.

The per-project pipeline is ``MigrateOrchestrator``, already covered by
test_migrate.py, so these tests replace it with a fake that records the
``MigrateOptions`` it received (proving flag forwarding, bundle naming, and
strict sequential order) and returns a scripted exit status per project.
The pairs-file parsing, batch report, skip logic, and exit codes are
exercised for real through the CLI.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from wandb_migrate.cli import main
from wandb_migrate.migrate import MigrateOptions

SRC_ENV = ("https://source.example.com", "src-key")
DST_ENV = ("https://target.example.com", "dst-key")


@pytest.fixture(autouse=True)
def _migrate_env(monkeypatch):
    """migrate-batch reads migrate's dedicated four-variable set."""
    monkeypatch.setenv("WANDB_SRC_BASE_URL", SRC_ENV[0])
    monkeypatch.setenv("WANDB_SRC_API_KEY", SRC_ENV[1])
    monkeypatch.setenv("WANDB_DST_BASE_URL", DST_ENV[0])
    monkeypatch.setenv("WANDB_DST_API_KEY", DST_ENV[1])
    monkeypatch.delenv("WANDB_BASE_URL", raising=False)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)


def _record_migrations(monkeypatch, *, statuses=None, raises=None):
    """Fake the per-project MigrateOrchestrator inside the batch loop.

    ``statuses`` maps a source path to the exit status its run() returns
    (default 0); ``raises`` maps a source path to an exception run() raises
    instead. Returns the list of MigrateOptions received, in call order.
    """
    received: list[MigrateOptions] = []
    statuses = statuses or {}
    raises = raises or {}

    class FakeOrchestrator:
        def __init__(self, options: MigrateOptions) -> None:
            self._options = options

        def run(self) -> int:
            received.append(self._options)
            error = raises.get(self._options.source)
            if error is not None:
                raise error
            return statuses.get(self._options.source, 0)

    monkeypatch.setattr("wandb_migrate.batch.MigrateOrchestrator", FakeOrchestrator)
    return received


def _write_pairs(tmp_path: Path, text: str) -> Path:
    pairs_file = tmp_path / "pairs.txt"
    pairs_file.write_text(text, encoding="utf-8")
    return pairs_file


def _read_report(pairs_file: Path) -> dict:
    return json.loads(
        pairs_file.with_name(f"{pairs_file.name}.report.json").read_text()
    )


def test_migrates_every_pair_sequentially_and_records_the_report(
    monkeypatch, tmp_path, capsys
) -> None:
    received = _record_migrations(monkeypatch)
    pairs_file = _write_pairs(
        tmp_path,
        "# comment rows and blanks are ignored\n"
        "\n"
        "acme/widgets  beta/widgets-copy\n"
        "acme/gadgets  beta/gadgets-copy\n",
    )

    status = main(["migrate-batch", str(pairs_file)])
    summary = json.loads(capsys.readouterr().out)

    assert status == 0
    assert [options.source for options in received] == [
        "acme/widgets",
        "acme/gadgets",
    ]
    assert received[0].target == "beta/widgets-copy"
    assert received[0].bundle == (
        Path(".wandb-migrate") / "bundles" / "acme_widgets_to_beta_widgets-copy"
    )
    assert received[1].bundle == (
        Path(".wandb-migrate") / "bundles" / "acme_gadgets_to_beta_gadgets-copy"
    )
    assert summary["projects_total"] == 2
    assert summary["projects_imported"] == 2
    assert summary["projects_ok"] == 0
    assert summary["projects_failed"] == 0
    report = _read_report(pairs_file)
    assert report["pairs_file"] == str(pairs_file)
    assert (
        report["projects"]["acme/widgets -> beta/widgets-copy"]["status"] == "imported"
    )
    assert report["projects"]["acme/gadgets -> beta/gadgets-copy"]["exit_code"] == 0


def test_migrates_every_pair_with_verify_flag_records_ok(
    monkeypatch, tmp_path, capsys
) -> None:
    received = _record_migrations(monkeypatch)
    pairs_file = _write_pairs(
        tmp_path,
        "acme/widgets  beta/widgets-copy\n",
    )

    status = main(["migrate-batch", str(pairs_file), "--verify"])
    summary = json.loads(capsys.readouterr().out)

    assert status == 0
    assert received[0].verify is True
    assert summary["projects_ok"] == 1
    assert summary["projects_imported"] == 0
    report = _read_report(pairs_file)
    assert (
        report["projects"]["acme/widgets -> beta/widgets-copy"]["status"] == "ok"
    )


def test_migrate_batch_suggests_concurrency_when_greater_than_1(
    monkeypatch, tmp_path, capsys
) -> None:
    _record_migrations(monkeypatch)
    pairs_file = _write_pairs(
        tmp_path,
        "acme/widgets  beta/widgets-copy\n",
    )

    status = main([
        "migrate-batch",
        str(pairs_file),
        "--partition-size",
        "10",
        "--concurrency",
        "4",
    ])
    assert status == 0
    err = capsys.readouterr().err
    assert f"uv run wandb-migrate verify-batch {pairs_file} --concurrency 4" in err


def test_migrate_batch_suggests_include_comments(
    monkeypatch, tmp_path, capsys
) -> None:
    _record_migrations(monkeypatch)
    pairs_file = _write_pairs(
        tmp_path,
        "acme/widgets  beta/widgets-copy\n",
    )

    status = main(["migrate-batch", str(pairs_file), "--include-comments"])
    assert status == 0
    err = capsys.readouterr().err
    assert f"uv run wandb-migrate verify-batch {pairs_file} --include-comments" in err


def test_forwards_the_shared_pipeline_flags_to_every_pair(
    monkeypatch, tmp_path
) -> None:
    received = _record_migrations(monkeypatch)
    pairs_file = _write_pairs(
        tmp_path,
        "acme/widgets beta/widgets\nacme/gadgets beta/gadgets\n",
    )

    status = main(
        [
            "migrate-batch",
            str(pairs_file),
            "--resolution",
            "high",
            "--partition-size",
            "50",
            "--concurrency",
            "3",
            "--prune-verified",
            "--verify",
            "--include-comments",
            "--clear-time-filters",
            "--skip-errors",
            "--allow-ephemeral-import-run",
            "--run-filter-json",
            '{"state": "finished"}',
            "--history-page-size",
            "4000",
        ]
    )

    assert status == 0
    assert received[0] == MigrateOptions(
        source="acme/widgets",
        target="beta/widgets",
        bundle=Path(".wandb-migrate") / "bundles" / "acme_widgets_to_beta_widgets",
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
        history_page_size=4000,
        dry_run=False,
    )
    assert received[1].source == "acme/gadgets"
    assert received[1].partition_size == 50


def test_continues_past_a_failing_project_and_exits_1(
    monkeypatch, tmp_path, capsys
) -> None:
    received = _record_migrations(monkeypatch, statuses={"acme/widgets": 1})
    pairs_file = _write_pairs(
        tmp_path,
        "acme/widgets beta/widgets\nacme/gadgets beta/gadgets\n",
    )

    status = main(["migrate-batch", str(pairs_file)])
    summary = json.loads(capsys.readouterr().out)

    assert status == 1
    assert [options.source for options in received] == [
        "acme/widgets",
        "acme/gadgets",
    ]
    assert summary["projects_failed"] == 1
    assert summary["projects_imported"] == 1
    assert summary["projects_ok"] == 0
    report = _read_report(pairs_file)
    assert report["projects"]["acme/widgets -> beta/widgets"]["status"] == "failed"
    assert report["projects"]["acme/widgets -> beta/widgets"]["exit_code"] == 1
    assert report["projects"]["acme/gadgets -> beta/gadgets"]["status"] == "imported"


def test_an_unexpected_exception_is_that_projects_failure_only(
    monkeypatch, tmp_path, capsys
) -> None:
    received = _record_migrations(
        monkeypatch, raises={"acme/widgets": RuntimeError("boom")}
    )
    pairs_file = _write_pairs(
        tmp_path,
        "acme/widgets beta/widgets\nacme/gadgets beta/gadgets\n",
    )

    status = main(["migrate-batch", str(pairs_file)])
    err = capsys.readouterr().err

    assert status == 1
    assert len(received) == 2
    assert "unexpected error: boom" in err
    entry = _read_report(pairs_file)["projects"]["acme/widgets -> beta/widgets"]
    assert entry["status"] == "failed"
    assert entry["error"] == "boom"


def test_rerun_skips_pairs_the_report_records_ok(
    monkeypatch, tmp_path, capsys
) -> None:
    received = _record_migrations(monkeypatch, statuses={"acme/gadgets": 1})
    pairs_file = _write_pairs(
        tmp_path,
        "acme/widgets beta/widgets\nacme/gadgets beta/gadgets\n",
    )

    first = main(["migrate-batch", str(pairs_file)])
    capsys.readouterr()
    second = main(["migrate-batch", str(pairs_file)])
    summary = json.loads(capsys.readouterr().out)

    assert first == 1
    assert second == 1
    # widgets succeeded on the first pass, so the second pass only retries
    # gadgets.
    assert [options.source for options in received] == [
        "acme/widgets",
        "acme/gadgets",
        "acme/gadgets",
    ]
    assert summary["projects_skipped"] == 1
    assert summary["projects_failed"] == 1


def test_rerun_after_every_pair_landed_is_all_skips(
    monkeypatch, tmp_path, capsys
) -> None:
    received = _record_migrations(monkeypatch)
    pairs_file = _write_pairs(tmp_path, "acme/widgets beta/widgets\n")

    first = main(["migrate-batch", str(pairs_file)])
    capsys.readouterr()
    second = main(["migrate-batch", str(pairs_file)])
    summary = json.loads(capsys.readouterr().out)

    assert (first, second) == (0, 0)
    assert len(received) == 1
    assert summary["projects_skipped"] == 1
    assert summary["projects_ok"] == 0


def test_dry_run_forwards_to_every_pair_and_leaves_the_report_untouched(
    monkeypatch, tmp_path
) -> None:
    received = _record_migrations(monkeypatch)
    pairs_file = _write_pairs(
        tmp_path,
        "acme/widgets beta/widgets\nacme/gadgets beta/gadgets\n",
    )

    status = main(["migrate-batch", str(pairs_file), "--dry-run"])

    assert status == 0
    assert all(options.dry_run for options in received)
    # A preview proves nothing about parity, so no pair may be recorded ok.
    assert not pairs_file.with_name(f"{pairs_file.name}.report.json").exists()


def test_dry_run_still_skips_pairs_already_recorded_ok(
    monkeypatch, tmp_path, capsys
) -> None:
    received = _record_migrations(monkeypatch)
    pairs_file = _write_pairs(
        tmp_path,
        "acme/widgets beta/widgets\nacme/gadgets beta/gadgets\n",
    )
    report_path = pairs_file.with_name(f"{pairs_file.name}.report.json")

    first = main(["migrate-batch", str(pairs_file)])
    report_before = report_path.read_text()
    capsys.readouterr()
    second = main(["migrate-batch", str(pairs_file), "--dry-run"])
    summary = json.loads(capsys.readouterr().out)

    assert (first, second) == (0, 0)
    # Both pairs migrated for real on the first pass; the dry-run pass skips
    # them (they are done) and rewrites nothing.
    assert len(received) == 2
    assert summary["projects_skipped"] == 2
    assert report_path.read_text() == report_before


def test_report_flag_overrides_the_default_sibling_path(
    monkeypatch, tmp_path
) -> None:
    _record_migrations(monkeypatch)
    pairs_file = _write_pairs(tmp_path, "acme/widgets beta/widgets\n")
    report_path = tmp_path / "elsewhere" / "batch.json"

    status = main(["migrate-batch", str(pairs_file), "--report", str(report_path)])

    assert status == 0
    payload = json.loads(report_path.read_text())
    assert payload["projects"]["acme/widgets -> beta/widgets"]["status"] == "imported"
    assert not pairs_file.with_name(f"{pairs_file.name}.report.json").exists()


def test_report_is_written_after_each_pair_so_interrupts_lose_nothing(
    monkeypatch, tmp_path
) -> None:
    pairs_file = _write_pairs(
        tmp_path,
        "acme/widgets beta/widgets\nacme/gadgets beta/gadgets\n",
    )
    report_path = pairs_file.with_name(f"{pairs_file.name}.report.json")
    seen_at_second_call: list[dict] = []

    class FakeOrchestrator:
        def __init__(self, options: MigrateOptions) -> None:
            self._options = options

        def run(self) -> int:
            if self._options.source == "acme/gadgets":
                seen_at_second_call.append(json.loads(report_path.read_text()))
            return 0

    monkeypatch.setattr("wandb_migrate.batch.MigrateOrchestrator", FakeOrchestrator)

    status = main(["migrate-batch", str(pairs_file)])

    assert status == 0
    (snapshot,) = seen_at_second_call
    assert snapshot["projects"]["acme/widgets -> beta/widgets"]["status"] == "imported"


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ("acme/widgets\n", "expected 'src-entity/src-project"),
        ("acme/widgets beta/widgets extra/ref\n", "expected 'src-entity/src-project"),
        ("not-a-ref beta/widgets\n", "source must be an entity/project ref"),
        ("acme/widgets not-a-ref\n", "target must be an entity/project ref"),
        (
            "acme/widgets beta/one\nacme/widgets beta/two\n",
            "duplicate source project acme/widgets",
        ),
        (
            "acme/one beta/widgets\nacme/two beta/widgets\n",
            "duplicate target project beta/widgets",
        ),
        (
            # Distinct refs whose underscore-joined bundle names collide.
            "acme_a/one tgt_b/two\nacme/a_one tgt/b_two\n",
            "collides with the pair on line 1",
        ),
        ("# only comments\n\n", "contains no project pairs"),
    ],
)
def test_invalid_pairs_files_fail_before_any_migration(
    monkeypatch, tmp_path, capsys, rows, message
) -> None:
    received = _record_migrations(monkeypatch)
    pairs_file = _write_pairs(tmp_path, rows)

    status = main(["migrate-batch", str(pairs_file)])
    err = capsys.readouterr().err

    assert status == 2
    assert received == []
    assert message in err
    # Every parse error names the pairs file (with the offending line number
    # where one exists), so a 200-row file stays debuggable.
    assert str(pairs_file) in err


def test_missing_pairs_file_fails_fast(monkeypatch, tmp_path, capsys) -> None:
    received = _record_migrations(monkeypatch)

    status = main(["migrate-batch", str(tmp_path / "absent.txt")])
    err = capsys.readouterr().err

    assert status == 2
    assert received == []
    assert "does not exist" in err


def test_corrupt_batch_report_fails_fast(monkeypatch, tmp_path, capsys) -> None:
    received = _record_migrations(monkeypatch)
    pairs_file = _write_pairs(tmp_path, "acme/widgets beta/widgets\n")
    pairs_file.with_name(f"{pairs_file.name}.report.json").write_text("{not json")

    status = main(["migrate-batch", str(pairs_file)])
    err = capsys.readouterr().err

    assert status == 2
    assert received == []
    assert "not valid JSON" in err


def test_requires_all_four_env_vars(monkeypatch, tmp_path, capsys) -> None:
    received = _record_migrations(monkeypatch)
    monkeypatch.delenv("WANDB_SRC_API_KEY")
    monkeypatch.delenv("WANDB_DST_BASE_URL")
    pairs_file = _write_pairs(tmp_path, "acme/widgets beta/widgets\n")

    status = main(["migrate-batch", str(pairs_file)])
    err = capsys.readouterr().err

    assert status == 2
    assert received == []
    assert "migrate-batch needs" in err
    assert "WANDB_SRC_API_KEY" in err
    assert "WANDB_DST_BASE_URL" in err
    assert "not consulted by migrate-batch" in err


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--concurrency", "2"], "--concurrency"),
        (["--prune-verified"], "--prune-verified"),
        (
            ["--partition-size", "2", "--prune-verified"],
            "--prune-verified requires --verify",
        ),
        (["--run-filter-json", "{}"], "--run-filter-json"),
        (["--partition-size", "0"], "--partition-size must be >= 1"),
        (
            ["--partition-size", "2", "--run-filter-json", "not json"],
            "must decode to a JSON object",
        ),
    ],
)
def test_rejects_the_same_invalid_flag_combinations_as_migrate(
    monkeypatch, tmp_path, capsys, argv, message
) -> None:
    received = _record_migrations(monkeypatch)
    pairs_file = _write_pairs(tmp_path, "acme/widgets beta/widgets\n")

    status = main(["migrate-batch", str(pairs_file), *argv])
    err = capsys.readouterr().err

    assert status == 2
    assert received == []
    assert message in err


@pytest.mark.parametrize(
    ("candidate", "parquet", "relog"),
    [("parquet_candidates", "parquet", "relog"), ("native_candidates", "direct_copy", "sdk_replay")],
)
def test_report_records_history_import_paths_per_project(
    monkeypatch, tmp_path, capsys, candidate, parquet, relog
) -> None:
    monkeypatch.chdir(tmp_path)

    class FakeOrchestrator:
        def __init__(self, options: MigrateOptions) -> None:
            self._options = options

        def run(self) -> int:
            bundle = self._options.bundle
            bundle.mkdir(parents=True)
            (bundle / "manifest.json").write_text(
                json.dumps(
                    {
                        "native_history_eligibility": {"runs": 3, candidate: 1},
                        "native_history_import": {
                            parquet: 1,
                            relog: 2,
                            "fallback_scenarios": {
                                "fork_or_rewind": 1,
                                "artifact_reference": 0,
                                "history_mismatch": 1,
                            },
                            "unavailable_reasons": {},
                        },
                    }
                )
            )
            return 0

    monkeypatch.setattr("wandb_migrate.batch.MigrateOrchestrator", FakeOrchestrator)
    pairs_file = _write_pairs(tmp_path, "acme/widgets  beta/widgets-copy\n")

    assert main(["migrate-batch", str(pairs_file), "--history-import", "parquet"]) == 0

    summary = json.loads(capsys.readouterr().out)
    report = _read_report(pairs_file)
    entry = report["projects"]["acme/widgets -> beta/widgets-copy"]
    assert entry["history_import_paths"]["import"]["parquet"] == 1
    assert entry["history_import_paths"]["export"]["parquet_candidates"] == 1
    totals = report["history_import_paths"]["totals"]
    assert totals["parquet"] == 1 and totals["relog"] == 2
    assert totals["fallback_scenarios"]["fork_or_rewind"] == 1
    assert summary["history_import_paths"] == report["history_import_paths"]


def test_history_path_report_tolerates_projects_without_import_counts(tmp_path):
    from wandb_migrate.batch import _batch_history_import_paths, history_import_paths

    (tmp_path / "manifest.json").write_text("[]")
    assert history_import_paths(tmp_path) == {}
    report = _batch_history_import_paths([
        {"source": "a/b", "target": "c/d", "history_import_paths": {}},
        {"source": "a/e", "target": "c/f", "history_import_paths": {
            "import": {"parquet": 1, "relog": 2},
        }},
    ])
    assert report["totals"]["parquet"] == 1
    assert report["totals"]["relog"] == 2
    assert "a/b -> c/d" not in report["projects"]
