"""The quality gate guards everything else, so it is tested too."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("coverage_gate", ROOT / "scripts" / "coverage_gate.py")
gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gate)


def _file(percent: float, functions: dict | None = None) -> dict:
    return {"summary": {"percent_covered": percent}, "functions": functions or {}}


def test_module_below_its_floor_fails_and_new_modules_need_the_default() -> None:
    files = {"src/wandb_migrate/a.py": _file(79.0), "src/wandb_migrate/new.py": _file(50.0)}
    failures = gate.check_module_floors(files, {"module_floors": {"src/wandb_migrate/a.py": 80.0}})
    assert len(failures) == 2
    assert "a.py" in failures[0] and "new.py" in failures[1]
    assert not gate.check_module_floors(
        {"src/wandb_migrate/a.py": _file(80.0)}, {"module_floors": {"src/wandb_migrate/a.py": 80.0}}
    )


def test_untested_handler_fails_unless_known_and_known_list_only_shrinks() -> None:
    functions = {
        "_handle_a": {"summary": {"covered_lines": 0}},
        "_handle_b": {"summary": {"covered_lines": 4}},
    }
    files = {gate.CLI_FILE: _file(90.0, functions)}
    assert "_handle_a" in gate.check_cli_handlers(files, {})[0]
    assert not gate.check_cli_handlers(files, {"known_untested_handlers": ["_handle_a"]})
    stale = gate.check_cli_handlers(files, {"known_untested_handlers": ["_handle_a", "_handle_b"]})
    assert stale and "tested now" in stale[0]


def test_untested_option_fails_unless_known(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(gate, "all_cli_options", lambda: {("cmd", "--x"), ("cmd", "--y")})
    report = tmp_path / "options.json"
    report.write_text(json.dumps([["cmd", "--x"]]))
    failures = gate.check_cli_options(report, {})
    assert len(failures) == 1 and "cmd --y" in failures[0]
    assert not gate.check_cli_options(report, {"known_untested_options": ["cmd --y"]})


def test_every_component_has_a_live_test() -> None:
    live = (ROOT / "tests" / "live" / "test_edge_cases.py").read_text()
    for component, spec in gate.COMPONENTS.items():
        assert f"def {spec['live_test']}(" in live, component


def test_option_recorder_sees_flags_passed_through_main(tmp_path, request) -> None:
    # The recorder in conftest.py must observe real CLI parses, or the option
    # rule would report every flag as untested. Looked up through pytest's
    # plugin manager: tests/live/conftest.py shadows it in sys.modules.
    from wandb_migrate import cli

    conftest = next(
        plugin
        for plugin in request.config.pluginmanager.get_plugins()
        if getattr(plugin, "__file__", None)
        and Path(plugin.__file__).resolve() == ROOT / "tests" / "conftest.py"
    )
    pair = ("plan", "--out")
    had = pair in conftest._parsed_options
    conftest._parsed_options.discard(pair)
    try:
        cli.main(["plan", "src/p", "dst/p", "--out", str(tmp_path / "spec.json")])
        assert pair in conftest._parsed_options
    finally:
        if had:
            conftest._parsed_options.add(pair)


def test_line_ranges_are_compact() -> None:
    assert gate._ranges([1, 2, 3, 7, 9, 10]) == "1-3, 7, 9-10"


def test_src_change_without_changelog_entry_fails() -> None:
    changelog = "## [Unreleased]\n\n## [0.2.0] - x\n"
    src = {"src/wandb_migrate/runs.py"}
    assert gate.check_changelog(src, [], changelog, "0.2.0")  # touched nothing
    assert gate.check_changelog(src | {"CHANGELOG.md"}, [], changelog, "0.2.0")  # touched, no entry
    assert not gate.check_changelog(src, ["- Fixed x"], changelog, "0.2.0")
    assert not gate.check_changelog({"docs/testing.md"}, [], changelog, "0.2.0")  # docs-only


def test_version_without_changelog_heading_fails() -> None:
    assert gate.check_version_heading("## [0.1.0] - x\n", "0.2.0")
    assert not gate.check_version_heading("## [0.2.0] - x\n", "0.2.0")


def test_ratchet_growth_detection() -> None:
    assert gate._grown(["a"], ["a", "b"]) == ["b"]
    assert gate._grown({"f": 2}, {"f": 3, "g": 1}) == ["f", "g"]
    assert gate._grown({"f": 2}, {"f": 1}) == []


def test_diff_policy_small_changes_must_be_fully_covered() -> None:
    assert gate.diff_coverage_failure(0, 0) is None
    assert gate.diff_coverage_failure(9, 10) is not None  # one untested line of a small fix
    assert gate.diff_coverage_failure(10, 10) is None
    assert gate.diff_coverage_failure(90, 100) is None
    assert gate.diff_coverage_failure(89, 100) is not None
