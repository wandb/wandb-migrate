"""Coverage gate: every feature stays tested, and new code arrives with tests.

Reads the coverage JSON written by ``pytest --cov`` and enforces five rules
against ``tests/quality/coverage_baseline.json``:

1. **Per-module floors (ratchet).** No module may drop below its recorded
   floor. A single project-wide percentage would let a well-tested module
   mask an untested one (registry.py sat at 11% under an 81% total).
2. **Every CLI command handler runs in at least one test.** A ``_handle_*``
   function no test executes is a shipped feature nothing checks. The known
   gaps are listed in the baseline and that list may only shrink.
3. **Every command option is exercised.** Each ``--flag`` of each command
   must be passed through the real CLI parser by at least one test (recorded
   by ``tests/conftest.py``). Known gaps are listed in the baseline and may
   only shrink.
5. **Changes are recorded.** A change under ``src/`` must update
   CHANGELOG.md, and the pyproject version must have a CHANGELOG heading,
   so every release says what it changed (and what a rollback undoes).
4. **Changed lines are covered.** Executable ``src/`` lines changed relative
   to the merge base with the base branch must be exercised by the suite, so
   a new feature or fix cannot land without a test reaching it.

Run via ``scripts/check.sh``; standalone:
``python scripts/coverage_gate.py coverage.json [--base origin/main]``.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "tests" / "quality" / "coverage_baseline.json"
CLI_FILE = "src/wandb_migrate/cli.py"
# A module added after the baseline was recorded must meet this from day one.
NEW_MODULE_FLOOR = 85.0
LIVE_SUITE = ROOT / "tests" / "live" / "test_edge_cases.py"
# Changed-lines policy (tune deliberately; see diff_coverage_failure).
SMALL_DIFF_LINES = 10
DIFF_COVERAGE_MIN_PERCENT = 90.0

# Every component the tool migrates: the modules that implement it, and the
# live end-to-end test that proves it against a real server. Adding a
# component means adding a row here AND its live test, or the gate fails.
COMPONENTS: dict[str, dict] = {
    "runs (config/summary/history)": {"modules": ["runs.py", "source_reads.py", "verify.py"], "live_test": "test_component_runs"},
    "run metadata (group/job_type/tags)": {"modules": ["runs.py"], "live_test": "test_component_run_metadata_group_job_type_tags"},
    "run terminal states": {"modules": ["runs.py"], "live_test": "test_component_run_terminal_states"},
    "run files": {"modules": ["runs.py"], "live_test": "test_component_runs"},
    "media": {"modules": ["media.py"], "live_test": "test_component_runs"},
    "system events": {"modules": ["system_events.py"], "live_test": "test_component_runs"},
    "console logs": {"modules": ["console_logs.py"], "live_test": "test_component_runs"},
    "artifacts": {"modules": ["artifacts.py"], "live_test": "test_component_artifacts"},
    "lineage": {"modules": ["artifacts.py"], "live_test": "test_component_lineage"},
    "reports": {"modules": ["reports.py"], "live_test": "test_component_reports"},
    "sweeps": {"modules": ["sweeps.py"], "live_test": "test_component_sweeps"},
    "registry": {"modules": ["registry.py"], "live_test": "test_component_registry"},
    "audit / exact-parity verdict": {"modules": ["audit.py", "verify.py"], "live_test": "test_migrate_proves_exact_parity"},
    "orchestration (migrate/migrate-batch)": {"modules": ["migrate.py", "batch.py", "partitions.py"], "live_test": "test_migrate_proves_exact_parity"},
}


def diff_coverage_failure(covered: int, total: int) -> str | None:
    """Decide whether the changed-line coverage of a diff is acceptable.

    ``covered`` of ``total`` executable src lines changed vs the base branch
    were run by the suite. Return a failure message, or None to pass.
    """
    # Docs- or test-only change: nothing executable to cover.
    if total == 0:
        return None
    # A small diff is usually a targeted fix; one untested line in it is the
    # whole fix untested, so small diffs need every line covered.
    if total <= SMALL_DIFF_LINES:
        if covered < total:
            return (
                f"changed lines covered {covered}/{total}: a change of "
                f"<= {SMALL_DIFF_LINES} executable lines must be fully covered"
            )
        return None
    percent = 100.0 * covered / total
    if percent < DIFF_COVERAGE_MIN_PERCENT:
        return (
            f"changed lines covered {covered}/{total} ({percent:.0f}%), below "
            f"{DIFF_COVERAGE_MIN_PERCENT:.0f}% — add tests that reach the lines below"
        )
    return None


def _percent(summary: dict) -> float:
    return float(summary.get("percent_covered", 0.0))


def check_module_floors(files: dict, baseline: dict) -> list[str]:
    floors = baseline.get("module_floors", {})
    failures = []
    for path, data in sorted(files.items()):
        if not path.startswith("src/"):
            continue
        actual = _percent(data["summary"])
        floor = floors.get(path, NEW_MODULE_FLOOR)
        if actual + 1e-9 < floor:
            label = "recorded floor" if path in floors else "new-module floor"
            failures.append(
                f"{path}: coverage {actual:.1f}% is below its {label} {floor:.1f}% "
                "— add tests for the code you changed or added"
            )
    return failures


def check_components(files: dict) -> list[str]:
    """Print per-component unit coverage; require a live test per component."""
    live_tests = set(re.findall(r"^def (test_\w+)", LIVE_SUITE.read_text(), re.M))
    failures = []
    print("component coverage (unit suite; live suite proves each against a real server):")
    for component, spec in COMPONENTS.items():
        percents = []
        for module in spec["modules"]:
            data = files.get(f"src/wandb_migrate/{module}")
            if data is None:
                failures.append(f"component {component!r} names unknown module {module}")
                continue
            percents.append(f"{module} {_percent(data['summary']):.0f}%")
        print(f"  {component:<40} {', '.join(percents)}")
        if spec["live_test"] not in live_tests:
            failures.append(
                f"component {component!r} has no live test {spec['live_test']}() in "
                f"{LIVE_SUITE.relative_to(ROOT)}"
            )
    return failures


def check_cli_handlers(files: dict, baseline: dict) -> list[str]:
    functions = files.get(CLI_FILE, {}).get("functions", {})
    untested = {
        name
        for name, data in functions.items()
        if name.startswith("_handle_") and data["summary"]["covered_lines"] == 0
    }
    known = set(baseline.get("known_untested_handlers", []))
    failures = [
        f"{CLI_FILE}: command handler {name}() is never executed by any test — "
        "every command needs at least one test that runs it"
        for name in sorted(untested - known)
    ]
    fixed = sorted(known - untested)
    if fixed:
        failures.append(
            f"handler(s) {fixed} are tested now — remove them from "
            "known_untested_handlers in tests/quality/coverage_baseline.json so they stay tested"
        )
    return failures


def all_cli_options() -> set[tuple[str, str]]:
    from wandb_migrate.cli import long_flags, subcommand_parsers

    return {
        (command, flag)
        for command, parser in subcommand_parsers().items()
        for flag in long_flags(parser)
    }


def check_cli_options(options_json: Path, baseline: dict) -> list[str]:
    exercised = {tuple(pair) for pair in json.loads(options_json.read_text())}
    untested = all_cli_options() - exercised
    known = {tuple(pair.split(" ", 1)) for pair in baseline.get("known_untested_options", [])}
    failures = [
        f"option `{command} {flag}` is never passed by any test — add a test that "
        "runs the command with it and asserts its effect"
        for command, flag in sorted(untested - known)
    ]
    fixed = sorted(f"{c} {f}" for c, f in known - untested)
    if fixed:
        failures.append(
            f"option(s) {fixed} are tested now — remove them from "
            "known_untested_options in tests/quality/coverage_baseline.json so they stay tested"
        )
    return failures


# Pin the diff format so a developer's git config (diff.noprefix,
# diff.mnemonicPrefix, diff.external) cannot turn the changed-lines rule into
# a silent 0/0 pass locally while CI enforces it.
_DIFF_FLAGS = ("--no-color", "--no-ext-diff", "--src-prefix=a/", "--dst-prefix=b/")


def _merge_base(base: str) -> str:
    result = subprocess.run(["git", "merge-base", base, "HEAD"], cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(
            f"coverage gate: cannot find merge base with {base!r}; fetch it "
            "(CI: actions/checkout with fetch-depth: 0) or pass --base"
        )
    return result.stdout.strip()


def changed_files(base: str) -> set[str]:
    """Files changed vs the merge base, including staged/unstaged/untracked work."""
    tracked = subprocess.run(
        ["git", "diff", *_DIFF_FLAGS, "--name-only", _merge_base(base)], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    untracked = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    return set(tracked) | set(untracked)


def changelog_added_entries(base: str) -> list[str]:
    """Bullet lines this change ADDS to CHANGELOG.md (vs the merge base)."""
    diff = subprocess.run(
        ["git", "diff", *_DIFF_FLAGS, "-U0", _merge_base(base), "--", "CHANGELOG.md"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout
    return [
        line[1:].strip()
        for line in diff.splitlines()
        if line.startswith("+") and not line.startswith("+++") and line[1:].lstrip().startswith("- ")
    ]


def check_changelog(
    files_changed: set[str], added_entries: list[str], changelog: str, project_version: str
) -> list[str]:
    failures = []
    if any(f.startswith("src/") for f in files_changed) and not added_entries:
        failures.append(
            "src/ changed but CHANGELOG.md gained no entry — add a '- ...' line under "
            "'## [Unreleased]' saying what changed for users"
        )
    failures += check_version_heading(changelog, project_version)
    return failures


def check_version_heading(changelog: str, project_version: str) -> list[str]:
    if f"## [{project_version}]" not in changelog:
        return [f"pyproject version {project_version} has no '## [{project_version}]' heading in CHANGELOG.md"]
    return []


def check_ratchet_against_base(base: str) -> list[str]:
    """Baselines may only tighten: no lowered floor, no new gap entry.

    Compared with the merge base's copy, so the rule holds even when a
    reviewer misses the JSON diff. (Absent at the base: nothing to compare.)
    """
    failures = []
    for rel, kind in (
        ("tests/quality/coverage_baseline.json", "coverage"),
        ("tests/quality/bug_class_baseline.json", "bug-class"),
    ):
        shown = subprocess.run(
            ["git", "show", f"{_merge_base(base)}:{rel}"], cwd=ROOT, capture_output=True, text=True
        )
        if shown.returncode != 0:
            continue
        old, new = json.loads(shown.stdout), json.loads((ROOT / rel).read_text())
        for module, floor in (old.get("module_floors") or {}).items():
            if module in (new.get("module_floors") or {}) and new["module_floors"][module] < floor:
                failures.append(f"{rel}: floor for {module} lowered {floor} -> {new['module_floors'][module]}")
        for key, values in old.items():
            if key.startswith("_") or key == "module_floors" or not isinstance(values, (list, dict)):
                continue
            grown = _grown(values, new.get(key))
            if grown:
                failures.append(f"{rel}: {key} grew by {grown} — the {kind} baseline may only shrink")
    return failures


def _grown(old: Any, new: Any) -> list[str]:
    if isinstance(old, dict) and isinstance(new, dict):
        return sorted(k for k, v in new.items() if v > old.get(k, 0))
    return sorted(set(new or []) - set(old or []))


def changed_src_lines(base: str) -> dict[str, set[int]]:
    """Added/modified line numbers per src file: committed vs merge base, plus
    staged and unstaged work (so the pre-commit hook sees what is about to land)."""
    diff = subprocess.run(
        ["git", "diff", *_DIFF_FLAGS, "-U0", _merge_base(base), "--", "src/"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    changed: dict[str, set[int]] = {}
    current = None
    for line in diff.splitlines():
        if line.startswith("+++ "):
            current = line[6:] if line.startswith("+++ b/") else None
        elif line.startswith("@@") and current:
            match = re.search(r"\+(\d+)(?:,(\d+))?", line)
            start, count = int(match.group(1)), int(match.group(2) or 1)
            changed.setdefault(current, set()).update(range(start, start + count))
    return changed


def check_changed_lines(files: dict, base: str) -> list[str]:
    covered = total = 0
    uncovered: list[str] = []
    for path, lines in sorted(changed_src_lines(base).items()):
        data = files.get(path)
        if data is None:
            continue
        executed = set(data["executed_lines"])
        executable = executed | set(data["missing_lines"])
        relevant = sorted(lines & executable)
        total += len(relevant)
        hit = [n for n in relevant if n in executed]
        covered += len(hit)
        missed = [n for n in relevant if n not in executed]
        if missed:
            uncovered.append(f"  {path}: lines {_ranges(missed)}")
    if total:
        print(f"coverage gate: changed lines covered {covered}/{total}")
    failure = diff_coverage_failure(covered, total)
    return [failure + "\n" + "\n".join(uncovered)] if failure else []


def _ranges(numbers: list[int]) -> str:
    spans, start, prev = [], numbers[0], numbers[0]
    for n in numbers[1:] + [None]:
        if n is not None and n == prev + 1:
            prev = n
            continue
        spans.append(f"{start}" if start == prev else f"{start}-{prev}")
        if n is not None:
            start = prev = n
    return ", ".join(spans)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("coverage_json", type=Path)
    parser.add_argument("--base", default="origin/main", help="Base branch for the changed-lines rule.")
    parser.add_argument("--skip-diff", action="store_true", help="Skip the changed-lines rule.")
    parser.add_argument("--options-json", type=Path, help="CLI options exercised by the suite (from tests/conftest.py).")
    args = parser.parse_args(argv)

    files = json.loads(args.coverage_json.read_text())["files"]
    baseline = json.loads(BASELINE.read_text())
    failures = (
        check_components(files)
        + check_module_floors(files, baseline)
        + check_cli_handlers(files, baseline)
    )
    if args.options_json:
        failures += check_cli_options(args.options_json, baseline)
    import tomllib

    project_version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    changelog = (ROOT / "CHANGELOG.md").read_text()
    if args.skip_diff:
        failures += check_version_heading(changelog, project_version)
    else:
        failures += check_changed_lines(files, args.base)
        failures += check_changelog(
            changed_files(args.base), changelog_added_entries(args.base), changelog, project_version
        )
        failures += check_ratchet_against_base(args.base)
    for failure in failures:
        print(f"coverage gate FAILED: {failure}", file=sys.stderr)
    if not failures:
        print("coverage gate passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
