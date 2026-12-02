"""The CI job the repo ruleset REQUIRES must exist and run the full gate.

The ruleset "Enforce Maintainer Review & CI" on main requires a status check
named ``test``. Renaming that job (it was briefly ``gate``) leaves the
required check pending forever: no PR could merge, and the gate would not be
what blocks merges. If the ruleset changes, update REQUIRED_CHECK with it.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CI = ROOT / ".github" / "workflows" / "ci.yml"
REQUIRED_CHECK = "test"


def _job_block(text: str, job: str) -> str:
    match = re.search(rf"^  {re.escape(job)}:\n(.*?)(?=^  [A-Za-z0-9_-]+:\n|\Z)", text, re.S | re.M)
    assert match, f"ci.yml has no `{job}` job, but the main-branch ruleset requires that check"
    return match.group(1)


def test_required_check_job_exists_and_runs_the_full_gate() -> None:
    block = _job_block(CI.read_text(), REQUIRED_CHECK)
    assert "scripts/check.sh" in block, "the required check must run the full gate (scripts/check.sh)"
    assert "fetch-depth: 0" in block, "the changed-lines rule needs the merge base"
    # A `name:` on the job would change the check's context away from `test`.
    assert not re.search(r"^    name:", block, re.M), "a job name would rename the required check"


# CI jobs must pin an expected runner label and declare an explicit timeout.
ALLOWED_RUNNERS = {"ubuntu-26.04-2-cores"}


def test_every_job_runs_on_an_allowed_runner_with_a_timeout() -> None:
    text = CI.read_text()
    jobs = re.findall(r"^  ([A-Za-z0-9_-]+):\n", text.split("\njobs:\n", 1)[1], re.M)
    assert jobs, "ci.yml defines no jobs"
    for job in jobs:
        block = _job_block(text, job)
        runner = re.search(r"^    runs-on: (\S+)$", block, re.M)
        assert runner and runner.group(1) in ALLOWED_RUNNERS, (
            f"job `{job}` must run on an allowed runner {sorted(ALLOWED_RUNNERS)}"
        )
        timeout = re.search(r"^    timeout-minutes: (\d+)$", block, re.M)
        assert timeout and 0 < int(timeout.group(1)) <= 60, f"job `{job}` needs timeout-minutes (1-60)"


def test_matrix_job_overrides_python_version_and_covers_supported_minors() -> None:
    import tomllib

    block = _job_block(CI.read_text(), "test-matrix")
    # Without UV_PYTHON, checked-in .python-version overrides setup-uv's python-version
    # so every matrix leg silently tests the same interpreter.
    assert "UV_PYTHON: ${{ matrix.python-version }}" in block, (
        "test-matrix must set UV_PYTHON so uv sync uses the matrix Python, not .python-version"
    )
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    pinned = (ROOT / ".python-version").read_text().strip()
    advertised = {
        m.group(1)
        for c in pyproject.get("classifiers", [])
        if (m := re.fullmatch(r"Programming Language :: Python :: (3\.\d+)", c))
    }
    matrix_line = re.search(r"python-version:\s*\[([^\]]+)\]", block)
    assert matrix_line, "test-matrix has no python-version matrix list"
    tested = set(re.findall(r'"(3\.\d+)"', matrix_line.group(1))) | {pinned}
    assert advertised == tested, (
        f"CI python versions {sorted(tested)} do not match pyproject classifiers {sorted(advertised)}"
    )
