from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Vocabulary retired from this project. It must not survive anywhere in the
# shipped tree -- not in code, docs, packaging metadata, or CI config.
RETIRED_VOCABULARY = re.compile(r"pclone|proximal|\bseed", re.I)

# Internal tooling links, local developer paths, and non-public repository URLs
# that must not survive in shipping files.
INTERNAL_REFERENCES = re.compile(
    r"\.atlassian\.net\b"
    r"|\.slack\.com/archives/"
    r"|docs\.google\.com/"
    r"|app\.notion\.com/"
    r"|\.wandb\.ml\b"
    r"|/Users/[A-Za-z0-9._-]+/"
    r"|~/wandb/"
    r"|\blinear\s+tickets?\b"
    r"|github\.com/wandb/(?!wandb-migrate\b|wandb\b|weave\b)",
    re.I,
)


def _project_table() -> dict:
    data = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text())
    return data["project"]


def _require_git() -> None:
    if shutil.which("git") is None or not (PROJECT_ROOT / ".git").exists():
        pytest.skip("git or .git directory unavailable")


def _shipping_files() -> list[Path]:
    """Every file that would ship: tracked plus untracked-but-not-ignored.

    Asking git means build artifacts, virtualenvs, and local bundles drop out
    automatically because they are already covered by .gitignore.
    """
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [PROJECT_ROOT / name for name in result.stdout.split("\0") if name]


def _decoded_text(path: Path) -> str | None:
    """Return the file's text, or None when it is binary or unreadable."""
    try:
        raw = path.read_bytes()
    except OSError:
        # Listed by git but not readable right now (e.g. staged deletion).
        return None
    if b"\x00" in raw:
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def test_project_name() -> None:
    assert _project_table()["name"] == "wandb-migrate"


def test_console_entrypoint_metadata() -> None:
    assert _project_table()["scripts"]["wandb-migrate"] == "wandb_migrate.cli:main"
    assert sys.version_info >= (3, 11)


def test_requires_python() -> None:
    project = _project_table()
    assert project["requires-python"] == ">=3.11,<3.16"
    classifiers = project.get("classifiers", [])
    for minor in ("3.11", "3.12", "3.13", "3.14", "3.15"):
        assert f"Programming Language :: Python :: {minor}" in classifiers


def test_dependency_surface() -> None:
    dependencies = _project_table()["dependencies"]

    assert any(dep.startswith("wandb[media]") for dep in dependencies)
    assert any(dep.startswith("wandb-workspaces") for dep in dependencies)

    forbidden = ("weave", "weave-haystack", "sweeps", "wandb-mcp-server")
    for dep in dependencies:
        for term in forbidden:
            assert term not in dep.lower(), f"dependency {dep!r} mentions {term!r}"


def test_python_version_is_not_ignored() -> None:
    assert (PROJECT_ROOT / ".python-version").read_text().strip() == "3.13"

    _require_git()

    result = subprocess.run(
        ["git", "check-ignore", "-q", ".python-version"],
        cwd=PROJECT_ROOT,
        check=False,
    )

    # git check-ignore exits 1 when the path is NOT ignored.
    assert result.returncode == 1


def test_description_uses_current_vocabulary() -> None:
    description = _project_table()["description"]

    assert not RETIRED_VOCABULARY.search(description), (
        f"pyproject description uses retired vocabulary: {description!r}"
    )

    lowered = description.lower()
    for term in ("export", "import", "verify"):
        assert term in lowered, (
            f"pyproject description does not mention {term!r}: {description!r}"
        )


def test_no_retired_vocabulary_anywhere() -> None:
    # Packaging metadata once kept retired words through a fully green suite
    # because no test looked outside src/. This walks everything git would
    # ship instead, so any file -- code, docs, pyproject, CI config -- is
    # covered the moment it exists.
    _require_git()

    this_file = Path(__file__).resolve()
    offenders: list[str] = []
    scanned: list[Path] = []

    for path in _shipping_files():
        if path.resolve() == this_file:
            # This module spells the retired words out in order to test for
            # them; matching itself would be a permanent false positive.
            continue

        text = _decoded_text(path)
        if text is None:
            continue

        relative = path.relative_to(PROJECT_ROOT)
        scanned.append(relative)
        for number, line in enumerate(text.splitlines(), start=1):
            if RETIRED_VOCABULARY.search(line):
                offenders.append(f"{relative}:{number}: {line.strip()}")

    # A silently empty file list would make this guard pass vacuously, which is
    # exactly the failure mode it exists to prevent. Anchor on the file that
    # actually regressed.
    assert Path("pyproject.toml") in scanned, f"file walk looks broken: {scanned}"

    assert not offenders, "retired vocabulary found in shipping files:\n" + "\n".join(
        offenders
    )


def test_no_internal_references_anywhere() -> None:
    # Keep internal links, ticket IDs, private repo citations, and dev paths out
    # of every file git would ship.
    _require_git()

    this_file = Path(__file__).resolve()
    offenders: list[str] = []
    scanned: list[Path] = []

    for path in _shipping_files():
        if path.resolve() == this_file:
            continue

        text = _decoded_text(path)
        if text is None:
            continue

        relative = path.relative_to(PROJECT_ROOT)
        scanned.append(relative)
        for number, line in enumerate(text.splitlines(), start=1):
            if INTERNAL_REFERENCES.search(line):
                offenders.append(f"{relative}:{number}: {line.strip()}")

    assert Path("pyproject.toml") in scanned, f"file walk looks broken: {scanned}"

    assert not offenders, "internal references found in shipping files:\n" + "\n".join(
        offenders
    )


def test_security_policy_present() -> None:
    policy = (PROJECT_ROOT / "SECURITY.md").read_text(encoding="utf-8")
    assert "security@coreweave.com" in policy


def test_every_sdk_settings_disables_stats_capture() -> None:
    # Every wandb.Settings(...) the tool constructs belongs to a replay or
    # repair process, never a real experiment: system-metrics capture on any
    # of them records the migration host's CPU/memory into the target run
    # and fails verification on system events, and omitting x_application
    # makes the SDK default to "wandb-init" instead of "wandb-migrate".
    # All Settings construction must therefore go through sdk_settings().
    import ast
    from types import SimpleNamespace

    from wandb_migrate.sdk_settings import (
        WANDB_APPLICATION,
        WANDB_APPLICATION_ENV_VAR,
        WANDB_APPLICATION_HEADER,
        application_headers,
        apply_default_wandb_application,
        sdk_settings,
    )

    offenders: list[str] = []
    for path in sorted((PROJECT_ROOT / "src" / "wandb_migrate").glob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and (
                    (isinstance(node.func, ast.Attribute) and node.func.attr == "Settings")
                    or (isinstance(node.func, ast.Name) and node.func.id == "Settings")
                )
                and path.name != "sdk_settings.py"
            ):
                offenders.append(f"{path.relative_to(PROJECT_ROOT)}:{node.lineno}")
    assert not offenders, (
        "direct wandb.Settings(...) outside sdk_settings():\n" + "\n".join(offenders)
    )

    captured: dict[str, object] = {}

    class FakeSettings:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

    sdk_settings(
        SimpleNamespace(Settings=FakeSettings),
        silent=True,
        x_disable_stats=False,
        x_application="other",
    )
    assert captured["silent"] is True
    assert captured["x_disable_stats"] is True
    assert captured["x_application"] == WANDB_APPLICATION

    headers = application_headers()
    assert headers == {WANDB_APPLICATION_HEADER: WANDB_APPLICATION}
    headers["X-Other"] = "mutated"
    assert application_headers() == {WANDB_APPLICATION_HEADER: WANDB_APPLICATION}
    assert WANDB_APPLICATION_ENV_VAR == "WANDB__APPLICATION"
    assert callable(apply_default_wandb_application)
