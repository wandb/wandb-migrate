"""The CLI and its reference docs must not drift apart.

AGENTS.md is the contract a coding assistant generates commands from, and
docs/commands.md is the per-flag reference operators read. A flag that ships
without a doc row is invisible to both, so it is effectively unsupported —
and an assistant reading the docs will never emit it. These tests fail the
moment argparse and the docs disagree.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from wandb_migrate.audit import (
    VERDICT_ACTIONABLE,
    VERDICT_EXACT,
    VERDICT_SERVER_ENFORCED_ONLY,
    audit_exit_code,
)
from wandb_migrate.cli import long_flags, subcommand_parsers

ROOT = Path(__file__).resolve().parents[2]
COMMANDS_MD = ROOT / "docs" / "commands.md"
AGENTS_MD = ROOT / "AGENTS.md"

# Commands whose reference lives in a dedicated runbook instead of a
# commands.md section. Their flags are checked against that file.
DOCUMENTED_ELSEWHERE = {
    "export-registry": ROOT / "docs" / "registry-runbook.md",
    "import-registry": ROOT / "docs" / "registry-runbook.md",
    "verify-registry": ROOT / "docs" / "registry-runbook.md",
}


def _commands_md_sections() -> dict[str, str]:
    text = COMMANDS_MD.read_text()
    return dict(re.findall(r"^### (\S+)\n(.*?)(?=^### |\Z)", text, re.S | re.M))


def test_audit_reference_matches_exit_codes() -> None:
    audit_section = _commands_md_sections()["audit"]
    documented = {
        verdict: int(code)
        for code, verdict in re.findall(r"^\| `(\d+)` \| `(\w+)` \|", audit_section, re.M)
    }
    expected = {
        verdict: audit_exit_code({"summary": {"verdict": verdict}})
        for verdict in (VERDICT_EXACT, VERDICT_SERVER_ENFORCED_ONLY, VERDICT_ACTIONABLE)
    }
    assert documented == expected


SUBCOMMANDS = subcommand_parsers()


@pytest.mark.parametrize("command", sorted(SUBCOMMANDS))
def test_every_flag_is_documented_in_its_command_section(command: str) -> None:
    if command in DOCUMENTED_ELSEWHERE:
        doc = DOCUMENTED_ELSEWHERE[command]
        text = doc.read_text()
    else:
        doc = COMMANDS_MD
        text = _commands_md_sections().get(command)
        assert text is not None, f"docs/commands.md has no '### {command}' section"
    missing = [
        flag
        for flag in long_flags(SUBCOMMANDS[command])
        # Boundaries, so `--out` is not satisfied by `--out-dir`, while a flag
        # shown only in a code block still counts as documented.
        if not re.search(rf"(?<![\w-]){re.escape(flag)}(?![\w-])", text)
    ]
    assert not missing, (
        f"{command}: flag(s) {missing} ship in argparse but are not documented in "
        f"{doc.relative_to(ROOT)} — add a row describing each"
    )


@pytest.mark.parametrize("command", sorted(SUBCOMMANDS))
def test_every_command_is_in_the_agents_contract(command: str) -> None:
    assert f"`{command}" in AGENTS_MD.read_text(), (
        f"AGENTS.md never mentions `{command}`; assistants generate commands "
        "from it, so an unlisted command is unusable to them"
    )


def test_agents_md_never_documents_a_flag_that_does_not_exist() -> None:
    # The reverse drift: AGENTS.md promising a flag argparse rejects makes an
    # assistant emit a command that exits 2. `--apply`/`--api-key` are cited
    # deliberately as flags that must NOT exist.
    real = {flag for parser in SUBCOMMANDS.values() for flag in long_flags(parser)}
    real |= {"--help", "--version"}
    deliberately_absent = {"--apply", "--api-key"}
    cited = set(re.findall(r"`(--[a-z][a-z0-9-]*)", AGENTS_MD.read_text()))
    phantom = sorted(cited - real - deliberately_absent)
    assert not phantom, f"AGENTS.md cites flag(s) no command accepts: {phantom}"


@pytest.mark.parametrize("file,section", [
    ("AGENTS.md", "### c. Standard run repair loop"),
    ("docs/partitioned-migration.md", "### The standard repair loop"),
    ("docs/troubleshooting.md", "**Fix — the standard repair loop:**"),
    ("docs/commands.md", "### verify-runs"),
])
def test_run_repair_docs_exclude_missing_provenance_before_replacement(file, section):
    """The exception must appear where operators choose runs to delete."""
    text = (ROOT / file).read_text().split(section, 1)[1]
    before_delete = text.split("```", 1)[0] if file != "docs/commands.md" else text.split("**Credentials:**", 1)[0]
    assert "config.wandb_migrate_source_created_at missing" in before_delete
    assert "expected_source_created_at" in before_delete and "target_id" in before_delete
    assert "do not delete" in before_delete.lower()


@pytest.mark.parametrize("file,needle", [
    ("docs/commands.md", "| `--replace-existing-runs` |"),
    ("AGENTS.md", "- **Rerun/retry per stage.**"),
])
def test_replacement_references_exclude_missing_provenance(file, needle):
    """Every reference that steers operators to --replace-existing-runs must
    state that the flag does NOT skip provenance-only runs — they must be
    removed from the selection and fixed in place."""
    line = (ROOT / file).read_text().split(needle, 1)[1].splitlines()[0]
    assert "config.wandb_migrate_source_created_at missing" in line
    lowered = line.lower()
    assert "does not" in lowered and "skip" in lowered
    assert "remove" in lowered and "selection" in lowered
