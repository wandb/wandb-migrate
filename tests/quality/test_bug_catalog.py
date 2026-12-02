"""The bug catalog stays truthful: every guard it names exists.

A regression test that is renamed or deleted silently re-opens its bug. This
test fails when that happens, and when a fixed bug has no guard at all.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CATALOG = json.loads((ROOT / "tests" / "quality" / "bug_catalog.json").read_text())
DOC = (ROOT / "docs" / "bug-catalog.md").read_text()


@pytest.mark.parametrize("bug", CATALOG["bugs"], ids=lambda bug: bug["id"])
def test_every_named_guard_exists(bug) -> None:
    for guard in bug["guards"]:
        file, _, name = guard.partition("::")
        path = ROOT / file
        assert path.exists(), f"{bug['id']}: guard file {file} is gone"
        if name:
            assert re.search(rf"^def {re.escape(name)}\(", path.read_text(), re.M), (
                f"{bug['id']}: guard test {guard} no longer exists — the bug is unguarded"
            )


@pytest.mark.parametrize("bug", CATALOG["bugs"], ids=lambda bug: bug["id"])
def test_bug_is_classified_guarded_and_documented(bug) -> None:
    assert bug["class"] in CATALOG["classes"], bug["id"]
    assert bug["status"] in {"fixed", "open"}, bug["id"]
    if bug["status"] == "fixed":
        assert bug["guards"], f"{bug['id']} is marked fixed but has no regression test"
    else:
        assert bug.get("next"), f"open bug {bug['id']} needs a next step"
    assert f"`{bug['id']}`" in DOC, f"{bug['id']} is missing from docs/bug-catalog.md"
