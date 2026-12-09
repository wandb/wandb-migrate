from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_devin_audit_skill_checks_the_snapshot_and_writes_the_status():
    skill = (ROOT / ".claude/skills/pii-audit-review/SKILL.md").read_text(encoding="utf-8")
    assert "POST /repos/wandb/wandb-migrate/statuses/{sha}" in skill
    assert "head SHA, title, or body has changed" in skill
    assert "stop without writing" in skill
    assert "140 characters" in skill
    assert "Never output raw PII" in skill
    assert not (ROOT / ".github/workflows/pii-audit.yml").exists()
    assert not (ROOT / "scripts/pii_audit.py").exists()
    assert not (ROOT / ".pii-allowlist").exists()


def test_devin_audit_skill_reports_safe_finding_locations():
    skill = (ROOT / ".claude/skills/pii-audit-review/SKILL.md").read_text(encoding="utf-8")
    skill = " ".join(skill.split())
    for location in (
        "`title`",
        "`body`",
        "`path:line`",
        "`commit <short-sha> message`",
        "`commit <short-sha> author email`",
        "`commit <short-sha> committer email`",
        "`comment`",
    ):
        assert location in skill
    assert "`+N more`" in skill
    assert "first finding's GitHub location" in skill
    assert "https://github.com/wandb/wandb-migrate/blob/<reviewed-sha>/<path>#L<line>" in skill
    assert "use that commit's SHA" in skill
    assert "comment's `html_url`" in skill
    assert "Pending and success link to the Devin session" in skill
    assert "final session report lists every finding" in skill
    assert "Never include raw PII or query strings" in skill
