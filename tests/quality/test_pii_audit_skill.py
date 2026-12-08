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
