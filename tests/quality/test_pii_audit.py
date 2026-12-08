import importlib.util
import json
import re
from pathlib import Path
from unittest.mock import Mock
from urllib.error import HTTPError

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("pii_audit", ROOT / "scripts" / "pii_audit.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)
HEAD = "a" * 40


def test_reports_each_surface_and_only_masked_values():
    # .test is reserved; join at runtime so the scanner does not flag its fixture.
    email = "synthetic" + "@" + "mail.test"
    other = "demo" + "@" + "mail.test"
    pr = {"title": f"Contact {email}.", "body": f"Contact {email} and {other}"}
    files = [{"filename": "demo.txt", "additions": 1,
              "patch": f"@@ -3,3 +8,3 @@\n context\n-{email}\n+{other}\n end"}]
    commits = [{"sha": HEAD, "commit": {"message": f"Contact {other}"}}]
    findings = list(audit.scan_pr(pr, files, commits, set()))
    assert [(f.kind, f.location, f.mask) for f in findings] == [
        ("email", "PR title", "s***@mail.test"),
        ("email", "PR body", "s***@mail.test"),
        ("email", "PR body", "d***@mail.test"),
        ("email", "demo.txt:9", "d***@mail.test"),
        ("email", f"Commit {HEAD} message", "d***@mail.test"),
    ]
    summary = audit.render_summary(findings)
    assert all(text in summary for text in ("Remove or replace it", "synthetic data", "Amend the commit"))
    assert "GitHub noreply address in Signed-off-by" in findings[-1].fix
    assert email not in summary and other not in summary


def test_placeholders_and_reviewed_hash(tmp_path):
    accepted = "synthetic" + "@" + "mail.test"
    other = "another" + "@" + "mail.test"
    path = tmp_path / ".pii-allowlist"
    path.write_text(audit.fingerprint("email", accepted) + "\n", encoding="utf-8")
    placeholders = [f"sample@{domain}" for domain in (
        "example.com", "example.org", "example.net", "wandb.com", "coreweave.com", "users.noreply.github.com"
    )]
    placeholders += ["202-555-0147", "000-12-3456", "4" + "1" * 15, '{"customer_email": "demo@example.org"}']
    assert not list(audit.scan("\n".join([*placeholders, accepted]), "PR body", "", audit.load_allowlist(path)))
    assert [f.mask for f in audit.scan(other, "PR body", "", audit.load_allowlist(path))] == ["a***@mail.test"]
    path.write_text("not a hash", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid allowlist"):
        audit.load_allowlist(path)


def test_commit_metadata_email_fails_the_audit_with_masked_field_locations(tmp_path):
    author = "synthetic" + "@" + "mail.test"
    committer = "different" + "@" + "mail.test"
    pr = {"head": {"sha": HEAD, "repo": {"full_name": audit.REPO}}, "base": {"sha": "b" * 40, "ref": "main"},
          "draft": False, "state": "open", "title": "Fixture PR", "body": "",
          "changed_files": 0, "commits": 1, "comments": 0}
    commit = {"sha": HEAD, "commit": {"message": "Update fixture", "author": {"email": author},
                                    "committer": {"email": committer}}}
    gh = Mock()
    gh.request.return_value = pr
    gh.pages.side_effect = [[], [commit], []]
    gh.commit_files.return_value = ([], "b" * 40)
    summary = tmp_path / "summary"
    _, verdict = audit.dispatch_verdict(dispatch(pr), "123")
    findings = audit.audit(gh, 1, set(), devin=verdict, summary_path=summary, run_url="https://example.org/run")
    assert [call.args[1] for call in gh.status.call_args_list] == ["pending", "failure"]
    assert [(f.kind, f.location, f.mask) for f in findings] == [
        ("email", f"Commit {HEAD} author.email", "s***@mail.test"),
        ("email", f"Commit {HEAD} committer.email", "d***@mail.test"),
    ]
    rendered = summary.read_text(encoding="utf-8")
    assert author not in rendered and committer not in rendered
    assert "Changing Signed-off-by alone does not change commit metadata." in rendered


def test_commit_metadata_email_uses_existing_exceptions():
    accepted = "reviewed" + "@" + "mail.test"
    for email in ("NO-REPLY@mail.test", "noreply@mail.test", "CURSORAGENT@CURSOR.COM",
                  "sample@wandb.com", "sample@coreweave.com", "sample@example.org",
                  "123+sample@users.noreply.github.com", accepted):
        commit = {"sha": HEAD, "commit": {"message": "Update fixture", "author": {"email": email},
                                        "committer": {"email": email}}}
        assert not list(audit.scan_pr({"title": "", "body": ""}, [], [commit],
                                     {audit.fingerprint("email", accepted)}))


@pytest.mark.parametrize("field", ["author.email", "committer.email"])
def test_devin_verdict_accepts_commit_metadata_email_location(field):
    location = f"Commit {HEAD} {field}"
    event = dispatch({"head": {"sha": HEAD}, "title": "", "body": ""},
                     [{"type": "email", "location": location, "masked_value": "s***@mail.test"}])
    _, verdict = audit.dispatch_verdict(event, "123")
    assert verdict.findings[0].location == location
    assert "Changing Signed-off-by alone does not change commit metadata." in verdict.findings[0].fix


@pytest.mark.parametrize("local", ["noreply", "No-Reply"])
def test_noreply_placeholders_do_not_require_an_allowlisted_domain(local):
    email = f"{local}@mail.test"
    commits = [{"sha": HEAD, "commit": {"message": f"Co-authored-by: Example Bot <{email}>"}}]
    pr = {"title": "", "body": json.dumps({"customer_" + "email": email})}
    assert not list(audit.scan_pr(pr, [], commits, set()))


def test_historical_customer_email_template_does_not_fail_audit():
    allowlist = audit.load_allowlist(ROOT / ".pii-allowlist")
    field = "customer_" + "email"
    historical_line = f"""pr = {{"body": f'{{{{"{field}": "{{email}}"}}}}'}}"""
    assert not list(audit.scan(historical_line, "fixture:56", "", allowlist))
    unrelated = "synthetic" + "@" + "mail.test"
    assert list(audit.scan(json.dumps({field: unrelated}), "PR body", "", allowlist))


@pytest.mark.parametrize("operation,endpoint,payload", [
    ("status lookup", f"commits/{HEAD}/statuses?per_page=100", None),
    ("status write", f"statuses/{HEAD}", {"state": "pending"}),
])
def test_api_error_reports_safe_operation_and_code(operation, endpoint, payload, capsys):
    fixture = "synthetic" + "@" + "mail.test"
    error = HTTPError(f"https://example.org/{fixture}", 403, fixture, None, None)
    github = audit.GitHub("fixture")
    github.opener.open = Mock(side_effect=error)
    with pytest.raises(HTTPError):
        github.request(endpoint, payload)
    captured = capsys.readouterr()
    assert f"GitHub {operation} failed: HTTP 403." in captured.err
    assert fixture not in captured.err + captured.out


@pytest.mark.parametrize("local", ["author", "noreplyx", "123+noreply", "no-reply+tag"])
def test_other_email_local_parts_are_still_flagged(local):
    email = f"{local}@mail.test"
    findings = list(audit.scan(email, "PR body", "", set()))
    assert [(f.kind, f.mask) for f in findings] == [("email", f"{local[0]}***@mail.test")]


@pytest.mark.parametrize("email", [
    "aider@aider.chat",
    "amp@ampcode.com",
    "codex@openai.com",
    "copilot@github.com",
    "crush@charm.land",
    "cursoragent@cursor.com",
    "openhands@all-hands.dev",
    "qwen-coder@alibabacloud.com",
    "vibe@mistral.ai",
])
def test_known_coding_agent_addresses_are_placeholders(email):
    message = f"Co-authored-by: Example Bot <{email}>\nCo-authored-by: Example Bot <{email.upper()}>"
    commits = [{"sha": HEAD, "commit": {"message": message}}]
    assert not list(audit.scan_pr({"title": "", "body": ""}, [], commits, set()))


@pytest.mark.parametrize(("local", "domain"), [
    ("someone", "cursor.com"),
    ("cursoragent+tag", "cursor.com"),
    ("cursoragent", "mail.test"),
])
def test_coding_agent_exceptions_require_the_exact_address(local, domain):
    findings = list(audit.scan(f"{local}@{domain}", "PR body", "", set()))
    assert [(f.kind, f.mask) for f in findings] == [("email", f"{local[0]}***@{domain}")]


def test_phone_accepts_no_space_after_parenthesized_area_code():
    number = "(415)" + "010" + "-1234"
    findings = list(audit.scan(number, "PR body", "", set()))
    assert [(f.kind, f.mask) for f in findings] == [("phone", "****1234")]
    assert number not in audit.render_summary(findings)


@pytest.mark.parametrize("label,date", [("DOB:", "2/3/2001"), ("date of birth =", "01/02/03"),
                                        ('"date_of_birth":', "2001-02-03"), ('"dob":', "2001-02-03")])
def test_birth_date_labels_accept_slash_and_iso_dates(label, date):
    findings = list(audit.scan(f'{label} "{date}"', "PR body", "", set()))
    assert [(f.kind, f.mask) for f in findings] == [("birth date", "[withheld]")]
    assert date not in audit.render_summary(findings)


def test_iban_has_to_pass_mod_97_and_is_masked():
    number = "GB82" + "WEST" + "1234" + "5698" + "7654" + "32"
    grouped = " ".join(number[i:i + 4] for i in range(0, len(number), 4))
    for value in (number, grouped):
        findings = list(audit.scan(f"IBAN: {value} NOTE", "PR body", "", set()))
        assert [(f.kind, f.mask) for f in findings] == [("IBAN", "****5432")]
        assert value not in audit.render_summary(findings)
        assert not list(audit.scan(value, "PR body", "", {audit.fingerprint("IBAN", number)}))
    assert not list(audit.scan(number[:-1] + "3", "PR body", "", set()))


def test_path_containing_pii_is_not_reprinted():
    email = "synthetic" + "@" + "mail.test"
    file = {"filename": f"data/{email}.txt", "additions": 1, "patch": f"@@ -0,0 +1 @@\n+{email}"}
    findings = list(audit.scan_patch(file, 1, set()))
    assert [f.location for f in findings] == ["Changed file #1 name", "Changed file #1 (path withheld):1"]
    assert email not in audit.render_summary(findings)


@pytest.mark.parametrize("status,unchanged", [("modified", True), ("renamed", True), ("removed", True),
                                               ("modified", False), ("renamed", False)])
def test_patchless_files_require_proof_of_unchanged_content(status, unchanged):
    file = {"filename": "fixture file.txt", "status": status, "sha": HEAD, "additions": 0, "deletions": 0}
    if status == "renamed":
        file["previous_filename"] = "old file.txt"
    gh = Mock()
    gh.request.return_value = {"sha": HEAD if unchanged else "c" * 40}
    verified, = audit.verify_patchless_files(gh, [file], "b" * 40)
    if unchanged:
        assert not list(audit.scan_patch(verified, 1, set()))
    else:
        with pytest.raises(ValueError, match="Unscannable"):
            list(audit.scan_patch(verified, 1, set()))
    if status == "removed":
        gh.request.assert_not_called()
    else:
        name = "old%20file.txt" if status == "renamed" else "fixture%20file.txt"
        gh.request.assert_called_once_with(f"contents/{name}?ref={'b' * 40}")


def test_audit_fails_for_sensitive_line_removed_before_the_pr_head():
    raw = "synthetic" + "@" + "mail.test"
    first = "b" * 40
    pr = {"head": {"sha": HEAD, "repo": {"full_name": audit.REPO}}, "base": {"sha": "c" * 40, "ref": "main"},
          "draft": False, "state": "open", "title": "Fixture PR", "body": "",
          "changed_files": 0, "commits": 2, "comments": 0}
    rows = [{"sha": commit, "commit": {"message": "Update fixture"}} for commit in (first, HEAD)]
    gh = Mock()
    gh.request.return_value = pr
    gh.pages.side_effect = [[], rows, []]
    added = {"filename": "fixture.txt", "additions": 1, "patch": f"@@ -0,0 +1 @@\n+{raw}"}
    removed = {"filename": "fixture.txt", "additions": 0, "patch": f"@@ -1 +0,0 @@\n-{raw}"}
    gh.commit_files.side_effect = [([added], "c" * 40), ([removed], first)]
    findings = audit.audit(gh, 1, set(), expected_head=HEAD, run_url="https://example.org/run")
    assert [(f.kind, f.location) for f in findings] == [("email", f"fixture.txt:1 (commit {first})")]
    assert raw not in audit.render_summary(findings)
    assert [call.args[1] for call in gh.status.call_args_list] == ["pending", "failure"]


def test_commit_diff_paginates_and_rejects_incomplete_totals():
    files = [{"filename": f"fixture-{i}.txt", "additions": 1, "deletions": 0} for i in range(101)]
    github = audit.GitHub("fixture")
    first = {"stats": {"additions": 101, "deletions": 0}, "parents": [{"sha": HEAD}], "files": files[:100]}
    github.request = Mock(side_effect=[first, {"files": files[100:]}])
    assert github.commit_files(HEAD) == (files, HEAD)
    assert [call.args[0] for call in github.request.call_args_list] == [
        f"commits/{HEAD}?per_page=100&page={i}" for i in (1, 2)
    ]
    github.request = Mock(side_effect=[first, {"files": []}])
    with pytest.raises(ValueError, match="Incomplete commit diff"):
        github.commit_files(HEAD)


@pytest.mark.parametrize("scenario,final", [("clean", "pending"), ("finding", "failure"),
                                           ("stale", None), ("truncated", None), ("binary", None)])
def test_audit_posts_status_on_head_and_fails_closed(tmp_path, scenario, final):
    email = "synthetic" + "@" + "mail.test"
    pr = {"head": {"sha": HEAD, "repo": {"full_name": audit.REPO}}, "base": {"sha": "b" * 40, "ref": "main"},
          "draft": False, "state": "open", "title": "Fixture PR",
          "body": email if scenario == "finding" else "", "changed_files": 1, "commits": 0,
          "comments": 0}
    latest = dict(pr, body="Changed since scan") if scenario == "stale" else pr
    additions = 0 if scenario == "binary" else 2 if scenario == "truncated" else 1
    file = {"filename": "fixture.txt", "status": "added", "additions": additions}
    if scenario != "binary":
        file["patch"] = "@@ -0,0 +1 @@\n+synthetic"
    gh = Mock()
    gh.request.side_effect = [pr, latest]
    gh.pages.side_effect = [[file], [], []]
    summary = tmp_path / "summary"
    options = {"expected_head": HEAD, "run_url": "https://github.com/example/repo/actions/runs/1",
               "summary_path": summary}
    if final:
        findings = audit.audit(gh, 1, set(), **options)
        assert bool(findings) == (final == "failure")
        assert email not in summary.read_text(encoding="utf-8")
    else:
        with pytest.raises(ValueError):
            audit.audit(gh, 1, set(), **options)
        assert not summary.exists()
    assert [(call.args[0], call.args[1], call.args[3]) for call in gh.status.call_args_list] == [
        (HEAD, state, options["run_url"]) for state in ["pending", *([final] if final else [])]
    ]
    if scenario == "clean":
        assert gh.status.call_args.args[2] == audit.WAITING
        assert audit.WAITING in summary.read_text(encoding="utf-8")


def dispatch(pr, rows=()):
    return {
        "action": audit.DEVIN_EVENT,
        "sender": {"id": 123},
        "client_payload": {
            "pr_number": 1,
            "head_sha": pr["head"]["sha"],
            "snapshot_digest": audit.snapshot_digest(pr),
            "verdict": "fail" if rows else "pass",
            "findings": list(rows),
        },
    }


def test_snapshot_digest_is_canonical_and_distinguishes_null_body():
    pr = {"head": {"sha": HEAD}, "title": "Fixture \u2603", "body": None}
    encoded = ('["' + HEAD + '","Fixture \\u2603",null]').encode()
    assert audit.snapshot_digest(pr) == audit.hashlib.sha256(encoded).hexdigest()
    assert audit.snapshot_digest(pr) != audit.snapshot_digest(dict(pr, body=""))
    assert audit.snapshot_digest(pr) == audit.snapshot_digest(dict(pr, comments=1))


def test_devin_skill_waits_for_the_trigger_heads_first_audit_status():
    skill = (ROOT / ".claude/skills/pii-audit-review/SKILL.md").read_text(encoding="utf-8")
    preflight = skill.split("2. Only use", 1)[0]
    assert "If the status is missing, poll the same head" in preflight
    assert "at most 5 minutes" in preflight
    assert "Stop immediately on failure" in preflight
    assert "If it is missing or is a\n   failure, stop" not in preflight


@pytest.mark.parametrize("scenario,final", [
    ("pass", "success"), ("fail", "failure"), ("pattern-hit", "failure"), ("comment-hit", "failure"),
    ("edited-title", None), ("edited-body", None), ("new-head", None),
])
def test_dispatch_reruns_scan_and_requires_a_current_verdict(tmp_path, scenario, final):
    raw = "synthetic" + "@" + "mail.test"
    pr = {"head": {"sha": HEAD, "repo": {"full_name": audit.REPO}}, "base": {"sha": "b" * 40, "ref": "main"},
          "draft": False, "state": "open", "title": "Fixture PR", "body": "",
          "changed_files": 0, "commits": 0, "comments": int(scenario == "comment-hit")}
    if scenario == "pattern-hit":
        pr["body"] = raw
    rows = [{"type": "name", "location": "fixture.txt:12", "masked_value": "J*** D***"}]
    event = dispatch(pr, rows if scenario == "fail" else [])
    if scenario in {"edited-title", "edited-body"}:
        pr[scenario.removeprefix("edited-")] = "Edited after review"
    if scenario == "new-head":
        pr["head"]["sha"] = "c" * 40
    number, verdict = audit.dispatch_verdict(event, "123")
    gh = Mock()
    gh.request.return_value = pr
    gh.pages.side_effect = [[], [], [{"id": 42, "body": raw}] if pr["comments"] else []]
    summary = tmp_path / "summary"
    findings = audit.audit(gh, number, set(), devin=verdict,
                           run_url="https://example.org/run", summary_path=summary)
    if final is None:
        assert not findings
        gh.status.assert_not_called()
        gh.pages.assert_not_called()
        assert not summary.exists()
        return
    assert [call.args[1] for call in gh.status.call_args_list] == ["pending", final]
    assert gh.status.call_args.args[0] == pr["head"]["sha"]
    assert bool(findings) == (final == "failure")
    rendered = summary.read_text(encoding="utf-8")
    assert raw not in rendered
    if scenario == "fail":
        assert "| name | \x60fixture.txt:12\x60 | \x60J*** D***\x60 | Replace it with synthetic data" in rendered
    if scenario == "comment-hit":
        assert "| email | `PR comment 42` | `s***@mail.test` | Edit or delete the comment." in rendered


@pytest.mark.parametrize("change", [
    {"head": {"sha": "c" * 40}}, {"title": "Older title"}, {"body": "Older body"},
])
def test_late_devin_verdict_preserves_current_pass(change):
    current = {"head": {"sha": HEAD, "repo": {"full_name": audit.REPO}}, "base": {"sha": "b" * 40, "ref": "main"},
               "draft": False, "state": "open", "title": "Fixture PR", "body": "",
               "changed_files": 0, "commits": 0, "comments": 0}
    stale = dict(current, **change)
    gh = Mock()
    gh.request.return_value = current
    gh.pages.return_value = []
    for pr in (current, stale):
        number, verdict = audit.dispatch_verdict(dispatch(pr), "123")
        audit.audit(gh, number, set(), devin=verdict, run_url="https://example.org/run")
    assert [(call.args[0], call.args[1]) for call in gh.status.call_args_list] == [
        (HEAD, "pending"), (HEAD, "success"),
    ]


def test_audit_reads_all_conversation_comment_pages():
    github = audit.GitHub("fixture")
    pr = {"head": {"sha": HEAD}, "base": {"sha": "b" * 40, "ref": "main"},
          "draft": False, "state": "open", "title": "Fixture PR", "body": "",
          "changed_files": 0, "commits": 0, "comments": 101}
    rows = [{"id": i, "body": "Clean comment"} for i in range(1, 102)]
    github.request = Mock(side_effect=[pr, rows[:100], rows[100:], pr])
    assert audit.audit(github, 1, set()) == []
    assert [call.args[0] for call in github.request.call_args_list] == [
        "pulls/1", "issues/1/comments?per_page=100&page=1", "issues/1/comments?per_page=100&page=2", "pulls/1",
    ]


@pytest.mark.parametrize("scenario", ["missing-row", "duplicate-row", "changed-count"])
def test_audit_fails_closed_on_incomplete_conversation_comments(scenario):
    github = audit.GitHub("fixture")
    row = {"id": 1, "body": "Clean comment"}
    pr = {"head": {"sha": HEAD, "repo": {"full_name": audit.REPO}}, "base": {"sha": "b" * 40, "ref": "main"},
          "draft": False, "state": "open", "title": "Fixture PR", "body": "",
          "changed_files": 0, "commits": 0, "comments": 2}
    rows = [row] if scenario == "missing-row" else [row, dict(row, id=1 if scenario == "duplicate-row" else 2)]
    github.request = Mock(side_effect=[pr, [], {}, rows, dict(pr, comments=3)])
    with pytest.raises(ValueError, match="Incomplete|PR changed"):
        audit.audit(github, 1, set(), run_url="https://example.org/run")
    assert [call.args[1]["state"] for call in github.request.call_args_list if len(call.args) == 2] == ["pending"]


@pytest.mark.parametrize("scenario", ["issue", "draft", "closed", "other-base", "eligible"])
def test_issue_comment_event_only_audits_eligible_prs(tmp_path, monkeypatch, scenario):
    issue = {"number": 1}
    if scenario != "issue":
        issue["pull_request"] = {}
    event = tmp_path / "event"
    event.write_text(json.dumps({"repository": {"full_name": audit.REPO}, "issue": issue, "action": "created"}))
    for key, value in {"GITHUB_TOKEN": "fixture", "GITHUB_EVENT_NAME": "issue_comment", "GITHUB_RUN_ID": "1",
                       "GITHUB_EVENT_PATH": str(event), "GITHUB_STEP_SUMMARY": str(tmp_path / "summary")}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr("sys.argv", ["pii_audit.py"])
    github = Mock()
    pr = {"head": {"sha": HEAD, "repo": {"full_name": audit.REPO}},
          "base": {"sha": "b" * 40, "ref": "dev" if scenario == "other-base" else "main"},
          "draft": scenario == "draft", "state": "closed" if scenario == "closed" else "open",
          "title": "Fixture PR", "body": "", "changed_files": 0, "commits": 0, "comments": 0}
    github.request.return_value = pr
    github.pages.return_value = []
    monkeypatch.setattr(audit, "GitHub", lambda token: github)
    assert audit.main() == 0
    if scenario == "eligible":
        assert [call.args[1] for call in github.status.call_args_list] == ["pending", "pending"]
    else:
        github.status.assert_not_called()
        github.pages.assert_not_called()
        if scenario == "issue":
            github.request.assert_not_called()


@pytest.mark.parametrize("scenario", [
    "sender", "unconfigured", "wrong-event", "extra-field", "boolean-number", "bad-digest",
    "pass-with-findings", "empty-fail", "too-many-findings", "extra-finding-field",
    "unknown-type", "markdown-location", "raw-location", "raw-mask", "long-mask",
])
def test_rejects_untrusted_or_unsafe_dispatch(scenario):
    raw = "synthetic" + "@" + "example.org"
    row = {"type": "email", "location": "PR body", "masked_value": "s***@example.org"}
    event = dispatch({"head": {"sha": HEAD}, "title": "Fixture", "body": None}, [row])
    payload = event["client_payload"]
    sender_id = "123"
    if scenario == "sender":
        event["sender"]["id"] = 456
    elif scenario == "unconfigured":
        sender_id = ""
    elif scenario == "wrong-event":
        event["action"] = "fixture"
    elif scenario == "extra-field":
        payload["extra"] = "fixture"
    elif scenario == "boolean-number":
        payload["pr_number"] = True
    elif scenario == "bad-digest":
        payload["snapshot_digest"] = "a" * 63
    elif scenario == "pass-with-findings":
        payload["verdict"] = "pass"
    elif scenario == "empty-fail":
        payload["findings"] = []
    elif scenario == "too-many-findings":
        payload["findings"] *= 41
    elif scenario == "extra-finding-field":
        row["fix"] = "fixture"
    elif scenario == "unknown-type":
        row["type"] = "fixture"
    elif scenario == "markdown-location":
        row["location"] = "PR body|extra"
    elif scenario == "raw-location":
        row["location"] = "docs/202-555-0147.txt:1"
    elif scenario == "raw-mask":
        row["masked_value"] = raw
    elif scenario == "long-mask":
        row["masked_value"] = "s***@" + "x" * 128 + ".test"
    with pytest.raises(ValueError):
        audit.dispatch_verdict(event, sender_id)


def test_workflow_uses_one_status_and_serializes_all_events():
    workflow = (ROOT / ".github" / "workflows" / "pii-audit.yml").read_text(encoding="utf-8")
    assert "\nconcurrency:\n  group: ${{ github.event_name == 'issue_comment' && github.event.issue.pull_request" in workflow
    assert "format('pii-comment-{0}', github.event.issue.number) || format('pii-audit-run-{0}', github.run_id)" in workflow
    assert "\n      queue: max\n" in workflow
    assert "\n  pull_request:\n    branches: [main]\n    types: [opened, reopened, synchronize, edited, ready_for_review]\n" in workflow
    assert "pull_request_target" not in workflow
    assert "github.event.pull_request.head.repo.full_name != github.repository" in workflow
    assert workflow.index("Reject fork pull requests") < workflow.index("actions/checkout@")
    assert "\n  pattern-scan:\n    name: pattern-scan\n" in workflow
    assert "\n  pii-audit:\n" not in workflow
    assert "\n  repository_dispatch:\n    types: [pii-devin-verdict]\n" in workflow
    assert "\n  issue_comment:\n    types: [created, edited, deleted]\n" in workflow
    assert "github.event_name == 'issue_comment' && github.event.issue.pull_request" in workflow
    assert "github.event.pull_request.number || github.event.issue.number || github.event.client_payload.pr_number" in workflow
    assert "cancel-in-progress: false" in workflow


def test_pattern_scan_uses_static_egress_runner():
    workflow = (ROOT / ".github" / "workflows" / "pii-audit.yml").read_text(encoding="utf-8")
    pattern_scan = re.split(r"\n  \S", workflow.split("\n  pattern-scan:\n", 1)[1], maxsplit=1)[0]
    assert "\n    runs-on: ubuntu-26.04-2-cores\n" in "\n" + pattern_scan


def test_latest_audit_status_uses_creator_from_individual_statuses():
    github = audit.GitHub("fixture")
    unrelated = {"context": "other"}
    latest = {"context": "pii-audit", "creator": {"id": 41898282}, "state": "failure"}
    github.request = Mock(side_effect=[[unrelated] * 100, [unrelated, latest, {"context": "pii-audit"}]])
    assert github.latest_audit_status(HEAD) == latest
    assert [call.args[0] for call in github.request.call_args_list] == [
        f"commits/{HEAD}/statuses?per_page=100&page=1", f"commits/{HEAD}/statuses?per_page=100&page=2",
    ]


@pytest.mark.parametrize("invalidate", [None, "title", "body", "creator", "pr-number", "head", "devin-fail"])
def test_comment_scan_only_reuses_a_current_trusted_devin_pass(invalidate):
    pr = {"head": {"sha": HEAD, "repo": {"full_name": audit.REPO}},
          "base": {"sha": "b" * 40, "ref": "main"}, "state": "open", "draft": False,
          "title": "Fixture PR", "body": "", "changed_files": 0, "commits": 0, "comments": 0}
    github = Mock()
    status = {}
    rows = []

    def publish(head, state, description, run_url):
        status[head] = {"state": state, "description": description, "creator": {"id": 41898282}}

    github.request.return_value = pr
    github.latest_audit_status.side_effect = status.get
    github.status.side_effect = publish
    github.pages.side_effect = lambda path, _: rows if path == "issues/1/comments" else []
    run_url = "https://example.org/run"
    _, verdict = audit.dispatch_verdict(dispatch(pr), "123")
    audit.audit(github, 1, set(), run_url=run_url, devin=verdict)
    assert status[HEAD]["state"] == "success"
    number = 1
    if invalidate in {"title", "body"}:
        pr[invalidate] = "Changed after approval"
    elif invalidate == "creator":
        status[HEAD]["creator"]["id"] = 123
    elif invalidate == "head":
        pr["head"]["sha"] = "c" * 40
    elif invalidate == "pr-number":
        number = 2
    elif invalidate == "devin-fail":
        _, verdict = audit.dispatch_verdict(dispatch(pr, [
            {"type": "name", "location": "PR body", "masked_value": "[withheld]"},
        ]), "123")
        audit.audit(github, 1, set(), run_url=run_url, devin=verdict)
    github.status.reset_mock()
    rows.append({"id": 42, "body": "Clean comment"})
    pr["comments"] = 1
    audit.audit(github, number, set(), run_url=run_url, ignore_ineligible=True)
    current = status[pr["head"]["sha"]]["state"]
    if invalidate is not None:
        assert current == ("failure" if invalidate == "devin-fail" else "pending")
        return
    assert current == "success"
    github.status.assert_not_called()
    rows[0]["body"] = "synthetic" + "@" + "mail.test"
    assert audit.audit(github, 1, set(), run_url=run_url, ignore_ineligible=True)
    assert status[HEAD]["state"] == "failure"
    rows.clear()
    pr["comments"] = 0
    assert not audit.audit(github, 1, set(), run_url=run_url, ignore_ineligible=True)
    assert status[HEAD]["state"] == "success"


def test_comment_rescan_keeps_original_masked_devin_findings_visible(tmp_path):
    pr = {"head": {"sha": HEAD, "repo": {"full_name": audit.REPO}},
          "base": {"sha": "b" * 40, "ref": "main"}, "state": "open", "draft": False,
          "title": "Fixture PR", "body": "", "changed_files": 0, "commits": 0, "comments": 0}
    github = Mock()
    github.request.return_value = pr
    status, comments = {}, []
    github.pages.side_effect = lambda path, _: comments if path == "issues/1/comments" else []
    github.latest_audit_status.return_value = status

    def publish(head, state, description, run_url):
        status.update(state=state, description=description, creator={"id": 41898282}, target_url=run_url)

    github.status.side_effect = publish
    runs = f"https://github.com/{audit.REPO}/actions/runs/"
    original, latest = tmp_path / "verdict", tmp_path / "rescan"
    _, verdict = audit.dispatch_verdict(dispatch(pr, [
        {"type": "name", "location": "PR title", "masked_value": "J*** D***"},
    ]), "123")
    assert audit.audit(github, 1, set(), run_url=runs + "100", summary_path=original, devin=verdict)
    assert "J*** D***" in original.read_text()
    assert not github.status.call_args_list[0].args[2].endswith("/100")
    assert audit.audit(github, 1, set(), run_url=runs + "101", summary_path=latest)
    assert (status["state"], status["target_url"]) == ("failure", runs + "100")
    assert runs + "100" in latest.read_text()

    comments.append({"id": 42, "body": "synthetic" + "@" + "mail.test"})
    pr["comments"] = 1
    assert audit.audit(github, 1, set(), run_url=runs + "102", summary_path=latest)
    assert (status["state"], status["target_url"]) == ("failure", runs + "102")
    assert "s***@mail.test" in latest.read_text() and runs + "100" in latest.read_text()

    pr["comments"] = 0
    comments.clear()
    assert audit.audit(github, 1, set(), run_url=runs + "103", summary_path=latest)
    assert (status["state"], status["target_url"]) == ("failure", runs + "100")
    assert runs + "100" in latest.read_text()


@pytest.mark.parametrize("early_exit", ["scan-error", "summary-error", "no-summary"])
def test_devin_failure_without_a_written_summary_cannot_be_linked(tmp_path, early_exit):
    pr = {"head": {"sha": HEAD, "repo": {"full_name": audit.REPO}},
          "base": {"sha": "b" * 40, "ref": "main"}, "state": "open", "draft": False,
          "title": "Fixture PR", "body": "", "changed_files": 0, "commits": 0, "comments": 0}
    gh = Mock()
    gh.request.return_value = pr
    gh.pages.return_value = []
    status = {}
    gh.latest_audit_status.return_value = status
    gh.status.side_effect = lambda head, state, description, url: status.update(
        state=state, description=description, target_url=url, creator={"id": 41898282},
    )
    _, verdict = audit.dispatch_verdict(dispatch(pr, [
        {"type": "name", "location": "PR title", "masked_value": "J*** D***"},
    ]), "123")
    original = tmp_path / "original"
    run_url = f"https://github.com/{audit.REPO}/actions/runs/100"
    if early_exit == "no-summary":
        assert audit.audit(gh, 1, set(), run_url=run_url, devin=verdict)
    else:
        if early_exit == "scan-error":
            gh.pages.side_effect = OSError("Incomplete scan")
        else:
            original.mkdir()
        with pytest.raises(OSError):
            audit.audit(gh, 1, set(), run_url=run_url, summary_path=original, devin=verdict)
    assert status["state"] == "failure"
    assert not status["description"].endswith("/100")
    gh.pages.side_effect = None
    rescan = tmp_path / "rescan"
    assert audit.audit(gh, 1, set(), run_url=run_url[:-3] + "101", summary_path=rescan)
    assert run_url not in rescan.read_text()
    assert status["state"] == "failure"


@pytest.mark.parametrize("stage,expected", [
    ("pr-lookup", "pending"), ("status-lookup", "pending"),
    ("initial-write", "pending"), ("final-write", "failure"),
    ("allowlist", "pending"), ("summary-clean", "pending"),
    ("summary-pattern", "failure"), ("summary-devin", "failure"),
    ("partial-scan", "failure"), ("revalidation", "failure"),
    ("status-unavailable", "success"), ("pr-unavailable", "success"),
    ("stale-verdict-after-pr-error", "success"),
])
def test_incomplete_rescan_invalidates_previous_success(tmp_path, monkeypatch, capsys, stage, expected):
    raw = "synthetic" + "@" + "mail.test"
    pr = {"head": {"sha": HEAD, "repo": {"full_name": audit.REPO}},
          "base": {"sha": "b" * 40, "ref": "main"}, "state": "open", "draft": False,
          "title": "Fixture PR", "body": "", "changed_files": 0, "commits": 0, "comments": 0}
    gh = Mock()
    gh.request.return_value = pr
    gh.pages.return_value = []
    status = {}
    error = OSError(raw)

    def publish(head, state, description, run_url):
        assert head == HEAD
        assert raw not in description
        status.update(state=state, description=description, creator={"id": 41898282})

    gh.status.side_effect = publish
    gh.latest_audit_status.return_value = status
    _, passed = audit.dispatch_verdict(dispatch(pr), "123")
    audit.audit(gh, 1, set(), run_url="https://example.org/run", devin=passed)
    assert status["state"] == "success"
    gh.status.reset_mock()
    event_name = "issue_comment"
    event = {"issue": {"number": 1, "pull_request": {}}}
    summary = tmp_path / "summary"
    if stage in {"pr-lookup", "revalidation"}:
        gh.request.side_effect = [error, pr] if stage == "pr-lookup" else [pr, error]
    if stage == "pr-unavailable":
        gh.request.side_effect = error
    if stage == "stale-verdict-after-pr-error":
        event_name, event = "repository_dispatch", dispatch(pr)
        gh.request.side_effect = [error, dict(pr, title="Edited after approval")]
    if stage in {"status-lookup", "status-unavailable"}:
        gh.latest_audit_status.side_effect = HTTPError("https://example.org", 503, raw, None, None)
    if stage == "status-unavailable":
        gh.status.side_effect = OSError("Unavailable")
    if stage in {"initial-write", "final-write"}:
        if stage == "initial-write":
            event_name, event = "repository_dispatch", dispatch(pr)

        def fail_first_write(*args):
            if gh.status.call_count == 1:
                raise error
            publish(*args)

        gh.status.side_effect = fail_first_write
    if stage == "allowlist":
        monkeypatch.setattr(audit, "load_allowlist", Mock(side_effect=error))
    if stage.startswith("summary-"):
        summary.mkdir()
    if stage == "summary-devin":
        event_name = "repository_dispatch"
        event = dispatch(pr, [{"type": "name", "location": "PR title", "masked_value": "[withheld]"}])
    if stage in {"summary-pattern", "partial-scan", "revalidation", "final-write"}:
        pr["comments"] = 2 if stage == "partial-scan" else 1
        comments = [{"id": 42, "body": raw}]
        if stage == "partial-scan":
            comments.append({"id": 42, "body": "Duplicate comment ID"})
        gh.pages.side_effect = lambda path, _: comments if path == "issues/1/comments" else []
    event["repository"] = {"full_name": audit.REPO}
    event_path = tmp_path / "event"
    event_path.write_text(json.dumps(event), encoding="utf-8")
    for key, value in {"GITHUB_TOKEN": "fixture", "GITHUB_EVENT_NAME": event_name, "GITHUB_RUN_ID": "1",
                       "GITHUB_EVENT_PATH": str(event_path), "GITHUB_STEP_SUMMARY": str(summary),
                       "PII_DEVIN_SENDER_ID": "123"}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr("sys.argv", ["pii_audit.py"])
    monkeypatch.setattr(audit, "GitHub", lambda token: gh)
    assert audit.main() == 1
    if stage in {"pr-unavailable", "stale-verdict-after-pr-error"}:
        assert gh.request.call_count == 4
        gh.status.assert_not_called()
    else:
        assert gh.status.call_args.args[1] == ("pending" if stage == "status-unavailable" else expected)
    assert status["state"] == expected
    output = capsys.readouterr().out
    assert "PII audit did not complete" in output
    assert raw not in output


@pytest.mark.parametrize("event_name", ["pull_request", "issue_comment", "repository_dispatch"])
@pytest.mark.parametrize("head_repo", [audit.REPO, "fixture/fork"])
def test_actions_events_only_write_statuses_for_same_repository_prs(tmp_path, monkeypatch, capsys, event_name, head_repo):
    pr = {"number": 1, "head": {"sha": HEAD, "repo": {"full_name": head_repo}},
          "base": {"sha": "b" * 40, "ref": "main"}, "state": "open", "draft": False,
          "title": "Fixture PR", "body": "", "changed_files": 0, "commits": 0, "comments": 0}
    event = dispatch(pr)
    event.update(repository={"full_name": audit.REPO}, pull_request=pr,
                 issue={"number": 1, "pull_request": {}})
    event_path = tmp_path / "event"
    event_path.write_text(json.dumps(event), encoding="utf-8")
    for key, value in {"GITHUB_TOKEN": "fixture", "GITHUB_EVENT_NAME": event_name, "GITHUB_RUN_ID": "1",
                       "GITHUB_EVENT_PATH": str(event_path), "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
                       "PII_DEVIN_SENDER_ID": "123"}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr("sys.argv", ["pii_audit.py"])
    github = Mock()
    github.request.return_value = pr
    github.pages.return_value = []
    monkeypatch.setattr(audit, "GitHub", lambda token: github)
    if head_repo == audit.REPO:
        assert audit.main() == 0
        final_state = "success" if event_name == "repository_dispatch" else "pending"
        assert [call.args[1] for call in github.status.call_args_list] == ["pending", final_state]
    else:
        assert audit.main() == 1
        assert "Fork pull requests are not supported" in capsys.readouterr().out
        github.status.assert_not_called()
        github.pages.assert_not_called()
