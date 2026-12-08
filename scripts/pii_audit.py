"""Scan PR data and publish only masked findings."""

import argparse
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import HTTPRedirectHandler, Request, build_opener

REPO = "wandb/wandb-migrate"
API = f"https://api.github.com/repos/{REPO}"
RUNS_URL = f"https://github.com/{REPO}/actions/runs/"
CONTEXT = "pii-audit"
GITHUB_ACTIONS_BOT_ID = 41898282
DEVIN_EVENT = "pii-devin-verdict"
WAITING = "Pattern scan clean; waiting for Devin review on approval"
SAFE_DOMAINS = {
    "example.com", "example.org", "example.net", "wandb.com", "coreweave.com",
    "noreply.github.com", "users.noreply.github.com",
}
CODING_AGENT_EMAILS = {
    "aider@aider.chat",
    "amp@ampcode.com",
    "codex@openai.com",
    "copilot@github.com",
    "crush@charm.land",
    "cursoragent@cursor.com",
    "openhands@all-hands.dev",
    "qwen-coder@alibabacloud.com",
    "vibe@mistral.ai",
}
PATTERNS = {
    "email": r"(?<![\w.+-])[\w.+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}(?![\w-]|\.[\w-])",
    "phone": r"(?<!\d)(?:\+1[ -]?)?(?:\(\d{3}\)[ -]?|\d{3}[ -])\d{3}[ -]\d{4}(?!\d)",
    "government ID": r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)",
    "payment card": r"(?<![\w-])\d(?:[ -]?\d){12,18}(?!\d)",
    "IBAN": r"(?<!\w)[A-Z]{2}[0-9]{2}(?:[A-Z0-9]{11,30}|(?: [A-Z0-9]{4}){2,7}(?: [A-Z0-9]{1,4})?)(?!\w)",
    "birth date": (r"""(?i)\b(?:dob|date[ _]of[ _]birth)["'\s]*[:=]\s*["']?"""
                   r"(?P<value>[0-9]{4}-[0-9]{2}-[0-9]{2}|[0-9]{1,2}/[0-9]{1,2}/(?:[0-9]{4}|[0-9]{2}))"
                   r"(?![0-9/-])"),
    "street address": r"(?i)\b\d{1,5} (?:[a-z]+ ){1,4}(?:street|avenue|road|lane|drive)\b",
    "credential": r"\b(?:gh[pousr]_|github_pat_|sk_live_)[a-zA-Z0-9_]{12,}\b",
    "customer data": r"""(?i)\b(?:customer_(?:name|org|entity|email))"\s*:\s*"(?P<value>[^"\r\n]+)""",
}
PATTERNS = {name: re.compile(pattern) for name, pattern in PATTERNS.items()}
HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
COMMIT_LOCATION = re.compile(r"Commit [0-9a-f]{40} (?P<field>message|(?:author|committer)\.email)")
COMMIT_EMAIL_FIX = ("Set git user.email to your GitHub noreply address, rewrite the affected commits with that "
                    "address in the flagged metadata fields, and push the rewritten branch with force-with-lease. "
                    "Changing Signed-off-by alone does not change commit metadata.")
FILE_LOCATION = re.compile(
    r"(?:File (?P<file>[A-Za-z0-9_./ -]+)|"
    r"(?P<path>[A-Za-z0-9_./ -]+|Changed file #[1-9][0-9]* \(path withheld\)):[1-9][0-9]{0,8})"
    r"(?: \(commit [0-9a-f]{40}\))?"
)
MASK_FORMATS = {
    "email": r"[A-Za-z0-9]?\*{3}@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+",
    **dict.fromkeys(("phone", "government ID", "payment card"), r"\*{4}[0-9]{4}"),
    "IBAN": r"\*{4}[A-Z0-9]{4}",
    "name": r"[A-Za-z]\*{3}(?: [A-Za-z]\*{3}){0,3}",
    "customer data": r"[A-Za-z]\*{3}",
}
DEVIN_KINDS = PATTERNS.keys() | {"name", "run data", "export/log", "screenshot"}


@dataclass(frozen=True)
class Finding:
    kind: str
    location: str
    mask: str
    fix: str


@dataclass(frozen=True)
class DevinVerdict:
    head: str
    digest: str
    findings: tuple[Finding, ...]


class UnsupportedForkPR(ValueError):
    pass


class IneligibleAudit(ValueError):
    pass


def digits(value):
    return "".join(char for char in value if char in "0123456789")


def normalize_iban(value):
    return value.replace(" ", "").upper()


def valid_iban(value):
    number = normalize_iban(value)
    if not 15 <= len(number) <= 34:
        return False
    rearranged = number[4:] + number[:4]
    numeric = "".join(str(ord(c) - ord("A") + 10) if "A" <= c <= "Z" else c for c in rearranged)
    return int(numeric) % 97 == 1


def iban_with_checksum(candidate):
    # A formatted match can consume a following word. Try group boundaries, longest first.
    while candidate:
        if valid_iban(candidate):
            return candidate
        candidate = candidate.rpartition(" ")[0]
    return None


def placeholder(kind, value):
    if kind == "email" or kind == "customer data" and PATTERNS["email"].fullmatch(value):
        value = value.lower()
        local, domain = value.rsplit("@", 1)
        return local in {"noreply", "no-reply"} or domain in SAFE_DOMAINS or value in CODING_AGENT_EMAILS
    if kind == "phone":
        return bool(re.search(r"55501\d{2}$", digits(value)))
    if kind == "government ID":
        return value.startswith(("000-", "666-", "9")) or value[4:6] == "00" or value.endswith("-0000")
    if kind == "payment card":
        number = digits(value)
        if number == "4" + "1" * 15 or len(set(number)) < 2 or not 13 <= len(number) <= 19:
            return True
        total = 0
        for i, char in enumerate(reversed(number)):
            n = int(char) * (2 if i % 2 else 1)
            total += n - 9 if n > 9 else n
        return total % 10 != 0
    return False


def fingerprint(kind, value):
    if kind == "email":
        local, domain = value.rsplit("@", 1)
        value = f"{local}@{domain.lower()}"
    elif kind in {"phone", "government ID", "payment card"}:
        value = digits(value)
    elif kind == "IBAN":
        value = normalize_iban(value)
    return hashlib.sha256(f"{kind}\0{value}".encode()).hexdigest()


def load_allowlist(path):
    entries = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        entry = line.partition("#")[0].strip()
        if entry:
            if not re.fullmatch(r"[0-9a-f]{64}", entry):
                raise ValueError("Invalid allowlist entry")
            entries.add(entry)
    return entries


def masked(kind, value):
    if kind == "email" or kind == "customer data" and PATTERNS["email"].fullmatch(value):
        local, domain = value.rsplit("@", 1)
        initial = local[0] if len(local) > 1 and local[0].isascii() and local[0].isalnum() else ""
        return f"{initial}***@{domain}"
    if kind in {"phone", "government ID", "payment card"}:
        return f"****{digits(value)[-4:]}"
    if kind == "IBAN":
        return f"****{normalize_iban(value)[-4:]}"
    if kind == "customer data" and len(value) > 1 and value[0].isascii() and value[0].isalpha():
        return f"{value[0]}***"
    return "[withheld]"


def scan(text, location, fix, allowlist):
    seen = set()
    for line in text.splitlines():
        for kind, pattern in PATTERNS.items():
            for match in pattern.finditer(line):
                value = match.groupdict().get("value") or match.group()
                if kind == "IBAN":
                    value = iban_with_checksum(value)
                    if value is None:
                        continue
                key = (kind, value)
                if key in seen or placeholder(kind, value) or fingerprint(kind, value) in allowlist:
                    continue
                seen.add(key)
                yield Finding(kind, location, masked(kind, value), fix)


def scan_patch(file, index, allowlist, *, commit=None):
    name = file["filename"]
    # Display paths only when they are plain text and contain no recognized sensitive pattern.
    safe = re.fullmatch(r"[A-Za-z0-9_./ -]+", name) and not any(p.search(name) for p in PATTERNS.values())
    path = name if safe else f"Changed file #{index} (path withheld)"
    context = f" (commit {commit})" if commit else ""
    yield from scan(name, f"Changed file #{index} name{context}",
                    "Rename the file without the sensitive value.", allowlist)
    patch = file.get("patch")
    if not patch:
        if file.get("status") == "removed" or file.get("same_blob") is True:
            return
        raise ValueError("Unscannable changed file")
    if not file["additions"]:
        return
    line_number = None
    additions = 0
    for line in patch.split("\n"):
        if match := HUNK.match(line):
            line_number = int(match[1])
        elif line.startswith("+") and line_number is not None:
            yield from scan(line[1:], f"{path}:{line_number}{context}",
                            "Replace it with synthetic data and remove it from affected commits.", allowlist)
            line_number += 1
            additions += 1
        elif line.startswith(" ") and line_number is not None:
            line_number += 1
        elif line and not line.startswith(("-", "\\")):
            raise ValueError("Invalid diff")
    if additions != file["additions"]:
        raise ValueError("Incomplete diff")


def needs_blob_check(file):
    return (not file.get("patch") and file.get("status") in {"modified", "renamed", "changed"}
            and file["additions"] == file["deletions"] == 0)


def verify_patchless_files(github, files, base):
    for file in files:
        if needs_blob_check(file):
            path = quote(file.get("previous_filename", file["filename"]), safe="/")
            previous = github.request(f"contents/{path}?ref={sha(base)}")
            file = dict(file, same_blob=(previous["sha"] == sha(file["sha"])))
        yield file


def sha(value):
    if not re.fullmatch(r"[0-9a-f]{40}", value):
        raise ValueError("Invalid commit SHA")
    return value


def scan_pr(pr, files, commits, allowlist):
    for field in ("title", "body"):
        yield from scan(pr[field] or "", f"PR {field}", f"Remove or replace it in the PR {field}.", allowlist)
    for i, file in enumerate(files, 1):
        yield from scan_patch(file, i, allowlist)
    for row in commits:
        commit = sha(row["sha"])
        metadata = row["commit"]
        fix = "Amend the commit message and push the rewritten branch with force-with-lease."
        for finding in scan(metadata["message"], f"Commit {commit} message", fix, allowlist):
            if finding.kind == "email":
                finding = replace(finding, fix=f"{fix} Use your GitHub noreply address in Signed-off-by.")
            yield finding
        for field in ("author", "committer"):
            email = (metadata.get(field) or {}).get("email") or ""
            for finding in scan(email, f"Commit {commit} {field}.email", COMMIT_EMAIL_FIX, allowlist):
                if finding.kind == "email":
                    yield finding


def scan_history(github, commits, allowlist):
    for row in commits:
        commit = sha(row["sha"])
        files, first_parent = github.commit_files(commit)
        for i, file in enumerate(verify_patchless_files(github, files, first_parent), 1):
            yield from scan_patch(file, i, allowlist, commit=commit)


def scan_conversation(github, number, expected, allowlist):
    if type(expected) is not int or expected < 0:
        raise ValueError("Invalid comment count")
    seen = set()
    for row in github.pages(f"issues/{number}/comments", expected):
        comment_id, body = row["id"], row["body"]
        if type(comment_id) is not int or comment_id < 1 or not isinstance(body, str):
            raise ValueError("Invalid comment data")
        if comment_id in seen:
            raise ValueError("Incomplete comment data")
        seen.add(comment_id)
        yield from scan(body, f"PR comment {comment_id}", "Edit or delete the comment.", allowlist)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class GitHub:
    def __init__(self, token):
        self.opener = build_opener(NoRedirect)
        self.headers = {"Accept": "application/vnd.github+json", "Authorization": f"Bearer {token}",
                        "X-GitHub-Api-Version": "2022-11-28"}

    def request(self, endpoint, data=None):
        request = Request(f"{API}/{endpoint}", headers=self.headers)
        if data is not None:
            request.add_header("Content-Type", "application/json")
            request.data = json.dumps(data).encode()
        try:
            with self.opener.open(request, timeout=15) as response:
                return json.load(response)
        except (OSError, ValueError) as error:
            operation = ("status write" if data is not None
                         else "status lookup" if "/statuses?" in endpoint
                         else "API read")
            detail = f"HTTP {error.code}" if isinstance(error, HTTPError) else type(error).__name__
            print(f"GitHub {operation} failed: {detail}.", file=sys.stderr)
            raise

    def pages(self, endpoint, expected):
        rows = []
        for page in range(1, (expected + 99) // 100 + 1):
            rows.extend(self.request(f"{endpoint}?per_page=100&page={page}"))
        if len(rows) != expected:
            raise ValueError("Incomplete API data")
        return rows

    def commit_files(self, commit):
        files = []
        for page in range(1, 31):
            data = self.request(f"commits/{sha(commit)}?per_page=100&page={page}")
            if page == 1:
                stats = data["stats"]
                parents = data["parents"]
            files.extend(data["files"])
            if len(data["files"]) < 100:
                break
        else:
            raise ValueError("Commit file limit reached")
        if (len({f["filename"] for f in files}) != len(files)
                or any(sum(f[key] for f in files) != stats[key] for key in ("additions", "deletions"))):
            raise ValueError("Incomplete commit diff")
        return files, parents[0]["sha"] if parents else None

    def latest_audit_status(self, head):
        for page in range(1, 12):
            rows = self.request(f"commits/{sha(head)}/statuses?per_page=100&page={page}")
            for row in rows:
                if row["context"] == CONTEXT:
                    return row
            if len(rows) < 100:
                return {}
        return {}

    def status(self, head, state, description, run_url):
        self.request(f"statuses/{sha(head)}", {"context": CONTEXT, "state": state,
                                              "description": description, "target_url": run_url})


def snapshot(pr):
    return (pr["head"]["sha"], pr["base"]["sha"], pr["base"]["ref"], pr["draft"],
            pr["state"], pr["title"], pr["body"], pr["comments"])


def snapshot_digest(pr):
    fields = [pr["head"]["sha"], pr["title"], pr["body"]]
    return hashlib.sha256(json.dumps(fields, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()


def stored_verdict(status, marker):
    if not status or (status.get("creator") or {}).get("id") != GITHUB_ACTIONS_BOT_ID:
        return None, None
    description = status["description"]
    if isinstance(description, str):
        match = re.search(rf"; Devin (pass|fail) {re.escape(marker)}(?:/([1-9][0-9]{{0,19}}))?\Z", description)
        if match:
            return match[1], match[2]
    return None, None


def devin_location_fix(location):
    if location in {"PR title", "PR body"}:
        return f"Remove or replace the value in the {location}."
    if match := COMMIT_LOCATION.fullmatch(location):
        if match["field"] == "message":
            return "Amend the commit message and push the rewritten branch with force-with-lease."
        return COMMIT_EMAIL_FIX
    match = FILE_LOCATION.fullmatch(location)
    if match:
        path = match["file"] or match["path"]
        if not any(pattern.search(path) for pattern in PATTERNS.values()):
            return "Replace it with synthetic data and remove it from affected commits."
    raise ValueError("Invalid Devin finding location")


def dispatch_verdict(event, sender_id):
    if (event.get("action") != DEVIN_EVENT or not re.fullmatch(r"[1-9][0-9]*", sender_id)
            or type(event["sender"]["id"]) is not int or str(event["sender"]["id"]) != sender_id):
        raise ValueError("Untrusted Devin verdict")
    payload = event["client_payload"]
    if not isinstance(payload, dict) or payload.keys() != {"pr_number", "head_sha", "snapshot_digest",
                                                          "verdict", "findings"}:
        raise ValueError("Invalid Devin payload")
    number, head, digest = payload["pr_number"], sha(payload["head_sha"]), payload["snapshot_digest"]
    verdict, rows = payload["verdict"], payload["findings"]
    if (type(number) is not int or not 0 < number <= 2**31 - 1
            or not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)
            or verdict not in ("pass", "fail") or not isinstance(rows, list)
            or len(rows) > 40 or bool(rows) != (verdict == "fail")):
        raise ValueError("Invalid Devin verdict")
    findings = []
    for row in rows:
        if not isinstance(row, dict) or row.keys() != {"type", "location", "masked_value"}:
            raise ValueError("Invalid Devin finding")
        kind, location, mask = row["type"], row["location"], row["masked_value"]
        if (not isinstance(kind, str) or kind not in DEVIN_KINDS
                or not isinstance(location, str) or len(location) > 256
                or not isinstance(mask, str) or len(mask) > 128
                or (mask != "[withheld]" and not re.fullmatch(MASK_FORMATS.get(kind, r"(?!)"), mask))
                or any(pattern.search(mask) for pattern in PATTERNS.values())):
            raise ValueError("Invalid Devin finding")
        findings.append(Finding(kind, location, mask, devin_location_fix(location)))
    return number, DevinVerdict(head, digest, tuple(findings))


def audit(github, number, allowlist=None, *, expected_head=None, run_url=None, summary_path=None,
          devin=None, ignore_ineligible=False):
    endpoint = f"pulls/{number}"

    def current_target():
        pr = github.request(endpoint)
        if pr["draft"] or pr["state"] != "open" or pr["base"]["ref"] != "main":
            if ignore_ineligible:
                return None
            raise IneligibleAudit("PR is no longer eligible")
        if run_url and (pr["head"]["repo"] or {}).get("full_name") != REPO:
            raise UnsupportedForkPR
        head = sha(pr["head"]["sha"])
        if expected_head is not None and head != expected_head:
            raise IneligibleAudit("Stale head")
        if devin is not None and (devin.head != head or devin.digest != snapshot_digest(pr)):
            return None
        return pr, head

    try:
        target = current_target()
    except (UnsupportedForkPR, IneligibleAudit):
        raise
    except Exception:
        if run_url:
            try:
                if recovered := current_target():
                    state = "failure" if devin is not None and devin.findings else "pending"
                    github.status(recovered[1], state, "PII audit did not complete", run_url)
            except Exception:
                pass
        raise
    if target is None:
        return []
    pr, head = target
    findings = []
    previous, verdict, marker, verdict_run_id = {}, None, None, None
    pending_written = False

    def publish(state, description, details_url=None):
        if verdict:
            description += f"; Devin {verdict} {marker}"
            if verdict_run_id:
                description += f"/{verdict_run_id}"
        github.status(head, state, description, details_url or run_url)

    try:
        if run_url:
            marker = f"#{number}/{snapshot_digest(pr)}"
            if devin is not None:
                verdict = "fail" if devin.findings else "pass"
            else:
                previous = github.latest_audit_status(head)
                verdict, verdict_run_id = stored_verdict(previous, marker)
            preserve = devin is None and verdict is not None
            if not preserve:
                publish("pending", "PII audit in progress")
                pending_written = True
        if allowlist is None:
            allowlist = load_allowlist(Path(__file__).resolve().parents[1] / ".pii-allowlist")
        files = github.pages(f"{endpoint}/files", pr["changed_files"])
        if any(needs_blob_check(file) for file in files):
            comparison = github.request(f"compare/{sha(pr['base']['sha'])}...{head}?per_page=1")
            files = list(verify_patchless_files(github, files, comparison["merge_base_commit"]["sha"]))
        commits = github.pages(f"{endpoint}/commits", pr["commits"])
        findings.extend(scan_pr(pr, files, commits, allowlist))
        findings.extend(scan_history(github, commits, allowlist))
        findings.extend(scan_conversation(github, number, pr["comments"], allowlist))
        if devin is not None:
            findings.extend(devin.findings)
        if snapshot(github.request(endpoint)) != snapshot(pr):
            raise ValueError("PR changed during the audit")
        retained_failure = verdict == "fail" and devin is None
        retained_failure_only = retained_failure and not findings
        original_details = RUNS_URL + verdict_run_id if retained_failure and verdict_run_id else None
        if retained_failure:
            findings.append(Finding("Devin review", "PR", "Withheld", "Resolve the Devin findings and request a new review."))
        if summary_path:
            summary = render_summary(findings)
            if not findings and verdict is None:
                summary = f"## PII audit\n\n{WAITING}.\n"
            if original_details:
                summary += f"\n[See the original masked Devin findings]({original_details}).\n"
            summary_path.write_text(summary, encoding="utf-8")
            if devin is not None and verdict == "fail" and run_url:
                if run := re.fullmatch(re.escape(RUNS_URL) + r"([1-9][0-9]{0,19})", run_url):
                    verdict_run_id = run[1]
        if run_url:
            pending_written = False
            if retained_failure_only:
                if previous["state"] != "failure" or (original_details and previous.get("target_url") != original_details):
                    publish("failure", "Devin found PII", original_details)
            elif findings:
                publish("failure", f"PII findings: {len(findings)}")
            elif verdict == "pass":
                if not preserve or previous["state"] != "success":
                    publish("success", "PII audit passed")
            else:
                publish("pending", WAITING)
    except Exception:
        has_findings = bool(findings or (devin and devin.findings)) or verdict == "fail"
        if run_url and (has_findings or not pending_written):
            try:
                publish("failure" if has_findings else "pending", "PII audit did not complete")
            except Exception:
                pass
        raise
    return findings


def render_summary(findings):
    if not findings:
        return "## PII audit\n\nNo PII findings.\n"
    rows = ["## PII audit", "", "| Type | Location | Masked value | How to fix |",
            "| --- | --- | --- | --- |"]
    rows.extend(f"| {f.kind} | `{f.location}` | `{f.mask}` | {f.fix} |" for f in findings)
    return "\n".join(rows) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pr", type=int, help="Read-only replay of an open PR")
    args = parser.parse_args()
    try:
        github = GitHub(os.environ["GITHUB_TOKEN"])
        if args.pr is not None:
            if args.pr < 1:
                raise ValueError("Invalid PR number")
            findings = audit(github, args.pr)
            print(render_summary(findings), end="")
        else:
            event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
            run = os.environ["GITHUB_RUN_ID"]
            if event["repository"]["full_name"] != REPO or not re.fullmatch(r"[0-9]+", run):
                raise ValueError("Invalid audit target")
            event_name = os.environ["GITHUB_EVENT_NAME"]
            if event_name == "pull_request":
                pr = event["pull_request"]
                number, expected_head, devin = int(pr["number"]), sha(pr["head"]["sha"]), None
            elif event_name == "issue_comment":
                issue = event["issue"]
                if "pull_request" not in issue:
                    return 0
                number, expected_head, devin = issue["number"], None, None
                if type(number) is not int or number < 1:
                    raise ValueError("Invalid PR number")
            elif event_name == "repository_dispatch":
                number, devin = dispatch_verdict(event, os.environ.get("PII_DEVIN_SENDER_ID", ""))
                expected_head = None
            else:
                raise ValueError("Invalid audit event")
            findings = audit(github, number, expected_head=expected_head, devin=devin,
                             ignore_ineligible=event_name == "issue_comment",
                             run_url=RUNS_URL + run,
                             summary_path=Path(os.environ.get("GITHUB_STEP_SUMMARY", "")))
        return int(bool(findings))
    except UnsupportedForkPR:
        print("Fork pull requests are not supported by the PII audit. Use a branch in this repository.")
        return 1
    except Exception as error:
        print(f"PII audit did not complete. Error type: {type(error).__name__}.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
