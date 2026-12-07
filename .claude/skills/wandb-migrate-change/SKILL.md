---
name: wandb-migrate-change
description: Mandatory workflow for ANY change to the wandb-migrate repository — a bug fix, a new command or flag, a verify/import behavior change, a docs or test change. Use whenever you are about to edit src/, tests/, docs/, AGENTS.md or CI in this repo, fix a migration bug, add a feature, open or update a PR, bump the version, or cut a release. Trigger phrases include "fix this bug", "bug report", "add a flag", "add a command", "open a PR", "ready to merge", "finalize the PR", "bump the version", "release", "rollback". Encodes the quality gate (scripts/check.sh), the test-must-fail-on-main rule, bug-class generalization, the bug catalog, docs/CLI drift, the live suite + independent parity oracle, changelog/versioning, and the repo's non-obvious test gotchas.
---

# wandb-migrate: how every change is made

Operators run this tool on production migrations, so a regression ships
straight into real data. Every change therefore goes through the same loop:
reproduce, fix the root cause, prove the test fails without the fix,
generalize the guard to the bug's *class*, record it, and pass the one gate
that CI also runs. AGENTS.md is the operational contract; this skill is the
engineering contract.

## The loop

1. **Read before you write.** Read AGENTS.md, the relevant docs, and the
   **whole** file you are about to change. Never overwrite an existing file
   (PR template, docs, configs) without reading it first; merge into it.
2. **Find the class.** Look up `docs/bug-catalog.md`. Name which class the
   problem belongs to (server-semantics, retry-bypass, false-success,
   silent-loss, tolerance-masks-drift, verify-compares-nothing, truncation,
   identity-mapping, untrusted-input, docs-drift) — or add a new class.
3. **Verify claims in code.** A bug report or a subagent audit is a
   hypothesis. Confirm each claim against the source (and the pinned SDK in
   `.venv/.../site-packages/wandb`) before fixing it.
4. **Fix the root cause**, at the shared mechanism when one exists (one
   helper used by every component beats N special cases).
5. **Prove the test fails without the fix.** Write the regression test, then:
   ```bash
   cp src/wandb_migrate/<file>.py "$SCRATCH/new.py"
   git show origin/main:src/wandb_migrate/<file>.py > src/wandb_migrate/<file>.py
   uv run pytest -q tests/<test_file>.py -k <test>   # must FAIL, for the reported reason
   cp "$SCRATCH/new.py" src/wandb_migrate/<file>.py  # restore
   ```
6. **Generalize.** Ask: would the class guard in
   `tests/quality/test_bug_class_guards.py` (or `test_http_calls_retry.py`,
   the live suite, the oracle) have caught this in ANY component? If not,
   extend the guard. Mutation-check a new guard: plant one instance in
   `src/`, confirm it fails, remove the plant.
7. **Tolerances are tested both ways.** Any verify tolerance gets a test that
   it absorbs harmless noise AND a test that it rejects real drift.
8. **CLI changes go through the CLI.** A new command/flag needs a test that
   runs it via `cli.main([...])` (function-level tests do not count as option
   coverage), a row in `docs/commands.md` (or its runbook), and an entry in
   AGENTS.md. `tests/quality/test_docs_drift.py` enforces this.
9. **Server-facing changes run live.** Import/verify/replay/registry changes
   run `uv run pytest -m live tests/live` against a test/lab instance (never
   production), or the PR states why not. A field-reported server-behavior
   bug adds its shape to `tests/live/test_edge_cases.py` and, if needed, to
   the independent oracle `tests/live/parity.py` (with every by-design
   difference named in its `ALLOWED` table).
10. **Record it.** Add/extend the entry in `tests/quality/bug_catalog.json`
    and `docs/bug-catalog.md`; add a line under `## [Unreleased]` in
    CHANGELOG.md. A behavior/contract change is a minor bump (0.x.0), a
    backward-compatible fix a patch bump (see docs/versioning.md).
11. **Pass the gate.** `scripts/check.sh` must pass (CI runs the same script).
    Never lower a floor or add an entry to `tests/quality/coverage_baseline.json`
    or `tests/quality/bug_class_baseline.json` to make a change pass — both
    are ratchets that only shrink.
12. **Review before pushing and before the PR is final.** Run a max-effort
    code AND public-hygiene review of the net diff (`origin/main...HEAD`),
    **every outgoing commit's individual diff, message, and author/committer
    emails** (`git log -p --diff-merges=separate --format=fuller origin/main..HEAD`),
    and **the drafted PR title/body** *before* `git push` or `gh pr create` — a leak
    added in one commit and removed in a later commit, or an existing commit
    authored with the wrong email, is still published on push even if the net
    diff or current `git config user.email` looks clean. Rewrite/squash
    locally before pushing to fix any confirmed finding.
13. **Never merge, push tags, or publish releases yourself.** Open/update
    the PR; merging and tagging (`vX.Y.Z`) are the maintainer's call.

## Public-repository hygiene (mandatory)

`wandb/wandb-migrate` is a **public open-source repository**. Never write any
of the following into tracked files, tests, fixtures, `docs/bug-catalog.md`,
`tests/quality/bug_catalog.json`, commit messages, or PR titles/bodies/comments:

- Real customer, company, or client names, or customer project/dataset/run names
  (always use generic placeholders such as `acme/vision`, `example.com`,
  `"field report"`).
- Internal ticketing URLs or IDs (Atlassian/Jira, Linear), internal chat links
  or temporary channel names (Slack), internal doc links (Google Docs, Notion),
  or real staging/customer W&B hostnames. Keep linking strictly one-way (from
  internal trackers to public GitHub, never the reverse).
- Citations to non-public repositories or their PRs/issues (under `wandb/`, only
  public repos `wandb/wandb-migrate`, `wandb/wandb`, and `wandb/weave` may be
  referenced).
- Internal-only memos, audit notes, release checklists, local migration bundles,
  credentials/tokens, presigned URLs, or local home-directory paths.
- Unintended personal or masked GitHub no-reply email addresses in commits or
  `Signed-off-by` trailers (maintainers committing on behalf of an organization
  should configure a repo-local corporate `user.email`).

## Design rules learned the hard way

- **Never predict server-assigned identity.** Target artifact numbers, run
  repair ids and sweep ids are the server's. Read them back (`logged.version`,
  mappings) and, when unmapped, match by content (digest alignment against
  the target's own listing). The first #61 design guessed slots; four
  reviewers reproduced five failures.
- **A mapping entry is a claim, not a fact.** Trust it only while the target
  still backs it (a deleted/replaced collection leaves stale applied entries).
- **Retries:** honor `Retry-After` but never wait less than the jittered
  backoff; stop when the schedule is spent; every wait fits a wall-clock
  deadline; reads may retry 5xx/dropped connections, writes only 429. Use the
  shared `source_reads.retry_wait`.
- **Tolerances are tested in BOTH directions** (absorbs noise, rejects real
  drift) at every magnitude the data has — including epoch timestamps. A
  "fix" to absolute float rounding was reverted because it bucketed event
  timestamps to 10,000 s.
- **Integrity checks compare against the SOURCE.** A digest computed from the
  bundle's own copy and compared with the target proves nothing about export.
- **Run the max-effort review before finalizing.** It caught regressions the
  author introduced in the same PR; verify every reviewer claim in code
  before acting on it, and track pre-existing findings in follow-up issues
  instead of widening the PR.

## Gotchas (each one cost time once)

- **Retired vocabulary.** `tests/test_project_metadata.py` rejects every
  word matched by its `RETIRED_VOCABULARY` pattern in all shipping files,
  tests, docstrings and this skill included. Read the pattern before naming
  things (for example, write "create the source runs").
- **conftest shadowing.** `tests/live/conftest.py` replaces `conftest` in
  `sys.modules`, so code that needs the top-level `tests/conftest.py` module
  must find it via `request.config.pluginmanager.get_plugins()` and a resolved
  `__file__` comparison.
- **Option coverage is recorded at dispatch.** `tests/conftest.py` wraps
  `cli._build_parser`; a flag counts only when its command's handler actually
  runs via `cli.main([...])` (parse-only tests do not count). `scripts/check.sh` sets
  `WANDB_MIGRATE_OPTION_REPORT` to collect them.
- **Public SDK `File` has `md5`, not `digest`.** `getattr(f, "digest", None)`
  is always None (Attrs raises AttributeError → default). Check attribute
  names against the pinned SDK source, never by guessing.
- **A global `~/.config/wandb/settings` `base_url` outranks `wandb.Api(overrides=...)`
  during key validation** (pinned SDK): both keys get validated against that
  host and fail with "An error occurred while verifying the API key". Select
  the instance through `WANDB_BASE_URL`/`WANDB_API_KEY` (as the tool does);
  `tests/live/parity.py:api()` sets them only while constructing a client.
- **`wandb.Api().run(path)` memoizes Run objects**: polling `.state` or
  `.summary` on the same Api never sees the server catch up — use a fresh Api
  or `load(force=True)`.
- **macOS has no `timeout`**: bound test runs with `perl -e 'alarm N; exec @ARGV' ...`
  (a hanging retry test is itself a bug signal).
- **Force-pushing a PR branch is blocked** as destructive: push a new branch
  and open a superseding PR instead.
- **`verify-*` compares against the bundle, not the source.** An export-side
  omission passes verify. Only `tests/live/parity.py` compares source and
  target directly.
- **Never edit frozen partition files or verification reports**; never change
  the pinned `wandb` / `wandb-workspaces` versions in `pyproject.toml`
  without running the live suite.
