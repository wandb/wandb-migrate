---
name: wandb-migrate-change
description: Extra rules for changing wandb-migrate on top of AGENTS.md. Load before editing src/, tests/, docs/ or CI, or before opening a PR.
---

# wandb-migrate: change-workflow extras

AGENTS.md is the contract — it already mandates `scripts/check.sh`, tests that
fail on main, `cli.main([...])` option coverage, the live suite, bug-catalog
entries, and the public-repo hygiene list. This skill adds what it omits.

## Loop extras

- Name the bug's class from `docs/bug-catalog.md` (server-semantics,
  retry-bypass, false-success, silent-loss, tolerance-masks-drift,
  verify-compares-nothing, truncation, identity-mapping, untrusted-input,
  docs-drift) or add a class.
- A bug report or subagent audit is a hypothesis; confirm each claim against
  the source (and the pinned SDK in `.venv/.../site-packages/wandb`) before
  fixing.
- Prove the regression test fails on main: `git show origin/main:<file> > <file>`,
  run the test — it must fail for the reported reason — then restore your version.
- Extend `tests/quality/test_bug_class_guards.py` (or `test_http_calls_retry.py`,
  the live suite, `tests/live/parity.py`) when it would not have caught the bug
  in ANY component. Mutation-check a new guard: plant one instance in `src/`,
  confirm it fails, remove it.
- Test every verify tolerance both ways: absorbs harmless noise AND rejects
  real drift, at each magnitude the data has (including epoch timestamps).
- Before push or PR: review the net diff AND every outgoing commit's diff,
  message, and author/committer emails
  (`git log -p --diff-merges=separate --format=fuller origin/main..HEAD`) plus
  the drafted PR title/body — a leak added in one commit and removed in a later
  one still publishes. Rewrite locally before pushing to fix confirmed findings.
- Record the fix in `tests/quality/bug_catalog.json`, `docs/bug-catalog.md`,
  and a `## [Unreleased]` line in CHANGELOG.md. Versioning: behavior/contract
  change = minor bump (0.x.0); backward-compatible fix = patch (docs/versioning.md).
- Never merge, push tags, or cut releases — the maintainer's call. Verify every
  reviewer claim in code; park pre-existing findings as follow-up issues rather
  than widening the PR.

## Design rules

- Never predict server-assigned identity (artifact numbers, run repair ids,
  sweep ids). Read them back (`logged.version`, mappings); when unmapped, match
  by content digest against the target's own listing.
- A mapping entry is a claim, not a fact — trust it only while the target still
  backs it (a deleted/replaced collection leaves stale applied entries).
- Retries: honor `Retry-After`, never wait less than the jittered backoff, stop
  when the schedule is spent, bound every wait by a wall-clock deadline. Reads
  retry 5xx/dropped connections; writes only 429. Use `source_reads.retry_wait`.
- Integrity checks compare against the SOURCE — a digest computed from the
  bundle's own copy proves nothing about export.
- `verify-*` compares against the bundle, not the source: an export-side
  omission still passes verify. Only `tests/live/parity.py` compares source and
  target directly (by-design differences named in its `ALLOWED` table).

## Gotchas

- `tests/test_project_metadata.py`'s `RETIRED_VOCABULARY` rejects certain words
  in all shipping files, tests, and docstrings — read the pattern before naming.
- `tests/live/conftest.py` replaces `conftest` in `sys.modules`; reach
  `tests/conftest.py` via `request.config.pluginmanager.get_plugins()` and a
  resolved `__file__` comparison.
- A flag counts as covered only when its command's handler runs via
  `cli.main([...])`: `tests/conftest.py` wraps `cli._build_parser` and
  `scripts/check.sh` sets `WANDB_MIGRATE_OPTION_REPORT`.
- Public SDK `File` has `md5`, not `digest` — check attribute names against the
  pinned SDK source, never by guessing.
- A global `~/.config/wandb/settings` `base_url` outranks
  `wandb.Api(overrides=...)` during key validation; select the instance through
  `WANDB_BASE_URL`/`WANDB_API_KEY` (as `tests/live/parity.py:api()` does).
- `wandb.Api().run(path)` memoizes Run objects — use a fresh Api or
  `load(force=True)` to see the server catch up.
- macOS has no `timeout`: bound test runs with `perl -e 'alarm N; exec @ARGV' ...`.
- Force-pushing a PR branch counts as destructive: push a new branch and open a
  superseding PR.
