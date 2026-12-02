# Testing and the quality gate

Every commit and every pull request goes through the same gate,
`scripts/check.sh`. CI runs exactly that script, so passing locally means
passing in CI.

## One-time setup (per clone)

```bash
uv sync
git config core.hooksPath .githooks   # runs scripts/check.sh before every commit
```

## What is enforced where

| Where | When | Enforced by | Can it be skipped? |
|---|---|---|---|
| **CI job `test`** (runs `scripts/check.sh`) | every PR to `main` and every push to it | the repo ruleset *Enforce Maintainer Review & CI*: the `test` check must pass, plus 1 approving review, before a merge | No. `tests/quality/test_ci_required_check.py` fails if the job is renamed and stops matching the ruleset |
| CI `test-matrix` (Python 3.11, 3.12, 3.14, 3.15) | every PR | informational, until an admin adds it to the ruleset | yes |
| Pre-commit hook (`.githooks/pre-commit`) | every local commit | each clone, once enabled with `git config core.hooksPath .githooks` | yes (`--no-verify`); CI still enforces |
| Live suite (`-m live`) | before merging a server-facing change | the PR template checklist, AGENTS.md and the repo skill | it is manual: it needs lab credentials |

## What the gate checks

| Check | Fails when |
|---|---|
| `uv lock --check` | `uv.lock` is out of date with `pyproject.toml` |
| `ruff check` | a lint error is present |
| Unit tests (`pytest`) | any test fails |
| CLI/docs drift (`tests/quality/test_docs_drift.py`) | a flag ships without a row in `docs/commands.md` (or its runbook), a command is missing from `AGENTS.md`, or `AGENTS.md` cites a flag no command accepts |
| Module floors | a module's coverage drops below its floor in `tests/quality/coverage_baseline.json` |
| Every command tested | a CLI command handler is never executed by any test |
| Every option tested | a `--flag` is never passed through the real CLI parser by any test |
| Every component has a live test | a migrated component in `scripts/coverage_gate.py` `COMPONENTS` has no live test |
| Bug-class guards (`tests/quality/test_bug_class_guards.py`, `tests/quality/test_http_calls_retry.py`) | new code repeats a known bug class anywhere in `src/`: a raw HTTP call outside a retrying wrapper, a broad `except` that swallows the error, an export failure record that verify never reads, an unpaginated GraphQL connection, or a command that can only exit 0 |
| Bug catalog (`tests/quality/test_bug_catalog.py`) | a regression test named in `tests/quality/bug_catalog.json` is renamed or deleted, or a fixed bug has no guard |
| Changed lines covered | `src/` lines changed against the base branch are not exercised by the suite |

The gate also prints coverage per migrated component, from the `COMPONENTS`
table in `scripts/coverage_gate.py`.

### The ratchet

`tests/quality/coverage_baseline.json` records today's known gaps: module floors, the
untested command handlers, and the untested options. **Floors may only go up,
and the gap lists may only shrink.** When you add tests that close a gap, the
gate tells you to remove it from the baseline, so it stays closed. Never lower
a floor or add a gap entry to make a change pass.

## Rules for every change

1. **A fix comes with a test that fails without it.** Run the new test against
   `main` (for example, `git stash` the `src/` change) and check that it fails
   for the reason the bug report describes.
2. **A new command or flag comes with a test that runs it through the CLI**
   (`cli.main([...])`). Testing only the underlying function does not count as
   option coverage, because it leaves the argparse wiring untested.
3. **Document new commands and flags** in `docs/commands.md` and `AGENTS.md`.
   The drift test enforces this.
4. **A server-facing change (import, verify, replay, or anything that reads or
   writes W&B) runs the live suite** before merge, or the PR explains why it
   was not run.
5. **A customer-found server-behavior bug adds its shape to the live suite**
   (`tests/live/test_edge_cases.py`, `_build_source` plus an assertion). The
   unit suite runs against fakes, and a fake only encodes what we already
   believe about the server. The live suite is what catches the gap between
   that belief and real behavior.

## Learning from bugs

Every bug is recorded in [bug-catalog.md](bug-catalog.md), along with its
class and the tests that guard it. When you fix a bug, do two things:

- Add a regression test for the bug itself.
- Ask whether the class's guard would have caught it. If it would not have,
  extend that guard. The aim is that the same mistake fails CI in any
  component, not only at the site you fixed.

## Source-vs-target parity (independent oracle)

`verify-*` compares the target against the **bundle**. A field that export
silently drops is missing on both sides, so verify still passes.
`tests/live/parity.py` closes that gap. It reads the source and the target
directly and compares every component field by field. Each by-design
difference is listed in its `ALLOWED` table, and anything else is a diff. It
is read-only, so it is safe to run against a real migration:

```bash
uv run python tests/live/parity.py src-entity/project dst-entity/project --bundle <bundle>
```

## The live suite

`tests/live/test_edge_cases.py` creates one source project that holds every
component, including the edge cases customers have hit:

- runs with group, job_type, and tags
- failed and killed runs
- media and run files
- an artifact collection with a deleted version
- lineage, a sweep, and a report
- optionally, a registry link

It then runs `migrate --verify` and asserts each component's verification
report plus direct reads of the target. It writes to the instance, so it never
runs implicitly:

```bash
export WANDB_SRC_BASE_URL=... WANDB_SRC_API_KEY=...   # a LAB instance, never a customer's
export WANDB_DST_BASE_URL=... WANDB_DST_API_KEY=...   # may be the same instance
export WANDB_MIGRATE_LIVE_SRC_ENTITY=<team> WANDB_MIGRATE_LIVE_DST_ENTITY=<team>
uv run pytest -m live tests/live -v
```

Registries are org-level. Set `WANDB_MIGRATE_LIVE_REGISTRY=1` only when SRC
and DST are different instances or orgs.
