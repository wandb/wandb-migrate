# Contributing to wandb-migrate

Thank you for your interest in contributing to `wandb-migrate`! Bug reports and
pull requests from repository collaborators are welcome. For substantive changes, please open an
[issue](https://github.com/wandb/wandb-migrate/issues) first to discuss the
scope and expected behavior.

The following steps apply only to authorized repository collaborators. For bug reports or feature requests, use [GitHub Issues](https://github.com/wandb/wandb-migrate/issues).

## Contributor License Agreement (CLA)

Contributors must agree to the [CoreWeave CLA](./CLA.md) when pushing code to this project.

Agreement with the CoreWeave CLA must be signified by including a `Signed-off-by` trailer in every submitted Git commit to this repository. By signing off, you certify that you have the right to submit the contribution and that you agree to and are bound by the CoreWeave Contributor License Agreement in effect at the date of your submission, found in [`CLA.md`](./CLA.md) in the root of this repository, which governs your submission. If you are contributing on behalf of an entity, you further certify that you are authorized to bind that entity to the CLA.

### How to Sign Off Commits

When committing changes, pass the `-s` or [`--signoff`](https://git-scm.com/docs/git-commit#Documentation/git-commit.txt---signoff) flag to `git commit` to include the `Signed-off-by` trailer:

```bash
git commit -s -m "feat: add feature description"
```

If you forgot to sign off your most recent commit, amend it with:

```bash
git commit --amend --no-edit -s
```

## Licensing

This project is licensed under the [Apache License, Version 2.0](./LICENSE) and
follows the [REUSE](https://reuse.software/) specification. Licensing metadata
lives in [`REUSE.toml`](./REUSE.toml), which covers every file in the
repository, so new files do not need per-file SPDX headers. CI enforces REUSE
compliance via `reuse lint`.

## Development Workflow

### Requirements

- Python 3.11–3.15
- [`uv`](https://docs.astral.sh/uv/)

### Setup

```bash
# Clone the repository
git clone https://github.com/wandb/wandb-migrate.git
cd wandb-migrate

# Install dependencies and sync virtual environment
uv sync
```

### Running the Quality Gate

Before opening a pull request, run the full quality gate (CI runs the same
script — lockfile check, `ruff` linting, `pytest` with coverage, module and
diff coverage floors, CLI/docs drift checks, bug-class guards, and changelog
checks; see [`docs/testing.md`](./docs/testing.md)):

```bash
scripts/check.sh
```

To run just the linter or unit tests during iteration:

```bash
uv run ruff check
uv run pytest -q
```

## Contribution Guidelines

1. **Follow Repository Contracts**: Adhere strictly to the operational contract documented in `AGENTS.md`.
2. **Security & Credentials**: Never hardcode or commit credentials, API keys, internal URLs, or test bundles into git.
3. **Pull Request Checklist**: Make sure every pull request includes a clear description of the change, related issues, and verification steps.
