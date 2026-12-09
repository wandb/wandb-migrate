# Versioning, releases, and rollback

## Which version am I running?

```bash
uv run wandb-migrate --version
# wandb-migrate 0.2.0 (wandb 0.31.3, python 3.13)
```

Quote this line in every bug report. Every bundle also records the release
that wrote it (`wandb_migrate_version` in `manifest.json` and in the
artifact reports), so you can always tell which release produced a bundle.

## The scheme

- **Single source of truth:** `version` in `pyproject.toml`.
  `wandb_migrate.__version__` reads it from the installed package metadata,
  and a test fails if the two ever disagree.
- **Semantic Versioning.** While the major version is 0:
  - a minor bump (`0.x.0`) is a behavior or contract change, such as a new
    exit code, a stricter verify, or a new required flag;
  - a patch bump (`0.x.y`) is a backward-compatible fix.
- **CHANGELOG.md** has one section per release, plus **Unreleased** for
  merged work that hasn't shipped yet. `scripts/check.sh` fails when `src/`
  changes without a changelog line, and when the pyproject version has no
  changelog heading.
- **Git tags.** Each release is an annotated tag `vX.Y.Z` on the `main`
  commit that shipped it.

## Cutting a release (maintainer)

1. Move the **Unreleased** lines under a new `## [X.Y.Z] - YYYY-MM-DD`
   heading, and set `version = "X.Y.Z"` in `pyproject.toml`.
2. Run `uv lock && scripts/check.sh`, then merge the PR.
3. Tag the merged commit on `main`:
   ```bash
   git checkout main && git pull
   git tag -a vX.Y.Z -m "wandb-migrate X.Y.Z"
   git push origin vX.Y.Z
   ```

## One-time: tag the rollback point

Releases before 0.2.0 were never tagged. The rollback point for 0.2.0 is
**`main` exactly as it was immediately before 0.2.0 merges**, whatever has
landed by then, never a hard-coded commit. Right after the 0.2.0 merge, a
maintainer tags the merge commit's first parent as `v0.1.0`, and the merge
commit itself as `v0.2.0`:

```bash
git checkout main && git pull
MERGE=$(git log --merges -1 --format=%H --grep="release-0.2.0")   # or the squash commit
git tag -a v0.1.0 "${MERGE}^1" -m "wandb-migrate 0.1.0 (main before 0.2.0)"
git tag -a v0.2.0 "${MERGE}" -m "wandb-migrate 0.2.0"
git push origin v0.1.0 v0.2.0
```

For a squash merge, `${MERGE}` is the squash commit and `${MERGE}^1` is still
the `main` commit it was applied on.

## Installing or rolling back to a release

From a checkout:

```bash
git fetch --tags
git checkout v0.1.0      # any released tag
uv sync
uv run wandb-migrate --version
```

To return to the latest release, run `git checkout main && git pull && uv sync`.

Rollback is safe for in-flight migrations. Bundles are plain files, and
re-running a command with a different release resumes from the same bundle.
The release notes for each version say what changes when you move across it.
For example, 0.2.0 makes `import-artifacts` exit 1 on failed versions and
resolves artifact versions on the target by content digest.
