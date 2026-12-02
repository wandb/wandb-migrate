# wandb-migrate Quickstart

`wandb-migrate` copies W&B projects from one W&B server to another, or between
teams on the same server. It copies runs (metrics, media, logs, files),
artifacts, lineage, sweeps, and reports, then checks that the copy matches the
original.

This page is for first-time users. For the full reference, see the
[README](../README.md) and [commands.md](commands.md).

## Terms used on this page

| Term | Meaning |
|---|---|
| **Instance** | A W&B server, for example `https://wandb.example.com` |
| **Source** | The instance you copy **from** |
| **Target** | The instance you copy **to** |
| **Entity** | A team or user name in W&B, for example `ml-team` |
| **Project** | A project inside an entity. Written as `entity/project`, for example `ml-team/image-model` |
| **Bundle** | A local folder where the tool stores the exported data between steps (`.wandb-migrate/bundles/...`) |

## Before you start (checklist)

- [ ] **Python 3.11–3.15.** Check with `python3 --version` (`uv` also downloads and manages a compatible Python automatically via `.python-version`, so you do not need to change your system Python).
- [ ] **uv**, the Python package runner. Install it with:
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```
  Then open a new terminal and check with `uv --version`.
- [ ] **git**. Check with `git --version`.
- [ ] **An API key for each instance.** Sign in to each instance in a browser and
  open `https://<instance-host>/authorize`. Use an admin key if you are
  migrating registries.
- [ ] **The target team (entity) already exists** on the target instance. The tool
  creates projects for you, but not teams.
- [ ] **Enough free disk space** for the bundle, roughly the size of the data you
  are migrating, including artifacts.
- [ ] **A machine close to the source**, ideally in the same cloud region. Avoid a
  laptop on VPN for large migrations.

## Step 1: Install the tool

```bash
git clone https://github.com/wandb/wandb-migrate.git
cd wandb-migrate
uv sync
uv run wandb-migrate --help
```

The last command should print a list of commands. Run every command on this
page from inside the `wandb-migrate` folder.

**Before each migration session**, get the latest version:

```bash
git pull && uv sync
```

## Step 2: Set your credentials

Never type API keys into commands. Put them in a private file instead:

```bash
cat > ~/.wandb-migrate.env <<'ENV'
export WANDB_SRC_BASE_URL=https://<source-host>
export WANDB_SRC_API_KEY=<source-api-key>
export WANDB_DST_BASE_URL=https://<target-host>
export WANDB_DST_API_KEY=<target-api-key>
ENV
chmod 600 ~/.wandb-migrate.env
```

Load it in every new terminal before running the tool:

```bash
source ~/.wandb-migrate.env
```

`SRC` is the source instance and `DST` is the target instance. For a migration
between two teams on the **same** instance, use the same URL and key for both.

## Step 3: Your first migration (one project)

**3a. Preview first (writes nothing to the target):**

```bash
uv run wandb-migrate migrate source-team/my-project target-team/my-project --dry-run
```

This exports the source project to a local bundle and shows what would be
imported. Nothing changes on the target.

**3b. Run the real migration:**

```bash
uv run wandb-migrate migrate source-team/my-project target-team/my-project --run-files all --verify
```

- `--run-files all` also copies code snapshots and files saved with `wandb.save()`.
- `--verify` checks every run, artifact, and link after copying.

**3c. Read the result.** The last line tells you the outcome, and so does the
exit code (`echo $?` right after the command):

| Exit code | Meaning | What to do |
|---|---|---|
| `0` | Perfect match | Done |
| `3` | Complete. Only platform limitations remain, such as runs that ended `crashed` | Done. Nothing to fix (see [What to expect](#what-to-expect)) |
| `1` | Something failed | Follow the repair steps the tool prints, or see [If something fails](#if-something-fails) |
| `2` | Bad command or missing credentials | Check the command and run `source ~/.wandb-migrate.env` |

**3d. Look at the result in the UI.** Open the target project in a browser and
spot-check a few runs: charts, media, the Files tab, and the Artifacts tab.

## More recipes

### Many projects at once

Create a file named `pairs.txt` with one line per project:

```text
source-team/project-a target-team/project-a
source-team/project-b target-team/project-b
```

Then run:

```bash
uv run wandb-migrate migrate-batch pairs.txt --run-files all --verify
```

Projects run one at a time. A report is saved next to `pairs.txt`. If you run
the same command again, finished projects are skipped and only failed ones are
retried.

### A large project (thousands of runs)

```bash
uv run wandb-migrate migrate source-team/big-project target-team/big-project \
  --partition-size 200 --concurrency 2 --run-files all --verify
```

This moves runs in groups of 200, two groups at a time. If it stops for any
reason, run the exact same command again and it continues where it left off.

### Runs with very long histories (100,000+ steps)

Add `--history-page-size 10000` to the `migrate` command. It reads history in
bigger pieces, which is much faster and avoids timeouts on the source.

### Check an existing migration again

```bash
uv run wandb-migrate verify-project .wandb-migrate/bundles/<bundle-folder>
```

This only reads from the target; it never changes anything. Bundle folders are
named `<source-entity>_<source-project>_to_<target-entity>_<target-project>`.

## If something fails

1. **Re-run the same command first.** Every step is safe to repeat, and many
   problems (timeouts, a busy server) go away on a second try.
2. If specific runs still fail verification, find their run ids in the output,
   then replace just those runs:

```bash
B=.wandb-migrate/bundles/<bundle-folder>

# Re-export the failed runs from the source
export WANDB_BASE_URL="$WANDB_SRC_BASE_URL" WANDB_API_KEY="$WANDB_SRC_API_KEY"
uv run wandb-migrate export-runs source-team/my-project target-team/my-project \
  --out "$B" --run-files all --run-id <run-id-1> --run-id <run-id-2>

# Delete and re-create them on the target (they come back as <run-id>-r1)
export WANDB_BASE_URL="$WANDB_DST_BASE_URL" WANDB_API_KEY="$WANDB_DST_API_KEY"
uv run wandb-migrate import-runs "$B" --replace-existing-runs --yes \
  --run-id <run-id-1> --run-id <run-id-2>

# Re-attach artifact links, then check everything
uv run wandb-migrate import-lineage "$B"
uv run wandb-migrate verify-project "$B"
```

`--replace-existing-runs` deletes those target runs before re-creating them, so
the tool requires `--yes` to confirm. To preview it safely, replace `--yes`
with `--dry-run`.

### Common errors

| You see | Fix |
|---|---|
| `command not found: uv` | Install uv (see the checklist), then open a new terminal |
| An error saying `WANDB_...` variables must be set (or are needed) in the environment | Run `source ~/.wandb-migrate.env` in this terminal |
| Entity or team not found on the target | Create the team on the target instance first |
| `context deadline exceeded` or timeouts during export | Add `--history-page-size 10000` and run the same command again |
| The tool stops and says the server is busy (429/5xx) | Wait a few minutes. If it printed a repair command, run that; otherwise run the same command again |
| `401` or permission errors | The API key is wrong or lacks access to that team; create a new key at `/authorize` |

More: [troubleshooting.md](troubleshooting.md).

## Useful options

| Option | What it does |
|---|---|
| `--dry-run` (or `-n`) | Preview only. Writes nothing to the target |
| `--verify` | Check everything after copying (off by default) |
| `--run-files all` | Also copy code snapshots and `wandb.save()` files. Default is `code` (code snapshots only); `none` skips them |
| `--partition-size N` | Move runs in groups of N. Safe to stop and resume |
| `--concurrency N` | Run N groups in parallel (needs `--partition-size`; start with 2) |
| `--history-page-size 10000` | Faster, safer export for runs with very long histories |
| `--include-comments` | Also copy comments on reports |
| `--clear-time-filters` | Remove date filters from reports so they show the migrated runs |
| `--skip-errors` | Keep going if a single artifact fails to export |
| `--allow-ephemeral-import-run` | Import artifacts that were not created by any run |
| `--out PATH` | Store the bundle somewhere other than `.wandb-migrate/bundles/` |

## What to expect

**Migrated:** runs (config, summary, full metric history, media including image
overlays, console logs, system metrics), run files, artifacts and their links to
runs, sweeps, reports, and registries (see [registry-runbook.md](registry-runbook.md)).

**Differences that are normal (no data is lost):**

- Migrated runs show the person who ran the migration as the creator, and new
  creation timestamps.
- Runs that ended `crashed` on the source show as `finished` or `failed`. The
  server does not allow setting `crashed`. This is what exit code `3` reports.
- On newer servers, histograms in the run *summary* show only as
  `{"_type": "histogram"}` through the API. The full histograms are in the
  run history and charts.
- `config.yaml`, `requirements.txt`, and `wandb-metadata.json` in the Files tab
  are regenerated by the migration, not copied.

**Not migrated:** Weave traces, workspace layouts, and automations.

## Tips

- Always start with **one small project**, check it in the UI, then do the rest.
- Run in a normal terminal window that stays open. Don't close the laptop lid
  during a long run.
- Keep the bundle on the machine's own disk, not a network drive.
- Bundles can be large. Keep a project's bundle until you're sure the
  migration is final: the bundle is what lets you re-verify or repair later.
  After that you can delete the whole bundle folder (never delete individual
  files inside it).
