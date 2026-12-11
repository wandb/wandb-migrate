# wandb-migrate

`wandb-migrate` clones a W&B (Weights & Biases) project from one W&B instance into another — for example, from multi-tenant SaaS (`api.wandb.ai`) to a dedicated or self-managed instance. It works in three stages: **export** the source project into a local bundle on disk, **import** a target project from that bundle, and **verify** the target against the bundle. The local bundle is the contract between stages: it can be inspected before anything touches the target, it makes long migrations resumable (every stage can be re-run and scoped), and it is the evidence the final `audit` command checks parity against. The single `migrate` command chains the whole pipeline in one invocation, and `migrate-batch` repeats it over a file of project pairs; the individual stage commands remain the building blocks for scoped and repair work.

> **New here?** Start with the one-page [Quickstart](docs/QUICKSTART.md): install, credentials, copy-paste recipes, and the key options.

## What gets migrated

- **Runs** — config, summary, full metric history with original steps, media (images, tables, HTML, audio, video, plots, ...), console logs, and system-metrics events.
- **Artifacts** — file bytes, manifests, aliases, and version order.
- **Artifact lineage** — used/logged edges between runs and artifact versions.
- **Sweeps** — config, state, and native run membership.
- **Reports** — viewspecs and runsets, with optional comment replay.

Not migrated in this release: **W&B Weave traces**, **workspaces**, and **automations**. See [docs/limitations.md](docs/limitations.md) for the full list and per-surface caveats.

## Requirements and installation

- Python 3.11–3.15
- [uv](https://docs.astral.sh/uv/)

```bash
git clone https://github.com/wandb/wandb-migrate.git
cd wandb-migrate
uv sync
uv run wandb-migrate --help
```

## Credentials

Every server-facing command reads its credentials from `WANDB_BASE_URL` and `WANDB_API_KEY` and fails fast, before contacting any endpoint, when either is unset. Credentials are intentionally *not* CLI flags: the W&B SDK captures `sys.argv` into `wandb-metadata.json` and uploads it to the target server, so an `--api-key` flag would leak the key in plain text on every imported run.

For a cross-instance migration, point the environment at the source instance for the export commands, then repoint it at the target instance for the import and verify commands:

```bash
export WANDB_BASE_URL=https://api.wandb.ai
export WANDB_API_KEY="$SOURCE_KEY"
uv run wandb-migrate export-runs src-entity/src-project tgt-entity/tgt-project \
  --out .wandb-migrate/bundles/src-project

export WANDB_BASE_URL=https://wandb.your-company.example
export WANDB_API_KEY="$TARGET_KEY"
uv run wandb-migrate import-runs .wandb-migrate/bundles/src-project
```

The exceptions are `migrate` and `migrate-batch`, which talk to both instances in one invocation. They read a dedicated four-variable set instead of the plain pair — all four required, and just as strictly environment-only — and perform the credential switch internally around each stage:

```bash
export WANDB_SRC_BASE_URL=https://api.wandb.ai                 # source instance
export WANDB_SRC_API_KEY="$SOURCE_KEY"
export WANDB_DST_BASE_URL=https://wandb.your-company.example   # target instance
export WANDB_DST_API_KEY="$TARGET_KEY"
```

Local-only commands (`plan`, `audit`, `prune-runs`) need no credentials.

## Quickstart: one-command migration

With the four `WANDB_SRC_*` / `WANDB_DST_*` variables set, `migrate` runs every export and the imports in stage order in one invocation, skipping surfaces the source project does not have. Verification and `audit` are **off by default**; pass `--verify` to include them, or run `verify-project` afterwards:

```bash
uv run wandb-migrate migrate acme/vision-lab acme-ml/vision-lab
uv run wandb-migrate verify-project .wandb-migrate/bundles/acme_vision-lab_to_acme-ml_vision-lab
```

Like the individual import commands, it **writes to the target by default**; add `--dry-run` (`-n`) to export for real and preview every import without touching the target. Without `--verify` it exits `0` when the import completes; with `--verify` it exits `0` only when the final audit proves exact parity. A failing stage halts with the specific repair command, and re-running the same `migrate` command afterwards resumes safely — every stage is rerun-safe, and completed partitions are skipped. For a large project, `--partition-size N` moves the run surface partition by partition, and `--concurrency N` spreads the partitions across worker processes. `--prune-verified` reclaims disk after each partition verifies, and requires `--verify`:

```bash
uv run wandb-migrate migrate acme/vision-lab acme-ml/vision-lab \
  --partition-size 200 --concurrency 2 --verify --prune-verified
```

To migrate several projects, list source/target pairs in a file (blank lines and `#` comments are ignored) and hand it to `migrate-batch`, which runs the same pipeline for every pair, strictly one project at a time:

```bash
cat > pairs.txt <<'EOF'
acme/vision-lab   acme-ml/vision-lab
acme/nlp-lab      acme-ml/nlp-lab
EOF
uv run wandb-migrate migrate-batch pairs.txt
```

Every row is validated before anything migrates, and each pair gets its own bundle under `.wandb-migrate/bundles/`. A batch report (default `pairs.txt.report.json`, next to the pairs file) records each pair's outcome: a failing project never stops the batch, and re-running the same command skips pairs already recorded `imported` or `ok` and retries only the failures. Pass `--verify` (or run `verify-batch` afterwards) to audit each pair. See [docs/commands.md](docs/commands.md#one-step-migration) for both commands' full contracts.

## The same clone, step by step

The individual commands are the building blocks `migrate` chains — use them directly when you want to inspect the bundle between stages, scope a pass to specific runs or artifacts, or run a repair workflow. Import commands **write to the target by default**; pass `--dry-run` (short form `-n`) to preview what a command would do instead of doing it. For a first migration, it is worth running each import command once with `--dry-run` before the real pass. The four repair flags that delete target data — `--replace-existing-runs` (`import-runs`), `--replace-target-sequence` (`import-artifacts`), `--recreate` (`import-sweeps`), and `--prune-extra-memberships` (`import-registry`) — additionally require `--yes` on a real run; without it the command exits before touching the target. Verify commands are read-only and write their reports into `<bundle>/target/`, where `audit` picks them up.

```bash
BUNDLE=.wandb-migrate/bundles/vision-lab

# ---- Source credentials ----
export WANDB_BASE_URL=https://api.wandb.ai
export WANDB_API_KEY="$SOURCE_KEY"

uv run wandb-migrate export-runs      acme/vision-lab acme-ml/vision-lab --out "$BUNDLE"
uv run wandb-migrate export-artifacts acme/vision-lab acme-ml/vision-lab --out "$BUNDLE"
uv run wandb-migrate export-reports   acme/vision-lab acme-ml/vision-lab --out "$BUNDLE"
uv run wandb-migrate export-sweeps    acme/vision-lab acme-ml/vision-lab --out "$BUNDLE"

# ---- Target credentials ----
export WANDB_BASE_URL=https://wandb.your-company.example
export WANDB_API_KEY="$TARGET_KEY"

uv run wandb-migrate import-sweeps    "$BUNDLE"   # first pass: create sweeps before their runs
uv run wandb-migrate import-runs      "$BUNDLE"
uv run wandb-migrate import-artifacts "$BUNDLE"
uv run wandb-migrate import-lineage   "$BUNDLE"
uv run wandb-migrate import-reports   "$BUNDLE"
uv run wandb-migrate import-sweeps    "$BUNDLE"   # second pass: finalize sweep states
uv run wandb-migrate repair-run-states "$BUNDLE"

uv run wandb-migrate verify-runs      "$BUNDLE"
uv run wandb-migrate verify-artifacts "$BUNDLE"
uv run wandb-migrate verify-lineage   "$BUNDLE"
uv run wandb-migrate verify-reports   "$BUNDLE"
uv run wandb-migrate verify-sweeps    "$BUNDLE"

uv run wandb-migrate audit "$BUNDLE"   # exits 0 only when every report proves parity
```

`audit` exits `0` only when every present verifier report proves parity; otherwise it writes the unresolved blocker categories, classified as `pipeline_actionable` or `server_enforced`, and exits `1`.

## Command overview

| Command | Purpose |
| --- | --- |
| **One-step migration** (both instances, via the four `WANDB_SRC_*` / `WANDB_DST_*` variables; writes by default, `--dry-run` / `-n` previews) | |
| `migrate` | Export and import one project in a single command. Verification and audit are off by default; pass `--verify` or run `verify-project` afterwards. |
| `migrate-batch` | Run the `migrate` pipeline for every source/target pair in a local file, strictly one project at a time; a batch report lets re-runs retry only the failures. |
| **Plan / inspect** (source credentials, except `plan` which needs none; read-only against the source, writes local files only) | |
| `inventory` | Build a read-only inventory; add `--sizes-only` for a source logical-byte estimate by run-file category and artifact type before exporting. |
| `plan` | Write a CloneSpec JSON file for source-to-target cloning. |
| `plan-run-partitions` | Freeze source runs into fixed-size partition files for partition-by-partition export/import/verify. |
| **Export** (source credentials) | |
| `export-runs` | Export a source project's run surface into a local bundle. |
| `export-artifacts` | Export source project artifacts into a local bundle. |
| `export-reports` | Export source project W&B Reports (raw viewspecs) into a local bundle. |
| `export-sweeps` | Export source project sweeps (config, state, run membership) into a local bundle. |
| **Import** (target credentials; writes by default, `--dry-run` / `-n` previews) | |
| `import-sweeps` | Import target sweeps; run before `import-runs`, then again after it to finalize sweep states. |
| `import-runs` | Import a target project from a local run-surface bundle. |
| `import-artifacts` | Import target artifacts from a local artifact bundle. |
| `import-lineage` | Replay per-run artifact lineage edges (used/logged artifacts) onto target runs. |
| `import-reports` | Import target W&B Reports, rewriting source project refs. |
| **Verify** (target credentials; read-only) | |
| `verify-project` | Verify all present surfaces in a migrated bundle against the target and finish with `audit`. |
| `verify-batch` | Run `verify-project` sequentially for every pair in a pairs file; updates the batch report. |
| `verify-runs` | Verify target run-surface parity against a local bundle. |
| `verify-artifacts` | Verify target artifact parity against a local artifact bundle. |
| `verify-lineage` | Verify replayed artifact lineage edges against the target project. |
| `verify-reports` | Verify target W&B Report parity against a local report bundle. |
| `verify-sweeps` | Verify target sweep parity against a local sweep bundle. |
| **Repair / maintenance** (writes/deletes by default, `--dry-run` / `-n` previews) | |
| `repair-run-states` | Repair replayable terminal run states in an existing target project (target credentials; writes to the target). |
| `prune-runs` | Reclaim disk space by deleting exported payloads of verified runs, keeping run metadata (no credentials; deletes from the local bundle, and requires an explicit `--run-id` / `--run-ids-file` selection). |
| **Audit** | |
| `audit` | Combine run, artifact, lineage, report, and sweep verifier reports into a single exact-parity verdict. |
| **Replay utilities** | |
| `replay-system-events` | Replay exact source system metrics onto a destination run via filestream. |
| `replay-console-logs` | Replay exact source console logs onto a destination run via filestream. |

The repair flags that delete target data — `--replace-existing-runs` (`import-runs`), `--replace-target-sequence` (`import-artifacts`), and `--recreate` (`import-sweeps`) — require `--yes` unless the run is a `--dry-run`.

See [docs/commands.md](docs/commands.md) for every flag and the operational details behind each command.

## Using with a coding assistant

This repo ships [AGENTS.md](AGENTS.md) (and `CLAUDE.md`) — an operational contract that lets Claude Code, Cursor, and similar tools generate correct `wandb-migrate` commands for your situation. Open the repo in your assistant and ask in plain language, for example:

- "Give me the commands to clone `acme/vision-lab` from `api.wandb.ai` to our dedicated instance."
- "Runs verification failed for 3 runs — what is the repair loop?"
- "This project has 40,000 runs. Set up a partitioned migration."
- "Migrate these six projects to our new instance, one after another."

The assistant reads the contract and produces the exact command sequence, including the credential switches and the dry-run preview passes.

## FAQ

### Why did my `crashed` runs land as `finished` or `failed`? Why does `audit` (or `migrate`) exit 1 even though everything migrated?

The `crashed` run state is server-derived in W&B — the server sets it when a run stops heartbeating — and no client-facing API under customer credentials can set it on a run. The SDK's exit-code path on `run.finish()` maps only to `finished`, `failed`, or `killed`. So a source run that ended `crashed` migrates with **all of its data intact** (history, media, logs, artifacts, lineage), but its terminal state on the target reads `finished` or `failed`.

The pipeline is explicit about this at every stage: `export-runs` and `import-runs` print a note listing the affected run ids, `verify-runs` reports them under `unsupported_state_run_ids` without failing those runs, and `audit` records the state divergence as a `server_enforced` blocker — a documented platform limitation, not a migration failure. Because exact parity is genuinely not met, `audit`, `verify-project`, and `migrate --verify` still exit 1; when that state divergence is the *only* thing left, the final message says so ("migration complete: ... only server-enforced platform limitations remain"). There is no repair command to run — do not reach for `--replace-existing-runs` or `repair-run-states`, neither can produce a `crashed` state. (`killed` runs are different: those replay correctly, automatically.) See [docs/limitations.md](docs/limitations.md).

### Verification flagged runs right after import — is my data missing?

Usually not: W&B materializes replayed data (history rows, system events, console-log counts, summary keys, artifact listings, lineage edges, sweep membership) asynchronously, so a verify chained immediately after an import can read the target before it has caught up. The verifiers already wait for this: whenever the target has *less* than the bundle expects, they re-check for up to a settle window (default 60 seconds) before reporting a failure — and they never wait on a genuine value mismatch, so real drift is still caught immediately. On a slow or rate-limited target instance, raise the window with `--verify-settle-seconds` (on the `verify-*` commands, `migrate`, and `migrate-batch`) or the `WANDB_MIGRATE_VERIFY_SETTLE_SECONDS` environment variable. A failure that persists across a re-run of the same read-only `verify-*` command is real — use the repair workflows in [docs/troubleshooting.md](docs/troubleshooting.md).

### The export keeps failing runs with "request canceled" or "context deadline exceeded"

That is a slow source, not an unreadable run. Run history is read page by page, and each page makes the source rebuild that run's entire history dataset, so wide or long runs cost tens of seconds per request — and concurrent partition workers multiply the load. Two knobs bound it, on `export-runs`, `migrate`, and `migrate-batch`: `--source-http-timeout` (default 50 seconds, deliberately just under the 55 a W&B backend allows one GraphQL request; travels as `WANDB_HTTP_TIMEOUT`; the flag wins, and the default applies only when you have not set that variable yourself) and `--export-retry-seconds` (default 600; exponential jittered backoff per run, travelling as `WANDB_MIGRATE_EXPORT_RETRY_SECONDS`). Counter-intuitively, *raising* `--history-page-size` usually helps rather than lowering it, because each page pays the same dataset rebuild whatever its size. Under `migrate`, a run left out this way halts the pipeline at `export-runs` with a scoped re-export repair. See [docs/troubleshooting.md](docs/troubleshooting.md#source-reads-time-out-mid-response-during-export-runs).

## Documentation

- [docs/commands.md](docs/commands.md) — full command reference: flags, defaults, scoping, rerun semantics.
- [docs/partitioned-migration.md](docs/partitioned-migration.md) — migrating large projects partition by partition, including concurrency rules.
- [docs/media.md](docs/media.md) — how run-history media (images, tables, incremental tables, plots, ...) is exported, replayed, and verified.
- [docs/limitations.md](docs/limitations.md) — unsupported surfaces and server-enforced parity limits.
- [docs/troubleshooting.md](docs/troubleshooting.md) — common failures and their repair commands.
- [docs/native-history-import.md](docs/native-history-import.md) — opt-in direct-copy native history import: path checks, fallback counts and job resumption.
- [docs/security.md](docs/security.md) — trust boundaries, credential handling, and what a bundle contains.
- [docs/performance-timing.md](docs/performance-timing.md) — per-run export/import bottleneck measurements and local timing summaries.
- [AGENTS.md](AGENTS.md) — the operational contract for coding assistants (also useful as a human runbook).
- [CHANGELOG.md](CHANGELOG.md) — release history.

## Support and license

`wandb-migrate` is open-source software licensed under the [Apache License, Version 2.0](LICENSE).

Report bugs or feature requests via [GitHub Issues](https://github.com/wandb/wandb-migrate/issues) and include the output of `uv run wandb-migrate --version`. See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines and CLA details.
