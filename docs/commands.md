# Command reference

`wandb-migrate` clones a W&B project from one instance into another through a
three-stage pipeline: **export** the source project into a local bundle,
**import** a target project from the bundle, and **verify** the target against
the bundle. This page documents every command. For the end-to-end walkthrough
see the [README](../README.md); for large projects see
[partitioned-migration.md](partitioned-migration.md); for what is and is not
migrated see [limitations.md](limitations.md).

The canonical order for a full clone is:

```
export-runs -> export-artifacts -> export-reports -> export-sweeps
  -> [switch to target credentials]
  -> import-sweeps -> import-runs -> import-artifacts -> import-lineage -> import-reports
  -> import-sweeps (second pass, finalizes sweep states)
  -> repair-run-states
  -> verify-runs -> verify-artifacts -> verify-lineage -> verify-reports -> verify-sweeps
  -> audit
```


**Version.** `wandb-migrate --version` prints the release, the pinned W&B SDK
and the Python version, for example `wandb-migrate 0.2.0 (wandb 0.31.3, python
3.13)`. See [versioning.md](versioning.md) for releases and rollback.

## Conventions

**Invocation.** All commands run through `uv run` from the repository root:

```bash
uv run wandb-migrate <command> [options]
```

**Credentials.** Every server-facing command reads `WANDB_BASE_URL` and
`WANDB_API_KEY` from the environment and fails fast (exit code 2, with a clear
message) when either is unset. Credentials are intentionally not CLI flags:
the W&B SDK captures `sys.argv` into `wandb-metadata.json` and uploads it to
the target server, so an API-key flag would leak the key in plain text on
every imported run. For a cross-instance clone, point the environment at the
**source** instance for the export commands and at the **target** instance for
the import, verify, and repair commands. Local-only commands (`plan`, `audit`,
`prune-runs`) need no credentials. Each command section below states which
instance its credentials must point at. The exceptions are [`migrate`](#migrate)
and [`migrate-batch`](#migrate-batch), which talk to both instances in one
invocation and therefore read a dedicated four-variable set instead of the
plain pair.

**The `bundle` argument.** Import, verify, repair, and audit commands take a
`bundle` positional: the directory a prior export wrote with `--out`. The
bundle records the target project in `clone_spec.json`; the `--target` flag on
import/verify/repair commands overrides that recorded target with a different
`entity/project`.

**Writing is the default; `--dry-run` previews.** The import commands
(`import-runs`, `import-artifacts`, `import-lineage`, `import-reports`,
`import-sweeps`) and `repair-run-states` write to W&B when you run them. Pass
`-n` / `--dry-run` to preview the same pass instead: a dry run reports what
the command would do and never mutates the target. `prune-runs` is the same
shape locally — it deletes bundle payloads unless `-n` / `--dry-run` is
passed. For a first-time migration, previewing each stage with `--dry-run`
before the real pass is worth the extra minute.

Every real import performs a shared target precheck before touching any
surface: a missing target *entity* is a hard early failure, because entities
(teams/users) can only be created on the target server itself — create the
team there (or fix `WANDB_BASE_URL`/`WANDB_API_KEY`) and rerun — while a
missing target *project* is simply created up front. If the project cannot be
created (due to server restrictions or missing credentials), the precheck fails
with an error indicating that the project must be created first or permissions
must be updated, rather than surfacing a raw HTTP 403/404. Dry runs skip the
precheck, since a dry run never mutates the target.

**`--yes` confirms a destructive flag.** Four flags delete data on the
target: `--replace-existing-runs` (`import-runs`) deletes the selected target
runs and re-creates them under repair ids, `--replace-target-sequence`
(`import-artifacts`) deletes the target artifact collection, `--recreate`
(`import-sweeps`) deletes the mapped target sweeps and their member runs, and
`--prune-extra-memberships` (`import-registry`) unlinks target registry
memberships no bundle record expects.
Using one of them for real requires `--yes`; without it the command exits `2`
before touching anything, with a message offering both `--dry-run` and
`--yes`. Under `--dry-run` no confirmation is needed, since nothing is
deleted, and `--yes` without a destructive flag does nothing. Those four
commands are the only ones that take `--yes`; `repair-run-states` has none,
because it mutates run states rather than deleting anything.

**Verify commands are read-only.** Each `verify-*` command writes a report
JSON and exits `0` on parity, nonzero on mismatch. `audit` combines the
reports into the final gate.

**Run-ids files.** Flags named `--run-ids-file` take a text file with one run
id per line; blank lines and `#` comments are ignored. Partition files written
by `plan-run-partitions` have exactly this format.

**Exit codes.** Commands exit `2` on missing environment variables, on
argument errors argparse itself detects (unknown flags, bad choices, missing
required arguments) or spec validation errors, and when a destructive flag
(`--replace-existing-runs`, `--replace-target-sequence`, `--recreate`,
`--prune-extra-memberships`) is used
for a real run without `--yes` — that check runs before any work, so nothing
is written. Invalid inputs detected at runtime (for example a malformed
`entity/project` ref) exit `1` with the error
on stderr. `verify-*`, `audit`, `repair-run-states`, and `import-lineage` exit
`1` on mismatch, blocker, unsettled repair, or failed edge. `import-runs`
and `import-artifacts` exit `1` when any selected run or artifact version
failed to import — each still attempts every selected item first (one failure
never aborts the pass), and the failures are printed on stderr and recorded in
the mapping and ledgers. The other import commands (`import-reports`,
`import-sweeps`) exit
`0` even when individual items fail — per-item errors are printed and
recorded in the mapping and ledgers, and the matching `verify-*` command is
the gate that turns unresolved failures into a nonzero exit. `0` means
success.

## One-step migration

### migrate

```
wandb-migrate migrate [-h] [--out OUT]
                      [--verify]
                      [--verify-settle-seconds SECONDS]
                      [--resolution {minimal,balanced,high,forensic}]
                      [--partition-size PARTITION_SIZE]
                      [--concurrency CONCURRENCY] [--prune-verified]
                      [--include-comments] [--clear-time-filters]
                      [--skip-errors] [--allow-ephemeral-import-run]
                      [--run-filter-json RUN_FILTER_JSON]
                      [--source-http-timeout SECONDS]
                      [--export-retry-seconds SECONDS]
                      [--history-page-size N]
                      [-n]
                      source target
```

One command that runs the canonical migration pipeline: every export, the imports
in stage order (including the two-pass sweep sandwich and
`repair-run-states`). By default, verification and audit are skipped, and `migrate`
exits 0 with a note showing the command to run (`verify-project`) to verify the
project. Passing `--verify` opts into running all five verifiers and `audit` at the
end. Surfaces the source project does not have are detected after export and
skipped — a runs-only project migrates without artifact, report, sweep, or
lineage stages — and lineage replay runs only when both runs and artifacts are
present.

**Credentials.** `migrate` talks to both instances in one invocation, so it is
the one command that does not read the plain pair. It requires all four of:

```bash
export WANDB_SRC_BASE_URL=https://api.wandb.ai        # source instance
export WANDB_SRC_API_KEY=<source-api-key>
export WANDB_DST_BASE_URL=https://target.example.com  # target instance
export WANDB_DST_API_KEY=<target-api-key>
```

and fails fast (exit `2`) when any is unset. Around each stage it points the
standard `WANDB_BASE_URL` / `WANDB_API_KEY` pair at the right instance —
source for exports and partition planning, target for imports, verifies, and
run-state repair — and restores the previous values afterwards. As everywhere
else, keys are never CLI flags.

**Defaults.** The bundle lives at `.wandb-migrate/bundles/<source-entity>_<source-project>_to_<target-entity>_<target-project>`
unless `--out` says otherwise. The run surface exports at
`--resolution forensic` by default; `--include-comments` forwards to
`import-reports` and `verify-reports`. Like the individual import commands,
`migrate` writes to the target by default.

**Stage passthrough flags.** Three per-stage escape hatches forward to the
stage that owns them, with exactly the semantics documented on the individual
command:

- `--clear-time-filters` forwards to [`import-reports`](#import-reports):
  time-anchored runset filter clauses (`createdAt`, `heartbeatAt`,
  `updatedAt`) are stripped on import so the migrated report renders with
  runs instead of empty panels. `verify-reports` needs no matching flag — it
  reads the choice per report from the mapping entry the import wrote.
- `--skip-errors` forwards to [`export-artifacts`](#export-artifacts):
  per-artifact export failures are recorded in the manifest and ledger and
  the export continues instead of halting the migration on the first failing
  artifact. The missing artifacts still fail `verify-artifacts` later, so a
  partial export halts at verify with the full picture rather than at export
  — it never audits clean.
- `--allow-ephemeral-import-run` forwards to
  [`import-artifacts`](#import-artifacts): artifacts no imported run
  produced are logged from a temporary target run that is deleted afterward
  (artifacts retained). Without it, a bundle containing no-lineage artifacts
  halts at `import-artifacts`.
- `--verify-settle-seconds` forwards to every verify stage, including the
  scoped partition verifies run by spawned workers: the settle window (see
  the [Verify](#verify) intro; default 60) that verification waits for the
  target backend to catch up before reporting still-missing data. Raise it on
  slow or rate-limited target instances.
- `--source-http-timeout`, `--export-retry-seconds` and
  `--history-page-size` forward to every run export, including the scoped
  partition exports run by spawned workers: the per-request source deadline,
  the per-run transient-failure retry budget, and the history rows per read
  (see [Source-read tuning](#source-read-tuning)). Raise the first two on a
  slow or rate-limited source.
- `--history-import {relog,parquet}` forwards to run export and run import
  (default `relog`); see [`export-runs`](#export-runs) and
  [`import-runs`](#import-runs). `parquet` copies runs that have a native
  snapshot through the target's history import API and uses relog the
  rest.
- `--run-files {none,code,all}` forwards to every run export (default
  `code`); see [`export-runs`](#export-runs).

**A partial run export halts the pipeline at `export-runs`.** A run whose
export fails is dropped from the bundle index, so `migrate` stops there rather
than handing an incomplete bundle to `import-runs` — where the same gap would
resurface as a strict `--run-ids-file` mismatch one stage later. The repair it
prints is a scoped **re-export** of the failed ids, never
`--replace-existing-runs`, which deletes target runs and cannot recover a
source read. The standalone [`export-runs`](#export-runs) command's exit code
is unchanged.

**`--dry-run`** (`-n`) runs every export for real (exports only write
locally), then runs every import stage as its own `--dry-run` preview and
stops: verification, sweep finalization, run-state repair, and audit need a
written target and are skipped. Exit `0` reports a clean preview.

**Failure and re-run.** `migrate` never uses the destructive repair flags
(`--replace-existing-runs`, `--replace-target-sequence`, `--recreate`). A
failing stage halts the pipeline (exit `1`) and prints the stage, the error,
and the specific repair — for example the scoped
`import-runs --replace-existing-runs --yes` loop for failed runs, or the
`--recreate` cycle for sweeps whose members were attached as prior runs.
After the repair, re-running the same `migrate` command resumes: every
underlying stage is rerun-safe, imports converge or skip already-landed work,
and completed partitions are skipped outright (below). Without `--verify`,
exit `0` means the import completed. With `--verify`, exit `0` means the
final audit proved exact parity; a non-exact audit exits `1` with its
blockers classified `pipeline_actionable` vs `server_enforced`. When only
server-enforced blockers remain (for example crashed-state runs), the final
message states plainly that the migration is complete and nothing further is
repairable — the exit code stays `1` because exact parity is not met.

**Partitioned mode.** `--partition-size N` moves the run surface partition by
partition, automating [partitioned-migration.md](partitioned-migration.md):
the first pass freezes a partition plan under `<bundle>/run_partitions/`
(`--run-filter-json` scopes it), and every later pass reuses that plan — a
plan is a contract and is never regenerated mid-migration, and an existing
plan for a different source project is a hard error. Sweeps are created
before the first partition import so member runs are born native. Each
partition runs export → import; with `--verify`, a scoped verify follows
(report at `<bundle>/target/verification_pNNN.json`). `--prune-verified` then
prunes that partition's heavy bundle payloads, gated on its own report
(requires `--verify`). A partition whose report already proves every run ok
is skipped on re-runs with `--verify` (delete the report to force it through
again). Without `--verify`, a successful export/import writes
`<bundle>/target/imported_pNNN.json` and later passes skip that partition
(delete the imported marker to force it through again). After all partitions
land, the shared surfaces import; with `--verify`, every surface then verifies
— including one final unscoped `verify-runs`, because a scoped partition
report can never stand in for the project-wide gate `audit` reads.

Before workers start, `migrate` checks every partition file against the plan:
safe filename, declared count, unique membership, and a run-id digest. Workers
receive that validated in-memory membership, so an edited file cannot change a
partition halfway through the migration. A prior report skips a partition only
when it belongs to the same source and target, every row and summary agrees
that the expected runs passed, and its proof still matches the current exported
records, mapped target run IDs and verification contract revision. Reports
written before source-date checking are stale; re-run `verify-runs` with the
current version. Re-exporting a run or repairing it under a new target ID
also invalidates the old report, so the next pass verifies the new
state instead of trusting stale work. Without `--verify`, skip is gated on
the `imported_pNNN.json` marker written after a successful export/import of
that partition (same source/target and run-id membership).

**`--concurrency N`** (requires `--partition-size`) runs at most N partition
workers — processes, not threads, because each stage's credentials live in
process-global environment variables. Each free worker takes the next
partition from a shared queue, so one slow partition does not leave another
worker idle. A fatal export or import failure stops new assignments while
work already in flight finishes; a `verify-runs` failure is recorded and
remaining partitions keep running. `migrate` then reports every failed
partition and, if any failed, exits before the shared surface stages. A
crashed child process is reported as a worker
failure; a SIGKILL includes a possible out-of-memory hint and advises lowering
`--concurrency`. Concurrency is capped at the partition count. The practical
ceiling is the W&B backend's rate limits, not local CPU; start with 2–4.
If the server returns 429/502/503/504, the scheduler pauses, follows
`Retry-After` when supplied, and temporarily lowers the number of active
workers. It retries only export and verify, where replay is safe. It does not
automatically retry an import after an uncertain response because the target
may have accepted the write; the command stops and reports the affected
partition for operator review instead of risking a duplicate.

```bash
# Everything, one command:
uv run wandb-migrate migrate src-entity/src-project tgt-entity/tgt-project

# Rehearse it first:
uv run wandb-migrate migrate src-entity/src-project tgt-entity/tgt-project --dry-run

# Large project: 200-run partitions, two worker processes, reclaim disk as
# partitions land (pruning requires --verify):
uv run wandb-migrate migrate src-entity/src-project tgt-entity/tgt-project \
  --partition-size 200 --concurrency 2 --verify --prune-verified
```

Credentials: both instances, through the four `WANDB_SRC_*` / `WANDB_DST_*`
variables. Writes to the target by default; `--dry-run` previews.

### migrate-batch

```
wandb-migrate migrate-batch [-h] [--report REPORT]
                            [--verify]
                            [--verify-settle-seconds SECONDS]
                            [--resolution {minimal,balanced,high,forensic}]
                            [--partition-size PARTITION_SIZE]
                            [--concurrency CONCURRENCY] [--prune-verified]
                            [--include-comments] [--clear-time-filters]
                            [--skip-errors] [--allow-ephemeral-import-run]
                            [--run-filter-json RUN_FILTER_JSON]
                            [--source-http-timeout SECONDS]
                            [--export-retry-seconds SECONDS]
                            [--history-page-size N]
                            [-n]
                            pairs_file
```

Runs the [`migrate`](#migrate) pipeline for every source/target pair listed in
a local pairs file, **strictly one project at a time**. Each pair is a full
`migrate` run — same stage order, same partitioned mode, same failure and
resume semantics — so `migrate-batch` adds a sequential loop and a batch
report, not new pipeline behavior. Project-level concurrency is deliberately
absent: every pair talks to the same two instances, whose rate limits are the
real throughput ceiling, and each stage repoints the process-global credential
pair, which interleaved projects would corrupt. `--concurrency` keeps its
`migrate` meaning — worker processes for the partition phase *within* each
project.

**The pairs file.** One pair per line, whitespace-separated; blank lines and
`#` comments are ignored:

```
# staging batch, 2026-08
acme/widgets      beta/widgets
acme/experiments  beta/experiments
```

Every row is validated before anything migrates: a malformed row, a duplicate
source project, a duplicate target project, or two rows whose bundle
directory names collide all fail the invocation (exit `2`) up front, naming
the offending line — never after some projects already moved. Duplicate
targets are rejected because two sources importing into one target project
would interleave their surfaces; for a fan-out of one source to several
targets, run `migrate` directly per target.

**Bundles.** Each pair gets its own bundle at
`.wandb-migrate/bundles/<src-entity>_<src-project>_to_<tgt-entity>_<tgt-project>`.
There is no `--out`: the name is entity-qualified precisely so that
same-named projects owned by different entities (which `migrate`'s own
project-only default would collide on) stay distinct within one batch.

**The batch report and re-runs.** A report JSON (default
`<pairs-file-name>.report.json` next to the pairs file; `--report` overrides)
records each pair's outcome and is rewritten atomically after every attempt,
so an interrupted batch keeps its completed projects. Re-running the same
`migrate-batch` command skips pairs the report records `imported` (the
default, verification skipped) or `ok` (audited under `--verify`) and retries
only the failures. To force a completed pair through again, run `migrate` for
it directly or remove its entry from the report.

**Failure.** A failing project never stops the batch: projects are
independent, every pair is attempted, and each failure prints `migrate`'s own
per-stage repair. The batch prints a per-project summary and exits `1` when
any pair failed; exit `0` means every pair is imported (or recorded ok when
`--verify` is passed). Like `migrate`, it never uses the destructive repair
flags — the individual commands remain the repair building blocks, applied
per project against that pair's bundle.

**`--dry-run`** (`-n`) forwards to every pair (exports run for real, every
import is previewed) and leaves the batch report untouched: a preview proves
nothing about parity, so it never marks a pair as migrated. Pairs already
recorded ok by a previous real run are still skipped.

The remaining flags (`--verify`, `--resolution`, `--partition-size`, `--concurrency`,
`--prune-verified`, `--include-comments`, `--clear-time-filters`,
`--skip-errors`, `--allow-ephemeral-import-run`, `--run-filter-json`,
`--verify-settle-seconds`, `--source-http-timeout`, `--export-retry-seconds`,
`--history-page-size`, `--run-files`, `--history-import`) are [`migrate`](#migrate)'s,
applied uniformly to
every pair.

```bash
# Migrate every pair in the file, sequentially:
uv run wandb-migrate migrate-batch pairs.txt

# Large projects: partition each project's run surface, two partition
# workers inside each project:
uv run wandb-migrate migrate-batch pairs.txt --partition-size 200 --concurrency 2

# After fixing a failed project, retry only the failures:
uv run wandb-migrate migrate-batch pairs.txt
```

Credentials: both instances, through the same four `WANDB_SRC_*` /
`WANDB_DST_*` variables as `migrate` — one source instance and one target
instance for the whole batch. Writes to the target by default; `--dry-run`
previews.

## Plan and inspect

### inventory

```
wandb-migrate inventory [-h] [--out OUT] [--runs-limit RUNS_LIMIT]
                        [--artifact-types-limit ARTIFACT_TYPES_LIMIT]
                        [--sweeps-limit SWEEPS_LIMIT]
                        [--run-filter-json RUN_FILTER_JSON]
                        [--run-order RUN_ORDER]
                        [--sizes-only]
                        source
```

Builds a read-only inventory of a source W&B project — project metadata, a
sample of runs, the artifact types, the sweeps, and the local tool package
versions — so you can size and scope a migration before exporting anything.
It never writes to the source project or to a bundle.

```bash
uv run wandb-migrate inventory src-entity/src-project \
  --runs-limit 50 --out inventory.json
```

**Credentials:** source instance.

| Argument | Description |
| --- | --- |
| `source` | Source project ref, usually `entity/project`. |
| `--out OUT` | Write the inventory JSON to this path. Omit to print it to stdout. |
| `--runs-limit RUNS_LIMIT` | Maximum number of runs sampled into the inventory. Default: 20. |
| `--sizes-only` | Run only the size scan: metadata for all selected runs' files and all project artifact versions, using 32 concurrent metadata readers, and skip the runs/artifact-types/sweeps inventory samples. Adds a logical-byte breakdown to JSON and a readable summary to stderr. No payload downloads. |
| `--artifact-types-limit ARTIFACT_TYPES_LIMIT` | Maximum number of artifact types listed. Default: 50. |
| `--sweeps-limit SWEEPS_LIMIT` | Maximum number of sweeps listed. Default: 20. |
| `--run-filter-json RUN_FILTER_JSON` | Optional W&B Public API run filters as a JSON object (for example `{"state": "finished"}`), applied to the run sample. |
| `--run-order RUN_ORDER` | Sort order for the run sample, as a W&B Public API order key. A leading `-` sorts descending, `+` ascending. Default: `-created_at` (newest first). |

**Upfront size breakdown:**

```bash
uv run wandb-migrate inventory src-entity/src-project \
  --sizes-only --out inventory.json
```

The `sizes` JSON object reports run-file bytes for media, listed history files,
system metrics files, console logs, metadata files, and other files. Artifact
logical sizes are grouped by type across all versions, with internal types
shown separately. Repeated listings of an artifact ID count once. Run filters
and order also apply to the size scan; artifacts remain project-wide. This
metadata traversal can take time on large projects and reports progress.

`known_logical_bytes` is the sum of known listed sizes, **not** a physical
storage total or a migration disk/transfer estimate. Artifact sizes include
references and repeated content across versions. Run files and artifacts can
overlap, and run files may include files the migrator does not copy. File
listings may omit backend history/system metrics. Database storage, report and
sweep record sizes, final bundle size, and transfer size are explicitly
unavailable; missing sizes are counted as unknown, never assumed zero. An
export is needed to measure JSONL expansion and reconstructed media. No fixed
disk multiplier or throughput-based ETA is inferred from this subtotal.

Inspect `runs_complete`, `artifacts_complete`, each bucket's
`unknown_size_items`, and `errors` alongside byte counts. Completion flags refer
only to listing coverage, not coverage of all backend storage. The scan is not
an atomic snapshot of an active project. If run pagination fails after some
runs have been submitted, pending scans are collected before writing the partial
report. When the total run count is known and some runs were scanned,
`estimated_run_files_bytes` extrapolates the scanned mean
across the full run count — an order-of-magnitude figure only, since run sizes
vary widely and the sample follows `--run-order` (newest first by default), not
a random draw. Ctrl+C does not write a partial report or extrapolation.

**Outputs:** inventory JSON to stdout or to `--out`; with `--sizes-only`, a
human-readable breakdown also goes to stderr. Exit `0` on success; exit `1` if
the size scan encounters API errors, after writing its partial results. Unknown
sizes alone do not cause exit `1`.

**See also:** [`plan-run-partitions`](#plan-run-partitions) to freeze a large
project's runs into partitions, [`export-runs`](#export-runs) to start the
export.

### plan

```
wandb-migrate plan [-h] [--resolution {minimal,balanced,high,forensic}]
                   [--area {runs,artifacts,sweeps,reports}] [--out OUT]
                   source target
```

Writes a typed `CloneSpec` JSON file describing a source-to-target clone: the
project refs, the resolution, and the product areas in scope. Use it to review
and record what a clone at a given resolution covers. The export commands
generate an equivalent spec internally from their own flags and store it in
the bundle as `clone_spec.json`, so running `plan` is optional.

```bash
uv run wandb-migrate plan src-entity/src-project tgt-entity/tgt-project \
  --resolution forensic --out clone_spec.json
```

**Credentials:** none (local-only).

| Argument | Description |
| --- | --- |
| `source` | Source project ref, usually `entity/project`. |
| `target` | Target project ref, usually `entity/project`. |
| `--resolution {minimal,balanced,high,forensic}` | How much data the clone covers. `minimal`: the 50 newest runs with sampled history (500 rows), `latest` artifact aliases only. `balanced` (default): up to 200 finished runs, selected history keys capped at 100k rows per run. `high`: up to 1000 runs, full history scan capped at 1M rows per run, all artifact aliases. `forensic`: no run limit, full history, all artifact aliases with byte downloads. Real migrations should use `forensic`, which is the `export-runs` default. |
| `--area {runs,artifacts,sweeps,reports}` | Product area to include. Repeat to include multiple areas; omit for all. |
| `--out OUT` | Output path for the CloneSpec JSON. Default: `clone_spec.json` in the current directory. |

**Outputs:** the CloneSpec JSON file. Exit `0` on success.

**See also:** [`export-runs`](#export-runs), whose `--resolution` flag takes
the same values.

### plan-run-partitions

```
wandb-migrate plan-run-partitions [-h] --partition-size PARTITION_SIZE
                                  --out OUT
                                  [--run-filter-json RUN_FILTER_JSON]
                                  [--run-order RUN_ORDER]
                                  source
```

Freezes the source project's runs into fixed-size partition files for
partition-by-partition export/import/verify. It enumerates the source project
once (a listing query only — no history or media downloads), orders runs
deterministically by `(created_at, id)`, and writes fixed-size partition files
plus a manifest. The plan is a contract: regenerate it only into a fresh
`--out` directory, never mid-migration, because source runs added or deleted
since planning would silently change partition membership. See
[partitioned-migration.md](partitioned-migration.md) for the full workflow.

**Credentials:** source instance.

| Argument | Description |
| --- | --- |
| `source` | Source project ref, usually `entity/project`. |
| `--partition-size PARTITION_SIZE` | Number of runs per partition file. Required. |
| `--out OUT` | Directory for `partitions.json` and `partition_NNN.txt` files. Required. |
| `--run-filter-json RUN_FILTER_JSON` | Optional W&B Public API run filters as a JSON object, restricting which runs are partitioned. |
| `--run-order RUN_ORDER` | Order key for the server listing query only. Partition membership and file order are always the deterministic ascending `(created_at, id)` sort, regardless of this flag. Default: `+name`, the unique run id, so cursor pages cannot overlap when many runs share a timestamp. Custom non-unique order keys are accepted, but duplicate ids or a mismatch with the server's advertised total fail before partition files are written. |

**Outputs:** `partitions.json` and `partition_001.txt`, `partition_002.txt`,
... (one run id per line) in the `--out` directory; prints the manifest path.
Exit `0` on success.

**See also:** the `--run-ids-file` flags on [`export-runs`](#export-runs),
[`import-runs`](#import-runs), [`verify-runs`](#verify-runs), and
[`prune-runs`](#prune-runs), which consume partition files.

## Export

### Source-read tuning

Run history is read from the source page by page, and **each page makes the
source rebuild that run's entire history dataset** — the cost is per request,
not per row returned. Wide or long runs therefore take tens of seconds per
read, and concurrent partition workers multiply that load. Three knobs bound
it, on `export-runs`, [`migrate`](#migrate), and
[`migrate-batch`](#migrate-batch):

- `--source-http-timeout SECONDS` is the per-request deadline, in whole
  seconds. Default 50, deliberately just under the 55 seconds a W&B backend
  allows one GraphQL request, so a slow-but-answering source is waited out
  instead of abandoned mid-response. It travels as `WANDB_HTTP_TIMEOUT`, which
  the W&B SDK reads for its own GraphQL client. The flag wins over a value
  already in the environment, and the default applies only when the variable
  is unset. Whole seconds because the SDK parses the variable with `int()`.
- `--export-retry-seconds SECONDS` is how long one run's export retries
  transient failures, on an exponential backoff (2s doubling to a 60s cap,
  jittered so concurrent workers decorrelate). Default 600; `0` disables
  retrying. It travels as `WANDB_MIGRATE_EXPORT_RETRY_SECONDS`; the flag wins.
  Separately, `WANDB_MIGRATE_NATIVE_UPLOAD_RETRY_SECONDS` (default 300; `0`
  disables) bounds retries of native history import staged uploads.
  Errors that can never succeed — an unknown run, a samples request over the
  project's server-side limit — fail immediately rather than consume it.
- `--history-page-size N` is history rows per read. Because each page costs a
  full dataset rebuild whatever its size, *fewer, larger* pages mean less
  total source work — bounded by what one request can finish inside the
  source's 55-second limit. Default 1000, unchanged from before the flag
  existed.

Both env-carried knobs reach `migrate`'s spawned partition workers through the
environment, which is why they are variables rather than call arguments. The
symptom that calls for them is per-run export failures reading `net/http:
request canceled (Client.Timeout or context cancellation while reading body)`
or `context deadline exceeded`; see
[troubleshooting](troubleshooting.md#source-reads-time-out-mid-response-during-export-runs).

### export-runs

```
wandb-migrate export-runs [-h] --out OUT
                          [--resolution {minimal,balanced,high,forensic}]
                          [--run-limit RUN_LIMIT] [--run-id RUN_ID]
                          [--run-ids-file RUN_IDS_FILE]
                          [--include-internal-keys]
                          [--media {none,all}]
                          [--media-workers N]
                          [--history-import {relog,parquet}]
                          [--history-source {auto,artifact,scan}]
                          [--system-events {none,all}]
                          [--console-logs {none,all}]
                          [--source-http-timeout SECONDS]
                          [--export-retry-seconds SECONDS]
                          [--history-page-size N]
                          source target
```

Exports the source project's run surface into a local bundle before any
target mutation: per-run metadata, config, full metric history (including the
`_step` axis the user logged with), summary, run-history media bytes, exact
system-metrics rows, exact console-log rows, and each run's artifact lineage
refs (`used_artifacts` / `logged_artifacts`). This is the first stage of the
canonical pipeline. A scoped export (`--run-id` / `--run-ids-file`) pushes the
run ids to the server as a filter, traverses them by unique run id (`+name`),
re-exports each selected run from a clean directory, and merges its records
into the existing bundle index under an advisory file lock instead of
rebuilding it; re-running a partition's export is always safe. The exporter
requires every requested id to be listed before it writes any payloads.
See [media.md](media.md) for how run-history media is captured and replayed.

Run exports validate the unique run-id count against the server's advertised
total. If timestamp-ordered cursor pages overlap during an unscoped export,
the exporter automatically relists by unique run id (`+name`); scoped exports
use that unique ordering from the start. If the complete unique set still
cannot be obtained, the export fails before writing payloads instead of
silently claiming omitted runs as successes.

**Credentials:** source instance.

| Argument | Description |
| --- | --- |
| `source` | Source project ref, usually `entity/project`. |
| `target` | Target project ref, usually `entity/project`. Recorded in the bundle's `clone_spec.json` and used as the default target by later import/verify stages. |
| `--out OUT` | Bundle output directory. Required. Point every surface's export at the same directory to build one bundle. |
| `--resolution {minimal,balanced,high,forensic}` | How much run data to export; same levels as [`plan`](#plan). Default: `forensic` (all runs, full history, no row caps) — keep the default for real migrations, since lower resolutions cap run counts and sample or truncate history. |
| `--run-limit RUN_LIMIT` | Cap the number of runs exported, overriding the resolution's run limit. Mainly for smoke tests. |
| `--run-id RUN_ID` | Export only this source run id (pushed server-side). Repeatable; omit for all runs. A scoped export merges its records into an existing bundle index instead of rebuilding it. |
| `--run-ids-file RUN_IDS_FILE` | Export only the run ids listed in this file (one per line; blank lines and `#` comments ignored), e.g. a partition file written by `plan-run-partitions`. Combines with `--run-id`. |
| `--include-internal-keys` | Also export W&B-internal keys (keys starting with `_`, such as `_runtime` and `_timestamp`) in config, summary, and history rows. Filtered out by default. `_step` is always kept regardless, because it is the log step the user chose with `run.log(..., step=N)`. |
| `--media {none,all}` | Download run-file bytes for history/summary media (images, tables, HTML, audio, video, ...) into the bundle so `import-runs` can re-log them. Default: `all`. |
| `--media-workers N` | Number of media files and `run_table` artifacts downloaded in parallel per run. Each in-flight download uses disk in a temp cache before moving into the bundle, so keep roughly N times the largest media file free. Default: `32`. |
| `--history-import {relog,parquet}` | `relog` (default) stages nothing extra. `parquet` downloads each run's history artifact once; a run that passes the direct-copy checks gets its Parquet and the source's stored KeysInfo staged instead of `history.jsonl`, for a later native import. Runs with media, table, artifact-reference or other unsupported surfaces stay on SDK replay, and each run's path and fallback reason are counted in the manifest. |
| `--history-source {auto,artifact,scan}` | Where history rows come from. `artifact` reads the run's `wandb-history` internal artifact — one bulk parquet download on the artifact-egress path instead of the server-throttled paginated scan — and fails the run when no history artifact exists. `scan` always uses `run.scan_history`. `auto` uses the artifact when the run logged one (finished/crashed runs do; running runs and older self-hosted backends may not) and its highest `_step` matches the run's `lastHistoryStep`, and falls back to the scan otherwise (no artifact, a snapshot missing its tail, or a source that does not report `lastHistoryStep`). `artifact` fails the run in those cases instead. Either way `history.jsonl` is byte-identical: integral parquet floats coerce to the ints the scan endpoint serves. Default: `auto`. |
| `--history-import {relog,parquet}` | `relog` (default) stages nothing extra. `parquet` downloads each run's history artifact once; a run that passes the direct-copy checks gets its Parquet and the source's stored KeysInfo staged instead of `history.jsonl`, which `import-runs --history-import parquet` copies through the target's history import API. The four bookkeeping files are also staged separately, without affecting eligibility. Each run's path and fallback reason are counted in the manifest; see [native-history-import.md](native-history-import.md). |
| `--system-events {none,all}` | Download exact system-metrics rows into `wandb-events.jsonl` so `import-runs` can replay them via filestream. Default: `all`. |
| `--console-logs {none,all}` | Download exact console-log rows into `console_logs.jsonl` so `import-runs` can replay them via filestream. Default: `all`. |
| `--run-files {none,code,all}` | Which loose Files-tab content to copy. `code` (default) copies `code/` plus `diff.patch`; `all` adds every user-uploaded run file such as `wandb.save()` outputs, which can be large; `none` skips them. Media and the bookkeeping files the importer regenerates (config.yaml, requirements.txt, wandb-metadata.json, wandb-summary.json, output.log) are never copied by this surface. The first four are staged separately for native direct-copy imports; SDK replay regenerates them. `import-runs` re-uploads the staged files while the run replays, and `verify-runs` checks each file's presence and content digest. Default: `code`. |
| `--source-http-timeout SECONDS` | Per-request deadline for GraphQL reads against the source, in whole seconds. See [Source-read tuning](#source-read-tuning). Default: 50. |
| `--export-retry-seconds SECONDS` | How long one run's export retries transient source failures on an exponential backoff. See [Source-read tuning](#source-read-tuning). Default: 600; `0` disables retrying. |
| `--history-page-size N` | History rows requested per source read. Each page costs the source a full history-dataset rebuild regardless of how many rows it returns, so fewer, larger pages mean less total source work. See [Source-read tuning](#source-read-tuning). Default: 1000. |

**Outputs:** a bundle directory at `--out` containing `clone_spec.json`,
`manifest.json`, `runs/index.jsonl`, and per-run directories
`runs/<id>/` with `metadata.json`, `history.jsonl`, `wandb-events.jsonl`,
`console_logs.jsonl`, `media_manifest.json`, and downloaded media bytes under
`files/`. A scoped export records per-pass stats in the manifest under
`last_export`; a selected run whose re-export fails is removed from the index
and recorded in the manifest's `failed_runs`, and importing or verifying that
partition then fails until a re-export succeeds. A requested id that the
source no longer lists fails the scoped export before any payload or bundle
metadata is changed. Prints the bundle path; exit `0` on success.

**See also:** [`import-runs`](#import-runs), [`verify-runs`](#verify-runs),
[`prune-runs`](#prune-runs) (a scoped re-export rebuilds pruned payloads).

### export-artifacts

```
wandb-migrate export-artifacts [-h] --out OUT
                               [--artifact-type ARTIFACT_TYPE]
                               [--exclude-artifact-type EXCLUDE_ARTIFACT_TYPE]
                               [--artifact-ref ARTIFACT_REF]
                               [--include-internal-artifact-types]
                               [--artifact-limit ARTIFACT_LIMIT]
                               [--artifact-download {none,all}]
                               [--artifact-workers ARTIFACT_WORKERS]
                               [--skip-errors]
                               source target
```

Exports the source project's artifacts into the bundle: descriptors, manifest
entries, and (by default) the artifact file bytes. Export reruns are
resumable: bytes already staged in the bundle are reused rather than
re-downloaded (artifact versions are immutable, so a matching manifest digest
guarantees the same content), which also means re-running `export-artifacts`
is how bytes are staged into a descriptor-only or older bundle. A rerun scoped
with `--artifact-type` or `--artifact-ref` merges its records into the
existing bundle index instead of rebuilding it, so selective byte staging
never drops other records.

**Credentials:** source instance.

| Argument | Description |
| --- | --- |
| `source` | Source project ref, usually `entity/project`. |
| `target` | Target project ref, usually `entity/project`. |
| `--out OUT` | Bundle output directory. Required. Use the same directory as `export-runs`. |
| `--artifact-type ARTIFACT_TYPE` | Artifact type to export. Repeat to include multiple types; omit for all. Naming a reserved/internal type here also opts it in without `--include-internal-artifact-types`. |
| `--exclude-artifact-type EXCLUDE_ARTIFACT_TYPE` | Artifact type to exclude from export. Repeatable. |
| `--artifact-ref ARTIFACT_REF` | Exact source artifact ref to export, in the form `entity/project/name:v0` (a collection name plus a version alias). Repeatable. A ref- or type-scoped export merges into an existing bundle index instead of rebuilding it, and an exact ref also opts reserved/internal artifact types in. |
| `--include-internal-artifact-types` | Also export the reserved/internal artifact types (`run_table`, `wandb-events`, `wandb-history`, `wandb-run-incremental-table`) that the target server regenerates during run replay. Excluded by default because migrating them adds nothing product-visible; selecting one of these types with `--artifact-type` also opts it in. |
| `--artifact-limit ARTIFACT_LIMIT` | Cap the number of artifact versions exported. Mainly for smoke tests. |
| `--artifact-download {none,all}` | Download artifact file bytes into the local bundle. Default: `all`. Pass `none` for a descriptor-only export and stage bytes later by re-running `export-artifacts` (already-staged bytes are reused, not re-downloaded). |
| `--artifact-workers ARTIFACT_WORKERS` | Number of artifacts exported in parallel. The paginated project walk feeds a bounded pool; ledger and index records are still written in enumeration order, and a first in-order failure still aborts the pass unless `--skip-errors` is set. Each in-flight download uses disk in a temp cache before moving into the bundle, so keep roughly N times the largest artifact size free. Default: `24`. |
| `--skip-errors` | Record per-artifact export errors in the manifest and ledger and continue, instead of aborting the export on the first failure. Useful because some system artifacts have server manifests the SDK cannot parse. |

**Outputs:** artifact descriptors in `artifacts/index.jsonl`, staged file
bytes in the bundle, and manifest entries (including per-artifact errors when
`--skip-errors` is set). Prints the bundle path; exit `0` on success.

**See also:** [`import-artifacts`](#import-artifacts),
[`verify-artifacts`](#verify-artifacts), [`import-lineage`](#import-lineage)
(shared output edges need artifact bytes staged in the bundle).

### export-reports

```
wandb-migrate export-reports [-h] --out OUT [--report-id REPORT_ID]
                             [--report-limit REPORT_LIMIT]
                             source target
```

Exports the source project's W&B Reports. It lists the reports through the
public views API and stores each raw viewspec in the bundle; it also always
captures each report's discussion threads (comments) with the same GraphQL
query the report page uses, so `import-reports --include-comments` can replay
them later.

**Credentials:** source instance.

| Argument | Description |
| --- | --- |
| `source` | Source project ref, usually `entity/project`. |
| `target` | Target project ref, usually `entity/project`. |
| `--out OUT` | Bundle output directory. Required. Use the same directory as the other exports. |
| `--report-id REPORT_ID` | Limit export to this report view id. Repeatable; omit for all reports. |
| `--report-limit REPORT_LIMIT` | Cap the number of reports exported. Mainly for smoke tests. |

**Outputs:** report viewspecs (and their discussion threads) in
`reports/reports.jsonl`. Prints the bundle path; exit `0` on success.

**See also:** [`import-reports`](#import-reports),
[`verify-reports`](#verify-reports).

### export-sweeps

```
wandb-migrate export-sweeps [-h] --out OUT [--sweep-id SWEEP_ID]
                            [--sweep-limit SWEEP_LIMIT]
                            source target
```

Exports the source project's sweeps: each sweep's config, display name,
state, and run membership. Membership comes from one lightweight runs listing,
and run export also records each run's sweep id in its metadata, so
`import-sweeps` and `import-runs` can later recreate runs as native sweep
members.

**Credentials:** source instance.

| Argument | Description |
| --- | --- |
| `source` | Source project ref, usually `entity/project`. |
| `target` | Target project ref, usually `entity/project`. |
| `--out OUT` | Bundle output directory. Required. Use the same directory as the other exports. |
| `--sweep-id SWEEP_ID` | Limit export to this sweep id. Repeatable; omit for all sweeps. |
| `--sweep-limit SWEEP_LIMIT` | Cap the number of sweeps exported. Mainly for smoke tests. |

**Outputs:** sweep records in `sweeps/index.jsonl`. Prints the bundle path;
exit `0` on success.

**See also:** [`import-sweeps`](#import-sweeps), [`verify-sweeps`](#verify-sweeps).

## Import

### import-sweeps

```
wandb-migrate import-sweeps [-h] [--target TARGET] [-n] [--yes]
                            [--sweep-id SWEEP_ID] [--recreate]
                            bundle
```

Imports target sweeps from the bundle. Sweep importing is a two-pass sandwich
around run importing, because the W&B server only honors run-to-sweep membership
at run *creation*: the first `import-sweeps` pass recreates each sweep (through
the same mutation `wandb sweep` uses) and records the source-id-to-target-id
mapping; `import-runs` then reads that mapping and creates each member run as a
*native* sweep member — the same membership a sweep agent produces, so the
sweep workspace shows the runs by default; the second `import-sweeps` pass
finalizes each sweep's state from its initial `PENDING` to the source's state
once every expected member is attached. Servers that run sweep state changes
through the sweep state machine refuse to move a `PENDING` sweep anywhere but
`CANCELED`, and the SDK refuses to pause a `PENDING` sweep, so when the direct
change is refused the importer first starts the sweep by registering one agent
(host `wandb-migrate`, never heartbeating) and then sets the source's state;
that agent record is the only trace it leaves. Re-importing is idempotent: an already-mapped sweep is not recreated,
runs not yet in the target are reported as pending native attachment, and a
mapped sweep deleted on the target is recreated. Member runs that already
exist in the target can never become native members, so sweep creation
attaches them as *prior runs* (hidden by default in the sweep workspace) and
warns; `--recreate` repairs such a clone. Membership bookkeeping follows the
run mapping: a member run that was re-imported under a `-rN` repair id counts
as its mapped target run. The sweep's short id (and with it
the URL), creator, and timestamps are server-generated and cannot be chosen.

**Credentials:** target instance.

| Argument | Description |
| --- | --- |
| `bundle` | Bundle directory written by the export stage. |
| `--target TARGET` | Override the target project ref recorded in the bundle, usually `entity/project`. |
| `-n`, `--dry-run` | Preview only; do not write to W&B. Omitted means the sweeps are imported for real. |
| `--yes` | Confirm destructive deletion. Required with `--recreate` unless `--dry-run`. |
| `--sweep-id SWEEP_ID` | Import only this source sweep id. Repeatable; omit for all sweeps. Combined with `--recreate`, scopes the destructive repair to one sweep instead of every mapped sweep. |
| `--recreate` | Delete each mapped target sweep AND its member runs before importing, so a following `import-runs` recreates the runs as native sweep members. Repairs sweeps whose runs were attached as prior runs (hidden by default in the sweep workspace). Each deleted member run is recorded in `target/mapping.json`, because the server reserves deleted run ids: the following `import-runs` (e.g. `import-runs --sweep <sweep-id>`) sees the record and lands each run under a fresh `-rN` repair id instead of hanging on the tombstoned id. Re-run `import-lineage` afterward if lineage was already replayed onto the deleted runs. Requires `--yes` unless `--dry-run`. |

**Outputs:** `target/sweep_mapping.json` in the bundle (source sweep id to
target sweep id). Prints the mapping path; exit `0` on success.

**See also:** [`import-runs`](#import-runs) (`--sweep` re-imports one sweep's runs;
`--allow-unmapped-sweeps` bypasses the sweep-first ordering),
[`verify-sweeps`](#verify-sweeps).

### import-runs

```
wandb-migrate import-runs [-h] [--target TARGET] [-n] [--yes]
                          [--run-id RUN_ID] [--run-ids-file RUN_IDS_FILE]
                          [--replace-existing-runs] [--sweep SWEEP]
                          [--allow-unmapped-sweeps]
                          [--incremental-tables {replay,materialize}]
                          [--history-import {relog,parquet}]
                          bundle
```

New imports add `wandb_migrate_source_created_at` to the destination run's
config using the source `created_at` saved in `metadata.json`. An existing
config value is retained, so migrating a run again preserves its original
date. A missing source date leaves the field absent. `verify-runs` checks the
expected value.

This is custom metadata: the destination's built-in `created_at` still records
when the destination run was created. Existing target runs are not
automatically backfilled. Verification reports
`config.wandb_migrate_source_created_at missing` separately, with the expected
value in the report row's `expected_source_created_at` and the destination
run ID in `target_id`. This still fails verification. When it is a run's only
mismatch, `migrate` advises retaining that run and, if needed, updating the
field in place; it does not recommend deleting and recreating the run. Mixed
failures keep replacement guidance scoped to runs with other mismatches.

Imports the target project's runs from the bundle. Each source run is recreated
in the target with the same run id: config and metric history are replayed
row-by-row at the same `_step` values, run-history media is rebuilt from the
bundled bytes and re-logged at the same key and step, exact system-metrics
rows and console-log rows are replayed via filestream, sweep-member runs are
created as native members of their mapped target sweep, and the run is
finished with the source's terminal state (including `killed`, via the SDK
exit-code path). The one exception to same-id creation: a run whose target
counterpart was deleted by `import-sweeps --recreate` (recorded in
`target/mapping.json`) is imported under a fresh `-rN` repair id, because the
server reserves deleted run ids — retrying the source id would hang
`wandb.init` until its timeout. The rename lands in the mapping and
`verify-runs`, `verify-sweeps`, and `repair-run-states` follow it
automatically. Re-running an import is safe for runs that never landed, and a
plain rerun usually converges for partially landed runs — but treat
`verify-runs` as the gate: exclude runs missing only the provenance field
described above; for other persistent import mismatches, `--replace-existing-runs`
scoped to those ids is the deterministic repair. A real import also guards
incremental tables up front: it refuses to re-import a run whose bundled
history contains incremental tables when the target run exists with partially
landed history, recording a per-run error whose message includes the
copy-pasteable single-run repair command and continuing with the remaining
runs. That command is:

```bash
wandb-migrate import-runs <bundle> [--target <ref>] --run-id <id> --replace-existing-runs --yes
```

Each run's import also checks for run-file uploads the W&B SDK failed
silently: the SDK finishes a run normally even when some of its file uploads
(media bytes, summary files) were rejected by the server, so after finishing
each run the importer scans the run's own SDK debug log
(`debug-internal.log`, where wandb-core records one error per failed upload
task) and fails that run's import — with the same copy-pasteable
`--replace-existing-runs` repair command — instead of recording a success for
a run whose file bytes never landed. See
[troubleshooting.md](troubleshooting.md#n-run-file-uploads-failed-inside-the-wb-sdk)
for the failure mode (usually a storage or proxy misconfiguration on the
target instance).

The importer pins a short SDK filestream transmit interval so history rows
stream to the target in small batches during the replay loop, instead of one
final request that also carries the run-completion marker. This matters
because some servers snapshot a run's history the moment the run terminates:
history rows still in the server's asynchronous ingest queue at that moment
are permanently shadowed by the snapshot while the server's step pointer
advances anyway — a silent loss that a plain re-import cannot backfill (the
SDK's step guard drops the re-logged rows). Streaming during the replay
keeps that race down to the last seconds of trailing rows; any rows a
snapshot still shadowed surface as a `verify-runs` history mismatch,
repaired with the same `--replace-existing-runs` command. See
[troubleshooting.md](troubleshooting.md#history-rows-missing-on-a-server-that-snapshots-history-at-run-completion)
for the failure mode.

**Credentials:** target instance.

| Argument | Description |
| --- | --- |
| `bundle` | Bundle directory written by the export stage. |
| `--target TARGET` | Override the target project ref recorded in the bundle, usually `entity/project`. |
| `-n`, `--dry-run` | Preview only; do not write to W&B. Omitted means the runs are imported for real. |
| `--history-import {relog,parquet}` | `relog` (default) replays every run's history through the SDK and never contacts the native history import API. `parquet` copies runs that have a native snapshot (export with `--history-import parquet`) through the target's version-two history import API when the target reports it available within its limits, and uses relog the rest. A run whose native submission is pending in `target/native_history_imports.json` must be resumed with `parquet`; `relog` refuses it. |
| `--yes` | Confirm destructive deletion. Required with `--replace-existing-runs` unless `--dry-run`. |
| `--run-id RUN_ID` | Import only this source run id. Repeatable; omit for all runs. An ad-hoc id missing from the bundle index only warns (unlike `--run-ids-file`, where it is a hard error). |
| `--run-ids-file RUN_IDS_FILE` | Import only the run ids listed in this file (one per line; blank lines and `#` comments ignored), e.g. a partition file written by `plan-run-partitions`. Unlike `--run-id`, an id missing from the bundle index is a hard error (export that partition first). Combines with `--run-id` and `--sweep`. |
| `--replace-existing-runs` | Before importing each selected run, delete it from the target if it already exists (artifacts are retained), then import fresh under a repair id (`<source-id>-rN`): the server reserves deleted run ids, so the repair can never recreate the id it deletes. The rename is recorded in `target/mapping.json` and followed by `verify-runs` and `repair-run-states`, so the repair loop is unchanged. This is the deterministic repair for runs `verify-runs` flagged after a failed or interrupted import; scope it to the flagged ids or a partition file — except runs whose only mismatch is `config.wandb_migrate_source_created_at missing`. The flag does not skip those runs: every run in the selection (including a whole partition file) is deleted and recreated, so remove those run ids from the selection first and fix their config in place (see the provenance note above). Re-run `import-lineage` afterward if lineage was already replayed. Requires `--yes` unless `--dry-run`. |
| `--sweep SWEEP` | Import only member runs of this source sweep id. Repeatable; combines with `--run-id`. Useful after `import-sweeps --recreate` to re-import one sweep's runs without replaying the whole project. |
| `--allow-unmapped-sweeps` | Import sweep-member runs even when their target sweep has not been created by `import-sweeps` yet. Such runs are created without sweep membership and can only be attached later via the destructive `import-sweeps --recreate` cycle, so by default the import refuses and asks for `import-sweeps` to run first. |
| `--incremental-tables {replay,materialize}` | How to replay incremental tables. `replay` (default) re-logs each series as a native INCREMENTAL table so the target mirrors the source's log mode and increment-per-step structure; `materialize` flattens each series into one regular immutable table, which renders all rows in the UI without the incremental preview cap at the cost of a target log mode that differs from the source. Two source-side conditions override `replay`, each warned on stderr: a series whose increment numbering restarts (the same key re-logged from increment 0, which cannot be appended into one live table) falls back to materialization, and a series whose increment bytes are missing from the bundle cannot be rebuilt at all — neither replayed nor materialized — so it is replayed as its raw placeholder dict. Re-export the run to recover missing increment bytes. |
| `--history-import {relog,parquet}` | `relog` (default) replays every run's history through the SDK and never contacts the native history import API. `parquet` copies runs that have a native snapshot (export with `--history-import parquet`) through the target's version-two history import API when the target reports it available within its limits, and uses relog the rest. After a native job succeeds, the four separately staged bookkeeping files are uploaded; a 429 retries, while other upload failures leave the ledger resumable and skip the successful commit on retry. A commit that returns `FAILED` is reported with its error code; delete the destination run and migrate it again (`--replace-existing-runs --yes`). A run whose native submission is pending in `target/native_history_imports.json` must be resumed with `parquet`; `relog` refuses it instead of replaying it. |

**Outputs:** `target/mapping.json` in the bundle (source run id to target run
id, including repair-id renames). A scoped import merges its entries into the
mapping at write time under an advisory lock. Per-run errors are reported on
stderr and recorded in the bundle ledger; the import continues with the
remaining runs. Prints the mapping path. Exits `0` when every selected run
imported (or previewed) cleanly, `1` when any run failed — the nonzero exit
means "complete, but some runs did not land", so a chained workflow stops
instead of silently proceeding past failed runs. Runs that were pruned with
`prune-runs` are refused ("re-export this run's partition first") instead of
silently replaying an empty history.

**See also:** [`import-sweeps`](#import-sweeps) (run it first),
[`verify-runs`](#verify-runs) (the gate for convergence),
[`repair-run-states`](#repair-run-states), [`prune-runs`](#prune-runs),
[`import-lineage`](#import-lineage), [media.md](media.md) for media replay
details.

### import-artifacts

```
wandb-migrate import-artifacts [-h] [--target TARGET]
                               [--artifact-type ARTIFACT_TYPE]
                               [--artifact-ref ARTIFACT_REF]
                               [--allow-existing] [--allow-synthetic-run]
                               [--allow-ephemeral-import-run]
                               [--allow-internal-artifact-types]
                               [--replace-target-sequence] [-n] [--yes]
                               bundle
```

Imports target artifacts from the bundle, uploading only staged or
reference-backed artifact versions. Artifact importing is idempotent: refs
whose mapping entry is already applied to the same target are skipped up
front, and a target artifact that exists without a mapping entry (for example
one created by an interrupted pass) is verified against the bundle and adopted
into the mapping without re-uploading — artifact versions are immutable, so a
verified match is exactly what the import would have written. Only a content
mismatch fails. A real import also guards artifact version order, so `v3`
cannot be uploaded into an empty target collection as a wrong `v0`.

**Credentials:** target instance.

| Argument | Description |
| --- | --- |
| `bundle` | Bundle directory written by the export stage. |
| `--target TARGET` | Override the target project ref recorded in the bundle, usually `entity/project`. |
| `--artifact-type ARTIFACT_TYPE` | Artifact type to import. Repeat to include multiple types; omit for all. Naming a reserved/internal type here also puts it in scope. |
| `--artifact-ref ARTIFACT_REF` | Exact source artifact ref to import, in the form `entity/project/name:v0`. Repeatable. |
| `--allow-existing` | Re-upload even when the target artifact ref already exists (dedupes server-side). By default an existing target version is verified against the bundle and adopted into the mapping without re-uploading; only a content mismatch fails. |
| `--allow-synthetic-run` | Allow creating a synthetic target run when the source artifact's `logged_by` run is unavailable. Refused by default because synthetic logging runs can break exact parity. |
| `--allow-ephemeral-import-run` | Allow a temporary target run for no-lineage artifacts: the run is created, the artifact uploaded, then the run is deleted while retaining artifacts. |
| `--allow-internal-artifact-types` | Select reserved/internal artifact types (`run_table`, `wandb-events`, `wandb-history`, `wandb-run-incremental-table`) — skipped by default because the target server regenerates them during run replay, and default importing of them fails with "already exists" conflicts — and replay them through W&B's private InternalArtifact path. An explicit `--artifact-type` or `--artifact-ref` selection also puts them in scope. |
| `--replace-target-sequence` | Before importing, delete the matching target artifact collection once and replay from the selected `v0`. Use only to repair tombstoned or wrong-version target sequences. Requires `--yes` unless `--dry-run`. |
| `-n`, `--dry-run` | Preview only; do not write to W&B. Omitted means the artifacts are imported for real. |
| `--yes` | Confirm destructive deletion. Required with `--replace-target-sequence` unless `--dry-run`. |

**Outputs:** `target/artifact_mapping.json` in the bundle, merged across
repeated import passes and written incrementally after each successful artifact
operation. Each entry records whether it came from a real import or a dry
run, and dry-run entries never overwrite applied entries. Prints the mapping
path.

**See also:** [`export-artifacts`](#export-artifacts),
[`verify-artifacts`](#verify-artifacts), [`import-lineage`](#import-lineage).

### import-lineage

```
wandb-migrate import-lineage [-h] [--target TARGET] [-n] bundle
```

Replays per-run artifact lineage edges (used/logged artifacts) onto target
runs. Run it after `import-runs` and `import-artifacts`. It resumes each
target run and restores both edge kinds, translating source refs through the
applied entries in `target/artifact_mapping.json`: input edges via
`use_artifact` on the mapped target ref, and shared output edges — W&B
content-deduplicates identical uploads, so several source runs can list the
same version as an output while only the `logged_by` run physically created it
— by re-logging the identical bundled bytes from the non-creator runs, which
dedupes onto the imported target version instead of creating new versions.
Shared output edges therefore need artifact bytes in the bundle; a `--dry-run`
pass warns which refs are missing local bytes so you can re-run
`export-artifacts` first. Refs without an applied mapping (for example
excluded reserved types) are recorded as skipped rather than failing, and each
resumed run is re-finished with its source terminal state so lineage replay
does not flip failed/killed runs back to finished.

**Credentials:** target instance.

| Argument | Description |
| --- | --- |
| `bundle` | Bundle directory written by the export stage. |
| `--target TARGET` | Override the target project ref recorded in the bundle, usually `entity/project`. |
| `-n`, `--dry-run` | Preview only; do not write to W&B. The dry run reports which refs would be replayed and which are missing local bytes. Omitted means the edges are replayed for real. |

**Outputs:** `target/artifact_lineage.json` in the bundle (replayed and
skipped edges). Exits nonzero when any edge replay fails.

**See also:** [`verify-lineage`](#verify-lineage),
[`export-artifacts`](#export-artifacts) (stages missing bytes without
re-downloading staged ones), [`import-runs`](#import-runs) (re-run `import-lineage`
after `--replace-existing-runs` replaced a run whose lineage was already
replayed).

### import-reports

```
wandb-migrate import-reports [-h] [--target TARGET] [-n]
                             [--include-comments]
                             bundle
```

Imports target W&B Reports from the bundle. It rewrites project refs that point
at the source project (runset project objects and panel entity/project
configs; runsets pointing at third projects keep their names), then
round-trips each spec through typed report models before replaying it — the
normalization regenerates the self-describing shape a new view needs and
strips frontend view-ref objects that would dangle in a new view. The
`authors` byline is replayed as plain display names with usernames blanked,
because source usernames would produce dead or wrong profile links on the
target. Because run importing preserves source run ids, rewritten runset
selections resolve in the target — so run `import-reports` after `import-runs`
(and after `import-artifacts` when reports link artifacts); a report imported
into a project without its runs saves fine but renders empty panels.
Re-importing an applied report updates the same target view instead of
duplicating it. Report id, URL slug, name, timestamps, and view creator are
server-generated, so this surface is structural rather than exact by design.

Runset filters are copied verbatim, so a filter anchored on a server-assigned
timestamp (`createdAt`, `heartbeatAt`) keeps its source-side window while the
imported runs receive new timestamps — the imported report can then show
different runs, or none. The import warns per affected report on stderr and
records the offending keys in the mapping entry
(`time_anchored_filter_keys`); review and adjust those filters in the target
report after importing.

**Credentials:** target instance.

| Argument | Description |
| --- | --- |
| `bundle` | Bundle directory written by the export stage. |
| `--target TARGET` | Override the target project ref recorded in the bundle, usually `entity/project`. |
| `-n`, `--dry-run` | Preview only; do not write to W&B. Omitted means the reports are imported for real. |
| `--include-comments` | Also replay report comments (discussion threads) onto the target reports. Off by default. The poster of a replayed comment is necessarily the importing identity, so each body carries the original commenter's plain display name and timestamp as a prefix, and user/panel mention tokens are flattened to plain text (which also keeps the target server from emailing mentioned users). Replay is append-only and idempotent per comment: re-importing posts only source comments not yet present in the mapped target thread, so comments added on the source after the first clone land on the next export + import pass without duplicating the rest. |
| `--clear-time-filters` | Strip time-anchored runset filter clauses (`createdAt`, `heartbeatAt`, `updatedAt`) on import so migrated reports render with runs instead of empty panels; imported runs get new timestamps, so such filters would select different runs. The choice is recorded per report in the mapping, so `verify-reports` needs no matching flag. Off by default. |

**Outputs:** `target/report_mapping.json` in the bundle (source report to
target view id, and source thread to target thread id; merged across passes,
dry-run entries never overwrite applied ones). Prints the mapping path.

**See also:** [`export-reports`](#export-reports),
[`verify-reports`](#verify-reports) (pass `--include-comments` there too when
comments were imported), [`import-runs`](#import-runs).

## Verify

All verifiers share one **settle window** for backend lag: W&B materializes
replayed data asynchronously, so a verify chained right after an import can
read the target before it has caught up. Whenever the target has *less* than
the bundle expects — history rows, system events, console-log counts, summary
keys that are missing or still `None`, artifact versions missing from the
target, lineage edges, sweep state/membership — the verifier re-checks for up
to the window (default 60 seconds, in 5-second steps) before reporting a
failure. It never waits on a genuine value mismatch between two present
values, so a longer window cannot mask real drift. Configure it with `--verify-settle-seconds` (below, and on
`migrate`/`migrate-batch`) or the `WANDB_MIGRATE_VERIFY_SETTLE_SECONDS`
environment variable; the flag wins. Raise it on slow or rate-limited target
instances; a failure that persists across a re-run of the same read-only
verify command is real.

### verify-project

```
wandb-migrate verify-project [-h] [--target TARGET] [--out OUT]
                             [--concurrency CONCURRENCY]
                             [--verify-settle-seconds SECONDS]
                             [--include-comments] [--deep-media]
                             [--include-internal-keys]
                             [--include-internal-artifact-types]
                             bundle
```

Runs all present surface verifiers (`verify-runs`, `verify-artifacts`, `verify-lineage`,
`verify-reports`, `verify-sweeps`) for an already-migrated bundle against the target
project and finishes with `audit` to produce a single exact-parity verdict. When
the bundle contains a partition plan, `--concurrency N` verifies partitions
concurrently across N worker processes, then still runs one unscoped `verify-runs`
because `audit` rejects scoped reports. Unpartitioned bundles ignore extra workers
after a note.

**Credentials:** target instance (`WANDB_BASE_URL`/`WANDB_API_KEY` or `WANDB_DST_*`).

| Argument | Description |
| --- | --- |
| `bundle` | Bundle directory written by the export stage. |
| `--target TARGET` | Override the target project ref recorded in the bundle, usually `entity/project`. |
| `--out OUT` | Report output path for the audit report JSON. |
| `--concurrency CONCURRENCY` | Worker processes for partition verification when a partition plan is present. Default: 1. Unpartitioned bundles verify runs in the current process. |
| `--verify-settle-seconds SECONDS` | The settle window. Default: 60. |
| `--include-comments` | Also verify report comments (discussion threads). |
| `--history-page-size N` | Forwarded to every run-surface verify, including partition workers; see [`verify-runs`](#verify-runs). Default: 1000. |
| `--deep-media` | Content-compare table cells, Plotly figures, and batched image bytes. |
| `--include-internal-keys` | Include internal wandb summary keys in run verification. |
| `--include-internal-artifact-types` | Include internal artifact types in artifact verification. |

**Outputs:** prints per-surface verifier summaries and audit summary JSON. Exits `0` on exact parity, `1` if blockers or mismatches are found.

### verify-batch

```
wandb-migrate verify-batch [-h] [--report REPORT]
                           [--concurrency CONCURRENCY]
                           [--verify-settle-seconds SECONDS]
                           [--include-comments] [--deep-media]
                           [--include-internal-keys]
                           [--include-internal-artifact-types]
                           pairs_file
```

Runs `verify-project` sequentially for each source/target project pair listed in a pairs file, updating the batch report JSON. Pairs already recorded `ok` are skipped. `--concurrency N` sets partition worker concurrency within each project.

**Credentials:** target instance (`WANDB_BASE_URL`/`WANDB_API_KEY` or `WANDB_DST_*`).

| Argument | Description |
| --- | --- |
| `pairs_file` | Local file of project pairs, one per line. |
| `--report REPORT` | Batch report JSON path (default: `<pairs_file>.report.json`). |
| `--concurrency CONCURRENCY` | Worker processes for partition verification within each project. Default: 1. |
| `--verify-settle-seconds SECONDS` | The settle window. Default: 60. |
| `--include-comments` | Also verify report comments. |
| `--history-page-size N` | Forwarded to every run-surface verify in each project; see [`verify-runs`](#verify-runs). Default: 1000. |
| `--deep-media` | Deep media verification. |
| `--include-internal-keys` | Include internal summary keys. |
| `--include-internal-artifact-types` | Include internal artifact types. |

**Outputs:** prints each pair's verification and final batch summary JSON. Exits `0` if all pairs verify ok, `1` otherwise.

### verify-runs

```
wandb-migrate verify-runs [-h] [--target TARGET] [--out OUT]
                          [--run-id RUN_ID]
                          [--run-ids-file RUN_IDS_FILE]
                          [--include-internal-keys]
                          [--verify-settle-seconds SECONDS] [--deep-media]
                          bundle
```

Verifies target run-surface parity against the bundle: run metadata, config,
history rows including the step axis, summary, and media values compared on
stable content fields (type, digests for byte-identical files, captions,
counts, dimensions, canonical table shape, inline payloads) while ignoring
per-upload volatility such as paths and re-serialized digests. History values
compare canonically: Arrow-union cells the server returns for mixed-type
columns decode to their member value, `NaN`/`Infinity`/`-Infinity` token
spellings match real non-finite floats, and numbers compare at 15 significant
digits with integral floats matching ints (so `4863104.0` equals `4863104`);
values that differ within 15 significant digits still fail. Read-only.
Native
direct-copy runs also compare each staged bookkeeping file's size and
SHA-256; SDK-replayed runs are excluded because replay regenerates those files.
If a run's only mismatch is `config.wandb_migrate_source_created_at missing`,
**do not delete** it. Set that config field on the existing `target_id` to the
report's `expected_source_created_at`, then re-run `verify-runs`. There is no
automatic backfill. Exclude these runs from replacement selections, even when
other runs in the same partition have real data mismatches.
This is the gate for run importing: a plain re-import that verifies clean has
converged. Other persistent import mismatches can be repaired with `import-runs
--replace-existing-runs --yes` scoped to those ids. Runs pruned with `prune-runs`
degrade to a history row-count check against the bundle index. Verification
follows repair-id renames recorded in `target/mapping.json` automatically.

**Credentials:** target instance.

| Argument | Description |
| --- | --- |
| `bundle` | Bundle directory written by the export stage. |
| `--target TARGET` | Override the target project ref recorded in the bundle, usually `entity/project`. |
| `--out OUT` | Report output path. Default: `target/verification.json` in the bundle — the path `audit` reads. |
| `--run-id RUN_ID` | Verify only this source run id. Repeatable; omit for all runs. A scoped verify requires `--out` so the project-wide `target/verification.json` is not overwritten. |
| `--run-ids-file RUN_IDS_FILE` | Verify only the run ids listed in this file (one per line; blank lines and `#` comments ignored), e.g. a partition file written by `plan-run-partitions`. An id missing from the bundle index is a hard error. Requires `--out`; combines with `--run-id`. |
| `--include-internal-keys` | Also compare W&B-internal keys (keys starting with `_`). Pair with a bundle exported with the same flag. |
| `--verify-settle-seconds SECONDS` | The settle window (see the [Verify](#verify) intro). Default: 60. |
| `--history-page-size N` | History rows per TARGET read while verifying. Reading a deep run's history back costs the target a dataset rebuild per page, exactly like export-side reads, so fewer, larger pages verify deep runs much faster. Default: 1000. |
| `--deep-media` | Download target media files and deep-compare content the placeholder check cannot cover: table cells (float-rounded), Plotly figure JSON, and batched image bytes. Requires a bundle exported with `--media all`. See [media.md](media.md). |

**Outputs:** a verification report JSON (summary printed to stdout). A scoped
verify's summary carries `scoped: true` and `runs_selected`; pruned runs are
listed under `payload_pruned_runs`/`payload_pruned_run_ids`. Exit `0` when
every selected run verifies, `1` on any mismatch.

**See also:** [`import-runs`](#import-runs) (`--replace-existing-runs` is the
repair for flagged runs), [`prune-runs`](#prune-runs) (consumes these reports
as proof), [`audit`](#audit).

### verify-artifacts

```
wandb-migrate verify-artifacts [-h] [--target TARGET] [--out OUT]
                               [--artifact-type ARTIFACT_TYPE]
                               [--exclude-artifact-type EXCLUDE_ARTIFACT_TYPE]
                               [--artifact-ref ARTIFACT_REF]
                               [--include-internal-artifact-types]
                               [--verify-settle-seconds SECONDS]
                               bundle
```

Verifies target artifact parity against the bundle, comparing target artifact
metadata and manifest entries. Read-only. It also emits per-type counts and
blocker counts for reserved artifact types, missing local bytes, missing
`logged_by` lineage, missing target refs, and target mismatches. For
reserved/internal artifact families, verification compares exact manifest
entries instead of the server-level artifact digest, because W&B can report a
server digest that differs from the manifest-derived content digest after
private replay. Note that `wandb-run-incremental-table` versions can never
verify byte-exactly even when opted in: increment entry names embed a
wall-clock timestamp, so target increment files and digests always differ
from the source's.

A **scoped** verify — one narrowed by `--artifact-type`, `--exclude-artifact-type`,
or `--artifact-ref` — **requires `--out`**, the same rule `verify-runs` applies to
`--run-id` / `--run-ids-file`. The default path is the project-wide report `audit`
reads as its gate, and a narrowed pass proves nothing about the artifacts it did not
look at; letting it overwrite that file would turn a one-artifact `ok` into an
apparent full-parity verdict. Scoped reports are additionally stamped
`summary.scoped: true`, and `audit` refuses to accept a stamped report as
project-wide evidence.

**Credentials:** target instance.

| Argument | Description |
| --- | --- |
| `bundle` | Bundle directory written by the export stage. |
| `--target TARGET` | Override the target project ref recorded in the bundle, usually `entity/project`. |
| `--out OUT` | Report output path. Default: `target/artifact_verification.json` in the bundle — the path `audit` reads. Required when the pass is scoped. |
| `--artifact-type ARTIFACT_TYPE` | Artifact type to verify. Repeat to include multiple types; omit for all. Naming a reserved/internal type also opts it in. |
| `--exclude-artifact-type EXCLUDE_ARTIFACT_TYPE` | Artifact type to exclude from verification. Repeatable. |
| `--artifact-ref ARTIFACT_REF` | Exact source artifact ref to verify, in the form `entity/project/name:v0`. Repeatable. |
| `--include-internal-artifact-types` | Also verify reserved/internal artifact types (`run_table`, `wandb-events`, `wandb-history`, `wandb-run-incremental-table`). Excluded by default; an explicit `--artifact-type` or `--artifact-ref` selection also opts them in. |
| `--verify-settle-seconds SECONDS` | The settle window (see the [Verify](#verify) intro); artifacts missing from the target are re-checked for up to this long. Default: 60. |

**Outputs:** a verification report JSON (summary printed to stdout). Exit `0`
on parity, `1` on any mismatch or blocker.

**See also:** [`export-artifacts`](#export-artifacts),
[`import-artifacts`](#import-artifacts), [`audit`](#audit).

### verify-lineage

```
wandb-migrate verify-lineage [-h] [--target TARGET] [--out OUT]
                             [--verify-settle-seconds SECONDS]
                             bundle
```

Verifies replayed artifact lineage edges against the target project: every
mapped input and output edge recorded by `import-lineage` must exist on the
corresponding target run. Read-only.

**Credentials:** target instance.

| Argument | Description |
| --- | --- |
| `bundle` | Bundle directory written by the export stage. |
| `--target TARGET` | Override the target project ref recorded in the bundle, usually `entity/project`. |
| `--out OUT` | Report output path. Default: `target/artifact_lineage_verification.json` in the bundle — the path `audit` reads when present. |
| `--verify-settle-seconds SECONDS` | The settle window (see the [Verify](#verify) intro); runs with missing edges are re-checked for up to this long. Default: 60. |

**Outputs:** a lineage verification report JSON (summary printed to stdout).
Exit `0` on parity, `1` on any missing edge.

**See also:** [`import-lineage`](#import-lineage), [`audit`](#audit).

### verify-reports

```
wandb-migrate verify-reports [-h] [--target TARGET] [--out OUT]
                             [--include-comments] [--no-strict]
                             bundle
```

Verifies target W&B Report parity against the bundle. It runs the expected
side through the same ref rewrite and typed normalization as `import-reports`
before comparing display name, description, and the spec block-by-block, and
it normalizes known-cosmetic differences (such as the two encodings of an
empty runset filter) instead of failing on them. Read-only. This surface is
structural rather than exact by design: report id, URL slug, name,
timestamps, and view creator are server-generated.

Reports whose runset filters anchor on server-assigned timestamps
(`createdAt`, `heartbeatAt`) are surfaced informationally — per report under
`time_anchored_filter_keys` and in the summary under
`reports_with_time_anchored_filters` — and never fail verification: the
filter values compare equal on both sides, but imported runs receive new
timestamps, so such a filter can select different runs (or none) on the
target. Review and adjust those filters in the target reports.

**Credentials:** target instance.

| Argument | Description |
| --- | --- |
| `bundle` | Bundle directory written by the export stage. |
| `--target TARGET` | Override the target project ref recorded in the bundle, usually `entity/project`. |
| `--out OUT` | Report output path. Default: `target/report_verification.json` in the bundle — the path `audit` reads when present. |
| `--include-comments` | Also compare replayed report comments against the bundle. Use when the bundle was imported with `import-reports --include-comments`. Off by default. |
| `--no-strict` | Disable strict verification checks. When strict is active (the default), every view ref in the target spec must point at the target view itself (a leaked source ref is a dangling pointer that hangs the report page) and internal ids on project refs pointing at the target project must resolve against the target instance (an unresolved or stale runset project id is the "saves fine but renders empty panels" state). Strict mode exists to catch exactly those two render-breaking failure modes, so only disable it deliberately. |

**Outputs:** a report verification JSON (summary printed to stdout). Exit `0`
on parity, `1` on any mismatch.

**See also:** [`import-reports`](#import-reports),
[`export-reports`](#export-reports), [`audit`](#audit).

### verify-sweeps

```
wandb-migrate verify-sweeps [-h] [--target TARGET] [--out OUT]
                            [--verify-settle-seconds SECONDS]
                            bundle
```

Verifies target sweep parity against the bundle: config, state, display name
(when the source set one — the fallback title is the sweep id, which cannot
match), and run membership, counting native members and prior runs together
and following the run mapping (a member re-imported under a `-rN` repair id
counts as its mapped target run). Read-only. Like reports, this surface is
structural rather than exact: the sweep's short id, URL, creator, and
timestamps are server-generated.

Right after an import, a sweep can read back mid-settle — state still
`PENDING`/`RUNNING` while the finalization write propagates, or member runs
missing from the lagging runs listing. Sweeps whose every mismatch is
transient-shaped like that are re-checked for up to the settle window (the
same allowance `verify-runs` gives its target reads; see the
[Verify](#verify) intro) before being reported; real drift — config or
display-name differences, extra members, a missing target sweep — is never
retried and fails immediately.

**Credentials:** target instance.

| Argument | Description |
| --- | --- |
| `bundle` | Bundle directory written by the export stage. |
| `--target TARGET` | Override the target project ref recorded in the bundle, usually `entity/project`. |
| `--out OUT` | Report output path. Default: `target/sweep_verification.json` in the bundle — the path `audit` reads when present. |
| `--verify-settle-seconds SECONDS` | The settle window (see the [Verify](#verify) intro). Default: 60. |

**Outputs:** a sweep verification report JSON (summary printed to stdout).
Exit `0` on parity, `1` on any mismatch. Each failing sweep's record carries
diagnostics: `missing_run_details` says, per missing member, whether the run
exists in the target at all (`exists_in_target: true` means it is attached to
nothing and only the `import-sweeps --recreate --yes` cycle can attach it;
`false` means it is not imported yet — run `import-runs`), and
`prior_member_run_ids` lists members attached as prior runs, which count as
membership here but are hidden by default in the sweep workspace.

**See also:** [`import-sweeps`](#import-sweeps),
[`export-sweeps`](#export-sweeps), [`audit`](#audit).

## Repair

### repair-run-states

```
wandb-migrate repair-run-states [-h] [--target TARGET] [--out OUT] [-n]
                                bundle
```

Repairs replayable terminal run states in an already-imported target project.
It currently repairs source runs whose terminal state was `killed` by resuming
the same target run id and finishing with the W&B SDK exit code that maps to
`killed`. A fresh `import-runs` uses the same exit-code path for killed source
runs, so this command is mainly for targets imported before that path existed
or for runs whose state drifted. It follows repair-id renames recorded in
`target/mapping.json` automatically.

**Credentials:** target instance.

| Argument | Description |
| --- | --- |
| `bundle` | Bundle directory written by the export stage. |
| `--target TARGET` | Override the target project ref recorded in the bundle, usually `entity/project`. |
| `--out OUT` | Report output path. Default: `target/run_state_repair.json` in the bundle. |
| `-n`, `--dry-run` | Preview only; do not write to W&B. Omitted means the states are repaired for real. |

**Outputs:** a repair report JSON (summary printed to stdout). Exits nonzero
if any selected repair does not settle into the expected state.

**See also:** [`import-runs`](#import-runs), [`verify-runs`](#verify-runs).

### prune-runs

```
wandb-migrate prune-runs [-h] [-n] [--run-id RUN_ID]
                         [--run-ids-file RUN_IDS_FILE]
                         [--verification-report VERIFICATION_REPORT]
                         [--force]
                         bundle
```

Reclaims disk space after runs have landed and verified. It deletes each
selected run's heavy exported payloads — `history.jsonl`,
`wandb-events.jsonl`, `console_logs.jsonl`, the downloaded media bytes under
`files/`, and `bookkeeping_files/` — while keeping `metadata.json` and the
per-run manifests,
which is all that the later metadata-only stages (`import-lineage`,
`verify-lineage`, `repair-run-states`, `audit`) need. Never `rm -rf` run
directories by hand: an index record without its `metadata.json` fails those
stages per-run. Pruning requires proof the runs landed, via
`--verification-report` or `--force`.

Reports must match the current verification contract as well as the bundle
and target mapping. Reports written before source-date checking cannot
authorize pruning; re-run `verify-runs` with the current version first.

Deleting is the default; `-n` / `--dry-run` previews the same pass. The proof
requirement is enforced identically during a dry run — a preview that would be
refused for lack of a verification report (or `--force`) fails the same way —
so a dry run is a faithful rehearsal of the real invocation.

**A selection is mandatory: there is no prune-everything mode.** Pass
`--run-ids-file` and/or `--run-id`; with neither, the command refuses before
reading the bundle index and exits `1` with

```
wandb-migrate: prune-runs requires an explicit selection: pass --run-ids-file (e.g. a finished partition file) and/or --run-id
```

The rule holds under `--dry-run` and `--force` alike: neither a preview nor a
forced prune can stand in for naming the runs.

**Credentials:** none (local-only).

| Argument | Description |
| --- | --- |
| `bundle` | Bundle directory written by the export stage. |
| `-n`, `--dry-run` | Preview only; do not delete bundle payloads. The same runs are selected and the same bytes are measured, but nothing is deleted, index records are not marked `payload_pruned`, and the report carries `"dry_run": true`. |
| `--run-id RUN_ID` | Prune only this run id. Repeatable; combines with `--run-ids-file`. Required unless `--run-ids-file` is given — the two together are the only way to select runs, and an empty selection is an error rather than "prune everything". |
| `--run-ids-file RUN_IDS_FILE` | Prune the run ids listed in this file (one per line; blank lines and `#` comments ignored), e.g. a finished partition file. An id missing from the bundle index is a hard error. Required unless `--run-id` is given. |
| `--verification-report VERIFICATION_REPORT` | A run-verification report (the `verify-runs --out` JSON) proving the selected runs landed; every selected id must be `ok` in one of the given reports. Repeatable. Required unless `--force`, including under `--dry-run`. |
| `--force` | Prune without proof of a passing verify. The payloads are only recoverable by re-exporting the partition from the source. |

**Outputs:** deletes payloads in place and marks the pruned index records
`payload_pruned`, which changes exactly two behaviors: `verify-runs` degrades
those runs to a history row-count check against the index record, and a real
`import-runs` refuses them ("re-export this run's partition first") instead of
silently replaying an empty history. A scoped re-export of the
partition rebuilds the payloads and clears the mark. Under `--dry-run` nothing
is deleted and no index record is marked; the report lists the same runs and
freed bytes with `"dry_run": true`. Prints a summary; exit `0` on success.

**See also:** [`verify-runs`](#verify-runs) (produces the proof reports),
[`export-runs`](#export-runs) (restores pruned payloads),
[partitioned-migration.md](partitioned-migration.md).

## Gate

### audit

```
wandb-migrate audit [-h] [--run-report RUN_REPORT]
                    [--artifact-report ARTIFACT_REPORT]
                    [--lineage-report LINEAGE_REPORT]
                    [--reports-report REPORTS_REPORT]
                    [--sweeps-report SWEEPS_REPORT] [--out OUT]
                    bundle
```

Combines the run, artifact, artifact-lineage, report, and sweep verifier
reports into a single exact-parity verdict — the final gate of the pipeline.
Each surface is optional and consumed when its report is present, so a bundle
that only migrated one surface audits cleanly. It exits `0` only when every
present report proves parity; otherwise it writes the unresolved blocker
categories, classifies each as `pipeline_actionable` (fixable by re-running or
extending a pipeline stage) or `server_enforced` (the target server generates
or forbids the value, so exact parity is impossible — see
[limitations.md](limitations.md)), and exits `1`.

**Credentials:** none (local-only).

| Argument | Description |
| --- | --- |
| `bundle` | Bundle directory written by the export stage. |
| `--run-report RUN_REPORT` | Run verifier report. Defaults to `bundle/target/verification.json` when present. |
| `--artifact-report ARTIFACT_REPORT` | Artifact verifier report. Defaults to `bundle/target/artifact_verification.json` when present. |
| `--lineage-report LINEAGE_REPORT` | Artifact lineage verifier report. Defaults to `bundle/target/artifact_lineage_verification.json` when present. |
| `--reports-report REPORTS_REPORT` | Report verifier report. Defaults to `bundle/target/report_verification.json` when present. |
| `--sweeps-report SWEEPS_REPORT` | Sweep verifier report. Defaults to `bundle/target/sweep_verification.json` when present. |
| `--out OUT` | Write the full audit JSON (verdict, blockers, classifications) to this path. The summary is printed to stdout either way. |

**Outputs:** the audit verdict (summary printed to stdout; full JSON to
`--out` when given). Exit `0` only when every present report proves parity,
`1` otherwise. Note that the defaults are the project-wide report paths: a
partition-scoped `verify-runs` writes to an explicit `--out` precisely so it
never overwrites `target/verification.json`, so run an unscoped `verify-runs`
(or pass `--run-report` explicitly) before auditing a partitioned migration.

**See also:** [`verify-runs`](#verify-runs),
[`verify-artifacts`](#verify-artifacts), [`verify-lineage`](#verify-lineage),
[`verify-reports`](#verify-reports), [`verify-sweeps`](#verify-sweeps),
[limitations.md](limitations.md).

## Utilities

### replay-system-events

```
wandb-migrate replay-system-events [-h] [--source SOURCE]
                                   [--events-file EVENTS_FILE]
                                   --dest DEST
                                   [--dest-run-id DEST_RUN_ID]
                                   [--dest-run-name DEST_RUN_NAME]
                                   [--batch-size BATCH_SIZE]
                                   [--no-verify] [--live]
                                   [--skip-create-dest] [--exitcode EXITCODE]
```

Replays exact source system-metrics rows onto a single destination run via
the filestream API. `import-runs` already does this for every run in a bundle;
this utility is for surgical, single-run replays — for example onto a run that
was created outside the pipeline. Specify exactly one input: `--source` (a
live download) or `--events-file` (a local export). Passing both, or neither,
exits `1` with `specify exactly one of --source or --events-file`.

```bash
# From a bundled export (works across instances):
uv run wandb-migrate replay-system-events \
  --events-file .wandb-migrate/bundles/src-project/runs/abc123/wandb-events.jsonl \
  --dest tgt-entity/tgt-project --dest-run-id abc123

# Or, when the source run lives on the destination instance, replace
# --events-file with --source src-entity/src-project/abc123 (never both).
```

**Credentials:** the environment credentials point at the destination
instance. `--source` downloads with those same credentials, so it only works
when the source run is on the same instance; to replay across instances,
export on the source instance first (`export-runs` writes
`wandb-events.jsonl` per run) and replay from the local file with
`--events-file`.

| Argument | Description |
| --- | --- |
| `--source SOURCE` | Source run as `entity/project/run_id` (downloads the live events store). Mutually exclusive with `--events-file`; exactly one is required. |
| `--events-file EVENTS_FILE` | Local `wandb-events.jsonl` (byte-exact lines; skips the API download), e.g. `runs/<id>/wandb-events.jsonl` from a bundle. |
| `--dest DEST` | Destination project as `entity/project`. Required. |
| `--dest-run-id DEST_RUN_ID` | Destination run id (resumed if it exists). |
| `--dest-run-name DEST_RUN_NAME` | Display name for a new destination run. |
| `--batch-size BATCH_SIZE` | Rows per filestream upload batch. Default: 200. |
| `--no-verify` | Skip the post-upload count check. |
| `--live` | Upload while the destination run session is still open, instead of after it finishes. |
| `--skip-create-dest` | Assume the destination run already exists; requires `--dest-run-id`. |
| `--exitcode N` | Exit code of the closing completion (1 failed, 255 killed, 0 finished). Default: with `--skip-create-dest`, preserve the destination run's current state; otherwise 0. |

**Outputs:** prints a JSON result including the destination run and upload
counts; verifies the uploaded row count after the replay unless `--no-verify`
is passed. Exit `0` on success.

**See also:** [`replay-console-logs`](#replay-console-logs),
[`export-runs`](#export-runs) (`--system-events all` captures the input
file), [`import-runs`](#import-runs).

### replay-console-logs

```
wandb-migrate replay-console-logs [-h] [--source SOURCE]
                                  [--logs-file LOGS_FILE] --dest DEST
                                  [--dest-run-id DEST_RUN_ID]
                                  [--dest-run-name DEST_RUN_NAME]
                                  [--batch-size BATCH_SIZE]
                                  [--no-verify] [--live]
                                  [--skip-create-dest] [--exitcode EXITCODE]
```

Replays exact source console-log rows onto a single destination run via the
filestream API. Like `replay-system-events`, this is a surgical single-run
utility; `import-runs` already replays console logs for every run in a bundle.
Specify exactly one input: `--source` (a live download) or `--logs-file` (a
local export). Passing both, or neither, exits `1` with `specify exactly one
of --source or --logs-file`.

```bash
# From a bundled export (works across instances):
uv run wandb-migrate replay-console-logs \
  --logs-file .wandb-migrate/bundles/src-project/runs/abc123/console_logs.jsonl \
  --dest tgt-entity/tgt-project --dest-run-id abc123

# Or, when the source run lives on the destination instance, replace
# --logs-file with --source src-entity/src-project/abc123 (never both).
```

**Credentials:** the environment credentials point at the destination
instance. `--source` downloads with those same credentials, so it only works
when the source run is on the same instance; to replay across instances,
export on the source instance first (`export-runs` writes
`console_logs.jsonl` per run) and replay from the local file with
`--logs-file`.

| Argument | Description |
| --- | --- |
| `--source SOURCE` | Source run as `entity/project/run_id` (downloads via the logLines GraphQL query). Mutually exclusive with `--logs-file`; exactly one is required. |
| `--logs-file LOGS_FILE` | Local `console_logs.jsonl` exported by wandb-migrate (skips the API download), e.g. `runs/<id>/console_logs.jsonl` from a bundle. |
| `--dest DEST` | Destination project as `entity/project`. Required. |
| `--dest-run-id DEST_RUN_ID` | Destination run id (resumed if it exists). |
| `--dest-run-name DEST_RUN_NAME` | Display name for a new destination run. |
| `--batch-size BATCH_SIZE` | Rows per filestream upload batch. Default: 1000. |
| `--no-verify` | Skip the post-upload count check. |
| `--live` | Upload while the destination run session is still open, instead of after it finishes. |
| `--skip-create-dest` | Assume the destination run already exists; requires `--dest-run-id`. |
| `--exitcode N` | Exit code of the closing completion (1 failed, 255 killed, 0 finished). Default: with `--skip-create-dest`, preserve the destination run's current state; otherwise 0. |

**Outputs:** prints a JSON result including the destination run and upload
counts; verifies the uploaded row count after the replay unless `--no-verify`
is passed. Exit `0` on success.

**See also:** [`replay-system-events`](#replay-system-events),
[`export-runs`](#export-runs) (`--console-logs all` captures the input file),
[`import-runs`](#import-runs).
