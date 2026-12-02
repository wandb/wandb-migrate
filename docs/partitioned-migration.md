# Partitioned migration

A project with too many runs to move in one pass can be migrated partition by partition: freeze the source project's runs into fixed-size partition files once, then run the export/import/verify pipeline against one partition at a time (or several concurrently). This page covers the partition plan, how the scoped stages behave, safe concurrency, rerun and repair semantics, and reclaiming disk space as partitions land. The one-step [`migrate --partition-size N`](commands.md#migrate) command automates this whole loop (including plan freezing, optional per-partition verify reports when `--verify` is passed, optional worker-process concurrency, and pruning); the commands below remain the building blocks for manual and repair work.

Partitioning applies to the run surface (`export-runs`, `import-runs`, `verify-runs`). The other surfaces — artifacts, lineage, reports, sweeps — are not partitioned and run once, in the standard stage order described in [commands.md](commands.md). If the project contains sweeps, run `import-sweeps` before importing any partition, so sweep-member runs are created as native sweep members.

Credentials follow the usual rule: server-facing commands read `WANDB_BASE_URL` and `WANDB_API_KEY` from the environment and fail fast when either is unset.

| Command | Credentials |
| --- | --- |
| `plan-run-partitions` | Source instance |
| `export-runs` | Source instance |
| `import-runs`, `verify-runs` | Target instance |
| `prune-runs` | None (local-only) |

## When to partition

Partition when a single unscoped `export-runs` / `import-runs` / `verify-runs` pass over the whole project is impractical: too many runs to export in one sitting, too much disk to hold every run's history and media at once, or a migration you want to land and check in increments. Partitioning turns "the project migrated" into a sequence of auditable statements — "partition N exported, imported, verified" — and lets you reclaim the local disk for each partition as soon as it has verifiably landed.

For small projects, skip this page and run the unscoped pipeline.

## Freezing the plan: `plan-run-partitions`

```bash
uv run wandb-migrate plan-run-partitions src-entity/src-project \
  --partition-size 200 \
  --out .wandb-migrate/bundles/src-project/run_partitions
```

`plan-run-partitions` enumerates the source project once — a listing query only, no history, media, or file downloads — orders the runs deterministically by `(created_at, id)`, and freezes them into:

- `partition_001.txt`, `partition_002.txt`, ... — fixed-size partition files, one run id per line. Blank lines and `#` comments are ignored wherever these files are consumed.
- `partitions.json` — a manifest recording the source project, run order and filters, partition size and count, total runs, each partition's first/last run id and creation timestamp, and a digest of its exact ordered run IDs.

`--run-filter-json` lets you plan over a filtered subset of the project using W&B Public API run filters. `--run-order` only changes the server listing traversal and is recorded in the manifest; partition membership and order always come from the deterministic `(created_at, id)` sort. The default traversal is `+name` (the unique run id), which prevents cursor pages from overlapping when many runs share a timestamp. If a custom non-unique order returns duplicate ids or fewer unique ids than the server's advertised total, planning fails before writing partition files.

**The plan is a contract.** Every later stage operates on exactly the frozen set, which is what makes per-partition progress meaningful. Regenerate a plan only into a fresh `--out` directory, and never mid-migration: source runs added or deleted since planning would silently change partition membership, so a regenerated `partition_003.txt` may no longer contain the runs you already exported, imported, or verified under that name. A rerun must use the same `--run-filter-json` value recorded in the plan; changing the requested subset requires a fresh bundle.

On every reuse, `migrate` validates the manifest, filenames, counts, digests, and duplicate membership before starting a worker, then carries the validated IDs in memory through export, import, and verify. Plans created by an older release are sealed once with digests after their current contents pass the other checks. A read-only legacy plan can still run from that validated in-memory snapshot, but it cannot be sealed for future reruns. Because the old format did not record a digest, either compatibility path cannot prove what the file contained when it was originally created.

## Scoped stages: `--run-ids-file` and `--run-id`

`export-runs`, `import-runs`, and `verify-runs` all accept `--run-ids-file` (typically a partition file) and repeatable `--run-id` for ad-hoc scoping; the two combine. Scoped behavior differs from unscoped in exactly the ways partitioning needs, and nowhere else — unscoped invocations keep their full-project behavior, including the complete index rebuild on export.

**Scoped `export-runs`** pushes the selected run ids to the server as a filter (it never lists the whole project), traverses the filtered set by unique run id (`+name`), re-exports each selected run from a clean per-run directory, and *merges* its records into the existing `runs/index.jsonl` and `manifest.json` under an advisory file lock instead of rebuilding them. Every requested id must be present in the filtered listing before payload export begins; persistent duplicate pages or a deleted/inaccessible requested run fail the command without changing the existing bundle. Top-level manifest counters are re-derived from the merged index, and per-pass statistics land under the manifest's `last_export` key.

**Scoped `import-runs`** merges its entries into `target/mapping.json` at write time, so partition passes never clobber each other's mappings. An id from `--run-ids-file` that is missing from the bundle index is a hard error ("export that partition first"), because a partition file names runs that are supposed to be in the bundle; an ad-hoc `--run-id` that matches nothing only warns.

**Scoped `verify-runs`** requires an explicit `--out` so a partition report can never overwrite the project-wide `target/verification.json` that `audit` reads by default. The same hard-error/warning split applies: a `--run-ids-file` id missing from the bundle index fails, an unmatched `--run-id` warns. A scoped report's summary carries `scoped: true` and `runs_selected`, so a partition report is never mistaken for a project-wide one.

```bash
# Source-instance credentials.
uv run wandb-migrate export-runs src-entity/src-project tgt-entity/tgt-project \
  --out .wandb-migrate/bundles/src-project \
  --run-ids-file .wandb-migrate/bundles/src-project/run_partitions/partition_001.txt

# Target-instance credentials.
uv run wandb-migrate import-runs .wandb-migrate/bundles/src-project \
  --run-ids-file .wandb-migrate/bundles/src-project/run_partitions/partition_001.txt
uv run wandb-migrate verify-runs .wandb-migrate/bundles/src-project \
  --run-ids-file .wandb-migrate/bundles/src-project/run_partitions/partition_001.txt \
  --out .wandb-migrate/bundles/src-project/target/verification_p001.json
```

`import-runs` writes to the target by default. Add `--dry-run` (short form `-n`) to preview the same scoped pass without writing — worth doing once on the first partition to confirm the scoping and the target ref before the migration starts moving data.

## Running partitions concurrently

Partitions may run concurrently from your own script: one export/import/verify pipeline per partition, launched as separate processes. Each process carries its own environment, so per-process `WANDB_BASE_URL`/`WANDB_API_KEY` give each stage the right instance's credentials in a cross-instance migration.

The shared bundle files — the runs index, the manifest, and `target/mapping.json` — are written with locked read-merge-write and atomic replace, and the append-only ledgers with single-write appends, so parallel partition passes cannot lose each other's records.

With `migrate --concurrency N`, workers pull from one shared queue instead of receiving fixed shares up front. That matters when some runs contain much more history or media than others: a worker that finishes early immediately takes the next partition. A fatal export or import failure stops new assignments, but partitions already in flight are allowed to finish so their completed work remains resumable. A `verify-runs` failure is recorded and remaining partitions keep running; `migrate` still exits before the shared surface stages if any partition failed.

Rules for safe concurrency:

- Keep the three stages **sequential within a partition**: export, then import, then verify.
- Never run the **same partition's** pipeline twice at once.
- Never run an **unscoped** `export-runs` or `verify-runs` — or another surface's export into the same bundle — concurrently with partitioned passes. An unscoped export rebuilds the whole index; an unscoped verify writes the project-wide report.
- Keep the bundle on a **local filesystem**. The locks are advisory `flock`s, which are unreliable on NFS.

The practical concurrency ceiling is the W&B backend and the migration host's memory, not local CPU. Start with 2–4 concurrent partitions and increase only if both keep up. If a worker is killed with `SIGKILL`, `migrate` reports a possible out-of-memory termination and advises retrying with lower `--concurrency`.

Server pressure is handled separately from host memory. A 429, 502, 503, or 504 makes the affected worker stop issuing more requests. For a 429, the migrator also explains that an operator who controls the affected W&B instance may restore throughput faster by raising its rate limit. The scheduler still honors `Retry-After` when present, otherwise uses bounded exponential backoff, and temporarily lowers the active worker limit. After two healthy server-contacting partitions it raises the limit one worker at a time. Export and verify can be retried automatically because they are read-only or safely replace local output. Import is deliberately not retried automatically after an uncertain response: the target may already have accepted part of the write, so replaying it blindly could duplicate data. Retry decisions are recorded in `ledgers/runs/retry.jsonl`. One request-level exception sits inside a run's import: the post-finish system-metrics and console-log replay resends a single filestream post after a 429 (a rate-limit rejection, so nothing landed), at the same offset, honoring `Retry-After` and using a per-post retry budget from `WANDB_MIGRATE_FILESTREAM_RETRY_SECONDS` (default 300 seconds; `0` disables retries); any 5xx, including 503, still fails the run. The budget controls whether another attempt starts, not a strict total deadline: an in-flight request may finish after it, subject to connection/read inactivity timeouts.

## Reruns, retries, and repair

### Re-running `export-runs`

Re-running a partition's export is always safe: the selected runs are refreshed from scratch and every other record is untouched. A selected run whose re-export *fails* is removed from the bundle — its local directory was already discarded for the refresh, so its index record is dropped rather than left pointing at missing files — and it is listed in the manifest's `failed_runs`. Importing or verifying that partition then fails with "export that partition first" until a re-export of the run succeeds. This is deliberate: a partition is either fully exported or explicitly not. Under `migrate --partition-size`, that partition halts at its `export-runs` stage rather than at the following `import-runs`, and the repair printed is a scoped re-export of the failed ids — never `--replace-existing-runs`, which deletes target runs and cannot recover a source read. Transient source-read timeouts are the usual cause; see [source-read tuning](commands.md#source-read-tuning) for the deadline and retry budget that prevent them.

### Re-running `verify-runs`

Always safe. All `verify-*` commands are read-only against the target.

### Re-running `import-runs`

Safe for runs that never landed on the target. For a run that already landed — fully or partially — a plain re-import *usually converges* rather than duplicating: history rows at already-landed steps are dropped by the SDK's monotonic-step guard on resume, and the system-events and console-log replays push the same lines at the same filestream offsets, which the offset-addressed backend treats as an overwrite. None of that is contractual, though — the step guard is client-side SDK behavior, and same-offset double-replay semantics are protocol-implied rather than guaranteed on every server version. Treat `verify-runs` as the gate: a plain rerun that verifies clean has converged; for runs it flags, use the repair loop below.

The SDK emits one warning per row its step guard refuses, which on a large re-import would bury the progress output under thousands of identical lines. `import-runs` suppresses those specific lines and reports the count once per run instead:

```
wandb-migrate:   run 3o8oirv2: 412 history row(s) already present on the target, dropped by the SDK step guard (expected on re-import)
```

That line is informational, not an error — a large count simply means the run had already largely landed. Every other W&B warning is passed through untouched.

### The incremental-table guard

One partial-import case is guarded up front instead of being left to verify. A writing `import-runs` **refuses** to re-import a run whose bundled history contains incremental tables when the target run exists with *partially* landed history (target last step below the bundle's max step) — resuming such a run would break the increment chain, because later increments reference session-local predecessors the step guard dropped. The refusal is recorded as a per-run error whose message includes a copy-pasteable single-run repair command:

```bash
wandb-migrate import-runs <bundle> [--target <ref>] --run-id <id> --replace-existing-runs --yes
```

(Run it with the usual `uv run` prefix. The `--target` flag appears only when you imported with `--target`, carrying the same ref. `--yes` is part of the command because `--replace-existing-runs` deletes the target run.)

and the pass continues with the remaining runs (and finishes with exit `1`, as it does whenever any selected run failed to import). The check is free for non-incremental runs (a local placeholder scan, no network) and costs one target query per incremental-table run; fresh imports, targets with no landed rows, and fully landed targets proceed as before. The check fails *closed*: a target query that errors for any reason other than "run not found" fails that run's import (recorded per-run, retryable by re-running the import) instead of silently skipping the guard.

### The standard repair loop: `--replace-existing-runs`

First inspect each failed row's `mismatches`. If the only mismatch is
`config.wandb_migrate_source_created_at missing`, **do not delete** that run.
Set that config field on the existing `target_id` to the report's
`expected_source_created_at`, then re-run `verify-runs`; there is no automatic
backfill. Exclude those metadata-only runs from any replacement selection.

For other persistent mismatches after a failed or interrupted import:

1. `verify-runs` fails for some runs in the partition.
2. `import-runs --replace-existing-runs --yes`, scoped with `--run-id` to runs with other mismatches. Use `--run-ids-file` only if every selected run needs replacement.
3. Re-verify the partition.

```bash
uv run wandb-migrate import-runs .wandb-migrate/bundles/src-project \
  --replace-existing-runs --yes \
  --run-id <failed-id-1> --run-id <failed-id-2>
```

`--replace-existing-runs` deletes target runs, so a real repair pass requires `--yes`; without it the command exits 2 before touching the target. Under `--dry-run` no confirmation is needed — drop `--yes` and keep `--replace-existing-runs` to see exactly which target runs the repair would delete and re-create. Scope the repair to the flagged ids; never run it unscoped over runs that already verified clean.

`--replace-existing-runs` deletes each selected run from the target if it already exists (artifacts are retained), then imports it fresh **under a repair id** — `<source-id>-r1`, `-r2`, ... on repeated repairs. The rename is unavoidable: the W&B server reserves deleted run ids for the undelete window, so a repair can never recreate the id it just deleted; attempting to would leave `wandb.init` silently retrying a 409 conflict until it times out. The rename is recorded per run as `target_id` in `target/mapping.json`, and `verify-runs` and `repair-run-states` follow it automatically, so the loop above needs no extra bookkeeping.

The replacement is journaled before deletion: `target/mapping.json` records both the old target ID and the chosen repair ID first. If the process stops after deletion or during replay, the next plain import continues that same repair ID instead of creating another run. Errors that happened before any target write are labeled separately and do not receive destructive delete-and-replace guidance.

If `import-lineage` had already replayed artifact lineage onto a run you replace, re-run `import-lineage` afterward — the replaced run is a new target run and needs its edges replayed again.

## Reclaiming disk: `prune-runs`

`prune-runs` is the supported way to reclaim local disk after a partition has landed. It deletes each selected run's heavy exported payloads — `history.jsonl`, `wandb-events.jsonl`, `console_logs.jsonl`, and the downloaded media bytes under `files/` — while keeping `metadata.json` and the per-run manifests, which is everything the later metadata-only stages (`import-lineage`, `verify-lineage`, `repair-run-states`, `audit`) need. Never `rm -rf` run directories by hand: an index record without its `metadata.json` fails those stages per-run.

Pruning requires proof the runs landed. Pass `--verification-report` (repeatable) with matching `verify-runs --out` report(s) in which **every selected id is `ok`**, has no recorded mismatch, and still names the current exported record and mapped target run ID. Re-exporting a run or replacing it under a repair ID makes an older report stale and it is rejected, as are reports for another source/target, malformed reports, and contradictory counts. `--force` overrides this gate, after which the payloads are only recoverable by re-exporting the partition from the source.

Proofs also include the verification contract revision. Reports written before
source-date checking cannot authorize pruning or skip a partition's verification.
Re-run `verify-runs` with the current version to create a fresh report.

```bash
uv run wandb-migrate prune-runs .wandb-migrate/bundles/src-project \
  --run-ids-file .wandb-migrate/bundles/src-project/run_partitions/partition_001.txt \
  --verification-report .wandb-migrate/bundles/src-project/target/verification_p001.json
```

`prune-runs` deletes by default. To preview a prune, add `--dry-run` (short form `-n`):

```bash
uv run wandb-migrate prune-runs .wandb-migrate/bundles/src-project --dry-run \
  --run-ids-file .wandb-migrate/bundles/src-project/run_partitions/partition_001.txt \
  --verification-report .wandb-migrate/bundles/src-project/target/verification_p001.json
```

A dry run selects the same runs and measures the same bytes, but deletes no payloads and marks no index records `payload_pruned`; its report carries `"dry_run": true` alongside the same `pruned_runs` / `pruned_run_ids` / `freed_bytes` keys describing what *would* be pruned. The proof requirement is enforced identically during a dry run: a selection without `--verification-report` (or `--force`), or one whose ids are not all `ok` in the given reports, fails the same way instead of previewing. A dry run is therefore a faithful rehearsal — if it succeeds, the same command without `--dry-run` prunes exactly that set.

Pruned index records are marked `payload_pruned`, which changes exactly two behaviors:

- `verify-runs` degrades those runs to a history *row-count* check against the index record (the report summary gains `payload_pruned_runs` and `payload_pruned_run_ids`); content, events, logs, and deep media are no longer re-comparable. Prune only after every verify pass you still need has run.
- A writing `import-runs` refuses those runs ("run payload was pruned from the bundle (prune-runs); re-export this run's partition before re-importing it") instead of silently replaying an empty history.

A scoped re-export of the partition rebuilds the payloads and clears the mark.

`prune-runs` is local-only and needs no credentials.

## Worked example

End to end for a plan plus its first partition, with the credential phases marked:

```bash
# ---- Source-instance credentials ----
export WANDB_BASE_URL=https://api.wandb.ai
export WANDB_API_KEY="$SOURCE_KEY"

# Freeze the plan once for the whole migration (200 runs per partition).
uv run wandb-migrate plan-run-partitions src-entity/src-project \
  --partition-size 200 \
  --out .wandb-migrate/bundles/src-project/run_partitions

# Export partition 1 into the bundle.
uv run wandb-migrate export-runs src-entity/src-project tgt-entity/tgt-project \
  --out .wandb-migrate/bundles/src-project \
  --run-ids-file .wandb-migrate/bundles/src-project/run_partitions/partition_001.txt

# ---- Target-instance credentials ----
export WANDB_BASE_URL=https://your-instance.wandb.io
export WANDB_API_KEY="$TARGET_KEY"

# Import partition 1. The first pass writes; preview it once with --dry-run
# before the first partition of a migration.
uv run wandb-migrate import-runs .wandb-migrate/bundles/src-project --dry-run \
  --run-ids-file .wandb-migrate/bundles/src-project/run_partitions/partition_001.txt
uv run wandb-migrate import-runs .wandb-migrate/bundles/src-project \
  --run-ids-file .wandb-migrate/bundles/src-project/run_partitions/partition_001.txt

# Verify partition 1 (scoped verify requires an explicit --out).
uv run wandb-migrate verify-runs .wandb-migrate/bundles/src-project \
  --run-ids-file .wandb-migrate/bundles/src-project/run_partitions/partition_001.txt \
  --out .wandb-migrate/bundles/src-project/target/verification_p001.json

# ---- No credentials needed ----
# Reclaim disk for the landed partition, gated on the passing verify report.
uv run wandb-migrate prune-runs .wandb-migrate/bundles/src-project \
  --run-ids-file .wandb-migrate/bundles/src-project/run_partitions/partition_001.txt \
  --verification-report .wandb-migrate/bundles/src-project/target/verification_p001.json
```

Repeat the export/import/verify/prune block for each remaining partition (sequentially or concurrently, within the rules above). Once every partition has landed, continue with the remaining surfaces and the final verification stages in the standard order — see [commands.md](commands.md). If anything fails along the way, [troubleshooting.md](troubleshooting.md) covers the common failure modes.
