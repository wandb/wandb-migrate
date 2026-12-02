# Troubleshooting

This guide is symptom-first: find the error text or behavior you are seeing, then apply the fix. Error messages are quoted verbatim from the tool so you can search this page for the exact string. Most per-run and per-artifact errors are also recorded in the bundle's ledgers and mapping files — see [Where reports and ledgers live](#where-reports-and-ledgers-live) at the end.

Command reference: [commands.md](commands.md). Partitioned workflows: [partitioned-migration.md](partitioned-migration.md). Known unsupported surfaces: [limitations.md](limitations.md).

## Command-line contract

### "error: unrecognized arguments: --apply"

```
wandb-migrate: error: unrecognized arguments: --apply
```

printed under the top-level usage line, exit status 2.

**Cause:** `--apply` no longer exists. The six commands that used to need it — `import-runs`, `import-artifacts`, `import-lineage`, `import-reports`, `import-sweeps`, and `repair-run-states` — now **write by default**, so there is no flag to opt into writing. Older runbooks and copy-pasted commands still carrying `--apply` fail during argument parsing, before the bundle is opened or the target is contacted.

**Fix:** drop the flag. To get the old preview behavior, pass `--dry-run` (short form `-n`) instead:

```bash
# target credentials
uv run wandb-migrate import-runs ./bundle --dry-run   # preview only; writes nothing
uv run wandb-migrate import-runs ./bundle             # writes to the target
```

`--dry-run` is available on all six of those commands and on `prune-runs`. The `verify-*` commands and `audit` never write to the target and have no such flag.

A first-time migration into an unfamiliar target is still worth previewing: run each import stage once with `--dry-run`, read the summary, then re-run it without the flag. That is advice, not the default — an import with no flags writes.

### "Re-run with --dry-run to preview, or add --yes to proceed"

```
wandb-migrate: --replace-existing-runs deletes the selected target runs and re-creates them under repair ids. Re-run with --dry-run to preview, or add --yes to proceed.
```

```
wandb-migrate: --replace-target-sequence deletes the target artifact collection and replays it from the selected v0. Re-run with --dry-run to preview, or add --yes to proceed.
```

```
wandb-migrate: --recreate deletes the mapped target sweeps and their member runs. Re-run with --dry-run to preview, or add --yes to proceed.
```

**Cause:** four repair flags delete data on the target, and because their commands now write by default, a real run with one of them requires explicit confirmation. The check runs before any work happens and exits 2 without touching the target or the bundle:

| Flag | Command | What it deletes on the target |
| --- | --- | --- |
| `--replace-existing-runs` | `import-runs` | the selected target runs (their artifacts are retained), then re-creates them under repair ids (`<source-id>-rN`) |
| `--replace-target-sequence` | `import-artifacts` | the matching target artifact collection, then replays it from the selected `v0` |
| `--recreate` | `import-sweeps` | each mapped target sweep **and its member runs**, so a following `import-runs` recreates them as native members |

**Fix:** rehearse with `--dry-run`, then confirm with `--yes`:

```bash
# target credentials
uv run wandb-migrate import-runs ./bundle --run-id abc123 --replace-existing-runs --dry-run
uv run wandb-migrate import-runs ./bundle --run-id abc123 --replace-existing-runs --yes
```

`--yes` is only needed for a real run: a dry run deletes nothing, so it is never required there (passing both is harmless). On these four commands `--yes` without one of the destructive flags is accepted and changes nothing — but the other commands reject it outright, so do not carry it into invocations that delete nothing. `repair-run-states` has no `--yes`: it mutates run states rather than deleting anything.

## Credentials

### "WANDB_BASE_URL and WANDB_API_KEY must be set"

```
wandb-migrate: WANDB_BASE_URL and WANDB_API_KEY must be set in the environment before running this command, for example:
  export WANDB_BASE_URL=https://api.wandb.ai
  export WANDB_API_KEY=<your-api-key>
```

(Only the missing variable is named when just one is unset.)

**Cause:** every server-facing command reads its credentials from the `WANDB_BASE_URL` and `WANDB_API_KEY` environment variables and fails fast, before contacting any endpoint, when either is unset. Credentials are intentionally not CLI flags: the W&B SDK captures `sys.argv` into `wandb-metadata.json` and uploads it, so an `--api-key` flag would leak the key in plain text on every imported run.

**Fix:** export both variables, pointed at the correct instance for the stage you are running:

- **Source credentials** — `inventory`, `plan-run-partitions`, `export-runs`, `export-artifacts`, `export-reports`, `export-sweeps`.
- **Target credentials** — every `import-*` command, every `verify-*` command, and `repair-run-states`.
- **No credentials needed** — `plan`, `audit`, and `prune-runs` are local-only.
- `replay-system-events` / `replay-console-logs` use the environment credentials for `--source` downloads and for writing to `--dest`. To replay across instances, export on the source instance first and replay from the local file with `--events-file` / `--logs-file`.

```bash
# export stages
export WANDB_BASE_URL=https://api.wandb.ai
export WANDB_API_KEY="$SOURCE_KEY"

# import/verify stages
export WANDB_BASE_URL=https://your-instance.example.com
export WANDB_API_KEY="$TARGET_KEY"
```

## Target entity and project

### "entity ... is missing or not accessible on the target instance"

```
entity 'team-name' is missing or not accessible on the target instance with these credentials; entities cannot be created by importing — on a multi-tenant instance the name may already be owned by another user or team, so use an entity you are a member of, create the team on the target server, or check WANDB_BASE_URL / WANDB_API_KEY, then rerun
```

**Cause:** every writing import performs a shared target precheck before touching any surface. A missing target *entity* (team or user) is a hard early failure because entities can only be created on the target server itself — in the UI or by an instance admin, never by the SDK. The server reports a missing entity and an inaccessible entity the same way, so wrong credentials produce this error too. The message can carry a suffix like `(server returned HTTP 404 for the target precheck)`: some servers — notably multi-tenant SaaS, where an entity name may exist but belong to someone else — reject the precheck at the HTTP level (401/403/404) instead of reporting a null entity, and the precheck translates those statuses into this error rather than leaking a raw `404 Client Error ... /graphql`.

**Fix:** use a target entity you are a member of, create the team on the target instance, or fix `WANDB_BASE_URL` / `WANDB_API_KEY` to point at the instance and identity you intended, then rerun the import command. On multi-tenant SaaS the team namespace is global — if the name is taken by someone else, pick a different target entity.

Note two related behaviors that are *not* errors:

- A missing target *project* is created automatically up front. You will see `wandb-migrate: created missing target project entity/project` on stderr.
- `--dry-run` skips the precheck entirely, so a wrong entity does not surface in a preview — it surfaces on the first real run.

### "does not exist and could not be created"

```
target project 'tgt-entity/tgt-project' does not exist and could not be created (server returned: HTTP 403 Forbidden). Ensure that the project is created or your credentials have permission to create projects under entity 'tgt-entity', then rerun this command.
```

**Cause:** the target entity exists, the project does not, and the precheck's `upsertModel` call to create it was rejected with a permission-shaped failure (HTTP 401/403/404, or a GraphQL permission error).

**Fix:** ensure that the project is created on the target first (for example, manually via the target web UI) or that your API key credentials have sufficient permissions to create projects under that entity, then rerun. Genuine network failures and 5xx responses are not translated into this error; they surface raw and are retryable.

## Partition and bundle state

### "export that partition first"

```
run ids from --run-ids-file are missing from the bundle index (export that partition first): abc123, def456
```

**Cause:** `import-runs`, `verify-runs`, and `prune-runs` treat ids from `--run-ids-file` as a frozen partition contract: any id missing from the bundle's run index is a hard error rather than a silent skip. This happens when the partition was never exported into this bundle, or when a run's re-export *failed* — a failed re-export removes the run's index record (its local files were already discarded for the refresh) and records the id in the manifest's `failed_runs`.

**Fix:** re-run the scoped export for that partition with source credentials, then retry the import or verify:

```bash
# source credentials
uv run wandb-migrate export-runs src-entity/src-project tgt-entity/tgt-project \
  --out ./bundle --run-ids-file ./bundle/run_partitions/partition_003.txt
```

Re-running a partition's export is always safe: selected runs are refreshed from scratch and merged into the index; other records are untouched.

### The existing partition plan is rejected before workers start

**Cause:** a partition file no longer matches its manifest, contains a duplicate run, maps to the same report name as another file, or has unsafe/malformed metadata. Continuing would make the tool's claim that a fixed batch was migrated unreliable.

**Fix:** do not edit or regenerate a plan inside an active bundle. If the source set or `--run-filter-json` intentionally changed, start a fresh bundle and plan. An older plan without digests is accepted only after its current contents pass the other checks, then it is sealed with digests for future reruns. If the legacy bundle is read-only, the current run uses the validated in-memory snapshot and warns that it could not add the future-rerun seal.

### "source did not return requested run ids"

```
source did not return 2 requested run id(s): abc123, def456. No run payloads were exported
```

**Cause:** a scoped `export-runs` treats every explicit id as an exact contract. The source listing no longer returned one or more ids from the partition file, usually because a run was deleted, became inaccessible, or no longer matches the plan's source filter. The command fails before changing the existing bundle, so a partial partition cannot be mistaken for a successful export.

**Fix:** first retry with the same frozen partition and source credentials in case the listing was transient. If the ids remain unavailable, restore source access or resolve the source-side deletion. Do not regenerate partitions into the existing migration; if the source set intentionally changed, create a fresh partition plan and bundle.

### Source reads time out mid-response during `export-runs`

Per-run export failures in `ledgers/runs/error.jsonl`, and a `skipped N unreadable run(s)` line on stderr:

```
net/http: request canceled (Client.Timeout or context cancellation while reading body)
context deadline exceeded (Client.Timeout or context cancellation while reading body)
context deadline exceeded
```

**Cause:** not an unreadable run, despite the wording of the summary line — a read that the source was still answering when a deadline expired. Run history is fetched page by page, and each page makes the source rebuild that run's entire history dataset, so wide or long runs cost tens of seconds per request and concurrent partition workers multiply that load. The first two messages are the client giving up mid-response (the deadline in `WANDB_HTTP_TIMEOUT`, which the SDK also parses with `int()`, so it must be a whole number); the bare third one is the source's own 55-second GraphQL limit. Under `migrate`, a run left out this way drops its bundle index record, and the pipeline halts at `export-runs` rather than importing an incomplete partition.

**Fix:** raise the two knobs and re-export the failed ids — a scoped export merges into the existing index and leaves already-exported runs alone.

```bash
uv run wandb-migrate export-runs src-entity/src-project tgt-entity/tgt-project \
  --out "$BUNDLE" --source-http-timeout 50 --export-retry-seconds 900 \
  --run-ids-file "$BUNDLE/run_partitions/partition_001.txt"
```

The defaults (50-second deadline, 600-second retry budget) already cover ordinary slowness; raise `--export-retry-seconds` when failures persist and the source is simply loaded. Counter-intuitively, *raising* `--history-page-size` usually helps rather than lowering it: each page pays the same full dataset rebuild whatever its size, so fewer, larger pages mean less total source work — as long as one request still finishes inside the source's 55-second limit. Lowering `--concurrency` also reduces the load several workers place on the same source. If the messages are instead `samples N exceeds project limit of M`, the project caps history samples server-side: set `--history-page-size` at or below that limit, which is not retryable and fails immediately by design.

### "run payload was pruned from the bundle"

Importing a pruned run fails per-run with:

```
run payload was pruned from the bundle (prune-runs); re-export this run's partition before re-importing it
```

`verify-runs` degrades instead of failing:

```
wandb-migrate:   run abc123 payload was pruned from the bundle: history compared by row count only (re-export the partition for full content verification)
```

and the verify summary gains `payload_pruned_runs` / `payload_pruned_run_ids`.

**Cause:** `prune-runs` deleted this run's exported history/events/logs/media payloads to reclaim disk, keeping only metadata (enough for `import-lineage`, `verify-lineage`, and `repair-run-states`). Replaying a pruned run would create an empty target run that looks like a successful import, so the import refuses; verify can only check history row counts against the index record.

**Fix:** a scoped re-export of the partition rebuilds the payloads and clears the `payload_pruned` mark:

```bash
# source credentials
uv run wandb-migrate export-runs src-entity/src-project tgt-entity/tgt-project \
  --out ./bundle --run-ids-file ./bundle/run_partitions/partition_003.txt
```

**Preventing it:** `prune-runs` deletes by default, so check the selection before committing to it with `--dry-run` (short form `-n`):

```bash
uv run wandb-migrate prune-runs ./bundle --dry-run \
  --run-ids-file ./bundle/run_partitions/partition_003.txt \
  --verification-report ./bundle/target/verification_p003.json
```

```
wandb-migrate: dry run: would prune payloads of 200 run(s), freeing 4821.6 MiB (nothing deleted; re-run without --dry-run to prune)
```

The dry run is a faithful rehearsal: the same selection is resolved and the same bytes are measured, and the `--verification-report` / `--force` proof requirement is enforced identically — a preview that would be refused for lack of proof raises the same error instead of previewing. What it does *not* do is delete payloads or mark index records `payload_pruned`; its report carries `"dry_run": true`.

### "target run ... is partially imported ... incremental tables"

```
target run abc123 is partially imported (target last history step 41 < bundle max step 120) and its bundled history contains incremental tables, whose replay cannot resume across import sessions; re-import just this run with:
  wandb-migrate import-runs ./bundle --run-id abc123 --replace-existing-runs --yes
```

**Cause:** an earlier import of this run was interrupted, and its history contains incremental tables. Incremental-table replay rebuilds each series from step 0 and assumes a fresh target run; resuming a partially landed run would drop the already-landed increments and leave a broken increment chain. The import refuses up front, records the error per-run, and continues with the remaining runs.

**Fix:** run the exact command printed in the error. It is copy-pasteable as emitted — the shape is

```bash
wandb-migrate import-runs <bundle> [--target <ref>] --run-id <id> --replace-existing-runs --yes
```

with the bundle path you passed, your `--target` override if you used one, and the flagged run id filled in. It deletes the partial target run and re-imports it fresh under a repair id; `--yes` is part of the printed command because the repair deletes. To see the scope before running it, add `--dry-run` to the printed command — a dry run deletes nothing, so the `--yes` it already carries has no effect there.

A related fail-closed variant appears when the guard's target query itself errors:

```
could not check target run abc123 for partially landed history before replaying its incremental tables (...); re-run import-runs to retry, or re-import deterministically with:
  wandb-migrate import-runs ./bundle --run-id abc123 --replace-existing-runs --yes
```

Re-run `import-runs` to retry the check, or use the printed `--replace-existing-runs` command to bypass it deterministically.

### "N run-file upload(s) failed inside the W&B SDK"

```
wandb-migrate:   run abc123 failed to import: ValueError: 2 run-file upload(s) failed inside the W&B SDK, so the target run is missing those file bytes: media/images/step_0.png: file transfer: upload: failed to upload: status: 405 Method Not Allowed ... (full records: wandb/run-.../logs/debug-internal.log). A rejected upload usually means a storage or proxy misconfiguration on the target instance; fix that first, then re-import this run deterministically with:
  wandb-migrate import-runs ./bundle --run-id abc123 --replace-existing-runs --yes
```

**Cause:** the W&B server accepted the run but rejected some of its file
uploads (media bytes, `wandb-summary.json`, ...). The SDK gives the importing
process no programmatic signal for this — uploads run inside the wandb-core
service process, `run.finish()` returns normally whether they landed or not,
and its exit statistics count a failed upload exactly like a successful one —
so `import-runs` scans the run's own `debug-internal.log` (where wandb-core
records one ERROR per failed upload task) and fails the run's import instead
of recording a success entry for a run whose bytes never landed. A rejected
upload with a 4xx/5xx status usually means the target instance's file-storage
endpoint or proxy is misconfigured (for example a signed upload URL whose PUT
the storage layer refuses); it is not fixed by retrying the import.

**Fix:** resolve the upload rejection on the target instance first (the
status line and response body in the message say what the server answered;
the referenced `debug-internal.log` has the full records including the upload
URLs). Then run the printed `--replace-existing-runs` command — it deletes
the incomplete target run and re-imports it fresh under a repair id, which
re-uploads every file. Confirm with `verify-runs --deep-media`, which
content-compares the media bytes the plain placeholder check cannot see.

## Run verification and repair

### verify-runs reports failed runs

```
wandb-migrate:   run abc123 failed verification: ...
```

and the summary shows `runs_failed` > 0 with the ids in `failed_run_ids` (the command exits 1).

**Cause:** typically a failed or interrupted import. A plain re-run of `import-runs` usually converges for runs that partially landed, but it is not guaranteed to; treat verify as the gate.

**Fix — the standard repair loop:** inspect each failed row's `mismatches`
first. If the only mismatch is `config.wandb_migrate_source_created_at missing`,
**do not delete** that run. Set that config field on the existing `target_id`
to the report's `expected_source_created_at`, then re-run `verify-runs`.
There is no automatic backfill. Exclude those metadata-only runs from the
replacement selection. For other persistent import mismatches, re-import
only the affected runs with `--replace-existing-runs`, then re-verify:

```bash
# target credentials
uv run wandb-migrate import-runs ./bundle --run-id abc123 --run-id def456 --replace-existing-runs --yes
uv run wandb-migrate verify-runs ./bundle --run-id abc123 --run-id def456 --out ./bundle/target/verification_repair.json
```

`--replace-existing-runs` deletes target runs, so a real run of it requires `--yes`; without the flag the command exits 2 and does nothing. To confirm the scope first, run the same import with `--dry-run` instead of `--yes`. Never run `--replace-existing-runs` unscoped over runs that verified clean.

What `--replace-existing-runs` does: it deletes each selected run from the target if it exists (artifacts are retained), then imports it fresh under a **repair id** (`<source-id>-r1`, `-r2`, ... on repeated repairs). You will see:

```
wandb-migrate:   re-importing abc123 as abc123-r1 (deleted run ids are reserved server-side and cannot be recreated)
```

The rename is deliberate: W&B reserves deleted run ids server-side during the undelete window, so the repair can never recreate the id it just deleted — attempting to would leave `wandb.init` silently retrying a 409 until its timeout. The rename is recorded as `target_id` in `target/mapping.json`, and `verify-runs` and `repair-run-states` follow it automatically, so the repair loop is otherwise unchanged.

**If artifact lineage had already been replayed** onto a replaced run, re-run `import-lineage` afterward. If you skip it, a later `import-lineage` can fail with:

```
target rejected run id abc123: deleted run ids are reserved server-side and cannot be recreated; if this run was replaced, re-run `import-runs --replace-existing-runs --yes` for it so the mapping records its repair id, then re-run import-lineage
```

which means the mapping does not yet record the run's repair id — run the commands the message names, in that order.

### "wandb.init timed out for run id ..."

```
wandb.init timed out for run id abc123 (RuntimeError: Run initialization has timed out after 300.0 sec.). If this run id was ever deleted on the target, deleted run ids are reserved server-side and init retries silently until the timeout — re-import the run with --replace-existing-runs --yes to land it under a fresh repair id. Otherwise check WANDB_BASE_URL connectivity and re-run import-runs.
```

**Cause:** most W&B servers reject a tombstoned (previously deleted) run id with an explicit "previously created and deleted" error, which the importer maps to an actionable message immediately. Some deployments instead answer in a way the SDK retries silently until its init timeout — the timeout is then the only symptom, so the importer attaches the likely cause and the repair to it. Runs deleted by wandb-migrate's own tooling (`--replace-existing-runs`, `import-sweeps --recreate`) never hit this: their deletions are recorded in the mapping and re-imports land under repair ids automatically. This error therefore usually means the run was deleted on the target outside the tool — by hand in the UI, or by an earlier migration attempt with a different bundle.

**Fix:** if the run id was ever deleted on the target, re-import it under a repair id: `import-runs --run-id <id> --replace-existing-runs --yes`. If it was never deleted, the timeout is a genuine connectivity or server problem — check `WANDB_BASE_URL` and re-run `import-runs` (re-running is safe; the failed run was recorded as a per-run error, not a success).

### Killed source runs show the wrong state on the target

**Symptom:** a source run whose terminal state was `killed` shows up on the target as `finished` (or another wrong state); `verify-runs` flags the state mismatch.

**Fix:** `repair-run-states`. It scans the bundle for source runs whose state is `killed`, resumes each mapped target run (following repair ids automatically), and re-finishes it with the W&B SDK exit code that maps to `killed`:

```bash
# target credentials
uv run wandb-migrate repair-run-states ./bundle --dry-run  # reports what it would repair
uv run wandb-migrate repair-run-states ./bundle            # writes
```

`repair-run-states` writes by default; `--dry-run` (`-n`) is the preview. It has no `--yes`, because it re-finishes existing target runs rather than deleting anything.

Progress and result lines look like:

```
wandb-migrate: scanning bundle for killed source runs to repair in tgt-entity/tgt-project (writing) ...
wandb-migrate: repairing run state: abc123 (state poll can take up to a minute) ...
wandb-migrate: run-state repair complete (3 killed run(s) checked, 2 repaired, 1 already killed, 0 failed)
```

The label on the first line is the mode: `(writing)` on a real pass, `(dry-run)` under `--dry-run` / `-n`.

It writes a report to `target/run_state_repair.json` (or `--out`) and exits nonzero if any selected repair does not settle into the expected state. A per-run message of the form `bundle metadata unreadable (...); re-export this run's partition and re-run repair-run-states` means the run's bundle files were deleted by hand — re-export that partition first (this is why bundle run dirs should never be removed manually; use `prune-runs`).

## Sweeps

### Sweep workspace looks empty; member runs hidden

**Symptom:** the target sweep exists but its workspace shows no runs by default. During importing you saw:

```
wandb-migrate:   3 member run(s) already exist in tgt-entity/tgt-project; attaching as prior runs (hidden by default in the sweep workspace). For native membership, re-import with `import-sweeps --recreate --yes` then `import-runs`.
```

A second pass over an existing sweep reports the same condition per sweep:

```
wandb-migrate:   sweep tgt-sweep-id: 3 member run(s) exist in the target but cannot be attached to an existing sweep (abc123, def456, ghi789). Re-import natively with `import-sweeps --recreate --yes` then `import-runs`.
```

**Cause:** runs were imported *before* their sweeps. The W&B server only honors run-to-sweep membership at run creation, so runs that already exist can only attach as *prior runs* — a separate sweep edge the sweep workspace hides from the default view. An existing run can never be converted to a native member.

**Fix — the re-creation cycle** (destructive: it deletes the mapped target sweeps and their member runs, then recreates everything):

```bash
# target credentials
uv run wandb-migrate import-sweeps ./bundle --recreate --yes  # scope with --sweep-id to repair one sweep
uv run wandb-migrate import-runs ./bundle                     # recreates the runs as native sweep members
uv run wandb-migrate import-sweeps ./bundle                   # second pass: finalizes sweep states
```

`--recreate` deletes the mapped target sweeps *and* their member runs, so a real run of it requires `--yes`; without it the command exits 2 before deleting anything. Rehearse the scope first with `uv run wandb-migrate import-sweeps ./bundle --recreate --dry-run`.

The recreated member runs land under `-rN` repair ids (`abc123` becomes `abc123-r1`), not their original ids: the server reserves deleted run ids, so `--recreate` records each deletion in `target/mapping.json` and the following `import-runs` mints a fresh repair id per deleted run instead of hanging on the tombstoned one. You will see one line per run:

```
wandb-migrate:   run abc123 was deleted by import-sweeps --recreate; importing as abc123-r1 (deleted run ids are reserved server-side and cannot be recreated)
```

The rename is followed automatically by `verify-runs`, `verify-sweeps`, and `repair-run-states`. If artifact lineage had already been replayed onto the deleted member runs, re-run `import-lineage` afterward.

To avoid this entirely, keep the canonical stage order: `import-sweeps` runs before `import-runs`. Importing member runs before their sweeps is refused up front:

```
2 source sweep(s) have no applied target sweep yet: sweep1, sweep2. Importing their member runs now would create them without sweep membership, which is only repairable by the destructive `import-sweeps --recreate --yes` + `import-runs` cycle. Run `import-sweeps` first (after `export-sweeps` if the bundle has no sweep surface), or pass --allow-unmapped-sweeps to import these runs without sweep membership.
```

### verify-sweeps: sweep state stuck at PENDING

**Symptom:** `verify-sweeps` reports `state: expected 'FINISHED', got 'PENDING'` (or similar).

Before reporting this, the verifier already waited: sweeps whose only mismatches are transient-shaped — state still `PENDING`/`RUNNING`, or members missing with none extra — are re-checked for up to a minute, so plain backend propagation lag right after an import does not reach the report. A persisting `PENDING` means the finalization actually has not happened.

**Cause:** a freshly imported sweep is created `PENDING` and only moves to the source's terminal state once every expected member run is attached. The first `import-sweeps` pass told you so:

```
wandb-migrate: some member runs are not in the target yet; run `import-runs` to create them as native sweep members, then `import-sweeps` again to finalize sweep states
```

**Fix:** run the second `import-sweeps` pass after `import-runs` completes. This second pass is part of the canonical full-clone order.

When membership is the mismatch, the failing sweep's record in the verification report carries `missing_run_details`: `exists_in_target: false` means the run is not imported yet (run `import-runs`), `true` means the run is in the target but attached to nothing — only the `--recreate` cycle above can attach it. `prior_member_run_ids` lists members that verification counts but the sweep workspace hides (prior runs).

To confirm which state a sweep is in, read its entry in `target/sweep_mapping.json`. The creating pass records `"status": "imported-awaiting-runs"` while member runs are still missing (`"imported"` when they were all attached at creation); the second pass rewrites it to `unchanged` (finalized), `awaiting-runs` (members still missing from the target), or `needs-recreate` (members exist but can only attach as prior runs — the `--recreate` cycle above).

### Sweep title differs on the target

**Cause (by design):** a sweep's title falls back to `displayName` → config name → sweep id. The sweep id leg is server-generated and can never match across instances, so `verify-sweeps` compares display names only when the source sweep has an explicit one. A source sweep titled by its own id showing a different id-title on the target is expected and is not reported as a mismatch.

## Artifacts and lineage

### "target artifact exists but does not match bundle"

```
target artifact exists but does not match bundle: tgt-entity/tgt-project/run-abc123-history:v0
```

**Cause (most common):** reserved/internal artifact families (`run_table`, `wandb-events`, `wandb-history`, `wandb-run-incremental-table`) were force-included in the import. The target server *regenerates* these during run replay, so importing them collides with the server-generated versions. They are excluded by default across `export-artifacts`, `import-artifacts`, and `verify-artifacts` for exactly this reason — note that naming one of these types with `--artifact-type`, or an exact version with `--artifact-ref`, also opts it in. `wandb-run-incremental-table` versions can never verify byte-exactly even when opted in: increment entry names embed a wall-clock timestamp.

**Fix:** leave the internal families excluded (the default) and let run replay regenerate them. If you explicitly selected an internal type without the import opt-in you will instead see:

```
artifact type 'wandb-history' is reserved/internal; rerun with --allow-internal-artifact-types to replay it through W&B's private InternalArtifact path
```

For an ordinary (non-internal) artifact, this error means the existing target version's content genuinely differs from the bundle — see the wrong-version repair below.

### import-lineage warns about missing local bytes

```
wandb-migrate: 4 shared output edge artifact(s) have no local bytes (src-entity/src-project/model:v2, ...); re-run `wandb-migrate export-artifacts` into this bundle first (it stages missing bytes without re-downloading staged ones) or their lineage replay will fail
```

**Cause:** shared output edges (several source runs listing the same artifact version as an output) are replayed by re-logging the identical bundled bytes, which dedupe server-side onto the imported target version. That requires the artifact bytes in the bundle; a descriptor-only export (`--artifact-download none`) or an incomplete one does not have them. The same root cause makes `import-artifacts` fail with:

```
src-entity/src-project/model:v2 has file-backed entry 'weights.pt' without local bytes; rerun artifact export with --artifact-download all
```

**Fix:** re-run `export-artifacts` into the same bundle with source credentials. Export reruns are resumable and digest-checked: bytes already staged are reused, not re-downloaded, so this stages only what is missing:

```bash
# source credentials
uv run wandb-migrate export-artifacts src-entity/src-project tgt-entity/tgt-project --out ./bundle
```

Then re-run `import-lineage`. To confirm the warning is gone before writing, run it once with `--dry-run` and then again without the flag.

### "cannot import ... before previous source artifact versions are imported"

```
cannot import src-entity/src-project/model:v3 before previous source artifact versions are imported: src-entity/src-project/model:v1 is not on the target
```

**Cause:** an earlier SOURCE version of the same collection has not landed on
the target yet — usually it failed earlier in the same pass (look for its own
`artifact import error` line). Target versions are numbered consecutively, so
importing `v3` first would give it the slot `v1` should have; the importer
refuses instead. Where a version landed is read from the target itself (the
applied mapping, or the target version with the same content digest), never
guessed from version numbers.

**Fix:** fix the earlier version's own error, then re-run the same
`import-artifacts` (or `migrate`) command — it is idempotent and lands the
versions in order. Do **not** reach for `--replace-target-sequence` for this
error: it deletes a healthy target collection and cannot fix an earlier
version that fails to import.

### "earlier source version(s) failed to export"

**Cause:** `export-artifacts --skip-errors` recorded an earlier version of the
collection as failed (`manifest.json` `failed_artifact_exports`). Importing
later versions now would number them into its slot on the target.

**Fix:** re-export the failed version (`export-artifacts ... --artifact-ref
<ref>`), then re-run the import.

### Repairing a tombstoned or wrong-version target collection

Only when the target collection itself is wrong (versions deleted on the
target, or content that does not match the bundle), repair it explicitly with
`--replace-target-sequence`, which deletes the target collection once and
replays it from the collection's first bundle version:

```bash
# target credentials
uv run wandb-migrate import-artifacts ./bundle --replace-target-sequence --yes
```

`--replace-target-sequence` deletes the target collection, so a real run of it
requires `--yes`; without it the command exits 2 before deleting anything.
Swap `--yes` for `--dry-run` to preview the repair first. The selection must
include the collection's first bundle version (which is `v0` only when the
source never deleted its oldest versions), or the repair refuses. The mapping
entries of the deleted collection are invalidated, so nothing counts as landed
until the replay re-imports it.

### "does not expose a source logged_by run"

```
src-entity/src-project/dataset:v0 does not expose a source logged_by run; refusing to create a synthetic or ephemeral target run
```

**Cause:** every W&B artifact must be logged by a run, and this artifact's source logging run is unavailable (deleted, or an internal artifact with no lineage). Importing it would require fabricating a target run, which is refused by default because it can break exact parity.

**Fix:** for no-lineage artifacts, pass `--allow-ephemeral-import-run`, which creates a temporary target run, uploads the artifact, then deletes the run while retaining the artifact:

```bash
# target credentials
uv run wandb-migrate import-artifacts ./bundle --allow-ephemeral-import-run
```

The ephemeral run is created under a generated id, tagged `wandb-migrate-ephemeral-artifact-import`, and deleted as soon as the artifact lands; the artifact is retained and its `target/artifact_mapping.json` entry records `"status": "imported-ephemeral-run"`. The alternative, `--allow-synthetic-run`, instead logs such artifacts from a persistent target run with the id `wandb-migrate-artifact-import`, which stays in the project afterward — prefer the ephemeral run unless you want that run to remain.

## Reports

### Imported report renders empty panels

**Cause:** the report was imported into a project whose runs are not there yet. Rewritten runset selections resolve by run id, and run importing preserves source run ids — so a report imported before its runs saves fine but renders empty panels. This is why the canonical order runs `import-reports` after `import-runs` (and after `import-artifacts` when reports link artifacts).

**Fix:** import the runs (and artifacts, if linked), then re-run `import-reports`. Re-importing an applied report updates the same target view instead of duplicating it.

### Report comments missing on the target

**Cause:** comment replay is opt-in. `export-reports` always captures each report's discussion threads in the bundle, but `import-reports` only re-posts them when given `--include-comments`, and `verify-reports` only compares them when given `--include-comments`.

**Fix:**

```bash
# target credentials
uv run wandb-migrate import-reports ./bundle --include-comments
uv run wandb-migrate verify-reports ./bundle --include-comments
```

Replayed comments are posted by the importing identity with the original commenter's plain name and timestamp prefixed to each body; replay is append-only and idempotent per comment.

### Report shows different runs (or none) after importing

**Symptom:** the imported report verifies clean but displays a different run set than the source report — often no runs at all. During importing you saw:

```
wandb-migrate:   warning: report 'Weekly training summary' filters runs on time-anchored key(s) createdAt; imported runs receive new server-assigned timestamps, so these filters may select different runs (or none) on the target — review the filter in the target report
```

**Cause:** the report's runset filters anchor on server-assigned timestamps (`createdAt`, `heartbeatAt`). Filter values are copied verbatim — there is no timestamp mapping that could restore their meaning — but imported runs are *created at import time*, so a source-side date window matches different runs (usually none) on the target. The specs still compare equal, which is why `verify-reports` passes: it surfaces the condition informationally instead, per report under `time_anchored_filter_keys` and in the summary under `reports_with_time_anchored_filters`.

**Fix:** open the report on the target and adjust the filter by hand — widen or drop the date window, or replace it with a selection that survives migration (run ids, tags, config values). The affected reports and keys are listed in `target/report_mapping.json` (per-entry `time_anchored_filter_keys`) and in the `verify-reports` report, so you do not have to hunt for them.

### verify-reports strict failures

`verify-reports` runs strict checks by default because they catch the two render-breaking failure modes:

1. **Leaked source view refs** — a mismatch like:

   ```
   spec.blocks[2].runsets[0].filtersRef: view ref points at foreign view(s) ['<source-view-id>']
   ```

   Every view ref in the target spec must carry the target view's own id. A ref pointing at another (source) view is a dangling pointer that makes the report page hang instead of rendering.

2. **Unresolved runset project ids** — surfacing as spec mismatches (`spec.blocks[3] (panel-grid) differs`, `spec.<key> differs`). In strict mode, internal ids on project refs pointing at the target project are resolved against the target instance on both sides, so a stale or unresolved runset project id — the "saves fine but renders empty panels" state — shows up as drift instead of being scrubbed away.

**Fix:** re-run `import-reports` for the flagged reports (it updates the same target view in place), then re-verify. `--no-strict` disables both checks, but since they exist to catch reports that will not render correctly, use it only when you have inspected the report on the target and accept the difference.

## History fidelity

### History rows missing on a server that snapshots history at run completion

**Symptom:** `import-runs` completed cleanly, but `verify-runs` reports
history mismatches on some runs — typically a handful of *trailing* rows
missing (the highest steps) — and the failure persists past the settle
window and across a re-run of the same verify command.

**Cause:** some servers — dedicated and on-prem deployments in particular —
snapshot a run's history the moment the run terminates. History rows still
in the server's asynchronous ingest queue at that moment are permanently
shadowed by the snapshot: the server's step pointer advances as if they
landed, `scan_history` never returns them, and a plain re-import cannot
backfill them (the SDK's monotonic-step guard drops every re-logged row at
an already-claimed step). `import-runs` pins a short filestream transmit
interval so history streams to the target throughout the replay loop, which
keeps this race down to the last couple seconds of trailing rows — but rows
still in flight when the run finishes can be lost silently, and only
`verify-runs` sees it.

**Fix:** re-import the flagged runs with the deterministic replace repair
(deletes each target run and re-creates it under a repair id):

```bash
# target credentials
uv run wandb-migrate import-runs ./bundle --run-id abc123 --replace-existing-runs --yes
```

The replace re-runs the same race, so on a target whose ingest queue is
backlogged the repair may need more than one verify/replace cycle. If runs
keep failing with the same trailing-row gap, the target's filestream
ingestion is dropping or indefinitely delaying writes — a server-side
condition (ingest workers down or backlogged, or writes disabled by server
configuration) that no import option fixes; involve the target instance's
operators. The bundle still holds every row, so the runs remain fully
repairable once the target ingests reliably.

### Target run history steps collapsed to 0..N-1

**Symptom:** an imported run's history renders with step values `0, 1, 2, ...` instead of the source's logged steps; `verify-runs` reports history mismatches on the step axis.

**Cause:** the bundle was exported by an older tool version whose `history.jsonl` rows carry no `_step`. Import replays each row at its recorded `_step` (the step the user chose with `run.log(..., step=N)`); without it, the SDK auto-increments steps from 0.

**Fix:** re-export the affected runs (or the whole bundle) with the current version, then re-import the affected runs with `--replace-existing-runs`:

```bash
# source credentials
uv run wandb-migrate export-runs src-entity/src-project tgt-entity/tgt-project --out ./bundle

# target credentials
uv run wandb-migrate import-runs ./bundle --run-id abc123 --replace-existing-runs --yes
```

## Performance and concurrency

### A partition worker was killed or the process pool stopped abruptly

**Symptom:** `migrate` reports a `partition worker` failure. If the child exited with `SIGKILL`, the message also says it may have been killed because the host ran out of memory.

**Cause:** each concurrent worker can hold a run's history, system events, media, and SDK state in memory. Large partitions multiplied by high `--concurrency` can exhaust the migration VM. `SIGKILL` can also come from an external operator or supervisor, so the message is deliberately a diagnosis hint rather than proof of OOM.

**Fix:** retry the same resumable migration with lower `--concurrency` (start with 2–3). If memory still grows too high, use a smaller partition size in a fresh bundle; never regenerate the existing frozen plan mid-migration.

### Concurrent partition passes are slow or seem hung

**Symptom:** several partition pipelines running in parallel slow to a crawl or appear stuck, with no errors.

**Cause:** the practical concurrency ceiling is the W&B backend's rate limits, not CPU. The shared bundle files are written with locked read-merge-write and atomic replace, so parallel partition passes do not corrupt each other — they just contend for server throughput.

**Fix:** reduce concurrency; start with 2–4 concurrent partitions. Keep the rules from [partitioned-migration.md](partitioned-migration.md): stages stay sequential *within* a partition; never run the same partition's pipeline twice at once; never run an unscoped export or verify (or another surface's export into the same bundle) concurrently with partitioned passes.

**NFS warning:** keep the bundle on a local filesystem. The bundle locks are advisory `flock`s, which are unreliable on NFS — a bundle shared over NFS during concurrent passes can lose records.

### The scheduler slowed down after a 429 or server error

**Symptom:** `migrate` pauses a partition, reports server pressure, and runs fewer partitions at once. Export or verify may be retried; import stops.

**Cause:** the source or target returned 429, 502, 503, or 504. A `the service process is busy and did not respond in time` error counts as 504: the W&B SDK's wandb-core process was still retrying a rate-limited or failing request when the SDK stopped waiting, so the server's own status never came back. Continuing at the same request rate usually makes recovery slower. An import response can also be ambiguous: the target may have accepted the write before the client saw the error.

**Fix:** for a 429, if you control the affected W&B instance, raising its rate limit may restore throughput faster. Otherwise, let the scheduler honor the server's `Retry-After` and recover its worker limit gradually. Automatic backoff and safe-stop handling remain active either way. If an import stopped, inspect the reported run and rerun the same migration after the server is healthy; the tool does not blindly replay that write. Retry decisions are recorded in `ledgers/runs/retry.jsonl`. This protects the server from request pressure, but it does not reduce worker memory—use lower `--concurrency` for possible OOM failures.

## Environment and dependencies

### Unexpected SDK import or API errors after manual package changes

**Cause:** a different `wandb` or `wandb-workspaces` version was installed into the environment by hand instead of using the locked dependencies from `uv.lock`.

**Fix:** restore the tested environment from the lockfile and run through `uv run` from the repo:

```bash
cd wandb-migrate
uv sync
uv run wandb-migrate --help
```

If you installed a different `wandb` into the environment by hand, `uv sync` puts the pinned versions back.

## Reading progress output

Every line the tool writes to stderr is stamped with the machine's local time to the second, and a line emitted while a partition is being processed names that partition, so a log read the next day still answers *when*, *which partition*, and *how far*:

```
[2026-09-04 14:03:07 PDT] wandb-migrate: exporting run 7/143 (5%): 3o8oirv2 ...
[2026-09-04 14:03:09 PDT] wandb-migrate: exported 3o8oirv2 (4007 history rows, 384 system-event rows, 0 console-log rows, 2 media files) in 2.1s, 1908 history rows/s
[2026-09-04 14:03:09 PDT] [partition_012] wandb-migrate: importing run 54/100 (54%): 3o8oirv2 (4007 history rows) ...
[2026-09-04 14:03:15 PDT] [partition_012] wandb-migrate:   imported 3o8oirv2 in 5.8s (4007 history rows, 690 history rows/s)
[2026-09-04 14:04:01 PDT] wandb-migrate: verifying report 4/4 (100%): Training overview ...
```

The `[partition_NNN]` scope is set by `migrate --partition-size` for every line its partition workers emit (concurrent workers share one stderr, so this is what keeps their lines attributable), and by any standalone `export-runs`, `import-runs`, `verify-runs`, or `prune-runs` pass given `--run-ids-file partition_NNN.txt`. Lines from the W&B SDK itself (`wandb: ...`) are not stamped; they do not pass through the tool.

The denominator in `7/143` is the number of items that pass will actually touch after selection filters, not the size of the source project, so the percentage reaches 100% exactly when the pass finishes. A scoped pass (`--run-ids-file`, `--artifact-ref`, ...) therefore counts only the selected items. `7/?` means the total could not be established — a listing that reports no count. The pass is working normally; only the denominator is unknown, and the tool shows that rather than inventing one.

### Durations

Each item and each stage reports how long it took, so the one run that is taking forty minutes stands out from the ones taking four seconds:

- **Per run.** `exported <id> (...) in 2.1s, 1908 history rows/s` and `imported <id> in 5.8s (...)`. The throughput figure is omitted for sub-second items, where it would only mislead.
- **Per pass.** `export complete (100/100 runs exported) in 4m12s`, `run import complete (100/100 imported) in 9m03s`, `run verification complete (100/100 ok) in 1m40s`, and the same for the artifact, lineage, report, and sweep verifiers.
- **Per stage under `migrate`.** Every stage banner closes with `=== import-runs done in 9m03s` (or `failed after ...`), each finished partition prints `[partition_012.txt] partition complete in 13m20s (export-runs 4m12s, import-runs 9m03s); 12/722 partition(s) done, 2h41m10s elapsed`, and the run ends with one `stage time: <stage> <total> across N partition(s)` line per stage followed by `migrate finished in ...`.
- **Per command.** Every invocation ends with `<command> finished in <duration> (exit <code>)`, so a wrapper script's log shows how long each step took even when the step is a single standalone command.

The same numbers are recorded in the bundle so they survive the terminal: `manifest.json` carries `export_timing` for an unscoped run export and `last_export.timing` for a scoped one; `target/mapping.json` carries `last_import` (counts plus `timing`); each verifier report and `target/run_state_repair.json` carry a top-level `timing`; `target/imported_pNNN.json` carries `stage_seconds` per stage and `completed_at`; and every export/import ledger success row records `duration_seconds`. Each `timing` block is `{"started_at", "finished_at", "duration_seconds"}` with local-zone ISO-8601 stamps.

### Retries are announced

A per-run export that hits a transient source error is retried on a backoff schedule (see `--export-retry-seconds`). Each attempt is announced with its cause, the wait before the next try, and the budget left, so a run that spends minutes in backoff never looks like a hang:

```
[2026-09-04 14:10:31 PDT] [partition_006] wandb-migrate:   run 3o8oirv2: export attempt 1 failed (ConnectionError: ... context deadline exceeded); retry 1/9 in 1.6s, 9m58s of retry budget left
[2026-09-04 14:10:33 PDT] [partition_006] wandb-migrate:   run 3o8oirv2: export attempt 2 failed (...); retry 2/9 in 2.9s, 9m56s of retry budget left
```

When a run is finally dropped, the reason is printed at that moment (`run <id> export failed after 10m02s: <error>`) as well as being recorded in `manifest.json` `failed_runs` and `ledgers/runs/error.jsonl`; a permanently unreadable run says so up front (`export failed with a non-retryable error (...); not retrying`).

## Where reports and ledgers live

Everything the pipeline writes about the target lives inside the bundle:

- `target/mapping.json` — run importing results, including repair-id renames (`target_id`).
- `target/verification.json` — the project-wide `verify-runs` report (scoped verifies require `--out` so they never overwrite it).
- `target/run_state_repair.json` — the `repair-run-states` report.
- `target/artifact_mapping.json`, `target/artifact_verification.json` — artifact importing and verification.
- `target/artifact_lineage.json`, `target/artifact_lineage_verification.json` — lineage replay and verification.
- `target/report_mapping.json`, `target/report_verification.json` — report importing and verification.
- `target/sweep_mapping.json`, `target/sweep_verification.json` — sweep importing and verification.
- `ledgers/<area>/<status>.jsonl` — append-only event ledgers per product area (`runs`, `artifacts`, `sweeps`, `reports`) and status (`success`, `error`, `skip`, `retry`), e.g. `ledgers/runs/error.jsonl`. Each line records the stage, source id, target id, and the full error message — the fastest way to find every run or artifact that failed a pass. The `stage` field names the pass that wrote the line: `export`, `import`, `import-lineage`, `prune`, or `repair-run-state`. A dry run of `prune-runs` still appends its `prune` lines, under status `skip` with `"dry_run": true` in the payload.

### Reading audit output

`audit` combines the verifier reports above (each consumed when present; defaults under `bundle/target/`, overridable per report with `--run-report`, `--artifact-report`, `--lineage-report`, `--reports-report`, `--sweeps-report`). It exits `0` only when every present report proves parity. Otherwise it writes the unresolved blockers, each classified under `remediation.status`:

- **`pipeline_actionable`** — fixable with the commands in this guide: re-export, scoped `import-runs --replace-existing-runs --yes`, `import-lineage`, `repair-run-states`, the sweep re-creation cycle, and so on. Re-run the relevant repair, re-verify, and re-run `audit`.
- **`server_enforced`** — cannot be fixed client-side with current credentials (for example, replaying the `crashed` run state, or replacing system-managed `wandb-history` sequences that already exist on the target). These are documented in [limitations.md](limitations.md); resolving them requires W&B admin/internal support or a clean target replay.

The audit summary reports `blocker_count`, `pipeline_actionable_blocker_count`, and `server_enforced_blocker_count`, and each blocker entry names its surface, kind, counts, and affected ids.
