# Parquet vs. relog for history imports

Native import copies a source run's history as it is: the Parquet files of its
latest `wandb-history` artifact and its stored KeysInfo are installed on the
destination run, instead of replaying every row through the SDK.
KeysInfo is copied, not rebuilt, because Parquet stores "key not logged" and
"logged null" the same way.

Parquet mode is opt-in. Every command defaults to `--history-import relog`,
which stages no Parquet snapshot and replays all history through the SDK, so a
native-import defect cannot affect a migration that did not ask for it.
Install the optional reader with `uv sync --extra native-parquet`.

## Server contract

Source (on the source instance):
`GET /history-exports/{entity}/{project}/runs/{run}/keys-info` returns
`{"version": 1, "keys_info": {...}}`, the run's stored KeysInfo exactly.
`run.historyKeys` is not a copy and is never used.

Target: the native history import API under
`/history-imports/{entity}/{project}`: create, upload and commit.
`wandb_migrate.native_history_client` implements both clients.
Credentials come from `WANDB_BASE_URL` and `WANDB_API_KEY`; the clients reject
non-HTTPS origins except localhost, never follow redirects, and bound
responses (2 MiB, or 64 MiB plus an envelope for KeysInfo).

## Choosing the path

Every check runs before any import job is created, so a run never switches
protocols after the target accepts it.

Once per migration:

- The source has the KeysInfo route. The first request answers it; an
  unstructured 404 or a 405 from the source router means an older source
  release, and every run uses relog without further requests.
- The target serves the import API at all. There is no separate probe
  route: the first run's create answers it. An unstructured 404 (route
  absent or disabled) or a 422 `native_import_unavailable` marks the target
  unavailable for the rest of the migration, and every run uses relog;
  a 422 `native_import_limits` sends only that run to relog. Both are
  pre-acceptance rejections — the ledger records the SDK choice and no
  pending native entry remains. A failed request (authentication, pressure)
  does not switch the migration; 429 is retried honoring `Retry-After` on a
  jittered backoff.

Per run, in this order; the first failing check is recorded:

1. Finished, and the source confirms it is not forked or rewound. The exporter
   queries `branchPoint` explicitly. A reported branch point, or a query that
   fails, sends the run to relog. Only an explicit null counts as
   confirmation.
2. The snapshot is the latest `run-<id>-history` artifact version, downloaded
   whole: every manifest entry present with matching size and MD5, and nothing
   extra.
3. The source returned the full KeysInfo (a 422 overflow stub or a missing
   value sends the run to relog).
4. Core's footer checks: every Parquet column has a KeysInfo key and every key
   has a column; footer row counts sum to the KeysInfo `_step` count; `_step`
   footer statistics bound each partition, partitions do not overlap, and the
   first and last steps match the KeysInfo `_step` min, max and `lastStep`.
   Decoded steps must be exact and strictly increasing.
5. No `wandb-artifact://` string in any decoded Parquet value (string columns,
   union arms and nested struct, list and map values) or in the summary.
   Config is not checked: its references are copied as-is, matching relog.
6. Referenced media bytes and supported table artifacts must be staged in
   full. Missing media, unsupported table artifacts, sweep membership and
   separately exported run files select relog. Used artifacts do not:
   `import-lineage` reconnects each run's "used" links after a direct copy
   exactly as it does after relog.
   `config.yaml`, `requirements.txt`, `wandb-metadata.json` and
   `wandb-summary.json` are staged separately and do not affect eligibility.
   System events and console logs replay separately after native commit.
   Event replay omits null padding from compacted reads so it cannot erase
   numeric columns during destination compaction. Measurements, timestamps,
   zero values and duplicate measurements are preserved; history nulls are unchanged.

The client does not repeat Core's column-type check (KeysInfo type counts
against Arrow types). A mismatch there fails the commit permanently; see
below.

## Export

`export-runs --history-import parquet` (or `migrate`/`migrate-batch` with the
flag) downloads each run's history artifact once. A run that passes the checks
gets `native_history/` (partitions and `keys_info.json`, the KeysInfo object
uploaded as is) and `native_history_spec.json`. Its `history.jsonl` is not
written. `import-runs` and `verify-runs` build it from the staged Parquet only
if they need it (relog against a target that later turns out unavailable
or over its limits, or verification). A run rejected after download converts
the same files for relog instead of downloading again, unless
`--history-source scan` is set.

Every run also stages the four bookkeeping files when present under
`bookkeeping_files/`, with size and SHA-256 records in
`bookkeeping_files_manifest.json`. They remain separate from `run_files/`, so
they do not reject a native direct-copy candidate.

The spec carries `keys_info` (`size`, `sha256` of the uploaded object) and,
per partition, `size`, `sha256`, `md5` (lowercase hex; the source manifest
stores base64), `rows`, `min_step` and `max_step`. Config is wrapped in the
server's native config shape, including `_wandb`.

Display name, tags, notes, group and job type come from source run metadata,
not Parquet. The native spec carries these fields separately; the destination
writes them through its run updater.
Sweep membership still uses relog so the existing sweep mapping and
run-creation ordering apply. Copying a run's group name preserves membership;
this does not migrate separate group settings or workspace configuration.

A re-export removes stale native files before refreshing the run. `prune-runs`
reclaims native, bookkeeping and other payload bytes while retaining their
manifests.

## Import

`import-runs --history-import parquet` records the chosen protocol and a stable
idempotency key in `target/native_history_imports.json` under the bundle lock
and syncs it before the first create. Network work stays outside the lock.
Then:

1. Create the job with the spec.
2. Upload `keys_info.json` and every partition not already selected. A 409
   saying the import has no history artifact yet means create did not finish:
   create again with the same key and retry.
3. Commit. Commit is synchronous and returns the final job. Any non-200
   response or transport failure is retried with backoff (2 s doubling to
   60 s, up to 30 minutes); a repeated create before each retry catches a
   lost response, since create returns the job's current state and upload
   receipts. Authentication failures are not retried.
4. After the job succeeds and its destination identity is checked, upload the
   staged bookkeeping files through the public run-file API, then report the
   staged names once through the `markRunFilesUploaded` mutation. The upload
   API only PUTs bytes to minted URLs; a run's file listing is populated by a
   separate notification (the filestream's `uploaded[]` for SDK-written runs,
   or bucket storage events), so without this call deployments without bucket
   events never index the files. A target whose schema predates the mutation
   is warned and left to bucket-event indexing. Writes retry only HTTP 429. A
   failed upload leaves the ledger unfinished; rerunning resumes the
   succeeded job and retries these idempotent uploads without committing
   again. `import-lineage` re-uploads the same staged files for a
   `parquet` run after replaying its artifact edges, because the resume
   session regenerates config.yaml and wandb-metadata.json and would
   otherwise replace the preserved source bytes.

Only a coded pre-acceptance Create rejection can switch one run to
relog: `native_import_limits`, `invalid_request`, `destination_run_exists`
or `artifact_ids_taken`. A missing route or `native_import_unavailable`
indicates that native import is unavailable for the target. An untagged
400/409/413, a malformed success body, or a lost response does not prove
Create failed; the submission stays pending and resumes natively.

A crashed or interrupted `wandb-migrate` resumes on rerun. It repeats Create
with the same spec and idempotency key, following each `next_page_token` on
the same POST route. It reads every page before uploading only the missing
files. A job already in `PROCESSING` is committed again to resume it. If a
continuation fails, rerunning starts the listing again for the same job,
without switching to relog.

`FAILED` (for example `invalid_snapshot`) is permanent. The run is reported
with its error code and the action "delete the destination run and migrate it
again" (the `--replace-existing-runs --yes` repair, which re-imports under a
repair id and therefore chooses its path afresh). It is never retried and never
falls back to relog. `CANCELLED` jobs keep their destination ID reserved
and need a fresh destination identity.

A pending submission pins its source record, sidecar and payload: a re-export
of that bundle reuses the original snapshot. Succeeded, failed and cancelled
jobs pin nothing. The ledger keeps a succeeded entry, so importing that run
again is a no-op in either mode. With `--history-import relog`, a run whose
Parquet submission is pending is refused rather than replayed.

## Measuring fallback

Each run records `native_history_eligibility` in the bundle index: status,
`reason` (the first failing check), `category` and `source_lineage`. The
categories are the RFC's three fallback scenarios plus three others:

| Category | Meaning |
| --- | --- |
| `fork_or_rewind` | Scenario 1: forked, rewound, or not confirmed otherwise |
| `artifact_reference` | Scenario 2: a `wandb-artifact://` string in history or summary |
| `history_mismatch` | Scenario 3: the history artifact is missing, stale or incomplete, or does not match KeysInfo |
| `not_yet_supported` | Media, tables, typed summary values and other surfaces |
| `native_unavailable` | Once per migration: source route missing, target unavailable, or `relog` selected |
| `other` | Anything else (not finished, source changed during export, run name or tags) |

The bundle manifest has two summaries. `native_history_eligibility` is written
at export: candidates, `fallback_scenarios` counts, all categories and reasons,
and `unavailable_reasons`. `native_history_import` is rebuilt from the import
ledger after every import pass: how many runs took `parquet` and
`relog`, with the same counts for the final path (including
`target_unavailable` and `target_limits` decided at import). `import-runs`
prints each run's path. `migrate-batch` copies both summaries into each
project's report entry and, with `--history-import parquet`, adds batch totals
under `history_import_paths`.

## Media metadata verification

Direct copy registers referenced media at the paths stored in the cells and
recreates supported table artifacts. When client IDs collide on the target,
the client remaps them consistently in the copied cells and artifact references.

For a run recorded as `parquet`, `verify-runs` checks every referenced
media file's size and MD5 against the uploaded spec, even without `--deep-media`.
Missing files, missing metadata and mismatches fail verification. This checks
metadata; downloading and comparing media contents remains a separate check.
Pruned native specs are reported as skipped. The bookkeeping manifest remains,
so its destination files are still checked after their bundle bytes are
pruned. Relog retains its existing media verification because it can
change file paths and encodings.

For a run recorded as `parquet`, `verify-runs` also downloads each staged
bookkeeping file and checks its size and SHA-256. A missing manifest or file,
changed content, and export errors fail verification. The manifest survives
pruning, so destination files remain verifiable after bundle bytes are
removed. SDK-replayed runs are excluded because their bookkeeping files are
regenerated by the replay.

## Standalone client

An internal native-only import can be submitted with:

```bash
uv run python -m wandb_migrate.native_history_client team/project \
  snapshot-spec.json native-partitions --idempotency-key stable-snapshot-key
```

The directory holds the partitions and `keys_info.json`. The command verifies
every declared size and digest before creating a job, prints its job ID, uploads
what is not yet selected, and commits until the job is final. Repeat the same
spec and key to resume; `--job-id` checks the expected identity. There is no
SDK fallback in this client.
