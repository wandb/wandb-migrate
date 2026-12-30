# Changelog

All notable changes to wandb-migrate, newest first. Versions follow
[Semantic Versioning](https://semver.org): while the major version is 0, a
**minor** bump (0.x.0) marks a behavior or contract change and a **patch**
bump (0.x.y) a backward-compatible fix. Every release is a git tag `vX.Y.Z`
on `main`, so any release can be reinstalled or rolled back; see
[docs/versioning.md](docs/versioning.md). Every change to `src/` adds a line
under **Unreleased** (`scripts/check.sh` enforces it).

## [Unreleased]

### Added

- Parquet history migrations automatically forward signed export receipts when
  available, so supported targets can waive usage charges for verified imports.
- Added `import-runs`, `migrate`, and `migrate-batch` `--history-import
  {relog,parquet}` (default `relog`): with `parquet`, runs that carry a staged native
  snapshot are copied through the target's version-two history import API when
  it is available and within its limits; every other run uses relog. Native
  submissions are tracked in `target/native_history_imports.json` with
  idempotent resume semantics — a pending job resumes on rerun, `FAILED` jobs
  report a repair action, and `relog` mode refuses a run whose native submission
  is pending rather than replaying it.
- Native history import now falls back to whole-run SDK replay with reason
  `table_collection_repeated` when a run logged two versions of one table
  collection (same entry filename, different contents); the collision is
  detected before any artifact download, so no native intent or job is
  created.
- Run timing records now carry `history_import` (requested mode, path taken
  and its reason) and `schema_version` 2; `python -m wandb_migrate.timing`
  breaks runs down by direct-copy vs SDK-replay path and fallback reason.
- Native history import now direct-copies runs that used artifacts:
  `import-lineage` reconnects each run's "used" links after import, as it does
  after SDK replay. Sweep membership still uses SDK replay, and
  `wandb-artifact://` references inside history or summary still do.
- `import-artifacts` re-uploads a direct-copy run's staged bookkeeping files
  after resuming it to log an artifact, so the resume session's regenerated
  files no longer replace the preserved source bytes.
- Native direct-copy bookkeeping uploads are now reported through
  `markRunFilesUploaded` so they are indexed on targets without bucket
  storage events, and `import-lineage` re-uploads them after resuming a
  direct-copy run so the source bytes remain the run's last write.
- Native direct-copy imports now preserve and verify the source run's
  bookkeeping files, including requirements.txt, with resumable uploads.
- Native history import now copies notes, group and job type with the run
  metadata; sweep membership still uses SDK replay.

### Changed

- The native history HTTP client can follow Create continuation tokens to
  collect upload receipts without exceeding the per-response size limit.

- Direct-copy bookkeeping uploads now run the up-to-four staged run files
  concurrently over one shared `wandb.Api` per credential pair (the SDK
  serializes requests onto a single thread-safe service connection), and the
  run-phase timings attribute native work honestly: the reference-file upload
  pool reports `native_references` (measured in the calling thread since pool
  threads have no timing context) and the export-side snapshot re-check and
  reference staging report `native_snapshot_recheck` and
  `native_reference_staging` instead of untimed `other`.
- Upgraded pinned `wandb` SDK dependency to `wandb[media]==0.31.3` and
  configured every SDK session (`x_application="wandb-migrate"` via a shared
  `sdk_settings` helper and `WANDB__APPLICATION=wandb-migrate` in CLI startup)
  as well as direct filestream and registry GraphQL requests to send the
  `X-Wandb-Application: wandb-migrate` header.
- Added Python 3.14 and 3.15 support (`requires-python = ">=3.11,<3.16"`,
  updated PyPI classifiers, refreshed transitive dependencies in `uv.lock` for
  `cp314`/`cp315` wheels while keeping `wandb[media]==0.31.1` and
  `wandb-workspaces==0.4.13` pinned, and expanded the CI `test-matrix` to cover
  Python 3.11, 3.12, 3.14, and 3.15 alongside the `.python-version` 3.13 gate).
- Upgraded pinned SDK dependencies to `wandb[media]==0.31.1` and
  `wandb-workspaces==0.4.13`: replaced the removed `wandb_gql`, `api.client`,
  and `wandb.apis.internal.Api` calls with `wandb.Api`'s service GraphQL
  transport and public sweep helpers, and updated HTTP error classification
  for `WandbApiFailedError` responses (`http_status`).
- Updated the `registry` module docstring to reference
  `docs/registry-runbook.md`.

### Fixed

- Native history import now reads every Create receipt page before uploading,
  and only falls back to SDK replay on a missing route or coded refusal before
  acceptance. Ambiguous failures keep the original submission pending.

- Run history verification compares values canonically: Arrow-union cells the
  server returns for mixed-type columns decode to their member value, `NaN`/
  `Infinity` tokens match real non-finite floats, and numbers compare at 15
  significant digits with integral floats matching ints — an integral float
  spelled `4863104.0` no longer fails against `4863104` when the run's history
  is value-identical.

- Deep table verification accepts matching numeric NaNs, including decoded
  NPZ array cells, while still rejecting changes to other values.

- Restore numeric NumPy table columns from NPZ sidecars instead of importing
  their JSON nulls. Invalid sidecars fail staging or remain unresolved.
- Deep verification reads the full target artifact for artifact-staged tables,
  including array values, instead of the truncated run-file preview.

- `run_table` staging keeps a run-file table copy that is strictly longer
  than a cap-shaped artifact copy — but only for plain tables matched by the
  placeholder's resolved `artifact_path` reference — instead of overwriting it
  and losing the extra rows. Media tables always stage the artifact for its
  media-cell references (recording no `rows` when a longer run-file copy was
  dropped), positional fallback matches always overlay unconditionally, and
  the recorded stored count covers only ref-resolved matches whose staged
  copy dropped no rows and has readable array sidecars. The parity
  oracle shares the importer's keep predicate and manifest-derived traits —
  media tables keep the artifact expectation and retain logged nrows when
  staging drops rows — and no longer applies the source-cap rewrite to
  `incremental-table-file` placeholders.
- New run imports retain the original creation time in config as
  `wandb_migrate_source_created_at`. An existing value is preserved across
  repeat migrations. Verification checks the field; the destination's
  built-in creation timestamp is unchanged.
- Older imports missing only source-date metadata get a distinct verification
  mismatch and metadata-only guidance, without delete/recreate instructions.
  Verification still fails until the metadata is supplied; no automatic
  backfill is performed. Mixed failures keep replacement guidance scoped to
  runs with other mismatches.
- `_abort_partition_executor` now snapshots worker processes and the executor
  manager thread before calling Python 3.14+'s
  `ProcessPoolExecutor.terminate_workers()` or `shutdown(wait=False)`, falls
  through to the bounded join, `SIGKILL` escalation, and reap wait, and joins
  the manager thread before returning — preventing early returns on Python
  3.14/3.15 and closing the concurrent `Popen.poll()` reap race across Python
  versions.
- `import-sweeps` pass 2 now waits up to the verify settle window when a
  sweep's pending member runs are already recorded in `target/mapping.json`
  for the target project, so a lagging/cached `runs()` listing no longer skips
  finalizing target sweep states.
- `verify-runs` now flushes `wandb.Api`'s cached run map before each retry in
  its summary settle loop, so lagging summary keys are actually re-fetched from
  the target server instead of returning the first stale read for the entire
  settle window.
- A wandb-core `the service process is busy and did not respond in time`
  error now counts as 504 server pressure. wandb-core retries 429/5xx past the
  SDK's wait, so the server's status never reached the tool and importers
  moved on to the next item instead of stopping.
- `import-sweeps` no longer creates a duplicate target sweep when reading a
  mapped sweep fails for a reason other than "not found"; the sweep is
  recorded as an error and re-checked on the next pass. `verify-sweeps` fails
  such a sweep under its real read error instead of "target sweep missing".
- Run tables larger than the SDK's 200,000-row artifact limit
  (`Table.MAX_ARTIFACT_ROWS`) no longer lose rows or misreport on verify:
  import raises the cap to fit the staged table, export records the row count
  the source artifact actually stored in `media_manifest.json`, and
  `verify-runs` compares expected `nrows` against that stored count (reported
  per run as `tables_capped_on_source`) instead of failing a run that lost
  nothing relative to its source.
- `import-sweeps` pass 2 records a sweep whose settle re-check fails as an
  error and keeps settling the others, instead of aborting the command. It
  also re-checks sweeps a lagging runs listing reports as `needs-recreate`
  when `target/mapping.json` records their members as imported, and names the
  sweeps still lagging instead of advising `import-runs`.
- `import-sweeps` finalizes FINISHED, RUNNING and PAUSED sweeps on servers
  that route sweep state changes through the sweep state machine, which
  refuses to move a `PENDING` sweep anywhere but `CANCELED` ("PENDING sweeps
  cannot be stopped"); the target sweep stayed `PENDING` and `verify-sweeps`
  failed. When the direct change is refused, the importer starts the sweep by
  registering one agent (host `wandb-migrate`) and then sets the state. This
  also fixes PAUSED sweeps everywhere: the SDK refuses to pause a `PENDING`
  sweep.
- `export-runs` stages a `run_table` artifact's full table over the run-file
  copy when that copy is missing, malformed, or at the SDK's 10,000-row cap
  (replay of a larger no-media table silently truncated), matched to the exact
  version each placeholder's `artifact_path` names; an unresolvable plain
  table keeps its run-file copy (`skipped`) rather than a wrong version.

## [0.2.0] - 2026-10-15

### Changed (behavior/contract)

- `import-artifacts` exits `1` when any selected version fails, and `migrate`
  halts at that stage (same contract as `import-runs`). It used to exit `0`.
- Where a source artifact version landed on the target is read from the
  target, never predicted from version numbers: the applied mapping entry
  (only while the target still holds that version with the same digest), else
  the target version holding the same content, aligned in source order. Content
  already on the target is adopted instead of re-uploaded (`log_artifact`
  dedupes only against `latest`).
- An artifact version whose earlier source version FAILED to export
  (`--skip-errors`) is refused instead of shifting into its slot.
- `verify-artifacts` checks that target versions keep the source order within
  each collection (replacing a per-version number check that could never fail).
- Run files are verified against the SOURCE md5 (falling back to size when the
  target exposes none), and a run whose file export recorded errors fails
  verify. Bundles exported earlier fall back to size.
- `--replace-target-sequence` starts from the collection's first bundle
  version (not necessarily `v0`) and invalidates the deleted collection's
  mapping entries.

### Fixed

- Artifact collections with deleted source versions (`v0, v1, v8`) import
  fully, recorded with the version the server assigns (`source v8 → target
  v2`). Re-runs, pre-filled targets and lost mappings adopt by digest.
- Registry links resolve through applied artifact mappings only; a failed
  import is never linked to a guessed version.
- A producer run resumed to log an artifact keeps its source terminal state
  (killed stays killed; an upload failure no longer marks a finished run
  failed).
- Retries never tight-loop: a `Retry-After: 0` (or past date) no longer
  resends at full speed until the budget runs out; `Retry-After` is honored
  but never shorter than the jittered backoff; non-finite values are ignored.
- Registry GraphQL retries server pressure: reads retry 429/5xx and dropped
  connections, writes retry 429 only, every wait fits the
  `WANDB_MIGRATE_EXPORT_RETRY_SECONDS` budget. A single 429 used to fail the
  registry pass.
- Aborting a partitioned `migrate` waits for a force-killed worker to exit
  before returning, so no worker can still be writing to the target after the
  run stops.
- `latest` is restored on the version the source had it on, when a newer
  version imported in the same pass took it (re-logging old content moves
  `latest` back to an older version; seen live).
- A transient failure reading an artifact's producing run is retried, and a
  persistent one fails that artifact's export instead of being written into
  the bundle as data (seen live as `WandbAPI is not initialized`).
- A target collection that does not exist yet (HTTP 404) is read as empty
  instead of failing the first version of every new collection (found by the
  live suite on a real server).
- Run-file export: a truncated download (checked against the source md5) or a
  failed one no longer leaves partial bytes that import would upload, and
  source file names cannot write outside the bundle.

### Known (tracked, not changed in this release)

- Verify's float comparison is absolute (6 decimal places): values below
  `5e-7` collapse to `0.0`. A significant-digit rounding was tried and
  reverted (it bucketed event timestamps to 10,000 s). Tracked as
  `absolute-6-decimal-rounding` in docs/bug-catalog.md.

### Added

- `export-runs --history-import parquet` stages a native Parquet snapshot and
  the source's stored KeysInfo per eligible run instead of `history.jsonl`
  (`native_history_bundle`): snapshot eligibility checks and reasons, the
  spec sidecar, per-run and manifest eligibility summaries. Runs with media,
  table, artifact-reference or otherwise unsupported surfaces stay on SDK
  replay.
- Added a native history HTTP client (`native_history_client`) for the
  server's native history import API: job create (idempotent, returning the
  job's current state and upload receipts, with 429 retry honoring
  `Retry-After` and pre-acceptance `error_code` classification into
  unavailable/limits exceptions), staged partition and KeysInfo upload,
  commit with lost-response probing, and source-side KeysInfo fetch, with
  file digest helpers and `X-Wandb-Application` request headers. Library
  code only — no CLI wiring yet.
- `wandb-migrate --version` prints the release, the pinned W&B SDK and the
  Python version.
- Quality gate `scripts/check.sh` runs before every commit
  (`.githooks/pre-commit`) and in CI. It covers the lock file, lint, tests,
  per-module coverage floors, every command and option exercised, changed
  lines covered, CLI/docs drift, bug-class guards, the bug catalog, and the
  changelog. CI also tests Python 3.11 and 3.12. See
  [docs/testing.md](docs/testing.md).
- Live end-to-end suite (`uv run pytest -m live tests/live`) with one test per
  migrated component, plus an independent source↔target parity oracle
  (`tests/live/parity.py`, read-only) that compares the source directly with
  the target instead of with the bundle.
- [docs/bug-catalog.md](docs/bug-catalog.md): every bug found so far, its
  class, and the guard that now prevents the class across components.
- AGENTS.md and docs now cover the registry commands, the 4th destructive
  flag (`import-registry --prune-extra-memberships`), and seven previously
  undocumented flags.

## [0.1.0] - 2026-10-13

Baseline: `main` immediately before 0.2.0 merges. That is the rollback point,
tagged `v0.1.0` from the 0.2.0 merge commit's first parent (see
docs/versioning.md). At the time of writing it includes #58 and #60:
filestream replays retry 429s and close a run with its real exit code, and
standalone `replay-*` keeps the destination state (`--exitcode` overrides it).

- Clone a W&B project across instances through a bundle-based pipeline:
  `export-*` a source project into a local bundle, `import-*` a target
  project from the bundle, `verify-*` the target against the bundle, then
  `audit` the combined verifier reports.
- One-step migration: `migrate <source> <target>` chains every export and the
  imports in stage order (including the two-pass sweep sandwich and
  `repair-run-states`) in a single command, skipping surfaces absent from
  the source. Verification and `audit` are off by default; pass `--verify`
  to include them, or run `verify-project` afterwards. It talks to both
  instances in one invocation, so it reads
  `WANDB_SRC_BASE_URL`/`WANDB_SRC_API_KEY` and
  `WANDB_DST_BASE_URL`/`WANDB_DST_API_KEY` (all four required) and points
  the standard pair at the right instance around each stage.
  `--partition-size N` automates the partitioned workflow — the plan is
  frozen once and always reused, with per-partition membership digests and
  duplicate/count/path validation before any worker starts; each partition
  runs export → import, and (when `--verify`) a scoped verify; partitions
  already imported (`imported_pNNN.json`) or proven by their verify report
  are skipped on re-runs; `--concurrency N` lets free worker processes pull the
  next partition from a shared queue, stops new assignments after a fatal
  export or import failure, keeps dispatching after a `verify-runs` failure
  so remaining partitions still run, and reports abrupt child exits
  (including a possible OOM hint for `SIGKILL`). When the server returns 429/502/503/504, partition workers stop
  adding load, the scheduler honors `Retry-After`, temporarily reduces the
  active worker limit, and restores it after healthy work. On a 429 it also
  tells operators who control the instance that raising its rate limit may
  restore throughput faster. Only export and verify are retried automatically;
  import is never replayed automatically
  after an uncertain server response because the write may already have
  landed;
  `--prune-verified` reclaims bundle disk per verified partition (requires
  `--verify`);
  `--dry-run` exports for real and previews every import. `migrate` never
  uses the destructive repair flags: a failing stage halts with the
  specific repair command, and re-running the same `migrate` command
  resumes safely. The individual commands are unchanged and remain the
  building blocks for scoped and repair work.
- Interrupted run replacement is resumable: the chosen repair id is written
  to `target/mapping.json` before deletion, reused after a partial failure,
  and never confused with a failure that happened before any target write.
  Partition completion and `prune-runs` accept only a matching, internally
  consistent run-verification report bound to the current exported record and
  mapped target run ID, so a stale or malformed report cannot skip work or
  authorize payload deletion.
- Batch migration: `migrate-batch <pairs-file>` runs the `migrate`
  pipeline for every `src-entity/src-project tgt-entity/tgt-project` row
  in a local file, strictly one project at a time (partition-level
  `--concurrency` still applies within each project). Rows are fully
  validated up front — malformed refs, duplicate sources, duplicate
  targets, and bundle-name collisions fail before anything migrates — and
  each pair gets its own entity-qualified bundle under
  `.wandb-migrate/bundles/`. A batch report (default
  `<pairs-file-name>.report.json`) records each pair's outcome after every
  attempt; re-runs skip pairs recorded `imported` or `ok` and retry only
  failures. A failing project never stops the batch: every pair is
  attempted and the command exits `1` if any failed, `0` when every pair
  is imported (or audited ok when `--verify` is passed). `--dry-run`
  forwards to every pair and leaves the report untouched. Reads the same
  four `WANDB_SRC_*`/`WANDB_DST_*` variables as `migrate`.
- Surfaces: runs (history, config, summary, media, console logs, system
  events), artifacts (bytes, manifests, version order), artifact lineage
  (used/logged edges), sweeps (config, state, native run membership), and
  reports (viewspecs, runsets, optional comments).
- `wandb.Table` columns that embed media (for example an image column) now
  migrate their media. The run file stores only a degraded reference table
  (media cells collapsed to their class-name string, e.g. `"Image"`); the
  real per-cell media lives in the run's `run_table` artifact. `export-runs`
  overlays that artifact's full table plus its media bytes onto the bundle,
  and `import-runs` rebuilds the table cell-by-cell so the target re-uploads
  working media instead of dead cells. Previously these images were dropped
  silently and both the baseline and `--deep-media` verify still passed. See
  [docs/media.md](docs/media.md#tables-with-media-columns).
- Image mask and bounding-box overlays now migrate. `import-runs` rebuilds
  `wandb.Image` values with their `masks`/`boxes` (and batched images with
  `all_masks`/`all_boxes`) from the bundled mask PNGs and `boxes2D.json`
  files instead of re-logging the bare image, and `export-runs` captures the
  run's `mask/class_labels` / `bounding_box/class_labels` config singletons
  under `overlay_singletons` in `metadata.json` so import restores them on
  the target — those singletons are what the media panel's overlay toggle and
  legend read, so without them the target showed the image with no way to
  turn the overlay on. Class ids that JSON stringified are coerced back to
  ints (the SDK rejects string keys). The target's `boxes2D.json` is written
  from the source file's exact value, with class labels recovered from the
  singletons attached to the object afterwards, so a source that logged boxes
  without explicit `class_labels` keeps a byte-identical box file and its
  digest still verifies. An overlay whose bytes are missing from
  the bundle is dropped with an `image overlay(s) dropped` warning while the
  image itself still lands; re-export the run to stage the bytes. Media
  tables logged under keys with slashes or spaces are now matched to their
  `run_table` artifact even though the SDK sanitizes that collection name
  with a CRC suffix, so their embedded media stages instead of being skipped.
  `verify-runs` no longer fails a summary whose source placeholder is a bare
  `{"_type": "images/separated"}` stub while the target re-log carries the
  batch metadata the SDK computes (`count`, `width`, `height`, `format`,
  `captions`); every field the source does carry is still compared. See
  [docs/media.md](docs/media.md#image-overlays-masks-and-bounding-boxes).
- History streams to the target during the replay loop: `import-runs` pins a
  short SDK filestream transmit interval so history rows go out in small
  batches (never one final request that also carries the run-completion
  marker). This shrinks a silent-loss race on servers that snapshot run
  history the moment a run terminates (dedicated/on-prem deployments): rows
  still in the server's async ingest queue at that moment are permanently
  shadowed by the snapshot while the step pointer advances anyway, so 200-OK
  imports could lose most of a run's history and a plain re-import could not
  backfill it. With streaming, only the last seconds of trailing rows can
  race the snapshot; any rows a snapshot still shadowed surface as a
  `verify-runs` history mismatch, repaired with the deterministic
  `--replace-existing-runs --yes` command.
- A shared, configurable verify settle window: every verifier waits for
  target backend lag the same bounded way — whenever the target has *less*
  than the bundle expects (history rows, system events, console-log counts,
  summary keys that are missing or still `None`, artifact versions missing
  from the target, lineage edges, sweep state/membership), it re-checks for
  up to the window (default 60 seconds, in 5-second steps) before reporting a
  failure, and never waits on a genuine value mismatch between two present
  values. A `verify-runs` failure in partitioned `migrate` does not stop
  remaining partitions; export and import failures still halt new
  assignments. Configure with
  `--verify-settle-seconds` on the `verify-*` commands, `migrate`, and
  `migrate-batch`, or the `WANDB_MIGRATE_VERIFY_SETTLE_SECONDS` environment
  variable (the flag wins; the variable is how the window reaches spawned
  partition workers). Defaults preserve the previous hardcoded behavior.
- Source-read tuning so a slow source cannot silently drop runs. Run history
  is read page by page and each page makes the source rebuild that run's whole
  history dataset, so reads on a large or loaded project outran the SDK's own
  default client deadline and were abandoned mid-response — the export then
  recorded `net/http: request canceled (Client.Timeout or context cancellation
  while reading body)` per run. `--source-http-timeout` (on `export-runs`,
  `migrate`, `migrate-batch`) now publishes a whole-second deadline, default
  50, deliberately just under the 55 seconds a W&B backend allows one GraphQL
  request; it travels as `WANDB_HTTP_TIMEOUT`, the flag wins over a value
  already in the environment, and the default is applied only when that
  variable is unset. `--export-retry-seconds` (default 600, travelling as
  `WANDB_MIGRATE_EXPORT_RETRY_SECONDS`, flag wins) replaces the previous two
  attempts two seconds apart with an exponential jittered backoff bounded by
  the budget, while errors that can never succeed — an unknown run, a samples
  request over the project's server-side limit — still fail immediately
  instead of consuming it. Both reach spawned partition workers through the
  environment.
- `--history-page-size` on `export-runs`, `migrate`, and `migrate-batch` makes
  the previously unreachable history page size tunable. Each page costs the
  source a full history-dataset rebuild regardless of how many rows it
  returns, so fewer, larger pages mean less total source work, bounded by what
  one request can finish inside the source's 55-second limit. The default
  leaves the long-standing 1000 rows per request unchanged.
- A partial run export now halts `migrate` at `export-runs` instead of at the
  following `import-runs`. The exporter drops each failed run's index record,
  so the gap previously resurfaced one stage later as a strict
  `--run-ids-file` mismatch carrying the `import-runs
  --replace-existing-runs --yes` repair — which deletes target runs and cannot
  recover a source read. The repair printed now is a scoped re-export.
  `RunBundleExporter.errors` exposes the per-run failures the way
  `RunBundleImporter.errors` already did; the standalone `export-runs`
  command's exit code is unchanged.
- Crashed-state runs are called out early: `export-runs` and `import-runs`
  print a note listing runs whose source terminal state was `crashed` (their
  data migrates in full, but the state lands as `finished`/`failed` — a
  server-enforced platform limitation), instead of the user first learning
  it from the audit blocker at the end of the pipeline. When only
  server-enforced blockers remain, `migrate` states that the migration is
  complete and nothing further is repairable (exit codes unchanged). The
  README gained an FAQ covering both this and verify-vs-backend-lag.
- The `import-*` commands and `repair-run-states` write to the target by
  default; `--dry-run` (`-n`) previews the same work without writing.
  `verify-*` and `audit` are always read-only against the target.
- `import-runs` exits `1` when any selected run failed to import. Every
  selected run is still attempted first (a failing run never aborts the
  pass), and the failed ids are printed on stderr and recorded in the
  mapping and ledgers — the nonzero exit makes chained workflows stop
  instead of proceeding past failed runs.
- `import-runs` detects run-file uploads the W&B SDK failed silently. The
  SDK finishes a run normally even when the server rejected some of its
  file uploads (for example media bytes refused with an HTTP error), so
  after finishing each run the importer scans the run's SDK debug log and
  fails that run's import — with a copy-pasteable `--replace-existing-runs`
  repair command — instead of recording a success entry for a run whose
  file bytes never landed.
- Partitioned migration for large projects: `plan-run-partitions` freezes
  deterministic run partitions; export/import/verify accept `--run-ids-file`
  and can run concurrently per partition.
- Run listing fails closed on incomplete or duplicate cursor pages instead of
  silently omitting runs. Full exports fall back to unique run-id ordering,
  partition planning uses it by default and validates the advertised total,
  and import/verify reject duplicate bundle ids.
- Repair workflows: `import-runs --replace-existing-runs`,
  `import-artifacts --replace-target-sequence`, `import-sweeps --recreate`,
  and `repair-run-states`. The first three delete target state, so a real
  run also requires `--yes`; under `--dry-run` it is not needed.
- The sweep `--recreate` cycle re-imports its deleted member runs under
  `-rN` repair ids. `import-sweeps --recreate` records each deleted member
  run in `target/mapping.json`; the following plain `import-runs` sees the
  record and mints a fresh repair id instead of retrying the tombstoned
  source id (which the server reserves — `wandb.init` would hang on silent
  409 retries until its timeout). Sweep membership bookkeeping — import,
  state finalization, and `verify-sweeps` — follows the run mapping, so
  members re-imported under repair ids (by the recreate cycle or by
  `--replace-existing-runs`) count as attached instead of reading as
  missing forever. A `wandb.init` timeout for a run id also carries the
  tombstone guidance now, for deployments whose 409 never surfaces as an
  explicit error.
- `verify-sweeps` re-checks transiently mismatched sweeps for up to a
  minute (state still `PENDING`/`RUNNING`, or members missing with none
  extra — the shapes backend listing lag produces right after an import)
  before reporting them, matching the allowance `verify-runs` gives its
  target reads. Real drift is never retried. Failing sweeps now carry
  diagnostics: `missing_run_details` says per missing member whether the
  run exists in the target (attached to nothing — needs the `--recreate`
  cycle) or is not imported yet (run `import-runs`), and
  `prior_member_run_ids` lists members hidden by default in the sweep
  workspace.
- The target precheck maps a failed project creation to a clear error. If the
  project cannot be created (due to server restrictions or missing credentials)
  on precheck, the CLI reports exactly what went wrong and what the requirement
  is instead of surfacing a raw HTTP 403/404. Non-permission failures still
  surface raw.
- Time-anchored report runset filters (`createdAt`, `heartbeatAt`) are
  surfaced instead of migrating silently: filter values are copied
  verbatim while imported runs get new server-assigned timestamps, so such
  a report can show different runs (or none) on the target even though it
  verifies clean. `import-reports` warns per affected report and records
  the keys in the mapping entry; `verify-reports` lists them
  informationally (`time_anchored_filter_keys` per report,
  `reports_with_time_anchored_filters` in the summary) without failing
  verification.
- `prune-runs` reclaims bundle disk space by deleting the exported payloads
  of runs proven by a `verify-runs` report, keeping run metadata so lineage,
  state repair, and audit keep working. `--dry-run` (`-n`) previews the
  deletion under the same proof requirement.
- `audit` combines the per-surface verification reports into a single
  parity verdict with `pipeline_actionable` vs `server_enforced` blocker
  classification.
- Progress output reports `position/total (percent%)` uniformly across every
  stage, counting the items a pass will actually touch. A total that cannot
  be established renders as `7/?` rather than being guessed.
- The W&B SDK's monotonic-step warning, emitted once per history row its
  guard refuses during a re-import, is suppressed and reported as a single
  count per run. All other W&B warnings pass through untouched.
- Not supported in this release: W&B Weave traces, workspaces, and
  automations. See [docs/limitations.md](docs/limitations.md).
