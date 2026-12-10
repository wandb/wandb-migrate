# Export and import phase timings

Run export and import automatically print per-run phase durations and append
structured measurements to `BUNDLE/timings/runs.jsonl`. This also applies to
partition workers and `migrate`. No extra flag is needed. Timing does not add
network requests or change replay order.

After your test migration, summarize the bundle locally (no credentials needed):

```bash
uv run python -m wandb_migrate.timing .wandb-migrate/bundles/test-project
```

The summary groups export and import separately, with import grouped by target
project. It prints seconds and percentages for each phase, largest first.
It includes all recorded invocations, failures, and reruns. Use a fresh bundle
for each benchmark experiment to avoid combining separate experiments.

| Export phase | Work measured |
| --- | --- |
| `metadata_and_lineage` | Run metadata, artifact-edge reads, and metadata serialization |
| `history_fetch` | Advancing the history iterator, including page fetches and SDK decoding |
| `history_process_and_write` | Normalizing rows, writing JSONL, collecting media references |
| `history_checksum` | Reading and hashing the exported history |
| `media_download_and_tables` | Downloading media and staging table artifact content |
| `system_events` | Reading and saving system metrics |
| `console_logs` | Reading and saving console logs |
| `retry_backoff` | Waiting between export attempts |

| Import phase | Work measured |
| --- | --- |
| `sdk_init` | Initializing the destination run |
| `history_read` | Reading and parsing local history rows |
| `media_reconstruction` | Rebuilding media and incremental-table SDK objects |
| `log_submission` | Calls to `run.log`, including synchronous SDK processing |
| `summary_update` | Submitting the non-media summary update |
| `sdk_finish_drain` | Waiting for SDK finish, outstanding uploads, and completion; includes error-path finish calls |
| `upload_error_check` | Inspecting SDK logs for failed uploads |
| `system_events` | Reading and replaying local system metrics |
| `console_logs` | Reading and replaying local console logs |

`other` accounts for time inside the measured run operation outside these
phases, including setup and cleanup. Phase counters count timed operations,
not HTTP requests: for example, advancing a buffered history iterator is not
necessarily a page fetch.

These are **elapsed client-operation timings**, not CPU or network profiles.
SDK uploads execute in the background during reconstruction and submission,
so `sdk_finish_drain` is only the remaining wait at finish, not total upload
time. Reconstruction-heavy results suggest investigating preparation work;
long finish waits suggest examining SDK transfer activity, retries, and target
latency. Neither proves that more parallelism will help.

The summary uses **summed per-run elapsed time**, not whole-job wall time.
Partition workers overlap. Project listing, import prechecks before replay,
shared mapping/index writes, artifacts, reports, sweeps, verification, and
partition scheduling are outside these run measurements. Compare with existing
stage durations in the manifest and target mapping to identify overhead outside
run replay. The timings show where each worker spends time; they do not measure
the speedup possible from running more workers. Use the same frozen runs on fresh
targets at different worker counts to establish that.

Each JSONL record includes stage, source run ID, target project for imports,
start time, process ID, status, exception type when failed, total duration,
phase durations, and operation counts. Export measurements include all attempts
and retry waits for that run invocation. Failed phases retain elapsed time.
Records append under a local filesystem lock, survive bundle payload pruning,
and contain no row data, API credentials, or request URLs. Timing-write failures
warn without changing the migration outcome. Abrupt process termination can
prevent an in-progress run's timing record from being written.

## History import path (`schema_version` 2)

Every record also carries `history_import` (`null` when it could not be
computed without failing the run, for example an export that errored):

| Field | Meaning |
| --- | --- |
| `requested` | The `--history-import` value the run was invoked with (`native`, `sdk`, or `null`) |
| `path` | `direct_copy` or `sdk_replay`; `null` on a failed export |
| `reason` | The eligibility or ledger reason behind the path (for example `keys_info_matches_footers`, `unsupported_metadata`, `target_unavailable`, `sdk_selected`) |
| `category` | The reason's fallback category |

A run fell back only when `requested` is `native` and `path` is `sdk_replay`;
`requested: "sdk"` with `reason: "sdk_selected"` means SDK replay was chosen,
not a fallback.

Semantics differ by stage: an **export** record's path is the *planned* path —
import can still fall back (for example when the target lacks the history
import API) — while an **import** record's path is what actually landed, read
back from `target/native_history_imports.json`. The emit line prints the same
path inline (`import phases consumer (success, 1.52s, direct_copy): ...`).
The summary groups runs into three paths: `direct_copy`, `fell back to
sdk_replay` (`requested` was `native`), with run counts and summed seconds
plus run counts per fallback reason, and `sdk_replay by choice` (`requested`
was `sdk` or unset), with run counts and summed seconds. Records written
before `schema_version` 2 have no `history_import` field and are counted
under path `unknown`.

## Sharing timings with W&B

When reporting a slow migration or unexpected fallbacks, send only
`BUNDLE/timings/runs.jsonl`. It contains run IDs, entity and project names,
durations, and the history-import path and reason — but no row data, config
or summary values, credentials, or request URLs. Never send the rest of the
bundle; see [docs/security.md](security.md) for what bundle payloads contain.
