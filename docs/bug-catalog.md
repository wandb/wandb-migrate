# Bug catalog

Every bug found in wandb-migrate so far, its **class**, and what now stops
that whole class from coming back, in every component. The machine-checked
source is `tests/quality/bug_catalog.json`, and `tests/quality/test_bug_catalog.py` fails if a
guard test named there disappears.

**With every bug fix:**
1. Add an entry to `tests/quality/bug_catalog.json`.
2. Ask what *class* the bug belongs to, and whether that class's guard would
   have caught it. If not, strengthen the guard so that it does, in
   `tests/quality/test_bug_class_guards.py` or the live suite, not only at the fixed
   site.

## Classes and their guards

| Class | What went wrong | What guards it, across every component |
|---|---|---|
| server-semantics | The code assumed how the W&B server behaves (numbering, state derivation, materialization), and the server behaves differently | Live suite plus the independent source↔target oracle (`tests/live/`) |
| retry-bypass | An HTTP call skipped the retry policy, so one 429 failed a stage | `tests/quality/test_http_calls_retry.py`: an AST scan over all of `src/` |
| false-success | A command exited 0 while items failed, so pipelines continued past the gap | `test_no_new_command_that_can_only_exit_zero` plus per-command exit tests |
| silent-loss | A failure was swallowed, or recorded where verify/audit never looks | `test_no_new_broad_except_that_swallows_the_error`, `test_every_failure_export_records_is_consumed_by_verify_or_audit` |
| tolerance-masks-drift | A verify tolerance hid real drift, or failed on harmless noise | Tolerance tests in both directions |
| verify-compares-nothing | A check compared a value that is always empty or None | Parity oracle plus content-level tests |
| truncation | A paginated read stopped at the first page | `test_no_new_graphql_connection_without_pagination` |
| identity-mapping | A target object was looked up by source identity instead of through the mapping | Mapping-following tests plus the oracle |
| untrusted-input | Source or bundle data reached a path, URL or request unchecked | `tests/test_untrusted_data.py` |
| docs-drift | Shipped behavior and the docs/AGENTS.md contract disagreed | `tests/quality/test_docs_drift.py` |

The static guards freeze today's existing sites in
`tests/quality/bug_class_baseline.json`, per innermost function. Those counts
may only go down, and `scripts/coverage_gate.py` also compares the file with
the base branch's copy, so a baseline can't quietly grow. The JSON is the
source of truth for the current counts; this page doesn't copy them.

## Fixed

| Bug | Found | Fix | Class |
|---|---|---|---|
| `pii-audit-runner-ip-denied` | PR #6 live probe | Route authenticated audit requests through the shared static-egress CI runner | server-semantics |
| `pii-audit-rescan-hides-devin-findings` | PR #2 review | Keep the original masked Devin failure linked across comment rescans | silent-loss |
| `pii-audit-review-starts-before-pattern-status` | PR #2 review | Poll for the triggering head's status within a bounded wait while rechecking eligibility and approval | server-semantics |
| `pii-audit-flags-historical-template` | PR #6 live probe | Reword the live fixture and allowlist the exact benign pattern match in commit history | tolerance-masks-drift |
| `pii-audit-incomplete-rescan-preserves-success` | PR #2 review | Clear success on incomplete scans, preferring failure when findings are known | false-success |
| `pii-audit-comment-status-and-queue` | PR #2 AppSec review | Reuse only a matching Actions-recorded verdict, coalesce comments separately, and serialize status writers in a non-replacing job queue | server-semantics |
| `pii-audit-public-repo-trigger` | PR #2 AppSec review | Use the supported PR trigger and reject fork status writes across all audit events | server-semantics |
| `pii-audit-stale-verdict-resets-status` | PR #2 review | Ignore verdicts for an outdated head or snapshot before writing any status | server-semantics |
| `pii-audit-misses-commit-metadata-email` | PR #2 review | Scan Git author and committer emails with existing exceptions and masked field locations | silent-loss |
| `pii-audit-misses-conversation-comments` | PR #2 review | Scan all PR conversation comments and withhold success when pagination is incomplete | silent-loss |
| `pii-audit-flags-noreply-placeholders` | PR #2 review | Accept exact `noreply` and `no-reply` local parts and documented coding-agent addresses without new domain exceptions | tolerance-masks-drift |
| `pii-audit-rejects-metadata-only-changes` | PR #2 review | Accept deleted files and verify identical blob IDs for metadata-only changes | tolerance-masks-drift |
| `pii-audit-misses-parenthesized-phones` | PR #2 review | Recognize parenthesized area codes without a following space | silent-loss |
| `pii-audit-misses-labelled-birth-dates` | PR #2 review | Recognize slash dates and ISO dates under standard birth date labels | silent-loss |
| `pii-audit-misses-intermediate-commit-content` | PR #2 review | Scan the complete added-line diff of each PR commit | silent-loss |
| `stale-run-verification-contract` | #77 review: reports from before source-date checking still authorized pruning and partition skips | this change; bind the verification contract revision into the shared proof | false-success |
| `matching-array-nans-fail-deep-verification` | PR #80 review: identical decoded NaNs compared unequal | Compare corresponding numeric NaNs as equal; retain real differences | tolerance-masks-drift |
| `serialized-npz-cells-import-as-nulls` | PR #80 review: array values became JSON nulls | Restore NPZ values; compare decoded cells in deep verification and the independent oracle | silent-loss |
| `deep-table-verification-uses-truncated-preview` | PR #80 review: full source tables were compared against target previews | Read the exact target artifact for artifact-staged tables | tolerance-masks-drift |
| `manual-provenance-repair-docs` | #77 review: standard repair docs still directed metadata-only failures toward deletion | this change; exclude missing-provenance-only runs at every repair entry point | docs-drift |
| `missing-provenance-destructive-repair` | #77 review: an older import missing only source-date metadata received delete/recreate guidance | this change; classify the missing field separately and preserve those run identities | identity-mapping |
| `source-run-created-at-not-preserved` | field report: original run creation time existed only in the export bundle | this change; retained as verified destination config metadata | silent-loss |
| `artifact-version-gaps` | field report: skipped versions after gaps | #61 | identity-mapping |
| `import-artifacts-exit-0` | field report | #61 | false-success |
| `filestream-429-abort` | field report | #58, #60 | retry-bypass |
| `partial-replay-leaves-run-crashed` | field report | #60 | server-semantics |
| `standalone-replay-flips-state` | field report | #60 | server-semantics |
| `failed-runs-land-finished` | field report | #59 | server-semantics |
| `summary-histogram-trimmed` | field report | #45, #52 | server-semantics |
| `only-platform-limits-exit-1` | field report | #52 | false-success |
| `legacy-event-stream-overcount` | field report | #45 | server-semantics |
| `lineage-lost-for-replaced-creator` | lab | #49 | identity-mapping |
| `silent-sdk-upload-failure` | lab | #8 | silent-loss |
| `duplicate-run-pagination` | large-project test | 39771fd | truncation |
| `config-float-round-trip` | lab (shipped untested; now tested) | d08cb67 | tolerance-masks-drift |
| `run-file-digest-always-none` | gap audit: run files checked by size only | this change | verify-compares-nothing |
| `registry-graphql-no-retry` | bug-class review (same class as filestream-429) | this change | retry-bypass |
| `undocumented-flags` | drift test: 7 flags, 3 commands, a 4th destructive flag | this change | docs-drift |
| `untrusted-paths-and-uris` | security review | #5, #6 | untrusted-input |
| `artifact-slot-prediction` | max-effort review: the first #61 design guessed target slots and trusted stale mappings (4 reviewers reproduced it) | this change | identity-mapping |
| `retry-after-zero-tight-loop` | full scan: 429 + `Retry-After: 0` resent ~1.9M POSTs/s | this change | retry-bypass |
| `registry-retry-unbounded-wait` | review: `Retry-After` honored with no deadline (13 h per call) | this change | retry-bypass |
| `run-file-partial-download-uploaded` | full scan: partial bytes uploaded, file absent from verify | this change | silent-loss |
| `run-file-path-traversal` | full scan: source file names joined unchecked | this change | untrusted-input |
| `new-collection-404-not-recognized` | **live suite** on the labs: every new target collection failed (`HTTP 404: can't find artifact collection`); unit fakes never used the real message | this change | server-semantics |
| `logged-by-error-stored-as-data` | full scan (A6), **reproduced live**: a transient `logged_by()` error was stored as the producer | this change | silent-loss |
| `latest-alias-taken-by-later-version` | **live suite**: source `latest` on an older version; importing a newer one moved it on the target | this change | server-semantics |
| `required-ci-check-renamed` | retest: the ruleset requires check `test`, and CI had renamed the job to `gate`, so no PR could ever merge | this change | false-success |
| `abort-returns-before-killed-worker-exits` | retest: a CI flake traced to abort returning right after SIGKILL, with a worker still alive | this change | false-success |
| `run-table-row-cap-silent-truncation` | **live migration loop**: an SDK-replayed >10,000-row table with no media columns landed truncated; `stage_table_artifact_media` assumed no `media/` manifest entries meant the run-file copy was complete, but the SDK also caps that copy at `Table.MAX_ROWS` | this change | server-semantics |
| `run-table-version-bound-to-wrong-path` | **PR review**: identical table content logged repeatedly is deduped by the server to fewer `run_table` versions than run-file paths, so version-index matching bound the wrong version to a step's path (log A, log A, log B -> step 1 got B); placeholders now resolve their own `artifact_path` to the exact artifact | this change | identity-mapping |
| `wandb-core-timeout-not-pressure` | **PR #75 review** (wandb 0.31.1): wandb-core retries 429/5xx past the SDK's wait, so callers got a status-less `did not respond in time` error and importers moved on; it now counts as 504 pressure | this change | retry-bypass |
| `sweep-lookup-error-read-as-deleted` | **PR #75 review**: `find_sweep` returned None for any non-pressure error, so a failed read made `import-sweeps` create a duplicate sweep and repoint the mapping | this change | silent-loss |
| `sweep-settle-error-aborts-pass` | **PR #75 review**: an error re-checking one sweep in the pass-2 settle loop aborted `import-sweeps`, leaving the other sweeps unfinalized with no error recorded | this change | silent-loss |
| `sweep-pass2-listing-lag` | **live suite** (PR #75): the target runs listing lags right after `import-runs`, so pass 2 skipped finalizing states and could report native members as `needs-recreate` | this change | server-semantics |
| `sweep-pending-state-refused` | **prod migration test** (PR #75 branch): a FINISHED source sweep stayed `PENDING` because servers with the sweep state machine accept only a cancel from `PENDING`; PAUSED never replayed anywhere since the SDK refuses to pause a `PENDING` sweep. The importer now starts the sweep with `createAgent` first | this change | server-semantics |
| `run-table-artifact-row-limit` | **external migration gap analysis**: a `run_table` artifact over `Table.MAX_ARTIFACT_ROWS` (200,000) relogged under the default cap and silently lost rows while verify passed; a source that had itself hit the cap made verify fail a run that lost nothing. Import raises the cap to fit, export records the stored row count, and verify compares against it (`tables_capped_on_source`). Related: `run-table-row-cap-silent-truncation` | this change | truncation |
| `run-table-shorter-artifact-overwrote-longer-copy` | **PR #80 review**: staging overwrote a longer run-file table copy with a capped artifact copy and recorded only the shorter count; staging now keeps the longer copy for ref-matched plain tables and records its count | this change | silent-loss |
| `positional-table-match-earned-row-waiver` | **PR #80 review**: positional fallback staging recorded a row count a wrong-version match could misuse; `rows` is recorded only for ref-resolved matches | this change | identity-mapping |
| `serialized-array-columns-earned-row-waiver` | PR #80 review: unreadable array sidecars received a row waiver | Validate sidecars before staging; report errors without a waiver | silent-loss |
| `incremental-delta-nrows-read-as-source-cap` | **PR #80 review**: the parity oracle applied the source-cap rewrite to cumulative `incremental-table-file` nrows; it now caps only `table-file` | this change | tolerance-masks-drift |
| `media-table-run-file-copy-kept-over-artifact` | **PR #80 review**: the longer-copy rule kept a media table's run-file copy over its artifact, losing the artifact's media-file cell references (run-file media cells degrade to class-name strings); media tables now always stage the artifact and record no `rows` when run-file rows were dropped | this change | silent-loss |
| `positional-overlay-tie-kept-earlier-version` | **PR #80 review**: the keep rule applied to positional fallback let an earlier staged artifact block a later candidate for the same path; positional staging now always overlays unconditionally | this change | identity-mapping |
| `parity-oracle-ignored-preserved-run-file-rows` | **PR #80 review**: the parity oracle expected only a capped artifact's row count while the importer stages a strictly longer run-file copy instead, so preserved rows read as drift; it now expects the run-file count and compares run-file data | this change | tolerance-masks-drift |
| `parity-oracle-run-file-expectation-masked-lost-media` | **PR #80 review**: the parity oracle took the longer run-file copy as expected data and applied the cap waiver for media and serialized-column tables, accepting class-name cell strings where images may be lost; it now shares the importer's keep predicate and manifest-derived traits, so media/serialized tables keep the artifact expectation and the logged nrows | this change | tolerance-masks-drift |
| `abort-terminate-workers-returns-before-exit` | **Python 3.14/3.15 review**: `_abort_partition_executor` returned right after calling Python 3.14's `ProcessPoolExecutor.terminate_workers()`, which clears `_processes` and sends `SIGTERM` without joining or escalating to `SIGKILL` | this change | false-success |
| `abort-manager-thread-reap-race` | **CI Python 3.11 matrix**: `_ExecutorManagerThread` and `_abort_partition_executor` raced on `os.waitpid()` inside `Popen.poll()`, causing `process.kill()` to hit `ProcessLookupError` and return while `is_alive()` still reported `True` until the manager thread wrote `returncode` | this change | false-success |

## Open (known, tracked, not yet fixed)

| Bug | Class | Next step |
|---|---|---|
| `system-events-intermittent-partial-points` | server-semantics | Not reproducible: one live run's target held fewer system-event measurements at equal row counts, while the source itself was still changing. (1) Verify should wait out the settle window when measurement points are fewer, not only when rows are; (2) export should wait for system events to stabilize before staging them |
| `absolute-6-decimal-rounding` | tolerance-masks-drift | Replace digest-of-rounded-rows with a structured per-value comparison (`math.isclose` at float32 epsilon; exact `_timestamp`). A significant-digit attempt was reverted; it bucketed timestamps to 10,000 s |
| `run-group-tags-lost` | server-semantics | Root cause unknown. Add a non-destructive `repair-run-metadata`, and reproduce with the live suite |
| `media-dead-reference-passes-verify` | silent-loss | Verify reads `media_manifest.json` errors. A raw source placeholder on the target must fail |
| `skip-errors-artifacts-vanish` | silent-loss | `verify-artifacts` fails on `failed_artifact_exports`. This contradicts docs/commands.md today |
| `failed-runs-invisible-to-verify` | silent-loss | `verify-runs`/`audit` fail on `manifest.failed_runs` |
| `console-logs-count-only` | verify-compares-nothing | Compare line content, and fail on console-log export errors |
| `registry-unpaginated` | truncation | Paginate the 4 registry connections |
| `run-notes-not-verified` | verify-compares-nothing | Add `notes` to `_verify_run` (the oracle already compares it) |
| `import-reports-sweeps-exit-0` | false-success | Decide whether to exit 1 on per-item failures, as runs and artifacts do (a contract change) |
