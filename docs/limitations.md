# Limitations

This page is the honest accounting of what `wandb-migrate` cannot do, why, and what (if anything) you can do about it. Read it before you promise anyone an "identical" project.

## What "parity" means here

`wandb-migrate` verifies a migration by comparing the target project against the local export bundle, surface by surface: `verify-runs`, `verify-artifacts`, `verify-lineage`, `verify-reports`, and `verify-sweeps` each write a JSON report, and `audit` combines every report that is present into a single verdict. `audit` exits `0` only when every present report proves parity. Otherwise it writes the unresolved blocker categories to its output and exits `1`, classifying each blocker as one of:

- **`pipeline_actionable`** — the mismatch can be fixed by re-running pipeline stages: re-export the affected runs or artifacts, re-import them (typically with `import-runs --replace-existing-runs --yes` scoped to the failing ids — that flag deletes the selected target runs, so a real run requires `--yes`), and re-verify. See [troubleshooting.md](troubleshooting.md) for the repair loops.
- **`server_enforced`** — the W&B server does not expose any way, under customer credentials, to replicate the source state on the target. No pipeline rerun will clear these. They are documented below so you can decide whether they matter for your project.

Parity itself is field-scoped: the verifiers compare the fields the pipeline can actually control (run ids, configs, tags, history rows and steps, summaries, media content, artifact manifests, lineage edges, report specs, sweep configs and membership) and deliberately exclude fields the server generates itself (timestamps, creator identity, URL slugs). Those exclusions are listed explicitly in the next section — a verifier passing does not mean those fields match, it means they cannot match and are therefore out of scope.

## Server-enforced limits

These cannot be fixed by this tool. They are surfaced by `audit` as `server_enforced` blockers where they affect verification.

### Crashed run state cannot be replayed

**What you will observe.** A source run whose public state is `crashed` lands on the target as `finished` (or `failed`) — with all of its data (history, media, logs, artifacts, lineage) intact. `export-runs` and `import-runs` print a note listing the affected run ids so this is visible before the end of the pipeline; `verify-runs` reports the state divergence under `unsupported_state_run_ids` without failing those runs; and `audit` records it as a `server_enforced` blocker (exit `1`, because exact parity is genuinely not met). When such blockers are the only thing left, `migrate` states in its final message that the migration is complete and nothing further is repairable.

**Why.** The W&B SDK's exit-code path on `run.finish()` maps only to `finished`, `failed`, or `killed` — never `crashed`. No confirmed path under customer credentials sets a run's public state to `crashed`: the SDK finish exit codes, the explicit state mutations (`upsertBucket`, `updateRunState`), and direct filestream close payloads were all probed without producing it.

**Workaround.** None for `crashed`. Note that `killed` **can** be replayed: resuming the target run and finishing it with the exit code that maps to `killed` works, and both `import-runs` and `repair-run-states` use this path automatically. See [troubleshooting.md](troubleshooting.md) for the `repair-run-states` procedure.

### Pre-existing system-managed `wandb-history` sequences cannot be replaced

**What you will observe.** When internal artifact types are opted in, `verify-artifacts` reports target `wandb-history` versions that mismatch the source manifest entries — typically `v0` — on a target project where run replay had already generated its own history artifacts.

**Why.** The target server generates `wandb-history` artifacts itself during run replay, and once a system-managed sequence exists it cannot be deleted or replaced through any confirmed current-credential API: `artifact.delete()`, `artifact.collection.delete()`, `run.delete(delete_artifacts=True)`, and importer-style replay over the existing generated sequence were all probed without removing or replacing it — the generated `v0` remains the canonical version for parity checks.

**Workaround.** Import into a clean target project. On a fresh target, the pipeline's default behavior is already correct: internal artifact families (`run_table`, `wandb-events`, `wandb-history`, `wandb-run-incremental-table`) are excluded from artifact export/import/verify by default because the target server regenerates them from run replay. Only opt them in deliberately, and only before the target has diverged. Once a target project has wrong generated history, the fix is to delete the target project and re-import, not to repair the sequence in place.

### Instance-local artifact references cannot be migrated

**What you will observe.** `import-artifacts` prints a line for each artifact carrying instance-local reference entries, `verify-artifacts` records them under `instance_local_reference_artifacts` in its summary without failing its own gate, and `audit` reports an `instance_local_reference` blocker classified `server_enforced`.

**Why.** An artifact manifest can carry *reference* entries instead of file bytes. Two reference schemes only mean something where they were created. `wandb-artifact://<hex>/<path>` — produced whenever an artifact references another artifact's entry, including implicitly via `Artifact.add()` on a media object already stored elsewhere — embeds the *source instance's* artifact primary key, which names a different artifact (or nothing) on the target. `file://` names a path on whichever machine logged it.

The pipeline replays both verbatim rather than resolving them. Resolving is what the SDK's `add_reference()` does by default, and doing it here would mean looking a source-chosen identifier up under the operator's *target* credentials — walking and checksumming a local directory for `file://`, or binding whatever unrelated target artifact happens to hold that numeric id for `wandb-artifact://`. Replaying verbatim keeps the manifest faithful to the source, but the entry still points somewhere that does not exist on the target.

Because the target manifest is then a verbatim copy of the bundle's, every field `verify-artifacts` compares agrees — which is why these are reported as unsupported rather than passing silently as verified content. The equality is a tautology, not evidence.

**Workaround.** Re-log the referenced content as a file-backed artifact on the source before migrating, so the bytes travel with the bundle. There is no in-place repair: a cross-instance rewrite of reference targets would require resolving source ids against the source instance and re-pointing them at their target counterparts, which the pipeline does not do.

### Server-generated identity fields never match

**What you will observe.** The following fields differ between source and target, always:

- **Sweeps:** the sweep short id (and therefore its URL), creator, and timestamps.
- **Reports:** the report id, URL slug, timestamps, and view creator.
- **Artifacts:** the created-at timestamp (and artifact author and commit hash — the SDK `log_artifact` path does not recreate them).
- **Runs:** the creator identity and built-in creation timestamp. Every imported run is created by the importing identity at import time, not by the original author at the original time.

**Why.** These fields are assigned by the server at creation time under the credentials performing the import. No public or private API accepts client-specified values for them.

**Workaround.** None. The verifiers exclude these fields from comparison, so they do not fail verification — but be aware of them if a downstream consumer keys on source URLs, creator names, or creation timestamps.

For run creation time, new imports retain the original date as custom config
metadata: `wandb_migrate_source_created_at`. The importer adds it when the
exported source date is available, preserving any existing value across repeat
migrations. Verification checks this field. It does not
change the built-in creation timestamp or automatically fix report filters
that use `createdAt`. Existing destination runs are not automatically backfilled.
If this field alone is missing, verification still fails but identifies the
missing provenance separately. `migrate` does not recommend deleting and
recreating those runs just to add metadata.

### `wandb-run-incremental-table` artifact versions never verify byte-exactly

**What you will observe.** If you opt the `wandb-run-incremental-table` internal type into `verify-artifacts`, its versions always mismatch: the target increment files and digests differ from the source's.

**Why.** Increment entry names inside these artifacts embed a wall-clock timestamp taken at logging time. Replaying the table on the target necessarily produces new timestamps, so the entry names — and with them the file digests — can never match the source bytes, even though the table content is identical.

**Workaround.** Verify content instead of bytes: `verify-runs` compares incremental tables on canonical shape, and `verify-runs --deep-media` accumulates the increments on both sides and compares the resulting table cells. Leave this internal type excluded from artifact verification (the default). See [media.md](media.md) for how incremental tables are replayed.

## Structural-by-design surfaces

Reports and sweeps clone **structurally**, not byte-exactly: the pipeline targets content and membership parity, and the verifiers are written to that bar.

- **Reports.** A raw exported report spec is only renderable together with frontend view-ref objects whose ids point at the *source* view; carried into a new view they are dangling pointers that hang the report page. `import-reports` therefore rewrites source-project references and normalizes the spec through typed report models before saving, which regenerates the self-describing fields the target needs and drops UI-state keys the typed models do not know. `verify-reports` runs the expected side through the same rewrite and normalization, then compares display name, description, and the spec block by block. The result is a report with the same content, panels, and runsets — resolving against the migrated runs — under a new server-assigned identity.
- **Sweeps.** Sweeps are recreated through the same mutation the `wandb sweep` CLI uses, and member runs are created as native sweep members via the two-pass importing order (see [commands.md](commands.md)). `verify-sweeps` compares config, state, display name (when the source set one — the fallback title is the sweep id, which cannot match by definition), and run membership. Identity fields are server-generated, as listed above.

This is the design target, not a shortcut: for both surfaces, byte-exact replay is impossible under customer credentials (server-generated identity, server-normalized specs), and structural parity is what makes the target *usable* — reports that render and sweeps whose runs show up in the sweep workspace.

## Not migrated in this release

The following surfaces are not exported, imported, or verified. `wandb-migrate` neither reads nor writes them.

- **W&B Weave traces** — calls, feedback, ops, objects, datasets, and evaluations. A project that uses Weave heavily will migrate its runs, artifacts, reports, and sweeps, but **no trace data comes across**. If your project's essential evidence lives in Weave, this tool does not cover it in this release.
- **Workspaces (saved views)** — workspace layouts, saved panel configurations, and runset filters outside of reports.
- **Automations** — triggers, webhooks, and related configuration.
- **W&B Launch state** — queues, agents, and launch jobs.
- **Team/entity settings and membership.** The target entity (team or user) must exist on the target instance before you import — entities can only be created on the target server itself, and every writing `import-*` command fails fast when the target entity is missing (a `--dry-run` preview skips that precheck). A missing target *project* is created automatically; a missing *entity* is not. If the project cannot be created (due to server restrictions or missing credentials), the automatic project creation fails with an error indicating the project must be created first or permissions must be updated.
- **Run comments.** (Report comments are different: they can be replayed opt-in via `import-reports --include-comments`, with the caveats below.)
- **Project-level settings** beyond creating the project itself.

## Data-shape caveats

These surfaces migrate, but with a defined transformation you should know about.

- **Unsupported media kinds.** Three media types cannot be rebuilt on the target: `partitioned-table` and `joined-table` (their bytes live only in artifact part files, not run files) and `eval-table` (its data routes through Weave, which is not supported in this release). `verify-runs` lists their occurrences per run under `unsupported_media` rather than letting the verbatim placeholder copy pass as verified content. For partitioned/joined tables, the underlying part files may still migrate through the artifact surface; for `eval-table` there is no workaround. All other run-history media kinds are rebuilt and re-logged — see [media.md](media.md).
- **Serialized NumPy table columns.** Regular tables restore numeric arrays from `media/serialized_data/*.npz` sidecars. Missing, corrupt, or pickle-dependent sidecars fail staging or leave an unresolved import; they are not imported as nulls. Standard verification compares table shape. Use `verify-runs --deep-media` to compare restored array values.
- **Deep-media table comparison.** When the bundle staged a full table artifact, `verify-runs --deep-media` reads the exact target artifact and its sidecars. An absent or unresolvable target artifact is a verification failure. Bundles containing only run-file copies still compare those copies; deep verification cannot prove rows absent from the bundle.
- **Media table whose run-file copy is longer than its artifact.** When a media table's run-file copy holds more rows than its capped `run_table` artifact, export stages the artifact (its media-cell references rebuild; the run file's degrade to strings), so the extra run-file rows are not imported and `verify-runs` flags the difference — row-level merging of the two copies is not implemented.
- **Re-verifying pre-fix imports.** Standard shape-only verification can miss target artifacts clipped by an older importer: the target placeholder may still report the full in-memory row count. This PR does not automatically identify or repair old imports. Deep verification against a full source bundle can expose the loss; re-import the affected runs to repair it.
- **Sweep agent provenance.** No sweep agents run during importing, so agent records and per-run agent provenance beyond membership are not replayed. One exception: when the target refuses to move a fresh `PENDING` sweep straight to the source's `FINISHED`, `RUNNING` or `PAUSED` state (servers with the sweep state machine allow only a cancel from `PENDING`), `import-sweeps` registers a single agent with host `wandb-migrate` to start the sweep, and that agent record stays on the target sweep. Membership itself is native: target runs appear in the sweep workspace exactly as agent-produced runs would.
- **Report comments** (opt-in via `import-reports --include-comments`). The poster of a replayed comment is necessarily the importing identity — comment authorship is server-assigned from the authenticated context — so each replayed body carries the original commenter's plain display name and timestamp as a text prefix. Mention tokens (`@[Name](username)` and panel references) are flattened to plain text: the username may not exist on the target instance, or may belong to an unrelated user, and the panel reference points into the source view. Flattening also keeps the target server from emailing mentioned users during the replay.
- **Report authors byline.** The `authors` byline is replayed as plain display names with usernames blanked. The report page links each username to a profile on the rendering instance, so carrying source usernames across would produce dead links — or link to an unrelated same-username user on the target.
- **Time-anchored report filters.** Runset filters anchored on server-assigned timestamps (`createdAt`, `heartbeatAt`) are copied verbatim — there is no timestamp mapping that could restore their meaning — but imported runs are created at import time, so a source-side date window selects different runs (often none) on the target even though the specs compare equal. `import-reports` warns per affected report and records the keys in the mapping entry, and `verify-reports` lists them informationally without failing verification. The fix is manual: adjust the filter in the target report, or anchor it on something that survives migration (run ids, tags, config values).

## Environment constraints

- **Dependency pins.** `pyproject.toml` pins `wandb[media]==0.31.1` and `wandb-workspaces==0.4.13` to the tested releases; `uv sync` installs them automatically into the repo environment.
- **Bundles must live on a local filesystem.** Bundle files are protected by advisory `flock` locks, which are unreliable on NFS and other network filesystems. Keep the bundle directory on local disk, especially when running partitioned passes concurrently — see [partitioned-migration.md](partitioned-migration.md).
- **Throughput is bounded by W&B rate limits**, not by local CPU or bandwidth. Plan migration time accordingly, and when running partitions concurrently start with 2–4 parallel partitions rather than scaling wide.

## Where to go next

- Repair procedures for `pipeline_actionable` failures: [troubleshooting.md](troubleshooting.md)
- Full command reference: [commands.md](commands.md)
- Media replay details: [media.md](media.md)
- Large projects and concurrency: [partitioned-migration.md](partitioned-migration.md)
