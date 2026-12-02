# Run-history media

Media logged into run history with `run.log()` — `wandb.Image`, `wandb.Table`, `wandb.Html`, audio, video, Plotly and Bokeh charts, molecules, 3D objects, model graphs, trace trees, histograms — is part of the run surface and is migrated by `export-runs`, `import-runs`, and `verify-runs`. This page explains what the bundle captures, how importing rebuilds each media kind on the target, and what verification does and does not compare. For the full flag reference see [commands.md](commands.md); for the list of unsupported surfaces see [limitations.md](limitations.md).

## What export captures

W&B stores media logged through `run.log()` as placeholder dicts in history and summary rows (for example `{"_type": "image-file", "path": "media/images/...", ...}`), with the actual bytes uploaded as run files. Replaying those placeholder dicts verbatim into another project would produce dead references — placeholders pointing at files that only exist in the source project.

By default, `export-runs` therefore:

1. detects every media placeholder in the exported history and summary rows (including media nested inside user dict keys, batched image `filenames`, and image mask/box overlay paths);
2. downloads each referenced `media/...` run file into `runs/<id>/files/` in the bundle;
3. records every download — path, size, sha256, or the error if the download failed — in `runs/<id>/media_manifest.json`.

A failed media download is recorded in the manifest rather than aborting the run export; importing falls back to raw-dict replay for that placeholder (see below).

Pass `--media none` to skip the byte download and export placeholders only:

```bash
uv run wandb-migrate export-runs src-entity/src-project tgt-entity/tgt-project \
  --out .wandb-migrate/bundles/src-project --media none
```

A bundle exported with `--media none` still imports, but every file-backed media value degrades to raw-dict replay (inline histograms and trace trees carry their payload in the placeholder itself and still rebuild) and `verify-runs --deep-media` has nothing to compare against.

## How importing rebuilds media

`import-runs` inspects each placeholder's `_type`, rebuilds the corresponding real `wandb` media object from the bundled bytes, and re-logs it at the same key and step. The target run then re-uploads its own media files, so panels render from working target-local references instead of dead source-project ones. The import writes to the target by default; `import-runs BUNDLE --dry-run` (short form `-n`) reports what it would rebuild without touching the target.

Single-file placeholders (bytes live in one run file under the placeholder's `path`) are rebuilt directly:

| Placeholder `_type` | Rebuilt as |
| --- | --- |
| `image-file` | `wandb.Image` (caption preserved) |
| `audio-file` | `wandb.Audio` (caption preserved) |
| `video-file` | `wandb.Video` (caption and container format preserved) |
| `html-file` | `wandb.Html` (logged without style injection, so the bytes stay identical) |
| `table-file` | `wandb.Table` from the exported columns and rows (media cells rebuilt too — see [Tables with media columns](#tables-with-media-columns)) |
| `incremental-table-file` | native incremental replay or materialization — see [Incremental tables](#incremental-tables) |
| `plotly-file` | `wandb.Plotly` from the exported figure JSON |
| `bokeh-file` | Bokeh media object from the original file bytes (byte-identical relog) |
| `object3D-file` | `wandb.Object3D` (caption preserved) |
| `molecule-file` | `wandb.Molecule` (caption preserved) |
| `graph-file` | `wandb.Graph` — see [Model graphs and trace trees](#model-graphs-and-trace-trees) |

Two placeholder kinds carry their full payload inline, with no run file at all: `histogram` (rebuilt as `wandb.Histogram`; both the explicit `bins` list and the packed uniform-bin encoding are handled) and `wb_trace_tree` (see below).

### Raw-dict fallback

A placeholder that cannot be rebuilt — its bytes are missing from the bundle, or its `_type` is not supported — keeps its raw dict and is replayed as-is. The result is a dead reference in the target (the placeholder still points at source-project files), so `import-runs` reports every such value on stderr with the run id, a count, and a preview of the affected placeholders. Missing bytes usually mean the bundle was exported with `--media none` or the download errored during export (check `runs/<id>/media_manifest.json`); re-export the affected runs to stage the bytes.

## Batched media lists

Logging a list of media objects (`run.log({"k": [media, media, ...]})`) produces a batch-level placeholder rather than a list of single-file ones: `images/separated`, `audio`, `videos`, `html`, `object3D`, or `molecule`. Importing rebuilds these item-by-item and re-logs the result as a list, so the SDK re-emits the same batch placeholder shape on the target.

Some batch metadata only exists at the batch level and is lost when a media object is rebuilt from a file path — the SDK computes it only when the object is constructed from raw arrays or tensors. Importing restores that metadata from the source placeholder onto the rebuilt objects before re-logging:

- per-item captions on image, molecule, and video batches;
- video width and height;
- audio durations and sample rates.

Without this restoration the relogged batch would render, but captions and duration/dimension metadata would silently disappear from the target panels even though the media bytes are identical.

## Image overlays (masks and bounding boxes)

A `wandb.Image` logged with `masks=` or `boxes=` produces an `image-file` placeholder whose `masks` / `boxes` sub-dicts point at their own run files: each mask is a `media/images/mask/<...>.mask.png`, each box set a `media/metadata/boxes2D/<...>.boxes2D.json` (holding `box_data` and `class_labels`). Batched images carry the same per-item structures under `all_masks` / `all_boxes`. Separately, the SDK records each overlay's class names in the run **config**, under `_wandb["mask/class_labels"]` and `_wandb["bounding_box/class_labels"]` keyed `<history-key>_wandb_delimeter_<overlay-key>`. The media panel reads those singletons to draw the overlay toggle and legend; without them the target shows the image with no way to turn the overlay on.

Export and import handle all three pieces:

1. `export-runs` downloads the mask and box run files like any other referenced `media/...` path, and copies the two class-label singletons out of the source config into `overlay_singletons` in `runs/<id>/metadata.json` (user config stays filtered of `_wandb` internals, so config verification is unaffected).
2. `import-runs` restores those singletons on the target run right after it is created, then rebuilds each image with real `wandb.ImageMask` / `wandb.BoundingBoxes2D` objects so the SDK re-uploads the overlay files under target-local paths and re-publishes the singletons itself. Class ids come back from JSON as strings and are coerced to ints, because the SDK validator rejects string keys.

An overlay whose bytes are missing from the bundle or unreadable is **dropped, not fatal**: the image is still rebuilt and re-logged without that overlay, and `import-runs` prints `N image overlay(s) dropped, images re-logged without them` with the affected mask/box keys. That is a deliberate floor — an image without its overlay is what the source shows a user who lost the overlay file, whereas keeping the raw placeholder would lose the image too. Re-export the run to stage the bytes. When the class labels for an overlay key are not in its file and more than one history key carries that overlay key with *different* labels, import does not guess: the SDK's default `class_<id>` names apply rather than a wrong class map.

`verify-runs` compares the mask/box placeholders on their stable fields (the overlay `_type`, and the mask and box file digests, which survive a byte-identical relog — import therefore hands the SDK the source box file's exact value and attaches class labels recovered from the singletons to the object afterwards, so a source that logged boxes without explicit `class_labels` still verifies). For batched images whose source *summary* placeholder is a bare stub — `{"_type": "images/separated"}` with none of the `count`/`width`/`height`/`format`/`captions` the SDK computes on relog — verification no longer reports the target's fuller placeholder as a mismatch; every field the source does carry is still compared exactly.

## Tables with media columns

A `wandb.Table` that contains a media column (for example an `image` column of `wandb.Image` cells) does **not** store that media in the run file. The run-file `media/table/<key>_<step>_<hash>.table.json` is a *degraded reference table*: it has no `column_types`, and every media cell is collapsed to its class-name string (an image cell becomes the literal `"Image"`). The real per-cell media placeholders and their bytes live only in the run's `run_table` artifact, `run-<run-id>-<key>` — which the artifact surface excludes by default as a reserved internal family, on the assumption that the target regenerates it during run replay.

Left unhandled, that assumption drops the media: the target regenerates the table *structure* but never receives the image bytes, so the migrated table renders with dead cells. `export-runs` therefore closes the gap on the run surface. A table key that contains characters other than `[A-Za-z0-9_.-]` (a slash or a space, say `Detection/BBox Table`) gets its collection name *sanitized* by the SDK — non-matching characters stripped and a short CRC suffix appended, e.g. `run-<run-id>-DetectionBBoxTable-3eT8MA` — so export matches artifacts by the sanitized form of `run-<run-id>-<key>` as well as the literal one. The same run-file copy is also silently truncated by the SDK at `Table.MAX_ROWS` (10,000 rows): `run.log` writes `media/table/...table.json` through `_to_table_json`, which cuts `data` to the cap, while the `run_table` artifact keeps up to 200,000 rows. So the staging trigger is broader than media columns — export stages the artifact for any `table-file` placeholder whose backing `run_table` artifact embeds media (any `media/...` manifest entry), **or** whose run-file copy is missing/unreadable, **or** whose row count is at the cap (a copy below the cap is complete and is never overlaid).

Which artifact to stage is decided by the placeholder's own `artifact_path` reference, resolved to the exact `run_table` version. A plain table whose reference is absent or unresolvable keeps its run-file copy (recorded `skipped`) rather than overlaying a possibly wrong version.

For each such placeholder, export:

1. downloads the artifact's full `<key>.table.json` — whose cells are real `image-file` (etc.) placeholders — and overlays it onto the degraded run-file copy at the same bundle path;
2. stages the artifact's referenced media bytes (`media/images/...`) alongside it under `runs/<id>/files/`, recorded in `media_manifest.json` with `"source": "run_table_artifact"`.

Importing then rebuilds the table cell-by-cell: each media-placeholder cell becomes a real `wandb` media object (the same rebuild used for top-level placeholders), so the target re-uploads the images and the table renders with working media. If any cell's bytes are missing from the bundle, the whole table falls back to raw-dict replay (a table with holes is never logged); re-export the run to stage the bytes. `--media none` skips this staging along with the rest of the byte download. A per-table failure during export is recorded in `media_manifest.json` and skipped, never aborting the run export. Tables without media columns and below the row cap are untouched — their run-file copy is already complete.

For tables matched by a resolved `artifact_path`, export records the stored row count in `media_manifest.json`. Verification uses that count when the source artifact was already capped at 200,000 rows. A longer plain run-file copy is kept when the artifact is cap-shaped; a tie uses the artifact. Media tables use the artifact because its cells contain usable media references. If that drops rows from a longer run-file copy, export records no row-count waiver and verification reports the difference. Positional fallback matches also receive no waiver. Serialized numeric array columns are restored from their NPZ sidecars; export validates those sidecars before replacing the run-file copy. Missing, corrupt, or pickle-dependent arrays produce a staging error. Old bundles without recorded row counts keep the strict comparison.

`verify-runs --deep-media` compares these tables cell-by-cell (media cells are normalized the same way as top-level media), so a table whose images failed to migrate fails deep verification; the baseline `verify-runs` compares only the table's canonical shape (`ncols`/`nrows`).

## Incremental tables

Tables logged with `log_mode="INCREMENTAL"` appear in history as one `incremental-table-file` placeholder per logged step, each carrying that step's delta rows in its own run file and listing all prior increment files under `previous_increments_paths` — so every placeholder self-describes the full accumulated content up to its step.

### Native replay (default)

By default, `import-runs` replays each incremental series in its native log mode: it keeps one live `wandb.Table(log_mode="INCREMENTAL")` instance per series, appends each bundled increment's delta rows, and re-logs the same instance at the same step. The target gets a real incremental table that mirrors the source's log mode and increment-per-step structure — including the workspace's incremental preview behavior — and the replay recreates the `run-<id>-incr-<key>` client artifacts that back incremental tables on the server.

### Materialization

```bash
uv run wandb-migrate import-runs .wandb-migrate/bundles/src-project \
  --incremental-tables materialize
```

`--incremental-tables materialize` flattens each series into one regular, immutable table instead: at each step, the accumulated rows so far are re-logged as a plain `wandb.Table`, so the final step carries the complete table content. This mode renders all rows in the UI without the incremental preview cap, at the cost of a target log mode that differs from the source (immutable instead of incremental).

### Automatic fallback

A series whose increment numbering restarts under the same key (the source restarted the series; appending into the live table would duplicate rows) falls back to materialization, with a warning on stderr. A series with increments whose bytes are missing from the bundle cannot be materialized either — materialization accumulates the same increment files — so those values degrade to raw-dict replay; re-run `export-runs` for that run's partition to stage the missing bytes first.

### Exact increment replay is not possible

In both modes, byte-exact increment replay — identical increment files, hashes, and client-artifact versions — is server-enforced impossible: increment file entries embed wall-clock timestamps, so target increment files and digests always differ from the source's. `verify-runs` accounts for this by comparing tables on canonical shape and, with `--deep-media`, on accumulated content (see [Verification](#verification)).

## Model graphs and trace trees

Model graphs (`graph-file`) have no path-based constructor in the SDK, so importing reconstructs the `wandb.Graph` node-by-node and edge-by-edge from the exported graph JSON, assigning each node's attribute dict wholesale to preserve attribute keys and ordering. The re-serialized graph file on the target is content-identical to the source.

Trace trees (`wb_trace_tree`) embed their whole content inline in the placeholder as JSON-dumped strings (`root_span_dumps`, `model_dict_dumps`); there is no run file. Importing reconstructs the root span with the exact field set so the relogged placeholder matches the source byte-for-byte — and because the full content lives inline, the baseline verify already compares it completely, with no deep pass needed.

## Verification

`verify-runs` is read-only. It compares media placeholders between the bundle and the target on stable content fields and deliberately ignores fields that can never survive a correct relog into another project.

Compared (stable content):

- `_type`;
- sha256/size digests, for types whose relog is byte-identical (images, audio, video, HTML, Bokeh, 3D objects, molecules);
- captions, item counts, dimensions, durations;
- canonical table shape: `table-file` and `incremental-table-file` placeholders both collapse to `_type`/`ncols`/`nrows` (with cumulative row counts), so a materialized incremental table still compares equal to its source, and the log mode — which rebuilds cannot always preserve — is not compared;
- inline payloads (histograms, trace trees).

Ignored (per-upload volatility):

- `path`, `artifact_path`, and related target-local file references — always different on the target;
- sha256/size digests for types whose files are re-serialized during rebuild (tables, Plotly charts, graphs), where the digest changes even when the content is identical.

### Deep media verification

```bash
uv run wandb-migrate verify-runs .wandb-migrate/bundles/src-project --deep-media \
  --out .wandb-migrate/bundles/src-project/target/verification.json
```

The digest-ignored types above are exactly where the baseline check is structural only, and batched image and molecule placeholders never carried per-file digests in the first place. `verify-runs --deep-media` closes that gap: it downloads the target's backing media files and compares actual content:

- **Tables**: columns, row count, then cell-by-cell with float rounding (cells can hold nested media, which is normalized the same way as top-level values).
- **Incremental tables**: checked once per key at its final state, since each placeholder self-describes the full history. A natively replayed target is accumulated from its own increment files; a materialized target is read from its one complete table file.
- **Plotly charts**: full figure JSON, with autogenerated volatile trace ids dropped and floats rounded.
- **Model graphs**: full graph JSON (format, nodes, edges) with floats rounded.
- **Image and molecule batches**: per-file sha256 of bundled bytes against target bytes. The molecule batch placeholder lists only filenames, no per-file digests, so its content is checkable only with `--deep-media`.

Deep verification requires a bundle exported with `--media all` (the default). Pairs that cannot be deep-checked — for example when the bundle has no local bytes — are recorded as skipped in the report without failing verification; content mismatches fail it.

One class of missing target bytes is caught earlier than either check: run-file uploads the W&B SDK failed silently during import (the SDK finishes a run normally even when the server rejected some uploads). `import-runs` scans each run's SDK debug log after finish and fails that run's import outright — necessary because the baseline placeholder comparison looks clean in this case (the placeholders were re-logged correctly; only the backing bytes are missing) and only `--deep-media` would notice. See [troubleshooting.md](troubleshooting.md#n-run-file-uploads-failed-inside-the-wb-sdk).

## Media that is not rebuilt

Two placeholder families cannot be rebuilt in a target project in this release:

- `partitioned-table` and `joined-table`: their bytes live only in artifact part files, not run files;
- `eval-table`: its data routes through the W&B Weave product, which this tool does not migrate.

Importing replays these placeholders verbatim, so the target holds a dead reference whose copied fields would otherwise compare equal. `verify-runs` therefore lists their occurrences per run under `unsupported_media` in the verification report (the first 20 per run; the run's `unsupported_media_count` carries the full total) instead of letting the verbatim copy pass as verified content. See [limitations.md](limitations.md) for the complete list of unsupported surfaces.

For regular tables staged from artifacts, `verify-runs --deep-media` compares the source bundle with the exact target artifact, including decoded array values. It does not substitute the target's 10,000-row run-file preview. Failure to resolve or read that artifact fails the content check. Run-file-only bundles continue to compare run-file content.
