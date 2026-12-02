# Security model

This page states what `wandb-migrate` treats as trusted, what it does not, and what an operator is responsible for. It exists because the tool's whole purpose is moving data across a trust boundary — typically from a multi-tenant instance you do not control to a dedicated one you do — so "where does this input come from" is a question with a real answer for every byte the pipeline touches.

## Trust boundaries

| Input | Trusted? | Why |
| --- | --- | --- |
| `WANDB_BASE_URL` / `WANDB_API_KEY` | Yes | Supplied by the operator's shell. |
| Command-line arguments | Yes | Supplied by the operator. |
| **Source project data** (run history, summaries, artifact manifests, run-file names, report specs, sweep configs) | **No** | Anyone who can log a run or artifact into the source project chooses these values. On a multi-tenant source that is not necessarily the operator. |
| **A bundle directory** | Yes, *if you produced it* | The bundle's indexes and manifests drive local file reads, uploads to the target, and deletions. See "Bundles are trusted input" below. |
| **Target project data** (read back by `verify-*`) | **No** | Same reasoning as the source; `verify-runs --deep-media` downloads target run files. |

## Source data is untrusted for filesystem purposes

The pipeline joins names supplied by the source server onto local paths: run-file names behind media placeholders, and artifact manifest entry paths. Both are user-controlled JSON on the source side, and the W&B SDK joins them onto a download root with a plain `os.path.join`, which does not stop a `..` component or an absolute path.

`wandb-migrate` therefore validates every such name before the download and re-checks where the SDK reports having written afterwards — the second check matters because the SDK joins the file name *the server returned*, not the one that was requested. A name that would escape the bundle is refused and recorded as a per-item error, the same way a genuinely missing file is: the export continues, and import falls back to the raw placeholder for that item.

Nothing about this is specific to a malicious actor. The same checks catch a source project whose data is merely malformed.

The same rule applies to URIs. An artifact manifest can carry *reference* entries — `s3://`, `gs://`, `file://`, `http(s)://` — and the SDK's `Artifact.add_reference()` defaults to resolving them: a `file://` reference is walked and checksummed, and an `http(s)://` reference is fetched. Doing that at import time would mean a source-chosen URI decides what the operator's machine reads and what it connects to. `wandb-migrate` therefore never re-resolves a bundled reference; it replays the path, digest, size, and extra fields the source manifest already recorded. That is also higher fidelity, since `verify-artifacts` compares against exactly those recorded values.

References whose target is instance-local — `file://`, which names a path on whichever machine logged it, and `wandb-artifact://`, which embeds the source instance's artifact id — are still migrated, because they are part of the artifact, but they cannot resolve on the target. `import-artifacts` prints one line per artifact carrying them, `verify-artifacts` records them as unsupported rather than letting a verbatim copy pass as verified content, and `audit` blocks on them. See [limitations.md](limitations.md).

## Bundles are trusted input

A bundle's `runs/index.jsonl`, `artifacts/index.jsonl`, and per-artifact `entries.jsonl` carry relative paths (`bundle_path`, `local_path`) that the pipeline resolves against the bundle root. Those paths decide which local files get read, which get uploaded to your target instance, and — for `prune-runs` — which get deleted.

Every one of those joins is containment-checked, so a path that escapes the bundle root is refused rather than followed. Treat that as defense in depth, not as a license: **do not import a bundle you did not produce yourself.** A bundle is a faithful copy of a source project's data, and importing it uploads that data into your instance under your credentials. The containment checks stop a bundle from reaching *outside itself*; they do not and cannot vet the content it legitimately carries.

If you receive a bundle from someone else, inspect `clone_spec.json` and `manifest.json` first, and prefer re-exporting from the source over importing a bundle of unknown provenance.

## Credentials

Credentials are read only from `WANDB_BASE_URL` and `WANDB_API_KEY`, never from command-line flags. This is deliberate and not merely stylistic: the W&B SDK captures `sys.argv` into `wandb-metadata.json` and uploads it to the target server with every imported run, so an `--api-key` flag would write the key in plain text into the project you are migrating into.

Two consequences for operators:

- **Do not add credential flags**, and do not wrap the CLI in something that puts a key in `argv`.
- **A migration uses two different keys** — source for the `export-*` commands, target for `import-*`, `verify-*`, and `repair-run-states`. Repoint the environment between stages rather than trying to hold both at once.

Identifiers that reach a URL path (entity, project, run id) are percent-encoded before the request is built, and `ProjectRef` rejects separators and control characters, so a value read out of a bundle cannot repoint an authenticated request at a different endpoint.

### Transport

`WANDB_BASE_URL` is used as given. If you point it at a plain `http://` endpoint, the API key travels as HTTP Basic auth over cleartext — the credential is base64-encoded, which is not encryption. Use `https://` for anything that is not a loopback address.

## What a bundle contains

A bundle is a verbatim copy of the source project's data. Nothing in it is redacted, because the tool's contract is exact parity and a redacted value would (correctly) fail verification. In particular a bundle can contain:

- run configs and summaries, including any credential that was logged as a config value;
- console logs, which are a common place for tokens to appear in practice;
- artifact file bytes and system-metrics rows.

Exception text that the pipeline records rather than raises has URL query strings stripped, because the object-store URLs behind artifact and run files are presigned and their query strings carry the signature. This covers every place such a message is persisted — `manifest.json`, `media_manifest.json`, the `target/*_mapping.json` files, the verify reports, and `ledgers/*/error.jsonl` — because all of them render the exception through one helper (`redaction.describe_exception`). Both message shapes are handled: the absolute URL that `requests` reports on an HTTP error, and the scheme-less `path?query` that urllib3 reports on a connection or retry failure. The rest of the message is kept for diagnosis.

Operator responsibilities that follow from this:

- **Treat a bundle as sensitive at rest.** Store it somewhere only the operator can read; the repo's `.gitignore` already excludes the conventional `.wandb-migrate/` location, but that is a convenience, not a control.
- **Do not attach a raw bundle to a support ticket.** Share the verify reports or the `audit` output instead.
- **Delete bundles when the migration is done.** `prune-runs` reclaims the heavy payloads of verified partitions while a migration is in flight; removing the directory is the end state.

## Reporting a vulnerability

Report suspected vulnerabilities according to [SECURITY.md](../SECURITY.md) (`security@coreweave.com`) rather than opening a public issue.
