# W&B Registry Migration Runbook

Companion to [README.md](../README.md) and [docs/commands.md](commands.md)
(the run/artifact/report/sweep pipeline). This guide covers the **registry
surface**: replaying org registries from a source instance onto a target.
Every command below is the exact form validated end-to-end across two W&B
server instances:

- v1 links-only — initial 4/4, incremental re-migration
  (alias move/add, new collection, source unlink), multi-bundle resolution.
- **v2 full scope, clean slate** — 4 registries (both default
  core registries adopted, a restricted allow-all custom, an
  organization-visibility curated-allowlist custom), 10 memberships
  including media-bearing model artifacts and a dataset-type collection,
  model cards, tags, ACLs, protected aliases: verify **exit 0**, re-runs
  idempotent; post-import source edits (7 model cards + a version
  description) reconciled by re-running the same three commands.
- **Gap-closing round** — empty collection recreated, automation
  recreated DISABLED against a pre-created same-name webhook integration,
  and a source unlink pruned via `--prune-extra-memberships --yes`
  (dry-run previewed the exact unlink): verify exit 0, zero extras.
- **Phased-backfill round** — registry links spanning TWO
  projects, imported with only one project migrated (2 memberships failed
  individually, import exit 1, nothing dangling on the target), then the
  second project migrated and the same import re-run (2 linked, verify
  exit 0); the `latest`-steal caveat demonstrated and now warned on.

---

## Scope: what the registry surface migrates

**Hard parity (verify fails on drift):**

| Level | Migrated |
|---|---|
| Registry | name (org-scoped `wandb-registry-<x>`); visibility (organization/restricted); artifact-type allowlist (allow-all vs curated + type list — append-only, created right the first time); description and icon (replicated on create; drift after adoption or a later edit is informational in verify); **protected aliases** (applied after link replay); **member/team role grants** on restricted registries (exact roles) |
| Defaults | `wandb-registry-model` / `wandb-registry-dataset` are **adopted and merged into** — the server forbids creating/deleting them |
| Collection | created by link replay with correct type (model, dataset, custom); **description (model card, markdown verbatim)**; **tags** (with categories) |
| Membership | every link, replayed in frozen per-collection source order, resolved through applied artifact mappings — including one artifact linked into several registries, and registries spanning several project bundles (`--extra-bundle`); **user aliases** (server-managed `latest`/`v<N>` excluded); **version tags** and **version descriptions** (written once per source artifact — they live on the shared version node — and reconciled even when added on the source after the artifact migrated) |

**Also migrated (with caveats):**

- **Empty collections** — recreated on the target with their description
  and tags (validated 2026-09-10).
- **Automations** — recreated **DISABLED** when the action is a generic
  webhook and a same-name webhook integration already exists on the target
  entity (create the integration first; the operator reviews and enables).
  Slack actions and automations whose integration is missing stay on the
  manual checklist — OAuth handshakes and secrets are not exportable.
  Verify reports recreated-vs-manual per collection.
- **Extra target memberships** — pruned on request:
  `import-registry ... --prune-extra-memberships --yes` unlinks target
  memberships absent from the bundle (destructive; `--yes` required unless
  `--dry-run`, which previews every unlink). Without the flag, extras stay
  and verify reports them informationally.

**Reported, not migratable (informational in verify):**

- **Version-index drift** — source unlink holes compact (the server
  assigns indexes; no API accepts one); pin by alias, never `:vN`
- **Unprovisioned principals** — users/teams absent from the target org
  (seats/SSO/team creation are org-admin work; grants apply automatically
  once you re-run import after provisioning)

**Operational:** legacy `<team>/model-registry` scan (un-migrated team
registries export as org-registry records, deduped against server-migrated
twins; modern targets cannot host legacy team registries); inventory
completeness guards (totalCount cross-checks warn when an under-privileged
key silently hides collections — use an **org-admin** key); idempotent,
resumable imports (`target/registry_mapping.json` written after every
record); `--dry-run` previews; `--skip-acls` skips member/protected-alias
replication; v1 bundles still import.

**Known not covered:** membership audit history / timestamps / authorship,
registry starring, TTL re-activation (linking disables TTL server-side),
Slack automation recreation (OAuth) and webhook secrets, user/team
provisioning.

---

## What a registry link is (30 seconds of theory)

A registry entry is a **pointer, not a copy**: an `artifactMembership` row
joining an already-existing artifact version to a collection inside an
org-scoped `wandb-registry-<name>` project. By server design,
`versionIndex` is assigned `max+1` **by link order** — no
API can set it — and the server manages the `latest` and `v<N>` aliases
itself. Two consequences drive everything below:

1. **Artifacts migrate first.** Registry links resolve through the applied
   entries in each project bundle's `target/artifact_mapping.json`.
2. **Version indexes renumber when the source has unlink holes.** Parity
   contract = membership set + user aliases + curation; index drift is
   informational. Pin by alias.

---

## Prerequisites (both methods)

```bash
git clone https://github.com/wandb/wandb-migrate.git && cd wandb-migrate
uv sync && uv run pytest -q          # all tests green before you start
source ~/.wandb-migrate.env          # mode-600 env file, see the main runbook
```

**Hard gates — do not skip:**

1. **Org-admin credentials on BOTH instances.** Restricted registries and
   server-migrated legacy twins are invisible to lesser keys, and the
   export warns rather than fails when the inventory shrinks. ACL
   replication and protected aliases need admin on the target.
2. **Source artifacts live under TEAM entities** (the server rejects
   registry links to personal-entity artifacts).
3. **Target org known**: sole-org targets resolve automatically; multiple
   orgs require `--organization <name>` on import.
4. **Target principals provisioned** (optional but recommended): users and
   teams holding registry roles on the source should exist on the target
   org first — otherwise their grants are skipped with warnings and
   verify reports them informationally until a re-run after provisioning.

Registry stages use the **plain credential pair** (`WANDB_BASE_URL` /
`WANDB_API_KEY`): source creds for `export-registry`, target creds for
`import-registry` / `verify-registry`. Run foreground in a normal terminal.

**Note:** `migrate` and `migrate-batch` **skip verification by
default** — pass `--verify`, or run `verify-project` / `verify-batch`
afterwards. The commands below include `--verify` because registry links
must only replay onto verified artifacts.

---

## Method A — single project pair (exact validated commands)

One project holds the linked artifacts; the registry gets its own bundle.

```bash
source ~/.wandb-migrate.env
cd wandb-migrate
PROJ=.wandb-migrate/bundles/<project-bundle>
REG=.wandb-migrate/bundles/<registry-bundle>

# 1. Migrate the project the registry links (runs incl. media, artifacts,
#    lineage, reports, sweeps) — audit must prove parity:
uv run wandb-migrate migrate <src-entity>/<project> <tgt-entity>/<project> \
  --out "$PROJ" --verify

# 2. Export the registry surface (source creds):
export WANDB_BASE_URL="$WANDB_SRC_BASE_URL" WANDB_API_KEY="$WANDB_SRC_API_KEY"
uv run wandb-migrate export-registry --out "$REG" \
  --source-project <src-entity>/<project>

# 3. Import onto the target (target creds) — rehearse, then write:
export WANDB_BASE_URL="$WANDB_DST_BASE_URL" WANDB_API_KEY="$WANDB_DST_API_KEY"
uv run wandb-migrate import-registry "$REG" --extra-bundle "$PROJ" -n
uv run wandb-migrate import-registry "$REG" --extra-bundle "$PROJ"

# 4. Verify (exit 0 is the gate):
uv run wandb-migrate verify-registry "$REG" --extra-bundle "$PROJ"
```

`--source-project` scopes the export to memberships whose linked artifact
lives in that project — across **all** registries (defaults + customs).
Omit it for the whole-org inventory pass.

Import flags (both methods): `--organization <name>` (required with multiple
target orgs), `--no-create-registries`, `--extra-bundle <path>` (repeatable),
`--skip-acls`, `--prune-extra-memberships` (destructive; `--yes` required
unless `-n`), `-n`/`--dry-run`.

## Method B — batch (many project pairs, then one registry pass)

The registry surface stays ONE pass at the end: registries are org-level
objects spanning projects, so migrate all contributing projects first,
then resolve the registry bundle through every project bundle.

```bash
source ~/.wandb-migrate.env
cd wandb-migrate

# 1. Migrate every project pair (pairs.txt rows: "src-ent/proj tgt-ent/proj";
#    bundles land at .wandb-migrate/bundles/<src-ent>_<proj>_to_<tgt-ent>_<proj>):
uv run wandb-migrate migrate-batch pairs.txt --verify
# exit 0 = every pair verified; re-running retries only failures

# 2. ONE unscoped registry export (source creds) — captures every registry,
#    collection, and membership the org-admin key can see:
export WANDB_BASE_URL="$WANDB_SRC_BASE_URL" WANDB_API_KEY="$WANDB_SRC_API_KEY"
REG=.wandb-migrate/bundles/org-registries
uv run wandb-migrate export-registry --out "$REG"

# 3. Import, passing EVERY contributing project bundle (target creds):
export WANDB_BASE_URL="$WANDB_DST_BASE_URL" WANDB_API_KEY="$WANDB_DST_API_KEY"
uv run wandb-migrate import-registry "$REG" -n \
  --extra-bundle .wandb-migrate/bundles/<src-ent>_<projA>_to_<tgt-ent>_<projA> \
  --extra-bundle .wandb-migrate/bundles/<src-ent>_<projB>_to_<tgt-ent>_<projB>
  # ...one --extra-bundle per pair in pairs.txt
uv run wandb-migrate import-registry "$REG" \
  --extra-bundle .wandb-migrate/bundles/<src-ent>_<projA>_to_<tgt-ent>_<projA> \
  --extra-bundle .wandb-migrate/bundles/<src-ent>_<projB>_to_<tgt-ent>_<projB>

# 4. Verify with the same --extra-bundle list:
uv run wandb-migrate verify-registry "$REG" \
  --extra-bundle .wandb-migrate/bundles/<src-ent>_<projA>_to_<tgt-ent>_<projA> \
  --extra-bundle .wandb-migrate/bundles/<src-ent>_<projB>_to_<tgt-ent>_<projB>
```

Mappings merge across bundles (the registry bundle's own mapping wins on
conflict, with a warning). A membership whose artifact has no applied
mapping fails individually with `unresolved_source_artifact` — migrate that
project, add its bundle, re-run; one bad link never aborts the pass.
(Validated 2026-09-10 in the single-pair form — the batch form composes the
same stages; the registry trio itself was validated resolving a
registry-only bundle entirely through `--extra-bundle`.)

## What a writing import does, in order

1. **Registries**: create missing ones replicating visibility, allowlist,
   description, icon (defaults are adopted); `--no-create-registries` to
   fail instead.
2. **Links**: replay in frozen per-collection source order with user
   aliases; collections auto-created; alias adds/moves reconcile on
   re-runs.
3. **Prune** (only with `--prune-extra-memberships --yes`): unlink extra
   target memberships in bundle-known collections — runs before curation.
4. **Curation**: empty collections recreated with their descriptions;
   collection descriptions (model cards) + tags; automations recreated
   DISABLED (same-name webhook integration required) or checklisted;
   version descriptions + tags once per source artifact.
5. **ACLs** (skip with `--skip-acls`): member/team role grants (absent
   principals warned and skipped), then protected aliases — always after
   links, because linking a protected alias requires registry admin.

Everything records into `target/registry_mapping.json` after every step —
interrupted runs resume; a completed run re-runs as
`0 linked, … already applied, 0 failed` and reconciles later source edits
(new links, aliases, cards, tags, descriptions) without touching what
already matches.

Exit code: every record is attempted, then the import exits **1 when any
membership or curation step failed** (same contract as `import-runs`), so
a scripted sequence stops instead of verifying a knowingly incomplete
import. It also **warns when a link backfills out of source order** (its
project migrated after a sibling's) because the server-managed `latest`
alias moves to the most recently linked version — see "Partially migrated
projects" below.

## Reading the verification report

`target/registry_verification.json`; exit 0 requires **registries +
collections + memberships all ok**.

- Failures: missing membership/collection/registry, membership whose
  source artifact has no applied mapping entry, missing user aliases,
  version tags/description drift, collection description drift or missing
  collection tags, visibility/allowlist drift, missing protected aliases,
  and missing grants OR role drift for principals that EXIST on the target.
- Informational (never fail): version-index drift, commit-hash difference,
  extra target memberships/members, registry description/icon drift (all
  registries), the empty-on-source annotation (a missing empty collection
  still fails), automation recreated-vs-manual name lists, legacy-origin
  notes, unprovisioned principals (with the org-admin action spelled out).

## Partially migrated projects (phased backfill)

Registries are entity-level; artifacts are project-level. Importing the
registry while some contributing projects are NOT yet migrated is safe and
was validated in a two-phase test (2026-09-11):

- Resolvable links land; each unresolvable membership fails individually
  with `unresolved_source_artifact` naming the project to migrate, and the
  import exits 1 so scripts stop. Nothing dangles on the target: a
  collection simply shows fewer versions, and a collection whose members
  all come from unmigrated projects does not exist yet. Settings, cards,
  tags, and ACLs still apply.
- `verify-registry` exits 1 listing exactly the missing memberships and
  collections until the gap closes.
- After migrating the remaining projects, re-run the SAME import with
  their bundles added via `--extra-bundle`: only the previously-failed
  memberships link; everything else reports already applied; verify exits
  0. Validated: 2 failed → migrate project B → 2 linked → verify exit 0.
- **One caveat**: a membership backfilled after higher-index siblings
  steals the server-managed `latest` alias (the server moves `latest` to
  the most recently linked version). The importer warns at exactly that
  link. User aliases and verify are unaffected; when `latest` matters,
  migrate all contributing projects BEFORE the first registry import.

## Incremental re-migration

Source changed after a migration? Re-run steps 1–4 of your method: `migrate`
re-runs are resumable, export rewrites the registry files from live source
state, import reconciles only the deltas, verify gates. Validated deltas:
new versions/collections, alias moves and adds, model-card and tag and
version-description edits, source unlinks (surface as informational extras
— remove them with `import-registry ... --prune-extra-memberships --yes`,
or leave them; removal is an operator decision).

---

## Operator notes (unchanged truths)

- Version numbering with source holes compacts; consumers pin by alias.
- A restricted registry is admin-only until grants land; grants for
  unprovisioned users/teams need seats/teams created first (org-admin),
  then a plain `import-registry` re-run applies them.
- Automations: webhook-backed ones are recreated DISABLED once the
  same-name webhook integration exists on the target (review + enable);
  Slack-backed ones need manual re-creation (OAuth) — the mapping/report
  carries the checklist either way.
- Linked artifacts resolve to the *target* entity/project — `use_artifact`
  paths change.
- Linking disables the artifact's TTL policy server-side (W&B behavior).
- Legacy team Model Registry data lands as org registries on the target;
  before exporting a source upgraded from ≤0.72, check:
  1. whether any `wandb-registry-*` projects exist beyond the two defaults;
  2. whether any `<team>/model-registry` projects or `*-mr-migrated` twins exist;
  3. that no legacy-to-org auto-migration is currently in flight (wait for it to settle before exporting);
  4. that you are using an **org-admin** credential (restricted registries and migrated twins are hidden from lesser keys).
