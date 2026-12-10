"""Registry migration: export-registry / import-registry / verify-registry.

A registry LINK is an artifactMembership row joining a source ArtifactVersion
to an org-registry portfolio collection; it carries its own versionIndex
(assigned by link order) and collection-scoped aliases. Migration = replaying
links against already-migrated artifacts, resolved through applied
target/artifact_mapping.json entries (import-artifacts must run first;
mappings from several project bundles merge via --extra-bundle).

Beyond links, the surface carries registry settings (visibility, artifact
type allowlist, description, icon), collection metadata (description, tags),
artifact version tags, restricted-registry members/roles, and protected
aliases. Empty collections are recreated; automations are recreated
DISABLED when a same-name generic-webhook integration exists on the target
(Slack OAuth and secrets cannot be exported — those stay on a manual
checklist). Legacy team-level
`<team>/model-registry` projects are exported as portfolio sources when the
server's own migrator has not already copied them into an org registry;
recreating legacy registries on a modern target is impossible (new orgs are
write-blocked for legacy paths), so legacy records map into org registries.

Version-index parity is BEST-EFFORT by construction: LinkArtifactInput has no
index field and source collections can hold holes from unlinks. Verify
compares membership SETS and aliases; index drift is reported informationally.

See docs/registry-runbook.md.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from .ledger import JsonlLedger
from .pressure import RETRYABLE_HTTP_STATUSES, parse_retry_after
from .sdk_settings import application_headers
from .source_reads import export_retry_delays, export_retry_seconds, retry_wait
from .models import LedgerEvent, LedgerStatus, ProductArea

REGISTRY_INDEX = "registry/index.jsonl"
REGISTRY_REGISTRIES = "registry/registries.jsonl"
REGISTRY_COLLECTIONS = "registry/collections.jsonl"
REGISTRY_MAPPING = "registry_mapping.json"
REGISTRY_VERIFICATION = "registry_verification.json"
REGISTRY_PROJECT_PREFIX = "wandb-registry-"
# Default core registries always exist on the target (the server lazily
# creates them on the first registries read) and can never be created,
# deleted, or renamed — imports into them are merges.
DEFAULT_REGISTRIES = {"wandb-registry-model", "wandb-registry-dataset"}
LEGACY_MODEL_REGISTRY_PROJECT = "model-registry"
# Auto-managed aliases the server maintains itself: 'latest' always moves to
# the newest link, and every membership carries a 'v<N>' alias mirroring its
# versionIndex. Neither is a user alias — replaying a source 'v2' onto a
# target membership that lands at index v1 (source unlink holes cannot be
# replayed) would misaddress it and collide with a future real v2.
AUTO_ALIASES = {"latest"}
_VERSION_ALIAS_RE = re.compile(r"^v\d+$")


def _user_aliases(aliases) -> set[str]:
    return {a for a in aliases if a not in AUTO_ALIASES and not _VERSION_ALIAS_RE.match(a)}


_REGISTRY_NODE_FIELDS = """
          name entityName description
          access
          allowAllArtifactTypesInRegistry
          icon { name color }
          protectedArtifactAliases { alias }
          members { username role { name } }
          teamMembers { role { name } team { name } }
          totalArtifactCollections
          artifactTypes(includeAll: true) { edges { node { name } } }
          artifactCollections(first: 200) { edges { node {
            __typename name
            ... on ArtifactPortfolio {
              id
              description
              defaultArtifactType { name }
              tags { edges { node { name tagCategoryName } } }
              triggers { totalCount edges { node { name enabled description
                triggeringCondition { __typename
                  ... on FilterEventTriggeringCondition { eventType filter } }
                triggeredAction { __typename
                  ... on GenericWebhookTriggeredAction { requestPayload
                    integration { __typename
                      ... on GenericWebhookIntegration { name urlEndpoint } } }
                  ... on NotificationTriggeredAction { title message severity
                    integration { __typename
                      ... on SlackIntegration { teamName channelName } } }
                }
              } } }
              artifactMemberships(first: 500) { edges { node {
                versionIndex
                aliases { alias }
                artifact {
                  commitHash versionIndex
                  description
                  tags { name }
                  artifactSequence { name project { name entityName } }
                }
              } } }
            }
          } } }
"""

_MEMBERSHIPS_QUERY = f"""
query Registries($first: Int!) {{
  viewer {{
    organizations {{
      name
      orgEntity {{ name }}
      registries(first: $first) {{
        edges {{ node {{
{_REGISTRY_NODE_FIELDS}
        }} }}
      }}
    }}
  }}
}}
"""

# Legacy team-level model registry: a plain `model-registry` project under a
# TEAM entity holding portfolio collections. Collections the server's own
# migrator already copied carry a non-null modelRegistryMigratedArtifactCollection
# pointer — those are deduped (the org-registry scan sees the copies).
_LEGACY_PROJECT_QUERY = """
query LegacyModelRegistry($entity: String!, $project: String!) {
  project(entityName: $entity, name: $project) {
    isMigratedRegistryProject
    artifactCollections(first: 200) { edges { node {
      __typename name
      ... on ArtifactPortfolio {
        id
        description
        defaultArtifactType { name }
        modelRegistryMigratedArtifactCollection { id }
        tags { edges { node { name tagCategoryName } } }
        artifactMemberships(first: 500) { edges { node {
          versionIndex
          aliases { alias }
          artifact {
            commitHash versionIndex
            description
            tags { name }
            artifactSequence { name project { name entityName } }
          }
        } } }
      }
    } } }
  }
}
"""

_VIEWER_TEAMS_QUERY = "{viewer{teams(first: 100){edges{node{name}}}}}"


_GQL_TIMEOUT_SECONDS = 50.0


def _is_mutation(query: str) -> bool:
    """True for a write. Leading ``#`` comments and fragment definitions are
    skipped so a commented or fragment-first mutation is never retried as a
    read (reads retry ambiguous 5xx; writes must not)."""
    body = "\n".join(
        line for line in query.splitlines() if not line.lstrip().startswith("#")
    )
    return re.search(r"(^|[}\s])mutation\b", body) is not None


def _gql(query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
    """POST one GraphQL request, retrying server pressure safely.

    Reads retry 429/502/503/504 and connection errors; writes (mutations)
    retry only 429, which the server sends without applying the request — a
    502/504 or a dropped connection on a write is ambiguous (it may have
    landed), so it fails for operator review, the same rule every other
    import surface follows. Retry-After is honored but never shortens the
    jittered backoff, and every wait fits a wall-clock deadline
    (WANDB_MIGRATE_EXPORT_RETRY_SECONDS), so a server that keeps saying
    "later" cannot stall a registry pass past the budget.
    """
    base = os.environ["WANDB_BASE_URL"].rstrip("/")
    mutation = _is_mutation(query)
    retryable = {429} if mutation else set(RETRYABLE_HTTP_STATUSES)
    delays = iter(export_retry_delays())
    deadline = time.monotonic() + export_retry_seconds()
    while True:
        remaining = deadline - time.monotonic()
        try:
            resp = requests.post(
                f"{base}/graphql",
                json={"query": query, "variables": variables or {}},
                auth=("api", os.environ["WANDB_API_KEY"]),
                headers=application_headers(),
                # Under the 55s a W&B backend allows one request, and never
                # past the retry deadline.
                timeout=max(1.0, min(_GQL_TIMEOUT_SECONDS, remaining)),
            )
        except (requests.ConnectionError, requests.Timeout) as exc:
            if mutation:
                raise
            error: BaseException | None = exc
            status = None
            retry_after = None
        else:
            if resp.status_code not in retryable:
                break
            error = None
            status = resp.status_code
            retry_after = parse_retry_after(resp.headers.get("Retry-After"))
        # Both bounds apply: the attempt schedule AND the wall-clock deadline.
        wait = retry_wait(retry_after, next(delays, None))
        if wait is None or time.monotonic() + wait > deadline:
            if error is not None:
                raise error
            break
        reason = f"HTTP {status}" if status is not None else type(error).__name__
        _progress(f"registry graphql {reason}; retrying in {wait:.1f}s ...")
        time.sleep(wait)
    if resp.status_code >= 400:
        raise RuntimeError(
            f"graphql HTTP {resp.status_code}: {resp.text[:300]}"
        )
    body = resp.json()
    if body.get("errors"):
        raise RuntimeError(f"graphql: {body['errors'][0].get('message', body['errors'])[:300]}")
    return body["data"]


def _progress(msg: str) -> None:
    import sys

    print(f"wandb-migrate: {msg}", file=sys.stderr, flush=True)


def _collection_tags(coll: dict[str, Any]) -> list[dict[str, str]]:
    out = []
    for e in ((coll.get("tags") or {}).get("edges") or []):
        node = e["node"]
        tag = {"tagName": node["name"]}
        if node.get("tagCategoryName"):
            tag["tagCategoryName"] = node["tagCategoryName"]
        out.append(tag)
    return sorted(out, key=lambda t: (t.get("tagCategoryName", ""), t["tagName"]))


def _collection_automations(coll: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for e in ((coll.get("triggers") or {}).get("edges") or []):
        n = e["node"]
        cond = n.get("triggeringCondition") or {}
        act = n.get("triggeredAction") or {}
        integ = act.get("integration") or {}
        slack_name = (
            f"{integ.get('teamName', '')}#{integ.get('channelName', '')}"
            if integ.get("teamName")
            else None
        )
        out.append(
            {
                "name": n.get("name") or "",
                "enabled": bool(n.get("enabled")),
                "description": n.get("description") or "",
                "event_type": cond.get("eventType"),
                "event_filter": cond.get("filter"),
                "action_type": act.get("__typename"),
                "request_payload": act.get("requestPayload"),
                "notification": (
                    {k: act.get(k) for k in ("title", "message", "severity")}
                    if act.get("__typename") == "NotificationTriggeredAction"
                    else None
                ),
                "integration_type": integ.get("__typename"),
                "integration_name": integ.get("name") or slack_name,
            }
        )
    return out


def _registry_doc(org: dict[str, Any], reg: dict[str, Any]) -> dict[str, Any]:
    return {
        "org": org["name"],
        "org_entity": org["orgEntity"]["name"],
        "registry": reg["name"],
        "description": reg.get("description") or "",
        "access": reg.get("access"),
        "allow_all_types": reg.get("allowAllArtifactTypesInRegistry"),
        "artifact_types": sorted(
            e["node"]["name"] for e in (reg.get("artifactTypes") or {}).get("edges", [])
        ),
        "icon": reg.get("icon") or None,
        "protected_aliases": sorted(
            p["alias"] for p in (reg.get("protectedArtifactAliases") or [])
        ),
        "user_members": sorted(
            (
                {"username": m["username"], "role": (m.get("role") or {}).get("name", "")}
                for m in (reg.get("members") or [])
                if m.get("username")
            ),
            key=lambda m: m["username"],
        ),
        "team_members": sorted(
            (
                {"team": m["team"]["name"], "role": (m.get("role") or {}).get("name", "")}
                for m in (reg.get("teamMembers") or [])
                if m.get("team")
            ),
            key=lambda m: m["team"],
        ),
        "legacy": False,
    }


class _RegistryScanState:
    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []
        self.registries: dict[str, dict[str, Any]] = {}
        self.collections: dict[tuple[str, str], dict[str, Any]] = {}


def _scan_collections(
    state: _RegistryScanState,
    *,
    registry_name: str,
    org_name: str,
    org_entity: str,
    reg: dict[str, Any],
    coll_edges: list[dict[str, Any]],
    want_project: str | None,
    legacy: bool,
) -> None:
    for cedge in coll_edges:
        coll = cedge["node"]
        if coll.get("__typename") != "ArtifactPortfolio":
            continue  # sequences hosted in the project are not links
        if legacy and coll.get("modelRegistryMigratedArtifactCollection"):
            _progress(
                f"  legacy collection {coll['name']} already migrated server-side "
                "to an org registry; deduped (the org scan carries the copy)"
            )
            continue
        automations = _collection_automations(coll)
        m_edges = (coll.get("artifactMemberships") or {}).get("edges", [])
        in_scope = 0
        for medge in m_edges:
            m = medge["node"]
            art = m["artifact"]
            seq = art["artifactSequence"]
            src_project = f"{seq['project']['entityName']}/{seq['project']['name']}"
            if want_project and src_project != want_project:
                continue
            in_scope += 1
            state.records.append(
                {
                    "org": org_name,
                    "org_entity": org_entity,
                    "registry": registry_name,
                    "registry_description": reg.get("description") or "",
                    "registry_access": reg.get("access"),
                    "registry_allow_all_types": reg.get("allowAllArtifactTypesInRegistry"),
                    "registry_artifact_types": sorted(
                        e["node"]["name"]
                        for e in (reg.get("artifactTypes") or {}).get("edges", [])
                    ),
                    "collection": coll["name"],
                    "collection_type": (coll.get("defaultArtifactType") or {}).get(
                        "name", "model"
                    ),
                    "version_index": m["versionIndex"],
                    "aliases": sorted(
                        _user_aliases(a["alias"] for a in m.get("aliases", []))
                    ),
                    "version_tags": sorted(
                        t["name"] for t in (art.get("tags") or [])
                    ),
                    "version_description": art.get("description") or "",
                    "source_ref": f"{src_project}/{seq['name']}:v{art['versionIndex']}",
                    "source_commit_hash": art["commitHash"],
                    "legacy": legacy,
                }
            )
        if want_project and in_scope == 0 and m_edges:
            continue  # collection entirely out of scope
        state.collections[(registry_name, coll["name"])] = {
            "registry": registry_name,
            "collection": coll["name"],
            "collection_type": (coll.get("defaultArtifactType") or {}).get("name", "model"),
            "description": coll.get("description") or "",
            "tags": _collection_tags(coll),
            "membership_count": len(m_edges),
            "automations": automations,
            "legacy": legacy,
        }


@dataclass(frozen=True)
class RegistryExportOptions:
    # Only export memberships whose SOURCE artifact lives in this
    # entity/project (the project being migrated). None = all links.
    source_project: str | None = None
    # Also scan legacy `<team>/model-registry` projects (on by default; a
    # source with none is a fast no-op).
    include_legacy: bool = True


class RegistryBundleExporter:
    def export(self, *, bundle_root: Path, options: RegistryExportOptions) -> Path:
        bundle_root.mkdir(parents=True, exist_ok=True)
        ledger = JsonlLedger(bundle_root)
        # NOTE: this read has a server-side write side effect on a pristine
        # org — the first authenticated registries read lazily creates the
        # empty default model/dataset registries.
        data = _gql(_MEMBERSHIPS_QUERY, {"first": 100})
        state = _RegistryScanState()
        want = options.source_project
        for org in data["viewer"]["organizations"]:
            for redge in org["registries"]["edges"]:
                reg = redge["node"]
                if not reg["name"].startswith(REGISTRY_PROJECT_PREFIX):
                    continue
                # Inventory completeness guard: an under-privileged key makes
                # the server HIDE collections instead of erroring.
                listed = len(reg["artifactCollections"]["edges"])
                total = reg.get("totalArtifactCollections")
                if total is not None and listed < total:
                    _progress(
                        f"  warning: registry {reg['name']} lists {listed} of "
                        f"{total} collections — the credential likely lacks "
                        "access (use an org-admin key) or pagination overflowed"
                    )
                state.registries[reg["name"]] = _registry_doc(org, reg)
                _scan_collections(
                    state,
                    registry_name=reg["name"],
                    org_name=org["name"],
                    org_entity=org["orgEntity"]["name"],
                    reg=reg,
                    coll_edges=reg["artifactCollections"]["edges"],
                    want_project=want,
                    legacy=False,
                )
        if options.include_legacy:
            self._scan_legacy(state, want)
        # When scoped, keep only registries that own in-scope memberships or
        # collections; unscoped exports carry every registry (settings of
        # zero-link registries migrate too).
        if want:
            keep = {r["registry"] for r in state.records} | {
                k[0] for k in state.collections
            }
            state.registries = {k: v for k, v in state.registries.items() if k in keep}
        # Deterministic replay order: per collection by source versionIndex.
        state.records.sort(key=lambda r: (r["registry"], r["collection"], r["version_index"]))
        for rec in state.records:
            ledger.append(
                LedgerEvent(
                    stage="export",
                    area=ProductArea.REGISTRY,
                    status=LedgerStatus.SUCCESS,
                    source_id=_membership_key(rec),
                )
            )
        index = bundle_root / REGISTRY_INDEX
        index.parent.mkdir(parents=True, exist_ok=True)
        with index.open("w", encoding="utf-8") as fh:
            for rec in state.records:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
        with (bundle_root / REGISTRY_REGISTRIES).open("w", encoding="utf-8") as fh:
            for _, doc in sorted(state.registries.items()):
                fh.write(json.dumps(doc, sort_keys=True) + "\n")
        with (bundle_root / REGISTRY_COLLECTIONS).open("w", encoding="utf-8") as fh:
            for _, doc in sorted(state.collections.items()):
                fh.write(json.dumps(doc, sort_keys=True) + "\n")
        empty = [c for c in state.collections.values() if c["membership_count"] == 0]
        autos = sum(len(c["automations"]) for c in state.collections.values())
        _progress(
            f"registry export complete ({len(state.records)} membership(s), "
            f"{len(state.collections)} collection(s), {len(state.registries)} "
            f"registr(y/ies)"
            + (f"; {len(empty)} empty collection(s) — recreated at import when absent" if empty else "")
            + (
                f"; {autos} automation(s) inventoried — recreated DISABLED when a "
                "matching webhook integration exists on the target"
                if autos
                else ""
            )
            + ")"
        )
        return index

    def _scan_legacy(self, state: _RegistryScanState, want: str | None) -> None:
        try:
            teams = [
                e["node"]["name"]
                for e in _gql(_VIEWER_TEAMS_QUERY)["viewer"]["teams"]["edges"]
            ]
        except Exception as exc:
            _progress(f"  warning: could not enumerate teams for the legacy scan: {exc}")
            return
        for team in teams:
            try:
                data = _gql(
                    _LEGACY_PROJECT_QUERY,
                    {"entity": team, "project": LEGACY_MODEL_REGISTRY_PROJECT},
                )
            except Exception as exc:
                _progress(f"  warning: legacy scan of {team}/model-registry failed: {exc}")
                continue
            proj = data.get("project")
            if not proj:
                continue
            # Legacy registries can only be recreated as org registries on a
            # modern target (new orgs are write-blocked for legacy paths).
            registry_name = f"{REGISTRY_PROJECT_PREFIX}{team}-legacy"
            _progress(
                f"  legacy model registry found: {team}/model-registry -> will "
                f"import as org registry '{registry_name}' (legacy team "
                "registries cannot be recreated on modern targets)"
            )
            state.registries[registry_name] = {
                "org": "",
                "org_entity": "",
                "registry": registry_name,
                "description": f"Migrated from legacy {team}/model-registry",
                "access": "RESTRICTED",
                "allow_all_types": True,
                "artifact_types": [],
                "icon": None,
                "protected_aliases": [],
                "user_members": [],
                "team_members": [],
                "legacy": True,
            }
            reg_like = {"description": f"Migrated from legacy {team}/model-registry"}
            _scan_collections(
                state,
                registry_name=registry_name,
                org_name="",
                org_entity="",
                reg=reg_like,
                coll_edges=proj["artifactCollections"]["edges"],
                want_project=want,
                legacy=True,
            )


def _membership_key(rec: dict[str, Any]) -> str:
    return f"{rec['registry']}/{rec['collection']}/{rec['source_ref']}@{rec['source_commit_hash']}"


def _load_records(bundle_root: Path) -> list[dict[str, Any]]:
    index = bundle_root / REGISTRY_INDEX
    if not index.exists():
        raise FileNotFoundError(f"no registry index at {index}; run export-registry first")
    return [json.loads(line) for line in index.read_text().splitlines() if line.strip()]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _load_registry_docs(bundle_root: Path, records: list[dict[str, Any]]) -> dict[str, dict]:
    """registries.jsonl by name; derived from membership records for v1 bundles."""
    docs = {d["registry"]: d for d in _load_jsonl(bundle_root / REGISTRY_REGISTRIES)}
    for rec in records:
        docs.setdefault(
            rec["registry"],
            {
                "registry": rec["registry"],
                "description": rec.get("registry_description") or "",
                "access": rec.get("registry_access"),
                "allow_all_types": rec.get("registry_allow_all_types"),
                "artifact_types": rec.get("registry_artifact_types") or [],
                "icon": None,
                "protected_aliases": [],
                "user_members": [],
                "team_members": [],
                "legacy": rec.get("legacy", False),
            },
        )
    return docs


def _artifact_target_refs(bundle_root: Path) -> dict[str, str]:
    """source qualified ref -> target ref, from APPLIED artifact_mapping entries."""
    path = bundle_root / "target" / "artifact_mapping.json"
    if not path.exists():
        raise FileNotFoundError(
            f"no {path}; run import-artifacts first — registry links resolve through it"
        )
    doc = json.loads(path.read_text())
    out: dict[str, str] = {}
    for src, entry in (doc.get("artifacts") or {}).items():
        # Only versions that actually LANDED: a failed or previewed import
        # (applied False) must never be linked into a registry. Entries from
        # older bundles without the field count as applied.
        if isinstance(entry, dict) and entry.get("target_ref") and entry.get("applied", True) is True:
            out[src] = entry["target_ref"]
    return out


def _merged_artifact_target_refs(
    bundle_root: Path, extra_bundles: tuple[Path, ...]
) -> dict[str, str]:
    """Union of applied artifact mappings across every contributing bundle.

    Artifact migration is per project, so a registry that links artifacts
    from several projects has its mappings spread across several bundles —
    pass each project's bundle via --extra-bundle. Extras merge first and
    the registry bundle's own mapping (when it has one) wins on conflict;
    a bundle without a mapping file is skipped, but at least one bundle
    must contribute one.
    """
    merged: dict[str, str] = {}
    contributed = 0
    for b in (*extra_bundles, bundle_root):
        if not (Path(b) / "target" / "artifact_mapping.json").exists():
            continue
        contributed += 1
        for src, ref in _artifact_target_refs(Path(b)).items():
            if src in merged and merged[src] != ref:
                _progress(
                    f"  warning: {src} maps to both {merged[src]} and {ref}; "
                    f"using {ref} (from {b})"
                )
            merged[src] = ref
    if not contributed:
        raise FileNotFoundError(
            f"no target/artifact_mapping.json in {bundle_root} or any --extra-bundle; "
            "run import-artifacts for the linked projects first — registry links "
            "resolve through their applied mappings"
        )
    return merged


def _read_target_registry_state() -> tuple[
    dict[tuple[str, str, str], dict[str, Any]], dict[str, dict[str, Any]],
    dict[tuple[str, str], dict[str, Any]],
]:
    """One query against WANDB_BASE_URL: (memberships, registries, collections).

    memberships: (registry, collection, sequence ref of the linked version)
    -> {version_index, aliases (user aliases only), commit_hash, version_tags}.
    The sequence ref is what artifact_mapping.json records, so it is the
    join the importer replays through.
    registries: name -> settings incl. protected aliases and members.
    collections: (registry, collection) -> {id, description, tags, automations}.
    """
    data = _gql(_MEMBERSHIPS_QUERY, {"first": 100})
    memberships: dict[tuple[str, str, str], dict[str, Any]] = {}
    registries: dict[str, dict[str, Any]] = {}
    collections: dict[tuple[str, str], dict[str, Any]] = {}
    for org in data["viewer"]["organizations"]:
        for redge in org["registries"]["edges"]:
            reg = redge["node"]
            registries[reg["name"]] = _registry_doc(org, reg)
            for cedge in reg["artifactCollections"]["edges"]:
                coll = cedge["node"]
                if coll.get("__typename") != "ArtifactPortfolio":
                    continue
                collections[(reg["name"], coll["name"])] = {
                    "id": coll.get("id"),
                    "description": coll.get("description") or "",
                    "tags": _collection_tags(coll),
                    "automation_count": ((coll.get("triggers") or {}).get("totalCount")) or 0,
                    "automation_names": sorted(
                        e["node"].get("name") or ""
                        for e in ((coll.get("triggers") or {}).get("edges") or [])
                    ),
                }
                for medge in (coll.get("artifactMemberships") or {}).get("edges", []):
                    m = medge["node"]
                    art = m["artifact"]
                    seq = art["artifactSequence"]
                    seq_ref = (
                        f"{seq['project']['entityName']}/{seq['project']['name']}/"
                        f"{seq['name']}:v{art['versionIndex']}"
                    )
                    memberships[(reg["name"], coll["name"], seq_ref)] = {
                        "version_index": m["versionIndex"],
                        "aliases": _user_aliases(a["alias"] for a in m.get("aliases", [])),
                        "commit_hash": art["commitHash"],
                        "version_tags": {t["name"] for t in (art.get("tags") or [])},
                        "version_description": art.get("description") or "",
                    }
    return memberships, registries, collections


@dataclass(frozen=True)
class RegistryImportOptions:
    dry_run: bool = False
    create_registries: bool = True
    organization: str | None = None  # target org; default: sole org on the instance
    # Bundles of other migrated projects whose applied artifact mappings the
    # registry links resolve through (artifact migration is per project).
    extra_bundles: tuple[Path, ...] = ()
    # Skip access-control replication (members/roles + protected aliases).
    skip_acls: bool = False
    # DESTRUCTIVE opt-in: unlink target memberships (in bundle-known
    # collections) that no bundle record expects — a source unlink since the
    # last import, or a target-native link. Requires --yes on the CLI.
    prune_extra_memberships: bool = False


class RegistryBundleImporter:
    def import_bundle(
        self, *, bundle_root: Path, options: RegistryImportOptions
    ) -> tuple[Path, int]:

        records = _load_records(bundle_root)
        registry_docs = _load_registry_docs(bundle_root, records)
        collection_docs = {
            (d["registry"], d["collection"]): d
            for d in _load_jsonl(bundle_root / REGISTRY_COLLECTIONS)
        }
        mapping_path = bundle_root / "target" / REGISTRY_MAPPING
        mapping: dict[str, Any] = (
            json.loads(mapping_path.read_text()) if mapping_path.exists() else {}
        )
        mapping.setdefault("memberships", {})
        mapping.setdefault("registries", {})
        mapping.setdefault("collections", {})
        mapping.setdefault("version_tags", {})
        art_map = _merged_artifact_target_refs(bundle_root, options.extra_bundles)
        ledger = JsonlLedger(bundle_root)
        from wandb_migrate.source_reads import default_wandb_api

        api = default_wandb_api()
        org = options.organization or _sole_org_name()
        # Live target state, read once: applied memberships are reconciled
        # against it (a source alias added after the original link would
        # otherwise never reach the target, because applied records skip).
        target_memberships, target_registries, target_collections = (
            _read_target_registry_state()
        )
        ensured: set[str] = set()
        ok = reconciled = skipped = failed = 0

        def save() -> None:
            _write_mapping(mapping_path, mapping)

        def led(status, key, message, target_id=None, error_type=None) -> None:
            ledger.append(
                LedgerEvent(
                    stage="import",
                    area=ProductArea.REGISTRY,
                    status=status,
                    source_id=key,
                    target_id=target_id,
                    message=message,
                    error_type=error_type,
                )
            )

        # ---- pass 1: registries (create/adopt with settings + icon) ----
        for name, doc in sorted(registry_docs.items()):
            if name in ensured:
                continue
            try:
                if not options.dry_run:
                    created = _ensure_registry(api, org, doc, options, target_registries)
                    mapping["registries"].setdefault(name, {})[
                        "created" if created else "adopted"
                    ] = True
                    save()
                else:
                    state = "exists" if name in target_registries else (
                        "would create" if options.create_registries else "MISSING (--no-create-registries)"
                    )
                    _progress(f"  registry {name}: {state}")
                ensured.add(name)
            except Exception as exc:
                failed += 1
                led(LedgerStatus.ERROR, name, str(exc), error_type=type(exc).__name__)
                _progress(f"  registry {name} failed: {exc}")

        # ---- pass 2: memberships (links + alias reconciliation) ----
        for rec in records:
            key = _membership_key(rec)
            prior = mapping["memberships"].get(key)
            if prior and prior.get("applied"):
                try:
                    target_ref = art_map.get(rec["source_ref"])
                    got = (
                        target_memberships.get(
                            (rec["registry"], rec["collection"], target_ref)
                        )
                        if target_ref
                        else None
                    )
                    missing = (
                        sorted(_user_aliases(rec["aliases"]) - got["aliases"]) if got else []
                    )
                    if not missing:
                        skipped += 1
                        continue
                    if options.dry_run:
                        _progress(f"  would add alias(es) {missing} to {prior['target_ref']}")
                        continue
                    # Collection-scoped aliases on a portfolio-fetched
                    # artifact update the membership, not the sequence.
                    linked_art = api.artifact(prior["target_ref"])
                    for alias in missing:
                        linked_art.aliases.append(alias)
                    linked_art.save()
                    prior["aliases"] = sorted(set(prior.get("aliases", [])) | set(missing))
                    save()
                    led(LedgerStatus.SUCCESS, key, f"aliases reconciled: added {missing}",
                        target_id=prior["target_ref"])
                    reconciled += 1
                    _progress(f"  reconciled aliases on {prior['target_ref']}: added {missing}")
                except Exception as exc:
                    failed += 1
                    led(LedgerStatus.ERROR, key, str(exc), error_type=type(exc).__name__)
                    _progress(f"  alias reconciliation for {key} failed: {exc}")
                continue
            try:
                target_ref = art_map.get(rec["source_ref"])
                if not target_ref:
                    raise LookupError(
                        f"unresolved_source_artifact: {rec['source_ref']} has no applied "
                        "entry in target/artifact_mapping.json — migrate its project's "
                        "artifacts first"
                    )
                link_path = f"{org}/{rec['registry']}/{rec['collection']}"
                aliases = sorted(_user_aliases(rec["aliases"])) or None
                if options.dry_run:
                    _progress(f"  would link {target_ref} -> {link_path} aliases={aliases or []}")
                    continue
                later_already_applied = any(
                    r["registry"] == rec["registry"]
                    and r["collection"] == rec["collection"]
                    and r["version_index"] > rec["version_index"]
                    and (mapping["memberships"].get(_membership_key(r)) or {}).get("applied")
                    for r in records
                )
                linked = api.artifact(target_ref).link(link_path, aliases=aliases)
                target_index = getattr(linked, "version", None)
                if later_already_applied:
                    _progress(
                        f"  warning: {rec['registry']}/{rec['collection']} backfilled "
                        "out of source order (its project migrated after a sibling's) "
                        "— the server-managed 'latest' alias now points at this "
                        "version, which may not be the source's latest. Complete all "
                        "contributing projects before the first registry import to "
                        "preserve 'latest'."
                    )
                mapping["memberships"][key] = {
                    "applied": True,
                    "target_ref": f"{link_path}:{target_index}" if target_index else link_path,
                    "target_version_index": target_index,
                    "aliases": aliases or [],
                }
                save()
                led(LedgerStatus.SUCCESS, key, "linked",
                    target_id=mapping["memberships"][key]["target_ref"])
                ok += 1
                _progress(
                    f"  linked {rec['source_ref']} -> {link_path} "
                    f"(source v{rec['version_index']} -> target {target_index})"
                )
            except Exception as exc:  # one bad link must not abort the pass
                failed += 1
                mapping["memberships"][key] = {"applied": False, "error": str(exc)[:300]}
                save()
                led(LedgerStatus.ERROR, key, str(exc), error_type=type(exc).__name__)
                _progress(f"  membership {key} failed to import: {exc}")

        # ---- pass 3: collection metadata, version tags, ACLs, checklists ----
        curation_failed = self._apply_curation(
            api=api,
            org=org,
            options=options,
            records=records,
            registry_docs=registry_docs,
            collection_docs=collection_docs,
            art_map=art_map,
            mapping=mapping,
            save=save,
            led=led,
        )
        failed += curation_failed
        _progress(
            f"registry import complete ({ok} linked, {reconciled} alias-reconciled, "
            f"{skipped} already applied, {failed} failed)"
        )
        return mapping_path, failed

    def _apply_curation(
        self, *, api, org, options, records, registry_docs, collection_docs,
        art_map, mapping, save, led,
    ) -> int:
        failed = 0
        dry = options.dry_run
        # Re-read target state so collection ids/tags reflect the links just
        # made (collections are created by the links themselves).
        # Read target state in dry-run too: previews must reflect what
        # actually exists (reads are harmless).
        fresh_memberships, _, target_collections = _read_target_registry_state()

        # DESTRUCTIVE opt-in: prune target memberships absent from the bundle.
        if options.prune_extra_memberships:
            expected = {
                (r["registry"], r["collection"], art_map[r["source_ref"]])
                for r in records
                if r["source_ref"] in art_map
            }
            # Union with collections.jsonl: a collection emptied on the
            # source has no membership records left, but its extras must
            # still be prunable.
            bundle_colls = {(r["registry"], r["collection"]) for r in records} | set(
                collection_docs
            )
            pruned = mapping.setdefault("pruned_memberships", [])
            for k, v in sorted(fresh_memberships.items()):
                if (k[0], k[1]) not in bundle_colls or k in expected:
                    continue
                ref = f"{org}/{k[0]}/{k[1]}:v{v['version_index']}"
                if dry:
                    _progress(f"  would unlink extra target membership {ref} ({k[2]})")
                    continue
                try:
                    api.artifact(ref).unlink()
                    pruned.append({"membership": ref, "linked_artifact": k[2]})
                    save()
                    led(LedgerStatus.SUCCESS, ref, f"pruned extra membership ({k[2]})")
                    _progress(f"  unlinked extra target membership {ref} ({k[2]})")
                except Exception as exc:
                    failed += 1
                    led(LedgerStatus.ERROR, ref, str(exc), error_type=type(exc).__name__)
                    _progress(f"  prune of {ref} failed: {exc}")

        # Collection description + tags (portfolios are created bare by links).
        for (reg_name, coll_name), doc in sorted(collection_docs.items()):
            ckey = f"{reg_name}/{coll_name}"
            entry = mapping["collections"].setdefault(ckey, {})
            tgt = target_collections.get((reg_name, coll_name))
            if doc.get("membership_count") == 0 and tgt is None:
                if dry:
                    _progress(f"  would create empty collection {ckey} (type {doc['collection_type']})")
                    continue
                try:
                    # Collections normally exist only as a link side effect;
                    # an empty one is recreated through the portfolio-create
                    # mutation directly (type row ensured first).
                    _gql(
                        "mutation($in: CreateArtifactTypesInput!){"
                        "createArtifactTypes(input:$in){__typename}}",
                        {"in": {"entityName": org, "projectName": reg_name,
                                "artifactTypes": [{"name": doc["collection_type"]}]}},
                    )
                    type_id = _gql(
                        "query($e:String!,$p:String!,$t:String!){project(entityName:$e,name:$p)"
                        "{artifactType(name:$t){id}}}",
                        {"e": org, "p": reg_name, "t": doc["collection_type"]},
                    )["project"]["artifactType"]["id"]
                    _gql(
                        "mutation($in: CreateArtifactPortfolioInput!){"
                        "createArtifactPortfolio(input:$in){artifactCollection{id}}}",
                        {"in": {"entityName": org, "projectName": reg_name,
                                "artifactTypeID": type_id, "name": coll_name,
                                "description": doc.get("description") or None}},
                    )
                    entry["created_empty"] = True
                    entry["description_applied"] = bool(doc.get("description"))
                    save()
                    _progress(f"  created empty collection {ckey}")
                    tgt = {"description": doc.get("description") or "", "tags": []}
                except Exception as exc:
                    failed += 1
                    led(LedgerStatus.ERROR, ckey, str(exc), error_type=type(exc).__name__)
                    _progress(f"  empty collection {ckey} failed: {exc}")
                    continue
            if dry:
                todo = []
                if doc.get("description") and not entry.get("description_applied"):
                    todo.append("description")
                want_tags = {(t.get("tagCategoryName", ""), t["tagName"]) for t in doc.get("tags", [])}
                if want_tags and not entry.get("tags_applied"):
                    todo.append(f"tags {sorted(t[1] for t in want_tags)}")
                if todo:
                    _progress(f"  would apply {' + '.join(todo)} to collection {ckey}")
                continue
            if tgt is None:
                continue  # links failed; membership errors already recorded
            try:
                if doc.get("description") and tgt["description"] != doc["description"]:
                    _gql(
                        "mutation($in: UpdateArtifactPortfolioInput!){"
                        "updateArtifactPortfolio(input:$in){artifactCollection{id}}}",
                        {"in": {"artifactPortfolioID": tgt["id"], "description": doc["description"]}},
                    )
                    entry["description_applied"] = True
                    save()
                    _progress(f"  applied description to collection {ckey}")
                have = {(t.get("tagCategoryName", ""), t["tagName"]) for t in tgt["tags"]}
                want = {(t.get("tagCategoryName", ""), t["tagName"]) for t in doc.get("tags", [])}
                missing = want - have
                if missing:
                    _gql(
                        "mutation($in: CreateArtifactCollectionTagAssignmentsInput!){"
                        "createArtifactCollectionTagAssignments(input:$in){tags{name}}}",
                        {"in": {
                            "entityName": org,
                            "projectName": reg_name,
                            "artifactCollectionName": coll_name,
                            "tags": [
                                {"tagName": n, **({"tagCategoryName": c} if c else {})}
                                for c, n in sorted(missing)
                            ],
                        }},
                    )
                    entry["tags_applied"] = True
                    save()
                    _progress(f"  applied tag(s) {sorted(n for _, n in missing)} to collection {ckey}")
                self._recreate_automations(
                    org=org, ckey=ckey, doc=doc, tgt=tgt, entry=entry, save=save
                )
            except Exception as exc:
                failed += 1
                led(LedgerStatus.ERROR, ckey, str(exc), error_type=type(exc).__name__)
                _progress(f"  collection curation for {ckey} failed: {exc}")

        # Version descriptions: once per SOURCE artifact — the description
        # lives on the shared version node (any write through a link mutates
        # it), and the artifact pipeline only sets it at first import, so a
        # description added on the source afterwards must reconcile here.
        desc_by_source: dict[str, str] = {}
        for rec in records:
            if rec.get("version_description"):
                desc_by_source.setdefault(rec["source_ref"], rec["version_description"])
        for source_ref, want_desc in sorted(desc_by_source.items()):
            target_ref = art_map.get(source_ref)
            if not target_ref:
                continue
            if dry:
                _progress(f"  would set version description on {target_ref}")
                continue
            try:
                art = api.artifact(target_ref)
                if (art.description or "") != want_desc:
                    art.description = want_desc
                    art.save()
                    _progress(f"  set version description on {target_ref}")
            except Exception as exc:
                failed += 1
                led(LedgerStatus.ERROR, source_ref, str(exc), error_type=type(exc).__name__)
                _progress(f"  version description for {source_ref} failed: {exc}")

        # Version tags: once per SOURCE artifact — tags live on the shared
        # version node, so writing them per membership would rewrite the
        # same node repeatedly (and any write through a link mutates it).
        by_source: dict[str, set[str]] = {}
        for rec in records:
            if rec.get("version_tags"):
                by_source.setdefault(rec["source_ref"], set()).update(rec["version_tags"])
        for source_ref, tags in sorted(by_source.items()):
            entry = mapping["version_tags"].setdefault(source_ref, {})
            already = set(entry.get("applied_tags") or [])
            missing = sorted(tags - already)
            if not missing:
                continue
            target_ref = art_map.get(source_ref)
            if not target_ref:
                continue  # unresolved artifacts already failed their memberships
            if dry:
                _progress(f"  would tag {target_ref} with {missing}")
                continue
            try:
                art = api.artifact(target_ref)
                current = {t for t in (getattr(art, "tags", None) or [])}
                to_add = sorted(set(missing) - current)
                if to_add:
                    _gql(
                        "mutation($in: CreateArtifactTagAssignmentsInput!){"
                        "createArtifactTagAssignments(input:$in){tags{name}}}",
                        {"in": {"artifactID": art.id,
                                "tags": [{"tagName": t} for t in to_add]}},
                    )
                    _progress(f"  tagged {target_ref} with {to_add}")
                entry["applied_tags"] = sorted(already | tags)
                save()
            except Exception as exc:
                failed += 1
                led(LedgerStatus.ERROR, source_ref, str(exc), error_type=type(exc).__name__)
                _progress(f"  version tags for {source_ref} failed: {exc}")

        # ACLs: members/roles + protected aliases (post-links: linking with a
        # protected alias requires registry admin, so protecting first could
        # deny the import principal mid-replay).
        if options.skip_acls:
            _progress("  --skip-acls: registry members/roles and protected aliases not replicated")
            return failed
        for name, doc in sorted(registry_docs.items()):
            entry = mapping["registries"].setdefault(name, {})
            short = name.removeprefix(REGISTRY_PROJECT_PREFIX)
            members = list(doc.get("user_members") or []) + [
                {"team": m["team"], "role": m["role"]} for m in (doc.get("team_members") or [])
            ]
            want_protected = sorted(doc.get("protected_aliases") or [])
            if dry:
                todo = []
                if members and not entry.get("members_applied"):
                    todo.append(f"{len(members)} member grant(s)")
                if want_protected and not entry.get("protected_aliases_applied"):
                    todo.append(f"protected aliases {want_protected}")
                if todo:
                    _progress(f"  would apply {' + '.join(todo)} on registry {name}")
                continue
            try:
                if members:
                    registry = api.registry(short, organization=org)
                    have_users = {}
                    for m in registry.user_members():
                        # SSO principals can lack a username in their attrs;
                        # they are never grant targets we replay, so skip.
                        username = getattr(m.user, "username", None)
                        if username:
                            have_users[username] = m.role
                    have_teams = {}
                    for m in registry.team_members():
                        team_name = getattr(m.team, "name", None)
                        if team_name:
                            have_teams[team_name] = m.role
                    applied = []
                    for m in doc.get("user_members") or []:
                        try:
                            if m["username"] not in have_users:
                                registry.add_members(api.user(m["username"]))
                            if have_users.get(m["username"]) != m["role"]:
                                registry.update_member(api.user(m["username"]), role=m["role"])
                            applied.append(f"user:{m['username']}={m['role']}")
                        except Exception as exc:
                            entry.setdefault("member_warnings", []).append(
                                f"user {m['username']} ({m['role']}): {str(exc)[:150]}"
                            )
                            _progress(f"  warning: member user {m['username']} on {name}: {exc}")
                    for m in doc.get("team_members") or []:
                        try:
                            if m["team"] not in have_teams:
                                registry.add_members(api.team(m["team"]))
                            if have_teams.get(m["team"]) != m["role"]:
                                registry.update_member(api.team(m["team"]), role=m["role"])
                            applied.append(f"team:{m['team']}={m['role']}")
                        except Exception as exc:
                            entry.setdefault("member_warnings", []).append(
                                f"team {m['team']} ({m['role']}): {str(exc)[:150]}"
                            )
                            _progress(f"  warning: member team {m['team']} on {name}: {exc}")
                    if applied:
                        entry["members_applied"] = applied
                        save()
                        _progress(f"  applied member grant(s) on {name}: {applied}")
                if want_protected:
                    have = {
                        p["alias"]
                        for p in _gql(
                            "query($e:String!,$p:String!){project(entityName:$e,name:$p)"
                            "{protectedArtifactAliases{alias}}}",
                            {"e": org, "p": name},
                        )["project"]["protectedArtifactAliases"]
                    }
                    missing = sorted(set(want_protected) - have)
                    if missing:
                        _gql(
                            "mutation($in: AddProjectProtectedAliasesInput!){"
                            "addProjectProtectedAliases(input:$in){aliases}}",
                            {"in": {"entityName": org, "projectName": name, "aliases": missing}},
                        )
                        _progress(f"  protected alias(es) {missing} applied on {name}")
                    entry["protected_aliases_applied"] = want_protected
                    save()
            except Exception as exc:
                failed += 1
                led(LedgerStatus.ERROR, name, str(exc), error_type=type(exc).__name__)
                _progress(f"  ACL replication for {name} failed: {exc}")
        return failed

    def _recreate_automations(self, *, org, ckey, doc, tgt, entry, save) -> None:
        """Best effort: recreate a collection automation DISABLED when a
        same-name generic-webhook integration exists on the target. Slack
        integrations need OAuth and secrets are never exportable, so
        everything else lands on the manual checklist."""
        autos = doc.get("automations") or []
        if not autos:
            return
        done = entry.setdefault("automations", {})
        webhooks = None
        for auto in autos:
            name = auto.get("name") or ""
            if not name or done.get(name):
                continue
            if auto.get("action_type") != "GenericWebhookTriggeredAction" or not auto.get(
                "integration_name"
            ):
                done[name] = {
                    "skipped": "manual recreation required (Slack OAuth or "
                    "non-webhook action; integrations/secrets are not exportable)"
                }
                save()
                _progress(
                    f"  automation '{name}' on {ckey} NOT recreated — manual checklist"
                )
                continue
            if webhooks is None:
                data = _gql(
                    'query($e:String!){entity(name:$e){integrations(first:100){edges{node{'
                    '__typename id ... on GenericWebhookIntegration { name urlEndpoint }}}}}}',
                    {"e": org},
                )
                webhooks = {
                    e["node"].get("name"): e["node"]["id"]
                    for e in ((data.get("entity") or {}).get("integrations") or {}).get("edges", [])
                    if e["node"].get("__typename") == "GenericWebhookIntegration"
                }
            integration_id = webhooks.get(auto["integration_name"])
            if not integration_id:
                done[name] = {
                    "skipped": f"webhook integration '{auto['integration_name']}' not "
                    "found on the target entity — create it, then re-run import"
                }
                save()
                _progress(
                    f"  automation '{name}' on {ckey} NOT recreated — webhook "
                    f"integration '{auto['integration_name']}' missing on target"
                )
                continue
            try:
                _gql(
                    "mutation($in: CreateFilterTriggerInput!){"
                    "createFilterTrigger(input:$in){__typename}}",
                    {"in": {
                        "name": name,
                        "description": auto.get("description") or None,
                        # Always disabled: a live trigger would fire during
                        # replay of later imports; the operator enables it.
                        "enabled": False,
                        "scopeType": "ARTIFACT_COLLECTION",
                        "scopeID": tgt["id"],
                        "triggeringEventType": auto.get("event_type"),
                        "eventFilter": auto.get("event_filter") or "{}",
                        "triggeredActionType": "GENERIC_WEBHOOK",
                        "triggeredActionConfig": {
                            "genericWebhookActionInput": {
                                "integrationID": integration_id,
                                "requestPayload": auto.get("request_payload"),
                            }
                        },
                    }},
                )
                done[name] = {"recreated": True, "enabled": False}
                save()
                _progress(
                    f"  recreated automation '{name}' on {ckey} (DISABLED — enable "
                    "manually after reviewing the webhook)"
                )
            except Exception as exc:
                done[name] = {"skipped": f"recreation failed: {str(exc)[:200]}"}
                save()
                _progress(f"  automation '{name}' on {ckey} failed to recreate: {exc}")



def _target_user_exists(username: str) -> bool:
    try:
        data = _gql('query($u:String!){user(userName:$u){id}}', {"u": username})
        return bool(data.get("user"))
    except Exception:
        return False


def _target_team_exists(team: str) -> bool:
    try:
        data = _gql('query($e:String!){entity(name:$e){id isTeam}}', {"e": team})
        return bool((data.get("entity") or {}).get("isTeam"))
    except Exception:
        return False


def _sole_org_name() -> str:
    data = _gql("{viewer{organizations{name}}}")
    orgs = [o["name"] for o in data["viewer"]["organizations"]]
    if len(orgs) != 1:
        raise RuntimeError(
            f"target has {len(orgs)} organizations ({orgs}); pass --organization explicitly"
        )
    return orgs[0]


def _ensure_registry(
    api: Any,
    org: str,
    doc: dict[str, Any],
    options: RegistryImportOptions,
    target_registries: dict[str, dict[str, Any]],
) -> bool:
    """Create the registry when missing; returns True when created.

    Default core registries (wandb-registry-model/dataset) always exist on
    the target and can never be created or deleted — they are adopted, and
    imports into them are merges.
    """
    name = doc["registry"]
    short = name.removeprefix(REGISTRY_PROJECT_PREFIX)
    if name in target_registries or name in DEFAULT_REGISTRIES:
        try:
            api.registry(short, organization=org)
            return False
        except Exception:
            if name in DEFAULT_REGISTRIES:
                # Lazily created on first read; a miss here is a permission
                # problem, not a missing registry.
                raise
    else:
        try:
            api.registry(short, organization=org)
            return False
        except Exception:
            pass
    if not options.create_registries:
        raise LookupError(
            f"registry '{short}' does not exist on the target org '{org}' and "
            "--no-create-registries was set"
        )
    # Replicate the source registry's settings. Server-side access 'PRIVATE'
    # means organization-wide visibility and 'RESTRICTED' means restricted;
    # bundles from before settings capture default to restricted, the safer
    # of the two.
    visibility = "organization" if doc.get("access") == "PRIVATE" else "restricted"
    allow_all = doc.get("allow_all_types")
    artifact_types = None
    if allow_all is False:
        # The SDK derives allowAllArtifactTypesInRegistry from `not
        # artifact_types`, so a curated source allowlist must be passed
        # through explicitly. Types are APPEND-ONLY server-side (no delete
        # mutation exists), which is also why an over-broad list is never
        # invented here.
        artifact_types = list(doc.get("artifact_types") or [])
        if not artifact_types:
            artifact_types = None
            _progress(
                f"  warning: source registry '{short}' restricts artifact types "
                "but exports an empty allowlist; created allow-all (the SDK cannot "
                "express an empty allowlist)"
            )
    api.create_registry(
        name=short,
        visibility=visibility,
        organization=org,
        description=doc.get("description") or "migrated by wandb-migrate",
        artifact_types=artifact_types,
    )
    icon = doc.get("icon")
    if icon and icon.get("name") and icon.get("color"):  # ProjectIconInput requires both
        try:
            _gql(
                "mutation($in: UpsertModelInput!){upsertModel(input:$in){project{id}}}",
                {"in": {"entityName": org, "name": name,
                        "icon": {"name": icon["name"], "color": icon["color"]}}},
            )
        except Exception as exc:
            _progress(f"  warning: could not replicate icon on '{short}': {exc}")
    _progress(
        f"  created registry '{short}' ({visibility}"
        + (f", artifact types {artifact_types}" if artifact_types else ", all artifact types")
        + f") on org '{org}'"
    )
    if visibility == "restricted":
        _progress(
            "  note: a freshly created restricted registry has NO members beyond "
            "the creator — replicated member grants follow in the ACL pass; "
            "users absent from the target org are warned and skipped"
        )
    return True


def _write_mapping(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, sort_keys=True))


class RegistryLinkVerifier:
    def verify(
        self,
        *,
        bundle_root: Path,
        out: Path | None = None,
        extra_bundles: tuple[Path, ...] = (),
    ) -> dict[str, Any]:
        records = _load_records(bundle_root)
        registry_docs = _load_registry_docs(bundle_root, records)
        collection_docs = {
            (d["registry"], d["collection"]): d
            for d in _load_jsonl(bundle_root / REGISTRY_COLLECTIONS)
        }
        art_map = _merged_artifact_target_refs(bundle_root, extra_bundles)
        # Target memberships are keyed by (registry, collection, sequence ref
        # of the linked artifact): the sequence ref is what
        # artifact_mapping.json records, so it is the join the importer
        # actually replayed through. commitHash rides along as an
        # informational content check only (a re-logged version is not
        # guaranteed to reproduce it).
        target, target_registries, target_collections = _read_target_registry_state()

        # Registry-level parity: settings + ACLs are hard requirements now
        # that import replicates them; description/icon drift is
        # informational (an adopted pre-existing registry keeps its own).
        registry_results = []
        registries_failed = 0
        for reg_name, doc in sorted(registry_docs.items()):
            entry: dict[str, Any] = {"registry": reg_name, "ok": True, "mismatches": [], "info": []}
            got_reg = target_registries.get(reg_name)
            if got_reg is None:
                entry["ok"] = False
                entry["mismatches"].append("registry missing on target")
                registry_results.append(entry)
                registries_failed += 1
                continue
            if doc.get("legacy"):
                entry["info"].append(
                    "legacy source registry imported as org registry (team-level "
                    "model-registry projects cannot exist on modern targets)"
                )
            adopted_default = reg_name in DEFAULT_REGISTRIES
            want_access = doc.get("access")
            if want_access is not None and not adopted_default and not doc.get("legacy"):
                if got_reg["access"] != want_access:
                    entry["ok"] = False
                    entry["mismatches"].append(
                        f"visibility: source access {want_access}, target {got_reg['access']}"
                    )
            want_allow_all = doc.get("allow_all_types")
            if want_allow_all is not None and not adopted_default:
                if got_reg["allow_all_types"] != want_allow_all:
                    entry["ok"] = False
                    entry["mismatches"].append(
                        f"artifact-type allowlist mode: source allowAll={want_allow_all}, "
                        f"target allowAll={got_reg['allow_all_types']}"
                    )
            want_types = set(doc.get("artifact_types") or [])
            if not got_reg["allow_all_types"] and not want_types <= set(got_reg["artifact_types"]):
                entry["ok"] = False
                entry["mismatches"].append(
                    f"artifact types missing from target allowlist: "
                    f"{sorted(want_types - set(got_reg['artifact_types']))}"
                )
            want_protected = set(doc.get("protected_aliases") or [])
            got_protected = set(got_reg.get("protected_aliases") or [])
            if not want_protected <= got_protected:
                entry["ok"] = False
                entry["mismatches"].append(
                    f"protected aliases missing on target: {sorted(want_protected - got_protected)}"
                )
            want_users = {m["username"]: m["role"] for m in doc.get("user_members") or []}
            got_users = {m["username"]: m["role"] for m in got_reg.get("user_members") or []}
            for username, role in sorted(want_users.items()):
                if username not in got_users:
                    # A grant can only exist for a principal the target org
                    # has. An absent principal is org provisioning (seats,
                    # SSO), which the pipeline cannot do — informational.
                    if _target_user_exists(username):
                        entry["ok"] = False
                        entry["mismatches"].append(
                            f"member user missing on target: {username} ({role})"
                        )
                    else:
                        entry["info"].append(
                            f"member user {username} ({role}) not provisioned on the "
                            "target org — grant after the user exists (org-admin task)"
                        )
                elif got_users[username] != role:
                    entry["mismatches"].append(
                        f"member role differs for {username}: source {role}, target {got_users[username]}"
                    )
                    entry["ok"] = False
            want_teams = {m["team"]: m["role"] for m in doc.get("team_members") or []}
            got_teams = {m["team"]: m["role"] for m in got_reg.get("team_members") or []}
            for team, role in sorted(want_teams.items()):
                if team not in got_teams:
                    if _target_team_exists(team):
                        entry["ok"] = False
                        entry["mismatches"].append(f"member team missing on target: {team} ({role})")
                    else:
                        entry["info"].append(
                            f"member team {team} ({role}) does not exist on the target "
                            "— create the team (or map to its renamed successor) and "
                            "grant manually (org-admin task)"
                        )
                elif got_teams[team] != role:
                    entry["ok"] = False
                    entry["mismatches"].append(
                        f"member role differs for team {team}: source {role}, target {got_teams[team]}"
                    )
            extra_users = sorted(set(got_users) - set(want_users))
            if extra_users:
                entry["info"].append(
                    f"extra target members (informational; includes the import principal): {extra_users}"
                )
            if got_reg["description"] != (doc.get("description") or ""):
                entry["info"].append("description differs (informational)")
            src_icon, tgt_icon = doc.get("icon"), got_reg.get("icon")
            if src_icon and tgt_icon and (
                src_icon.get("name") != tgt_icon.get("name")
                or src_icon.get("color") != tgt_icon.get("color")
            ):
                entry["info"].append("icon differs (informational)")
            registry_results.append(entry)
            registries_failed += not entry["ok"]

        # Collection-level parity: description + tags are hard when the
        # bundle carries them (empty collections included — import recreates
        # them); automation recreated-vs-manual status is informational.
        collection_results = []
        collections_failed = 0
        for (reg_name, coll_name), doc in sorted(collection_docs.items()):
            entry = {
                "collection": f"{reg_name}/{coll_name}",
                "ok": True,
                "mismatches": [],
                "info": [],
            }
            got = target_collections.get((reg_name, coll_name))
            if doc.get("membership_count") == 0:
                entry["info"].append("empty on source (no versions to link)")
            if got is None:
                entry["ok"] = False
                entry["mismatches"].append("collection missing on target")
            else:
                if doc.get("description") and got["description"] != doc["description"]:
                    entry["ok"] = False
                    entry["mismatches"].append("description differs")
                want_tags = {(t.get("tagCategoryName", ""), t["tagName"]) for t in doc.get("tags", [])}
                got_tags = {(t.get("tagCategoryName", ""), t["tagName"]) for t in got["tags"]}
                if not want_tags <= got_tags:
                    entry["ok"] = False
                    entry["mismatches"].append(
                        f"tags missing on target: {sorted(n for _, n in want_tags - got_tags)}"
                    )
                src_autos = {a["name"] for a in doc.get("automations") or [] if a.get("name")}
                if src_autos:
                    got_autos = set(got.get("automation_names") or [])
                    recreated = sorted(src_autos & got_autos)
                    missing = sorted(src_autos - got_autos)
                    if recreated:
                        entry["info"].append(
                            f"automation(s) recreated DISABLED on target: {recreated} — "
                            "review and enable manually"
                        )
                    if missing:
                        entry["info"].append(
                            f"automation(s) requiring manual recreation: {missing} "
                            "(Slack OAuth / missing webhook integration / secrets)"
                        )
            collection_results.append(entry)
            collections_failed += not entry["ok"]

        results = []
        ok = failed = 0
        for rec in records:
            key = _membership_key(rec)
            entry = {"membership": key, "ok": True, "mismatches": [], "info": []}
            expected_target_ref = art_map.get(rec["source_ref"])
            if not expected_target_ref:
                entry["ok"] = False
                entry["mismatches"].append(
                    "source artifact has no applied entry in target/artifact_mapping.json"
                )
                results.append(entry)
                failed += 1
                continue
            keyt = (rec["registry"], rec["collection"], expected_target_ref)
            got = target.get(keyt)
            if got is None:
                entry["ok"] = False
                entry["mismatches"].append(
                    f"membership missing on target: {expected_target_ref} not linked "
                    f"into {rec['registry']}/{rec['collection']}"
                )
            else:
                want_aliases = set(rec["aliases"])
                if not want_aliases <= got["aliases"]:
                    entry["ok"] = False
                    entry["mismatches"].append(
                        f"aliases: expected {sorted(want_aliases)}, got {sorted(got['aliases'])}"
                    )
                want_vtags = set(rec.get("version_tags") or [])
                if not want_vtags <= got.get("version_tags", set()):
                    entry["ok"] = False
                    entry["mismatches"].append(
                        f"version tags missing on target: {sorted(want_vtags - got['version_tags'])}"
                    )
                want_vdesc = rec.get("version_description") or ""
                if want_vdesc and got.get("version_description", "") != want_vdesc:
                    entry["ok"] = False
                    entry["mismatches"].append("version description differs on target")
                if got["version_index"] != rec["version_index"]:
                    entry["info"].append(
                        f"version index drift (informational): source v{rec['version_index']} "
                        f"-> target v{got['version_index']}"
                    )
                if got["commit_hash"] != rec["source_commit_hash"]:
                    entry["info"].append(
                        "commit hash differs source vs target (informational; a "
                        "re-logged version need not reproduce it)"
                    )
            results.append(entry)
            ok += entry["ok"]
            failed += not entry["ok"]

        # Target memberships in bundle-known collections that no bundle record
        # expects: a link removed on the source after the last import, or one
        # created directly on the target. Informational — the pipeline never
        # unlinks; removing a registry pointer is an operator decision.
        expected_keys = {
            (r["registry"], r["collection"], art_map[r["source_ref"]])
            for r in records
            if r["source_ref"] in art_map
        }
        bundle_collections = {(r["registry"], r["collection"]) for r in records} | set(
            collection_docs
        )
        extras = [
            {
                "registry": k[0],
                "collection": k[1],
                "linked_artifact": k[2],
                "aliases": sorted(v["aliases"]),
                "version_index": v["version_index"],
            }
            for k, v in sorted(target.items())
            if (k[0], k[1]) in bundle_collections and k not in expected_keys
        ]
        report = {
            "surface": "registry",
            "registries": registry_results,
            "collections": collection_results,
            "memberships": results,
            "extra_target_memberships": extras,
            "summary": {
                "ok": failed == 0 and registries_failed == 0 and collections_failed == 0,
                "registries_checked": len(registry_results),
                "registries_failed": registries_failed,
                "collections_checked": len(collection_results),
                "collections_failed": collections_failed,
                "memberships_checked": len(results),
                "memberships_ok": ok,
                "memberships_failed": failed,
                "extra_target_memberships": len(extras),
                "failed_membership_keys": [r["membership"] for r in results if not r["ok"]][:100],
                "failed_registries": [r["registry"] for r in registry_results if not r["ok"]],
                "failed_collections": [r["collection"] for r in collection_results if not r["ok"]],
            },
        }
        dest = out or bundle_root / "target" / REGISTRY_VERIFICATION
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(report, indent=1, sort_keys=True))
        _progress(
            f"registry verification complete ({ok}/{len(results)} membership(s) ok, "
            f"{failed} failed; {len(registry_results) - registries_failed}/"
            f"{len(registry_results)} registr(y/ies) ok; "
            f"{len(collection_results) - collections_failed}/{len(collection_results)} "
            f"collection(s) ok"
            + (f"; {len(extras)} extra target membership(s), informational" if extras else "")
        )
        return report
