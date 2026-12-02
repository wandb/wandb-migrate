"""Clone W&B Reports through a local bundle.

Reports are the narrative surface: text blocks, panel grids, and runsets that
reference the runs and artifacts of a project. The report *content* (the
viewspec) is client-writable through the ``upsertView`` mutation, so a report
can be replayed into a target project structurally exact. What cannot be
replayed is server-owned identity: the target report gets a fresh id, URL
slug, timestamps, and view creator, so this surface verifies as structural
rather than exact. The byline *is* replayed: the report page renders authors
from ``spec.authors``, so the importer carries the source authors across as
plain display names with usernames blanked (a source username on a different
instance is at best a dead profile link and at worst someone else's).
Comments (discussion threads) can be replayed too, opt-in via
``include_comments`` (off by default): they live server-side on the view, so
export always captures them through the same GraphQL query the report page
uses, and import re-posts them through ``createViewDiscussionComment`` when
asked. The poster of a replayed comment is necessarily the importing identity,
so each body is prefixed with the original commenter's plain display name and
timestamp, and mention tokens are flattened to plain text.

The pipeline mirrors the other surfaces: export raw viewspecs to a local
bundle first, import the target from the bundle, then verify the target against
the bundle. Importing rewrites only project refs that point at the source
project (runsets, panel project fields); runsets pointing at third projects
are preserved verbatim (their names — internal ids are re-resolved). The
rewritten spec is then round-tripped through ``wandb-workspaces``' typed
models before upsert: a raw spec minus its frontend ref objects is not
renderable (the report page hydrates panel-bank state from refs or from
self-describing typed fields, and refs cannot cross views), so the importer
must emit the normalized, self-describing shape — the same one
``Report.save()`` produces. Import reports after ``import-runs`` (and
``import-artifacts`` when reports link artifacts): run importing preserves
source run ids, which is what keeps rewritten runset selections resolvable.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from wandb_migrate import __version__
from wandb_migrate import target_precheck
from wandb_migrate.ledger import JsonlLedger
from wandb_migrate.pressure import server_pressure_from_exception
from wandb_migrate.redaction import describe_exception
from wandb_migrate.progress import Stopwatch, emit, format_progress
from wandb_migrate.source_reads import default_wandb_api, execute_graphql
from wandb_migrate.models import (
    CloneSpec,
    LedgerEvent,
    LedgerStatus,
    ProductArea,
    ProjectRef,
    utc_now_iso,
)


REPORTS_INDEX = "reports/reports.jsonl"
REPORT_MAPPING = "target/report_mapping.json"

# Spec keys the server owns or regenerates. The spec-side `discussionThreads`
# key is only the frontend's anchor cache — the comments themselves live
# server-side on the view and are replayed separately through the discussion
# API (see `_replay_comments`), so the stale anchors are dropped. Frontend ref
# objects (`ref`, `filtersRef`, `sortRef`, ...) carry a `viewID` pointing at
# the *source* report's view; persisting them into a target report leaves the
# renderer resolving dangling state and the report page hangs. Import drops
# them from the replayed spec and verify drops them from both sides, matching
# wandb_workspaces' own `_strip_refs` load behavior. `authors` is *not*
# dropped: the report page renders its byline from `spec.authors` (falling
# back to the view's creator — the importing identity — when it is empty), so
# the importer keeps the source byline as plain display names; see
# `_plain_name_author`.
_SERVER_OWNED_SPEC_KEYS = ("discussionThreads",)

# Keys that carry a project's instance-local internal id inside a
# project-shaped dict. They are re-resolved by the target server, so they are
# dropped whenever a project ref is rewritten or normalized.
_PROJECT_ID_KEYS = ("id", "internalId")

# Report comments (discussion threads) live server-side on the view, not in
# the spec, so they are exported through the same GraphQL query the report
# page uses and replayed through `createViewDiscussionComment`. The poster of
# a created comment is always the authenticated user (server-assigned), so
# original commenter identity is carried as a plain display name prefixed to
# each replayed body.
_VIEW_DISCUSSION_THREADS_QUERY = """
query WandbMigrateViewDiscussionThreads($viewID: ID!) {
  view(id: $viewID) {
    id
    discussionThreads {
      edges {
        node {
          id
          createdAt
          poster { name username }
          comments {
            edges {
              node {
                id
                createdAt
                body
                poster { name username }
              }
            }
          }
        }
      }
    }
  }
}
"""

_CREATE_VIEW_DISCUSSION_COMMENT_MUTATION = """
mutation WandbMigrateCreateViewDiscussionComment(
  $viewID: ID!
  $discussionThreadID: ID
  $body: String!
) {
  createViewDiscussionComment(
    input: {
      viewID: $viewID
      discussionThreadID: $discussionThreadID
      body: $body
      notifyAllSubscribers: false
    }
  ) {
    discussionThread { id }
    discussionComment { id }
  }
}
"""

# Comment bodies embed structured mention tokens: `@[Display Name](username)`
# for users (the server emails every mentioned username that resolves) and
# `&[Panel Title](panelRef)` for panels (the ref points into the *source*
# view's spec). Neither survives cloning — the username may not exist on the
# target instance (or worse, may belong to someone else) and the panel ref
# dangles — so replayed bodies flatten both to their plain display text.
_USER_MENTION_TOKEN = re.compile(r"@\[(?P<name>[^\]]*)\]\((?P<username>[^)]*)\)")
_PANEL_MENTION_TOKEN = re.compile(r"&\[(?P<title>[^\]]*)\]\((?P<ref>[^)]*)\)")
# A display name is free-form text set by the source account owner, and it is
# spliced into the replayed comment's attribution line. Cap it so one comment
# cannot carry an arbitrarily long header.
_MAX_ATTRIBUTION_LEN = 200


@dataclass(frozen=True)
class ReportExportOptions:
    report_ids: tuple[str, ...] = ()
    report_limit: int | None = None


# --------------------------------------------------------------------------- #
# Report connector: the only network boundary, injectable for tests.
# --------------------------------------------------------------------------- #


class ReportConnector:
    """Thin wrapper over the W&B views API.

    Listing goes through the public API's project-scoped report paginator;
    writes go through the same ``upsertView`` mutation ``wandb-workspaces``
    uses for ``Report.save()``. All GraphQL specifics live here so the
    exporter, importer, and verifier operate on plain dict records and stay
    unit-testable with a fake connector.
    """

    def iter_reports(self, project_path: str) -> Iterator[dict[str, Any]]:
        import wandb

        api = wandb.Api()
        for report in api.reports(path=project_path):
            yield _report_to_record(report)

    def normalize_spec(
        self,
        *,
        display_name: str,
        description: str,
        target_path: str,
        spec: dict[str, Any],
    ) -> dict[str, Any]:
        """Round-trip a raw viewspec through wandb-workspaces' typed models.

        A raw spec exported from the views API is *not* renderable once its
        frontend ref objects are stripped: the report page hydrates panel-bank
        state either from those refs (which point at the source view and
        cannot be carried across) or from self-describing typed fields
        (`type`, `flowConfig`, `localPanelSettings`, runset `project.id`, ...)
        that the frontend omits when refs are present. `upsertView` stores the
        spec verbatim, so importing a verbatim-minus-refs spec leaves the target
        report hanging instead of rendering. The typed round-trip — the same
        normalization `Report.save()` performs — regenerates the
        self-describing shape, including re-resolving every runset project's
        internal id against the target instance (network). It is deterministic
        and idempotent; UI-state fields the typed models do not know
        (e.g. `searchHistory`, `runNameTruncationType`) are dropped.
        """
        from wandb_workspaces.reports.v2 import interface as reports_interface
        from wandb_workspaces.reports.v2 import internal as reports_internal

        target = ProjectRef.parse(target_path)
        model = reports_internal.ReportViewspec.model_validate(
            {
                "displayName": display_name,
                "description": description,
                "project": {"name": target.project, "entityName": target.entity},
                "spec": spec,
            }
        )
        # `Report._from_model` indexes blocks[0]/blocks[-1]; specs that are
        # empty (or only empty paragraphs) would raise, so build them directly.
        if any(block != reports_internal.Paragraph() for block in model.spec.blocks):
            report = reports_interface.Report._from_model(model)
        else:
            report = reports_interface.Report(
                title=display_name,
                description=description,
                entity=target.entity,
                project=target.project,
            )
        report.width = model.spec.width  # _from_model does not carry width over
        normalized = report._to_model()
        return json.loads(normalized.spec.model_dump_json(by_alias=True, exclude_none=True))

    def upsert_report(
        self,
        *,
        target_path: str,
        display_name: str,
        description: str,
        spec: dict[str, Any],
        target_id: str | None = None,
        target_name: str | None = None,
    ) -> dict[str, Any]:
        """Create (``target_id=None``) or update a target report; returns id/name."""
        from wandb_workspaces.reports.v2 import gql as reports_gql
        from wandb_workspaces.reports.v2 import internal as reports_internal

        target = ProjectRef.parse(target_path)
        response = execute_graphql(
            default_wandb_api(),
            reports_gql.upsert_view,
            {
                "id": target_id,
                "name": target_name or reports_internal._generate_name(),
                "entityName": target.entity,
                "projectName": target.project,
                "description": description,
                "displayName": display_name,
                "type": "runs",
                "spec": json.dumps(spec),
            },
        )
        view = response["upsertView"]["view"]
        return {"id": view["id"], "name": view["name"]}

    def fetch_discussion_threads(self, view_id: str) -> list[dict[str, Any]]:
        """Read a view's discussion threads (report comments) with posters."""
        response = execute_graphql(
            default_wandb_api(),
            _VIEW_DISCUSSION_THREADS_QUERY,
            {"viewID": view_id},
        )
        view = response.get("view") or {}
        threads: list[dict[str, Any]] = []
        for edge in (view.get("discussionThreads") or {}).get("edges") or []:
            node = edge.get("node") or {}
            comments = [
                {
                    "id": comment.get("id"),
                    "created_at": comment.get("createdAt"),
                    "body": comment.get("body") or "",
                    "poster": comment.get("poster") or {},
                }
                for comment_edge in (node.get("comments") or {}).get("edges") or []
                if (comment := comment_edge.get("node") or {})
            ]
            threads.append(
                {
                    "id": node.get("id"),
                    "created_at": node.get("createdAt"),
                    "poster": node.get("poster") or {},
                    "comments": comments,
                }
            )
        return threads

    def create_discussion_comment(
        self,
        *,
        view_id: str,
        body: str,
        thread_id: str | None = None,
    ) -> dict[str, Any]:
        """Post a comment on a view; ``thread_id=None`` starts a new thread.

        The poster is server-assigned from the authenticated context (the
        importing identity) — original commenter identity cannot be set.
        """
        response = execute_graphql(
            default_wandb_api(),
            _CREATE_VIEW_DISCUSSION_COMMENT_MUTATION,
            {
                "viewID": view_id,
                "discussionThreadID": thread_id,
                "body": body,
            },
        )
        payload = response["createViewDiscussionComment"]
        return {
            "thread_id": payload["discussionThread"]["id"],
            "comment_id": payload["discussionComment"]["id"],
        }


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #


class ReportBundleExporter:
    def __init__(self, connector: ReportConnector | None = None) -> None:
        self._connector = connector or ReportConnector()

    def export(
        self,
        *,
        spec: CloneSpec,
        bundle_root: Path,
        options: ReportExportOptions | None = None,
    ) -> Path:
        options = options or ReportExportOptions()
        bundle_root.mkdir(parents=True, exist_ok=True)
        ledger = JsonlLedger(bundle_root)
        _ensure_clone_spec(bundle_root, spec)

        wanted = set(options.report_ids)
        index_path = bundle_root / REPORTS_INDEX
        _reset_file(index_path)
        emit(
            f"listing reports from {spec.source.path} ..."
        )
        exported = 0
        # Resolve the selected set before the loop so progress can report a
        # real denominator; report counts are small, so holding the list is
        # cheap next to the per-report work that follows.
        selected = [
            record
            for record in self._connector.iter_reports(spec.source.path)
            if not wanted or record["id"] in wanted
        ]
        total = len(selected)
        if options.report_limit is not None:
            total = min(total, options.report_limit)
        for record in selected:
            emit(
                f"exporting report "
                f"{format_progress(exported + 1, total)}: "
                f"{record.get('display_name') or record['id']} ..."
            )
            record["discussion_threads"] = self._connector.fetch_discussion_threads(
                record["id"]
            )
            record["content_digest"] = _content_digest(record)
            _append_jsonl(index_path, record)
            exported += 1
            ledger.append(
                LedgerEvent(
                    stage="export",
                    area=ProductArea.REPORTS,
                    status=LedgerStatus.SUCCESS,
                    source_id=record["id"],
                    target_id=record["id"],
                    payload={"display_name": record.get("display_name")},
                )
            )
            if options.report_limit is not None and exported >= options.report_limit:
                break

        manifest_path = bundle_root / "manifest.json"
        manifest = _read_json(manifest_path) if manifest_path.exists() else _base_manifest(spec)
        manifest["surface"] = _append_surface(manifest.get("surface"), "reports")
        manifest["reports_exported"] = exported
        _write_json(manifest_path, manifest)
        emit(
            f"report export complete ({exported} report(s) exported)"
        )
        return bundle_root


# --------------------------------------------------------------------------- #
# Import
# --------------------------------------------------------------------------- #


class ReportBundleImporter:
    def __init__(self, connector: ReportConnector | None = None) -> None:
        self._connector = connector or ReportConnector()

    def import_bundle(
        self,
        *,
        bundle_root: Path,
        target: ProjectRef | None = None,
        apply: bool = False,
        include_comments: bool = False,
        clear_time_filters: bool = False,
    ) -> Path:
        spec = CloneSpec.model_validate_json((bundle_root / "clone_spec.json").read_text())
        source, target = spec.source, target or spec.target
        if apply:
            target_precheck.ensure_target_project(target)
        ledger = JsonlLedger(bundle_root)

        mapping_path = bundle_root / REPORT_MAPPING
        mapping = _read_json(mapping_path) if mapping_path.exists() else {"reports": {}}

        records = _read_jsonl(bundle_root / REPORTS_INDEX)
        emit(
            f"importing {len(records)} report(s) into {target.path} "
            f"({'writing' if apply else 'dry-run'}) ..."
        )

        # Target listing fetched lazily, only when a record is about to be
        # created rather than updated. It feeds `_adoptable_target_report`,
        # which closes the duplicate-view crash window: report ids are
        # server-assigned, so a crash between `upsert_report` creating a view
        # and the mapping write recording it would otherwise make the rerun
        # create a second view.
        target_reports: list[dict[str, Any]] | None = None
        errors: list[dict[str, Any]] = []
        for position, record in enumerate(records, start=1):
            if apply:
                emit(
                    f"importing report {format_progress(position, len(records))}: "
                    f"{record.get('display_name') or record['id']} ..."
                )
            rewritten_spec = _prepare_import_spec(record["spec"], source, target)
            if clear_time_filters:
                rewritten_spec = _clear_time_anchored_filters(rewritten_spec)
            existing = mapping["reports"].get(record["id"]) or {}
            # Re-importing an already-applied report updates the same target view
            # instead of creating a duplicate.
            applied_before = bool(existing.get("applied"))
            display_name = record.get("display_name") or "Untitled Report"
            description = record.get("description") or ""
            time_anchored_keys = _time_anchored_filter_keys(record.get("spec") or {})
            if time_anchored_keys:
                # The filter values are copied verbatim (there is no timestamp
                # mapping that could restore their meaning), so the imported
                # report can silently show different runs — or none. Warn per
                # report and record the keys in the mapping entry.
                if clear_time_filters:
                    emit(
                        f"  cleared time-anchored filter key(s) "
                        f"{', '.join(time_anchored_keys)} on import"
                    )
                else:
                    emit(
                        f"  warning: report {display_name!r} filters "
                        f"runs on time-anchored key(s) "
                        f"{', '.join(time_anchored_keys)}; imported runs receive "
                        "new server-assigned timestamps, so these filters may "
                        "select different runs (or none) on the target — review "
                        "the filter in the target report"
                    )
            try:
                if apply:
                    import_spec = self._connector.normalize_spec(
                        display_name=display_name,
                        description=description,
                        target_path=target.path,
                        spec=rewritten_spec,
                    )
                    target_id = existing.get("target_id") if applied_before else None
                    target_name = existing.get("target_name") if applied_before else None
                    adopted = False
                    if not applied_before:
                        if target_reports is None:
                            target_reports = list(
                                self._connector.iter_reports(target.path)
                            )
                        candidate = _adoptable_target_report(
                            target_reports,
                            mapping["reports"],
                            display_name=display_name,
                            description=description,
                            import_spec=import_spec,
                        )
                        if candidate is not None:
                            target_id = candidate["id"]
                            target_name = candidate.get("name")
                            adopted = True
                            emit(
                                f"  adopting existing target report "
                                f"{target_id} for {record['id']} (matching "
                                "unmapped view, likely from an interrupted import)"
                            )
                        else:
                            # Write-ahead marker: if the create below succeeds
                            # but the process dies before the applied entry is
                            # written, the rerun sees `creating` and the
                            # adoption scan above picks the orphan up.
                            _merge_report_mapping(
                                mapping,
                                {
                                    record["id"]: {
                                        "target_id": None,
                                        "target_name": None,
                                        "target_project": target.path,
                                        "applied": False,
                                        "status": "creating",
                                        "threads": dict(existing.get("threads") or {}),
                                    }
                                },
                            )
                            _write_json(mapping_path, mapping)
                    result = self._connector.upsert_report(
                        target_path=target.path,
                        display_name=display_name,
                        description=description,
                        spec=import_spec,
                        target_id=target_id,
                        target_name=target_name,
                    )
                    thread_mapping = (
                        self._replay_comments(
                            record, target_view_id=result["id"], existing=existing
                        )
                        if include_comments
                        else dict(existing.get("threads") or {})
                    )
                    entry = {
                        "target_id": result["id"],
                        "target_name": result["name"],
                        "target_project": target.path,
                        "applied": True,
                        "status": (
                            "updated"
                            if applied_before
                            else ("adopted" if adopted else "imported")
                        ),
                        "threads": thread_mapping,
                    }
                    status, message = LedgerStatus.SUCCESS, entry["status"]
                else:
                    entry = {
                        "target_id": existing.get("target_id"),
                        "target_name": existing.get("target_name"),
                        "target_project": target.path,
                        "applied": applied_before,
                        "status": "dry-run",
                        "threads": dict(existing.get("threads") or {}),
                    }
                    status, message = LedgerStatus.SKIP, "dry-run"
                if clear_time_filters:
                    entry["clear_time_filters"] = True
                if time_anchored_keys:
                    entry["time_anchored_filter_keys"] = time_anchored_keys
                _merge_report_mapping(mapping, {record["id"]: entry})
                _write_json(mapping_path, mapping)
                ledger.append(
                    LedgerEvent(
                        stage="import",
                        area=ProductArea.REPORTS,
                        status=status,
                        source_id=record["id"],
                        target_id=entry.get("target_id"),
                        message=message,
                    )
                )
            except Exception as exc:
                # One broken report must not abort the rest of the pass.
                # Record it and continue; verify is the gate (matching the
                # runs/artifacts importers).
                pressure = server_pressure_from_exception(exc)
                ledger.append(
                    LedgerEvent(
                        stage="import",
                        area=ProductArea.REPORTS,
                        status=LedgerStatus.ERROR,
                        source_id=record["id"],
                        error_type=type(exc).__name__,
                        message=str(exc),
                    )
                )
                error_entry = {
                    "target_id": existing.get("target_id"),
                    "target_name": existing.get("target_name"),
                    "target_project": target.path,
                    "applied": applied_before,
                    "status": f"error: {describe_exception(exc)}",
                    "threads": dict(existing.get("threads") or {}),
                }
                _merge_report_mapping(mapping, {record["id"]: error_entry})
                _write_json(mapping_path, mapping)
                errors.append(
                    {"id": record["id"], "error": describe_exception(exc)}
                )
                if apply:
                    emit(
                        f"  report import error: {record['id']} -> "
                        f"{describe_exception(exc)}"
                    )
                if pressure is not None:
                    raise
                continue

        emit(
            f"report import complete ({len(records) - len(errors)}/{len(records)} "
            f"report(s) {'imported' if apply else 'planned'}"
            f"{f', {len(errors)} failed' if errors else ''})"
        )
        if errors and apply:
            preview = "; ".join(f"{item['id']} -> {item['error']}" for item in errors[:10])
            suffix = " ..." if len(errors) > 10 else ""
            emit(
                f"imported with {len(errors)} report error(s): {preview}{suffix}"
            )
        return mapping_path

    def _replay_comments(
        self,
        record: dict[str, Any],
        *,
        target_view_id: str,
        existing: dict[str, Any],
    ) -> dict[str, str]:
        """Replay the source report's discussion threads onto the target view.

        Comments cannot be updated in place by this pipeline (poster and
        timestamps are server-assigned), so replay is append-only and
        idempotent per comment: for a thread already mapped to a target
        thread, the target's existing comment bodies are counted and only
        source comments not yet present are posted — so a comment added to a
        source thread after the first clone lands on re-import without
        duplicating the earlier ones. A mapped thread that no longer exists on
        the target (e.g. deleted there) is recreated. The first comment of a
        new thread is posted with no thread id (the server creates the thread)
        and the rest reuse the returned target thread id.
        """
        thread_mapping: dict[str, str] = dict(existing.get("threads") or {})
        source_threads = record.get("discussion_threads") or []
        if not source_threads:
            return thread_mapping

        target_threads = {
            thread["id"]: thread
            for thread in self._connector.fetch_discussion_threads(target_view_id)
            if thread.get("id")
        }
        for thread in source_threads:
            source_thread_id = thread.get("id")
            if not source_thread_id:
                continue
            target_thread_id = thread_mapping.get(source_thread_id)
            target_thread = target_threads.get(target_thread_id) if target_thread_id else None
            if target_thread is None:
                # A comment create can reach the server and then raise before
                # returning its new thread id. On resume, recognize that
                # partial thread instead of posting its first comment twice.
                expected_bodies = [
                    _replayed_comment_body(comment)
                    for comment in thread.get("comments") or []
                ]
                claimed = set(thread_mapping.values())
                candidates = []
                for candidate in target_threads.values():
                    if candidate["id"] in claimed:
                        continue
                    actual_bodies = [
                        comment.get("body") or ""
                        for comment in candidate.get("comments") or []
                    ]
                    if actual_bodies and actual_bodies == expected_bodies[: len(actual_bodies)]:
                        candidates.append(candidate)
                if len(candidates) > 1:
                    raise RuntimeError(
                        f"multiple target discussion threads match source thread "
                        f"{source_thread_id}; refusing to create duplicate comments"
                    )
                target_thread = candidates[0] if candidates else None
                target_thread_id = target_thread.get("id") if target_thread else None
            existing_bodies = Counter(
                comment.get("body") or ""
                for comment in (target_thread or {}).get("comments") or []
            )
            for comment in thread.get("comments") or []:
                body = _replayed_comment_body(comment)
                if existing_bodies[body] > 0:
                    existing_bodies[body] -= 1
                    continue
                result = self._connector.create_discussion_comment(
                    view_id=target_view_id,
                    body=body,
                    thread_id=target_thread_id,
                )
                target_thread_id = result["thread_id"]
            if target_thread_id is not None:
                thread_mapping[source_thread_id] = target_thread_id
        return thread_mapping


# --------------------------------------------------------------------------- #
# Verify
# --------------------------------------------------------------------------- #


class ReportParityVerifier:
    def __init__(self, connector: ReportConnector | None = None) -> None:
        self._connector = connector or ReportConnector()

    def verify(
        self,
        *,
        bundle_root: Path,
        target: ProjectRef | None = None,
        out: Path | None = None,
        include_comments: bool = False,
        strict: bool = True,
    ) -> dict[str, Any]:
        spec = CloneSpec.model_validate_json((bundle_root / "clone_spec.json").read_text())
        source, target = spec.source, target or spec.target
        expected = _read_jsonl(bundle_root / REPORTS_INDEX)

        mapping_path = bundle_root / REPORT_MAPPING
        mapping = (_read_json(mapping_path) if mapping_path.exists() else {}).get("reports") or {}
        stopwatch = Stopwatch()

        emit(
            f"verifying {len(expected)} report(s) against {target.path} ..."
        )
        actual_by_id = {
            record["id"]: record for record in self._connector.iter_reports(target.path)
        }

        report: dict[str, Any] = {
            "generated_at": utc_now_iso(),
            "source": source.model_dump(mode="json"),
            "target": target.model_dump(mode="json"),
            "surface": "reports",
            "reports": [],
            "summary": {},
            "caveats": [
                "report id, URL slug, name, timestamps, and view creator are server-generated and excluded from comparison",
                (
                    "strict: internal ids on project refs pointing at the target project are compared (both sides resolve against the target instance); ids on other projects remain excluded"
                    if strict
                    else "project internal ids inside runsets are instance-local and excluded from comparison"
                ),
                (
                    "strict: view refs in the target spec must point at the target view itself; refs remain excluded from spec equality"
                    if strict
                    else "block ref anchors are server-owned spec keys and excluded from comparison"
                ),
                "spec authors are compared as plain display names with usernames blanked, matching what the importer replays",
                (
                    "comments are compared as replayed bodies: original poster name and timestamp prefixed, mention tokens flattened to plain text; target poster and timestamps are the importing identity and import time"
                    if include_comments
                    else "comments are not compared (import-reports/verify-reports were run without --include-comments)"
                ),
                "runsets pointing at projects other than the source are preserved verbatim, not rewritten",
                "an empty filterV2 runset filter and the legacy empty op-tree encode the same 'no filters' state and compare as equal",
                "time-anchored runset filters (createdAt, heartbeatAt, updatedAt) are surfaced informationally per report under time_anchored_filter_keys and never fail verification: imported runs receive new server-assigned timestamps, so such filters may select different runs on the target than on the source",
                "unmapped_target_report_ids lists target reports no applied mapping entry accounts for (pre-existing reports, or duplicates from an interrupted import); they are informational and do not fail verification",
            ],
        }

        ok_count = 0
        failed: list[str] = []
        for position, record in enumerate(expected, start=1):
            emit(
                f"verifying report {format_progress(position, len(expected))}: "
                f"{record.get('display_name') or record['id']} ..."
            )
            entry = mapping.get(record["id"]) or {}
            target_id = entry.get("target_id") if entry.get("applied") else None
            result = _verify_report(
                record,
                actual_by_id.get(target_id) if target_id else None,
                source,
                target,
                self._connector,
                include_comments=include_comments,
                strict=strict,
                clear_time_filters=entry.get("clear_time_filters", False),
            )
            report["reports"].append(result)
            if result["ok"]:
                ok_count += 1
            else:
                failed.append(record["id"])

        # Target reports no applied mapping entry points at. These are either
        # reports that predate the clone or duplicates left by a import that
        # crashed between creating a view and recording it; the importer's
        # adoption scan prevents new duplicates, and this listing surfaces any
        # that already exist. Informational: pre-existing target reports are
        # legitimate, so this never fails verification.
        mapped_target_ids = {
            entry.get("target_id")
            for entry in mapping.values()
            if entry.get("applied") and entry.get("target_id")
        }
        unmapped_target_ids = sorted(set(actual_by_id) - mapped_target_ids)

        # Informational, never a failure: these reports read the same on both
        # sides, but their filters anchor on timestamps the import could not
        # preserve, so what they *display* on the target can differ.
        time_anchored_report_ids = [
            result["id"]
            for result in report["reports"]
            if result.get("time_anchored_filter_keys")
        ]

        report["summary"] = {
            "ok": not failed,
            "reports_checked": len(expected),
            "reports_ok": ok_count,
            "reports_failed": len(failed),
            "failed_report_ids": failed[:100],
            "reports_with_time_anchored_filters": time_anchored_report_ids[:100],
            "unmapped_target_report_ids": unmapped_target_ids[:100],
        }
        emit(
            f"report verification complete ({ok_count}/{len(expected)} ok"
            f"{f', {len(failed)} failed' if failed else ''})"
        )
        if time_anchored_report_ids:
            preview = ", ".join(time_anchored_report_ids[:10])
            suffix = " ..." if len(time_anchored_report_ids) > 10 else ""
            emit(
                f"{len(time_anchored_report_ids)} report(s) filter "
                "runs on time-anchored keys (createdAt/heartbeatAt/updatedAt); imported runs "
                "have new timestamps, so review those filters on the target: "
                f"{preview}{suffix}"
            )
        if unmapped_target_ids:
            preview = ", ".join(unmapped_target_ids[:10])
            suffix = " ..." if len(unmapped_target_ids) > 10 else ""
            emit(
                f"{len(unmapped_target_ids)} target report(s) not accounted "
                f"for by the import mapping (pre-existing or duplicates from an "
                f"interrupted import): {preview}{suffix}"
            )
        report["timing"] = stopwatch.timing()
        emit(f"report verification finished in {stopwatch.elapsed_text()}")
        out = out or bundle_root / "target" / "report_verification.json"
        _write_json(out, report)
        return report


def _verify_report(
    expected: dict[str, Any],
    actual: dict[str, Any] | None,
    source: ProjectRef,
    target: ProjectRef,
    connector: ReportConnector,
    *,
    include_comments: bool = False,
    strict: bool = True,
    clear_time_filters: bool = False,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "id": expected["id"],
        "display_name": expected.get("display_name"),
        "ok": False,
        "mismatches": [],
    }
    # Informational, never a mismatch: a time-anchored filter compares equal
    # on both sides (values are copied verbatim), but imported runs carry new
    # server-assigned timestamps, so the filter can select different runs on
    # the target. Surfaced here so the report-level record carries it.
    time_anchored_keys = _time_anchored_filter_keys(expected.get("spec") or {})
    if time_anchored_keys:
        result["time_anchored_filter_keys"] = time_anchored_keys
    if actual is None:
        result["mismatches"].append("target report missing (no applied mapping or not found)")
        return result
    result["target_id"] = actual["id"]

    # Strict mode checks the raw target spec for dangling view refs before
    # they are stripped for the equality comparison below: a ref whose viewID
    # is not the target view's own id points into another (source) view and
    # makes the report page hang on render.
    if strict:
        result["mismatches"].extend(
            _foreign_view_ref_mismatches(actual.get("spec") or {}, actual["id"])
        )

    for field_name in ("display_name", "description"):
        if (expected.get(field_name) or "") != (actual.get(field_name) or ""):
            result["mismatches"].append(
                f"{field_name}: expected {expected.get(field_name)!r}, got {actual.get(field_name)!r}"
            )

    # The expected spec goes through the same rewrite + typed-model
    # normalization the importer applied, so a missed rewrite in the target (a
    # runset still pointing at the source project) surfaces as a mismatch
    # instead of being normalized away, and typed-layer reshaping (defaults
    # filled in, unmodeled UI-state keys dropped) does not read as drift.
    # In strict mode internal ids on target-pointing project refs are kept on
    # both sides: normalize_spec re-resolves them against the target instance
    # on the expected side, so an unresolved or stale id in the target report
    # surfaces as a mismatch instead of being scrubbed away.
    keep_ids_for = target if strict else None
    prep_spec = _prepare_import_spec(expected["spec"], source, target)
    if clear_time_filters:
        prep_spec = _clear_time_anchored_filters(prep_spec)

    expected_spec = _scrub_spec(
        connector.normalize_spec(
            display_name=expected.get("display_name") or "Untitled Report",
            description=expected.get("description") or "",
            target_path=target.path,
            spec=prep_spec,
        ),
        keep_target_project_ids=keep_ids_for,
    )
    actual_spec = _scrub_spec(actual["spec"], keep_target_project_ids=keep_ids_for)
    result["mismatches"].extend(_spec_mismatches(expected_spec, actual_spec))

    # Comments are compared as the replayed bodies (plain-name prefix, mention
    # tokens flattened), thread by thread in replay order — only when the
    # bundle was imported with comments, since by default they are not replayed.
    if include_comments:
        expected_threads = [
            [_replayed_comment_body(comment) for comment in thread.get("comments") or []]
            for thread in expected.get("discussion_threads") or []
            if thread.get("comments")
        ]
        actual_threads = [
            [comment.get("body") or "" for comment in thread.get("comments") or []]
            for thread in connector.fetch_discussion_threads(actual["id"])
        ]
        result["mismatches"].extend(_comment_mismatches(expected_threads, actual_threads))

    result["ok"] = not result["mismatches"]
    return result


def _comment_mismatches(
    expected: list[list[str]], actual: list[list[str]]
) -> list[str]:
    if expected == actual:
        return []
    if len(expected) != len(actual):
        return [f"comments: expected {len(expected)} threads, got {len(actual)}"]
    return [
        f"comments: thread {index} differs"
        for index, (expected_thread, actual_thread) in enumerate(zip(expected, actual))
        if expected_thread != actual_thread
    ]


def _spec_mismatches(expected: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    if expected == actual:
        return []
    mismatches: list[str] = []
    for key in sorted(set(expected) | set(actual)):
        expected_value, actual_value = expected.get(key), actual.get(key)
        if expected_value == actual_value:
            continue
        if key == "blocks" and isinstance(expected_value, list) and isinstance(actual_value, list):
            if len(expected_value) != len(actual_value):
                mismatches.append(
                    f"spec.blocks: expected {len(expected_value)} blocks, got {len(actual_value)}"
                )
                continue
            for index, (expected_block, actual_block) in enumerate(
                zip(expected_value, actual_value)
            ):
                if expected_block != actual_block:
                    block_type = (
                        expected_block.get("type")
                        if isinstance(expected_block, dict)
                        else type(expected_block).__name__
                    )
                    mismatches.append(f"spec.blocks[{index}] ({block_type}) differs")
            continue
        mismatches.append(f"spec.{key} differs")
    return mismatches or ["spec differs"]


# --------------------------------------------------------------------------- #
# Record shaping, ref rewriting, and normalization
# --------------------------------------------------------------------------- #


def _report_to_record(report: Any) -> dict[str, Any]:
    spec = getattr(report, "spec", None) or {}
    if isinstance(spec, str):
        spec = json.loads(spec)
    return {
        "id": report.id,
        "name": getattr(report, "name", None),
        "display_name": getattr(report, "display_name", None),
        "description": getattr(report, "description", None),
        "created_at": getattr(report, "created_at", None),
        "updated_at": getattr(report, "updated_at", None),
        "user": getattr(report, "user", None),
        "spec": spec,
    }


def _prepare_import_spec(
    spec: dict[str, Any],
    source: ProjectRef,
    target: ProjectRef,
) -> dict[str, Any]:
    """Rewrite source project refs to the target and drop server-owned keys."""
    rewritten = _rewrite_project_refs(spec, source, target)
    for key in _SERVER_OWNED_SPEC_KEYS:
        rewritten.pop(key, None)
    if rewritten.get("authors"):
        rewritten["authors"] = [_plain_name_author(author) for author in rewritten["authors"]]
    return _strip_view_refs(rewritten)


def _plain_name_author(author: Any) -> Any:
    """Reduce an author entry to a plain display name with no username.

    The report page renders the byline as ``name || username`` and links each
    author to ``/<username>`` on the *rendering* instance. Carrying source
    usernames across would produce dead profile links — or worse, links to an
    unrelated user who happens to have the same username on the target
    instance — so only the display name is kept. With an empty username the
    frontend renders the name as plain text linking to the home page.
    """
    if not isinstance(author, dict):
        return author
    return {"name": author.get("name") or author.get("username") or "", "username": ""}


def _replayed_comment_body(comment: dict[str, Any]) -> str:
    """Build the body posted to the target for a source comment.

    The actual poster on the target is the importing identity, so the original
    commenter is carried as a plain display name in a readable attribution
    line prefixed to the body. Comment bodies render as plain text with token
    substitution — not markdown — so the prefix uses no markup.
    """
    poster = comment.get("poster") or {}
    name = (
        _plain_attribution_text(poster.get("name") or "")
        or _plain_attribution_text(poster.get("username") or "")
        or "unknown user"
    )
    timestamp = _plain_attribution_text(_human_timestamp(comment.get("created_at")))
    header = f"Originally posted by {name} on {timestamp}" if timestamp else (
        f"Originally posted by {name}"
    )
    return f"{header}:\n\n{_flatten_mention_tokens(comment.get('body') or '')}"


def _human_timestamp(created_at: Any) -> str:
    """Render an ISO timestamp as e.g. ``2026-07-21 23:19 UTC``.

    Source timestamps come back as ISO strings (sometimes ``Z``-suffixed,
    sometimes naive-but-UTC); anything unparseable is passed through as-is
    rather than dropped.
    """
    if not created_at:
        return ""
    from datetime import datetime

    try:
        parsed = datetime.fromisoformat(str(created_at).replace("Z", "+00:00"))
    except ValueError:
        return str(created_at)
    return parsed.strftime("%Y-%m-%d %H:%M UTC")


def _flatten_mention_tokens(body: str) -> str:
    """Replace mention tokens with their plain display text.

    ``@[Name](username)`` tokens would make the target server email any
    matching username (which cross-instance may be an unrelated person), and
    ``&[Panel Title](ref)`` tokens point at panel refs in the source view that
    do not exist in the target. Both flatten to their visible text — no ``@``
    prefix, matching how the source UI displays the mention chip.

    Substitution runs to a fixpoint rather than once. A single pass never
    re-reads its own output, so a token nested inside another token —
    ``@[@[Shown](harmless)](victim)`` — collapses into a *live* ``@[Shown](victim)``
    that the target server would then resolve and notify, under the importing
    operator's identity. Each substitution strictly shortens the string (a
    token is replaced by a proper substring of itself), so the loop terminates.
    """
    while True:
        flattened = _PANEL_MENTION_TOKEN.sub(
            lambda match: match.group("title"),
            _USER_MENTION_TOKEN.sub(
                lambda match: match.group("name") or match.group("username"), body
            ),
        )
        if flattened == body:
            return body
        body = flattened


def _plain_attribution_text(value: str) -> str:
    """Reduce source-controlled text to one safe line for the attribution header.

    A W&B display name is free-form text the account owner sets, so it reaches
    here as untrusted as the comment body: a name of ``@[Bob](target-admin)``
    would otherwise splice a live mention into the header, and an embedded
    newline would let it forge a second "Originally posted by" line. Flatten
    tokens, collapse all whitespace, and cap the length.
    """
    collapsed = " ".join(_flatten_mention_tokens(value).split())
    return collapsed[:_MAX_ATTRIBUTION_LEN] if collapsed else ""


def _rewrite_project_refs(
    value: Any,
    source: ProjectRef,
    target: ProjectRef,
) -> Any:
    """Rewrite project-shaped dicts that point at the source project.

    A report spec carries project refs in two camelCase shapes: runset project
    objects (``{"entityName": ..., "name": ...}``) and panel/filter configs
    (``{"entityName": ..., "projectName": ...}``). Refs to other projects are
    preserved verbatim.

    Instance-local internal ids embedded next to a rewritten name (a runset
    project's ``id``) are dropped here; the typed-model normalization the
    importer applies before upsert re-resolves them against the target instance.
    """
    if isinstance(value, list):
        return [_rewrite_project_refs(item, source, target) for item in value]
    if not isinstance(value, dict):
        return value

    rewritten = {
        key: _rewrite_project_refs(val, source, target) for key, val in value.items()
    }
    if rewritten.get("entityName") == source.entity:
        if rewritten.get("name") == source.project:
            rewritten["entityName"] = target.entity
            rewritten["name"] = target.project
            for id_key in _PROJECT_ID_KEYS:
                rewritten.pop(id_key, None)
        if rewritten.get("projectName") == source.project:
            rewritten["entityName"] = target.entity
            rewritten["projectName"] = target.project
            for id_key in _PROJECT_ID_KEYS:
                rewritten.pop(id_key, None)
    return rewritten


def _scrub_spec(
    spec: dict[str, Any],
    *,
    keep_target_project_ids: ProjectRef | None = None,
) -> dict[str, Any]:
    """Drop server-owned and instance-local values before comparison.

    ``keep_target_project_ids`` (strict verification) preserves the internal
    ids on project dicts pointing at that project — both sides resolve those
    ids against the same target instance, so they must match and a stale or
    unresolved id in the target report surfaces as drift.
    """
    scrubbed = _strip_view_refs(spec)
    for key in _SERVER_OWNED_SPEC_KEYS:
        scrubbed.pop(key, None)
    scrubbed = _drop_project_ids(scrubbed, keep=keep_target_project_ids)
    return _canonicalize_empty_filter_formats(scrubbed)


# Runset-filter keys that anchor on server-assigned timestamps. Imported runs
# are created at import time, so a source-side createdAt/heartbeatAt/updatedAt window
# selects different runs (often none) on the target. The pipeline cannot
# rewrite such a filter meaningfully — there is no timestamp mapping — so
# import and verify surface these filters as warnings instead.
_TIME_ANCHORED_FILTER_KEYS = ("createdAt", "heartbeatAt", "updatedAt")


def _time_anchored_filter_keys(spec: Any) -> list[str]:
    """Time-anchored run-filter keys used anywhere in a report spec.

    Both filter encodings — the legacy op-tree and filterV2 — share the
    clause shape ``{"key": {"section": ..., "name": ...}, "op": ..., ...}``,
    so detection is one walk: any key object (a dict carrying ``section``)
    under a ``filters`` subtree whose ``name`` is a server-assigned timestamp
    counts.
    """
    found: set[str] = set()
    _collect_time_anchored_filter_keys(spec, False, found)
    return sorted(found)


def _collect_time_anchored_filter_keys(
    value: Any, inside_filters: bool, found: set[str]
) -> None:
    if isinstance(value, list):
        for item in value:
            _collect_time_anchored_filter_keys(item, inside_filters, found)
        return
    if not isinstance(value, dict):
        return
    if (
        inside_filters
        and "section" in value
        and value.get("name") in _TIME_ANCHORED_FILTER_KEYS
    ):
        found.add(str(value["name"]))
    for key, val in value.items():
        _collect_time_anchored_filter_keys(
            val, inside_filters or key == "filters", found
        )


def _clear_time_anchored_filters(value: Any, inside_filters: bool = False) -> Any:
    """Recursively strip time-anchored filter clauses (createdAt, heartbeatAt, updatedAt) from a spec."""
    if isinstance(value, list):
        cleaned_list = []
        for item in value:
            if (
                inside_filters
                and isinstance(item, dict)
                and isinstance(item.get("key"), dict)
                and item["key"].get("name") in _TIME_ANCHORED_FILTER_KEYS
            ):
                continue

            cleaned_item = _clear_time_anchored_filters(item, inside_filters)

            if (
                inside_filters
                and isinstance(cleaned_item, dict)
                and cleaned_item.get("op") in ("AND", "OR")
                and cleaned_item.get("filters") == []
            ):
                continue

            cleaned_list.append(cleaned_item)
        return cleaned_list

    if isinstance(value, dict):
        cleaned_dict = {}
        for k, v in value.items():
            cleaned_dict[k] = _clear_time_anchored_filters(v, inside_filters or k == "filters")
        return cleaned_dict

    return value


def _canonicalize_empty_filter_formats(value: Any) -> Any:
    """Fold the filterV2 encoding of "no filters" into the legacy empty tree.

    Modern frontends save a runset's empty filter set as
    ``{"filterFormat": "filterV2", "filters": []}``, while the typed
    wandb-workspaces round-trip that both import and verify apply predates
    filterV2: it drops the unmodeled ``filterFormat`` key and re-emits the
    legacy ``{"op": "OR", "filters": []}`` tree. Newer target servers then
    migrate that imported legacy tree back to filterV2 on upsert, so a clean
    clone reads back with the other encoding of the same empty filter set
    and would fail spec equality on a cosmetic difference. Both sides are
    folded to the legacy form. Non-empty filterV2 filters are left alone:
    the typed round-trip cannot carry them, so a difference there is real
    drift that must surface.
    """
    if isinstance(value, list):
        return [_canonicalize_empty_filter_formats(item) for item in value]
    if not isinstance(value, dict):
        return value
    canonical = {
        key: _canonicalize_empty_filter_formats(val) for key, val in value.items()
    }
    if canonical == {"filterFormat": "filterV2", "filters": []}:
        return {"op": "OR", "filters": []}
    return canonical


def _drop_project_ids(value: Any, keep: ProjectRef | None = None) -> Any:
    if isinstance(value, list):
        return [_drop_project_ids(item, keep) for item in value]
    if not isinstance(value, dict):
        return value
    scrubbed = {key: _drop_project_ids(val, keep) for key, val in value.items()}
    if "entityName" in scrubbed and ("name" in scrubbed or "projectName" in scrubbed):
        if keep is None or not _points_at_project(scrubbed, keep):
            for id_key in _PROJECT_ID_KEYS:
                scrubbed.pop(id_key, None)
    return scrubbed


def _points_at_project(value: dict[str, Any], ref: ProjectRef) -> bool:
    return value.get("entityName") == ref.entity and ref.project in (
        value.get("name"),
        value.get("projectName"),
    )


def _strip_view_refs(value: Any) -> Any:
    """Drop frontend view-ref objects, mirroring wandb_workspaces' ``_strip_refs``.

    Report specs embed transient frontend state under ``ref`` and ``*Ref``/
    ``*Refs`` keys (e.g. a runset's ``filtersRef``, ``sortRef``,
    ``groupSelectionsRef``), each a ``{viewID, type, id}`` object whose
    ``viewID`` points at the view it was saved from. Replaying them into a
    different view leaves the target report resolving dangling refs — the page
    hangs instead of rendering — so they must be stripped like the library does
    on load.
    """
    if isinstance(value, list):
        return [_strip_view_refs(item) for item in value]
    if not isinstance(value, dict):
        return value
    return {
        key: _strip_view_refs(val)
        for key, val in value.items()
        if not ((key == "ref" or key.endswith(("Ref", "Refs"))) and _is_view_ref(val))
    }


def _foreign_view_ref_mismatches(
    value: Any,
    own_view_id: str,
    path: str = "spec",
) -> list[str]:
    """Flag view refs in a target spec that point at another view.

    The importer strips every view ref before upsert and the target frontend
    only regenerates refs carrying the target view's own id, so a ref whose
    ``viewID`` differs is a dangling pointer into another (source) view —
    exactly the state that leaves the report page hanging instead of
    rendering. Refs with the target's own id are legitimate UI state and
    pass.
    """
    if isinstance(value, list):
        return [
            mismatch
            for index, item in enumerate(value)
            for mismatch in _foreign_view_ref_mismatches(
                item, own_view_id, f"{path}[{index}]"
            )
        ]
    if not isinstance(value, dict):
        return []
    mismatches: list[str] = []
    for key, val in value.items():
        if (key == "ref" or key.endswith(("Ref", "Refs"))) and _is_view_ref(val):
            refs = val if isinstance(val, list) else [val]
            foreign = sorted({ref["viewID"] for ref in refs} - {own_view_id})
            if foreign:
                mismatches.append(
                    f"{path}.{key}: view ref points at foreign view(s) {foreign}"
                )
            continue
        mismatches.extend(_foreign_view_ref_mismatches(val, own_view_id, f"{path}.{key}"))
    return mismatches


def _is_view_ref(value: Any) -> bool:
    if isinstance(value, dict):
        return (
            isinstance(value.get("viewID"), str)
            and isinstance(value.get("type"), str)
            and isinstance(value.get("id"), str)
        )
    if isinstance(value, list):
        return bool(value) and all(_is_view_ref(item) for item in value)
    return False


def _content_digest(record: dict[str, Any]) -> str:
    payload = {
        "display_name": record.get("display_name"),
        "description": record.get("description"),
        "spec": _scrub_spec(record.get("spec") or {}),
        "discussion_threads": record.get("discussion_threads") or [],
    }
    encoded = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


def _adoptable_target_report(
    target_reports: list[dict[str, Any]],
    mapping_entries: dict[str, Any],
    *,
    display_name: str,
    description: str,
    import_spec: dict[str, Any],
) -> dict[str, Any] | None:
    """Find an existing target view that matches what this create would write.

    Report ids are server-assigned, so creation is not naturally idempotent: a
    crash between ``upsert_report`` and the mapping write leaves an orphan view
    that a rerun would duplicate. Before creating, the importer looks for a
    target view not claimed by any mapping entry whose display name,
    description, and scrubbed spec equal what it is about to write — the same
    comparison surface the verifier uses — and adopts it instead. Ties are
    broken deterministically by id; extra orphans surface through the
    verifier's unmapped-report listing.
    """
    mapped_ids = {
        entry.get("target_id")
        for entry in mapping_entries.values()
        if entry.get("target_id")
    }
    expected_spec = _scrub_spec(import_spec)
    for candidate in sorted(target_reports, key=lambda record: str(record.get("id"))):
        if not candidate.get("id") or candidate["id"] in mapped_ids:
            continue
        if (candidate.get("display_name") or "") != (display_name or ""):
            continue
        if (candidate.get("description") or "") != (description or ""):
            continue
        if _scrub_spec(candidate.get("spec") or {}) == expected_spec:
            return candidate
    return None


def _merge_report_mapping(existing: dict[str, Any], incoming: dict[str, Any]) -> None:
    reports = existing.setdefault("reports", {})
    for source_id, incoming_entry in incoming.items():
        existing_entry = reports.get(source_id)
        if existing_entry and existing_entry.get("applied") and not incoming_entry.get("applied"):
            continue
        reports[source_id] = incoming_entry


# --------------------------------------------------------------------------- #
# Small IO helpers (mirrors runs.py conventions)
# --------------------------------------------------------------------------- #


def _base_manifest(spec: CloneSpec) -> dict[str, Any]:
    return {
        "schema_version": spec.schema_version,
        "wandb_migrate_version": __version__,
        "created_at": utc_now_iso(),
        "source": spec.source.model_dump(mode="json"),
        "target": spec.target.model_dump(mode="json"),
        "surface": "reports",
    }


def _append_surface(existing: Any, surface: str) -> str:
    if not existing:
        return surface
    parts = [part for part in str(existing).split("+") if part]
    if surface not in parts:
        parts.append(surface)
    return "+".join(parts)


def _ensure_clone_spec(bundle_root: Path, spec: CloneSpec) -> None:
    path = bundle_root / "clone_spec.json"
    if not path.exists():
        _write_json(path, spec.model_dump(mode="json"))


def _reset_file(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True))
        handle.write("\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
