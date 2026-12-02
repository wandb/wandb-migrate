from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import pytest

from wandb_migrate.models import CloneSpec, ProductArea, ProjectRef
from wandb_migrate.reports import (
    ReportBundleExporter,
    ReportBundleImporter,
    ReportExportOptions,
    ReportParityVerifier,
    _clear_time_anchored_filters,
    _flatten_mention_tokens,
    _merge_report_mapping,
    _prepare_import_spec,
    _replayed_comment_body,
    _time_anchored_filter_keys,
)


SOURCE = "src/proj"
TARGET = "tgt/proj"


def _report(report_id: str, title: str) -> dict[str, Any]:
    """A source report whose spec carries every ref shape the importer must handle:

    a runset pointing at the source project (with an instance-local internal
    id), a runset pointing at a third project, a runset with a null project
    (implicitly bound to the report's own project), a panel config with
    entityName/projectName keys, byline authors (replayed as plain names),
    server-owned discussionThreads, and
    frontend view-ref objects (block ``ref`` plus runset ``filtersRef``/
    ``sortRef``) whose viewID points at the source view.
    """
    return {
        "id": report_id,
        "name": f"slug-{report_id}",
        "display_name": title,
        "description": "a description",
        "created_at": "2026-07-01T00:00:00",
        "updated_at": "2026-07-02T00:00:00",
        "user": {"username": "alice", "email": "alice@example.com"},
        "spec": {
            "version": 5,
            "width": "readable",
            "panelSettings": {},
            "authors": [{"name": "Alice A", "username": "alice"}, {"username": "bob"}],
            "discussionThreads": [{"id": "thread-1"}],
            "blocks": [
                {
                    "type": "paragraph",
                    "children": [{"text": "conclusions"}],
                    "ref": {"type": "block", "viewID": report_id, "id": "block-ref-1"},
                },
                {
                    "type": "panel-grid",
                    "metadata": {
                        "runSets": [
                            {
                                "id": "rs-1",
                                "name": "Source runs",
                                "project": {
                                    "id": "internal-src-123",
                                    "entityName": "src",
                                    "name": "proj",
                                },
                                "selections": {"root": 1, "bounds": [], "tree": ["run1"]},
                                "filters": {"op": "OR", "filters": []},
                                "filtersRef": {
                                    "type": "filters",
                                    "viewID": report_id,
                                    "id": "filters-ref-1",
                                },
                                "sortRef": {
                                    "type": "sort",
                                    "viewID": report_id,
                                    "id": "sort-ref-1",
                                },
                            },
                            {
                                "id": "rs-0",
                                "name": "Implicit project runs",
                                "project": None,
                            },
                            {
                                "id": "rs-2",
                                "name": "Third-project runs",
                                "project": {
                                    "id": "internal-other-456",
                                    "entityName": "other",
                                    "name": "otherproj",
                                },
                            },
                        ],
                        "panelBankConfig": {
                            "state": 0,
                            "settings": {},
                            "sections": [
                                {
                                    "__id__": "sec-hidden",
                                    "name": "Hidden Panels",
                                    "isOpen": False,
                                    "panels": [],
                                    "sorted": 0,
                                }
                            ],
                        },
                        "panelBankSectionConfig": {
                            "__id__": "sec-main",
                            "name": "Report Panels",
                            "isOpen": True,
                            "sorted": 0,
                            "panels": [
                                {
                                    "__id__": "panel-1",
                                    "viewType": "Run History Line Plot",
                                    "config": {"entityName": "src", "projectName": "proj"},
                                    "layout": {"x": 0, "y": 0, "w": 8, "h": 6},
                                }
                            ],
                        },
                    },
                },
            ],
        },
    }


def _threads(report_id: str) -> list[dict[str, Any]]:
    """Source discussion threads: a two-comment thread whose bodies carry user
    and panel mention tokens, and a single-comment thread by a username-only
    poster."""
    return [
        {
            "id": f"{report_id}-thread-1",
            "created_at": "2026-07-03T00:00:00",
            "poster": {"name": "Alice A", "username": "alice"},
            "comments": [
                {
                    "id": f"{report_id}-comment-1",
                    "created_at": "2026-07-03T00:00:00",
                    "body": "Nice results @[Bob B](bob), see &[Loss plot](panel-ref-1)",
                    "poster": {"name": "Alice A", "username": "alice"},
                },
                {
                    "id": f"{report_id}-comment-2",
                    "created_at": "2026-07-03T01:00:00",
                    "body": "Agreed!",
                    "poster": {"username": "bob"},
                },
            ],
        },
        {
            "id": f"{report_id}-thread-2",
            "created_at": "2026-07-04T00:00:00",
            "poster": {"username": "bob"},
            "comments": [
                {
                    "id": f"{report_id}-comment-3",
                    "created_at": "2026-07-04T00:00:00",
                    "body": "One more question",
                    "poster": {"username": "bob"},
                }
            ],
        },
    ]


class FakeConnector:
    """In-memory stand-in for the W&B views API.

    Serves source reports and their discussion threads, stores upserts and
    posted comments into per-view stores (so the verifier can read them back),
    and assigns fresh server-side ids on create. ``normalize_spec`` is an
    identity pass-through: the real connector's typed round-trip is covered
    separately (it is `wandb-workspaces` code plus glue), and keeping the fake
    verbatim lets these tests assert on the importer's own rewrite/strip
    behavior.
    """

    def __init__(
        self,
        source_reports: list[dict[str, Any]],
        discussions: dict[str, list[dict[str, Any]]] | None = None,
    ) -> None:
        self._source = [copy.deepcopy(record) for record in source_reports]
        self._source_discussions = copy.deepcopy(discussions or {})
        self._targets: dict[str, dict[str, dict[str, Any]]] = {}
        self._target_discussions: dict[str, list[dict[str, Any]]] = {}
        self.normalized_specs: list[dict[str, Any]] = []
        self.upsert_count = 0
        self.comment_count = 0

    def iter_reports(self, project_path: str) -> Iterator[dict[str, Any]]:
        if project_path == SOURCE:
            yield from (copy.deepcopy(record) for record in self._source)
            return
        yield from (
            copy.deepcopy(record) for record in self._targets.get(project_path, {}).values()
        )

    def normalize_spec(
        self,
        *,
        display_name: str,
        description: str,
        target_path: str,
        spec: dict[str, Any],
    ) -> dict[str, Any]:
        self.normalized_specs.append(copy.deepcopy(spec))
        return copy.deepcopy(spec)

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
        self.upsert_count += 1
        if target_id is None:
            target_id = f"view-{self.upsert_count}"
            target_name = target_name or f"generated-{self.upsert_count}"
        self._targets.setdefault(target_path, {})[target_id] = {
            "id": target_id,
            "name": target_name,
            "display_name": display_name,
            "description": description,
            "user": {"username": "import-bot"},
            "spec": copy.deepcopy(spec),
        }
        return {"id": target_id, "name": target_name}

    def fetch_discussion_threads(self, view_id: str) -> list[dict[str, Any]]:
        if view_id in self._source_discussions:
            return copy.deepcopy(self._source_discussions[view_id])
        return copy.deepcopy(self._target_discussions.get(view_id, []))

    def create_discussion_comment(
        self,
        *,
        view_id: str,
        body: str,
        thread_id: str | None = None,
    ) -> dict[str, Any]:
        self.comment_count += 1
        comment = {
            "id": f"comment-{self.comment_count}",
            "created_at": "2026-07-21T00:00:00",
            "body": body,
            "poster": {"name": "Import Bot", "username": "import-bot"},
        }
        threads = self._target_discussions.setdefault(view_id, [])
        if thread_id is None:
            thread_id = f"tgt-thread-{self.comment_count}"
            threads.append(
                {
                    "id": thread_id,
                    "created_at": comment["created_at"],
                    "poster": comment["poster"],
                    "comments": [comment],
                }
            )
        else:
            thread = next(t for t in threads if t["id"] == thread_id)
            thread["comments"].append(comment)
        return {"thread_id": thread_id, "comment_id": comment["id"]}


def _spec() -> CloneSpec:
    return CloneSpec.default(
        source=ProjectRef.parse(SOURCE),
        target=ProjectRef.parse(TARGET),
        areas=[ProductArea.REPORTS],
    )


def test_export_writes_index_with_digests_and_manifest(tmp_path: Path) -> None:
    connector = FakeConnector([_report("r1", "Report One"), _report("r2", "Report Two")])
    bundle = ReportBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)

    lines = (bundle / "reports" / "reports.jsonl").read_text().strip().splitlines()
    assert len(lines) == 2
    for line in lines:
        assert json.loads(line)["content_digest"]

    manifest = json.loads((bundle / "manifest.json").read_text())
    assert manifest["surface"] == "reports"
    assert manifest["reports_exported"] == 2


def test_export_merges_into_existing_bundle_manifest(tmp_path: Path) -> None:
    (tmp_path / "manifest.json").write_text(
        json.dumps({"surface": "runs", "runs_exported": 7})
    )
    connector = FakeConnector([_report("r1", "Report One")])
    ReportBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["surface"] == "runs+reports"
    assert manifest["runs_exported"] == 7
    assert manifest["reports_exported"] == 1


def test_export_report_id_selection(tmp_path: Path) -> None:
    connector = FakeConnector([_report("r1", "One"), _report("r2", "Two")])
    ReportBundleExporter(connector=connector).export(
        spec=_spec(), bundle_root=tmp_path, options=ReportExportOptions(report_ids=("r2",))
    )

    lines = (tmp_path / "reports" / "reports.jsonl").read_text().strip().splitlines()
    assert [json.loads(line)["id"] for line in lines] == ["r2"]


def test_dry_run_import_writes_mapping_without_upserts(
    tmp_path: Path, prechecked_targets: list[str]
) -> None:
    connector = FakeConnector([_report("r1", "Report One")])
    ReportBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)

    mapping_path = ReportBundleImporter(connector=connector).import_bundle(bundle_root=tmp_path, apply=False)

    assert connector.upsert_count == 0
    assert prechecked_targets == []
    assert connector.normalized_specs == []
    mapping = json.loads(mapping_path.read_text())
    assert mapping["reports"]["r1"]["applied"] is False
    assert mapping["reports"]["r1"]["status"] == "dry-run"


def test_import_apply_rewrites_source_refs_and_drops_server_owned_keys(
    tmp_path: Path, prechecked_targets: list[str]
) -> None:
    connector = FakeConnector([_report("r1", "Report One")])
    ReportBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)

    mapping_path = ReportBundleImporter(connector=connector).import_bundle(bundle_root=tmp_path, apply=True)

    assert prechecked_targets == [TARGET]
    assert len(connector.normalized_specs) == 1
    mapping = json.loads(mapping_path.read_text())
    entry = mapping["reports"]["r1"]
    assert entry["applied"] is True
    assert entry["target_project"] == TARGET

    imported = connector._targets[TARGET][entry["target_id"]]
    assert imported["display_name"] == "Report One"
    spec = imported["spec"]
    # The byline is replayed as plain display names: usernames are blanked so
    # the target page never links to a (possibly unrelated) profile, and
    # username-only entries fall back to the username as the display name.
    assert spec["authors"] == [
        {"name": "Alice A", "username": ""},
        {"name": "bob", "username": ""},
    ]
    assert "discussionThreads" not in spec

    paragraph, panel_grid = spec["blocks"]
    assert "ref" not in paragraph

    source_runset, implicit_runset, other_runset = panel_grid["metadata"]["runSets"]
    # The rewritten project ref names the target; the instance-local internal
    # id is dropped here and re-resolved by the typed-model normalization
    # (identity in this fake) before upsert.
    assert source_runset["project"] == {"entityName": "tgt", "name": "proj"}
    assert source_runset["selections"]["tree"] == ["run1"]  # run ids are preserved by run importing
    # Frontend view-ref objects point at the source view and must be stripped,
    # but real content under similarly-shaped keys (e.g. `filters`) survives.
    assert "filtersRef" not in source_runset
    assert "sortRef" not in source_runset
    assert source_runset["filters"] == {"op": "OR", "filters": []}
    assert implicit_runset["project"] is None
    assert other_runset["project"] == {
        "id": "internal-other-456",
        "entityName": "other",
        "name": "otherproj",
    }

    panel_config = panel_grid["metadata"]["panelBankSectionConfig"]["panels"][0]["config"]
    assert panel_config == {"entityName": "tgt", "projectName": "proj"}


def test_reimport_updates_same_target_report_instead_of_duplicating(tmp_path: Path) -> None:
    connector = FakeConnector([_report("r1", "Report One")])
    ReportBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)

    importer = ReportBundleImporter(connector=connector)
    first = json.loads(importer.import_bundle(bundle_root=tmp_path, apply=True).read_text())
    second = json.loads(importer.import_bundle(bundle_root=tmp_path, apply=True).read_text())

    assert first["reports"]["r1"]["target_id"] == second["reports"]["r1"]["target_id"]
    assert second["reports"]["r1"]["status"] == "updated"
    assert len(connector._targets[TARGET]) == 1


def test_reimport_adopts_orphan_view_when_mapping_entry_was_lost(tmp_path: Path) -> None:
    """The duplicate-view crash window: a view created by `upsert_report` whose
    mapping entry never got written (process died in between). The rerun must
    adopt the matching orphan view instead of creating a second one."""
    connector = FakeConnector([_report("r1", "Report One")])
    ReportBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)

    importer = ReportBundleImporter(connector=connector)
    first = json.loads(importer.import_bundle(bundle_root=tmp_path, apply=True).read_text())
    orphan_id = first["reports"]["r1"]["target_id"]
    # Simulate the crash: the view exists on the target but the mapping is gone.
    (tmp_path / "target" / "report_mapping.json").unlink()

    mapping = json.loads(importer.import_bundle(bundle_root=tmp_path, apply=True).read_text())

    entry = mapping["reports"]["r1"]
    assert entry["status"] == "adopted"
    assert entry["applied"] is True
    assert entry["target_id"] == orphan_id
    assert len(connector._targets[TARGET]) == 1


def test_import_does_not_adopt_views_with_different_content(tmp_path: Path) -> None:
    connector = FakeConnector([_report("r1", "Report One")])
    ReportBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    # A pre-existing target report with the same title but different content
    # must not be adopted (and must not block creation).
    connector.upsert_report(
        target_path=TARGET,
        display_name="Report One",
        description="a description",
        spec={"version": 5, "blocks": [{"type": "paragraph", "children": [{"text": "other"}]}]},
    )

    mapping = json.loads(
        ReportBundleImporter(connector=connector).import_bundle(bundle_root=tmp_path, apply=True).read_text()
    )

    assert mapping["reports"]["r1"]["status"] == "imported"
    assert len(connector._targets[TARGET]) == 2


def test_import_records_error_and_continues(tmp_path: Path) -> None:
    """One broken report must not abort the pass: the error lands in the
    mapping and the remaining reports still import (matching runs/artifacts)."""

    class FailingUpsertConnector(FakeConnector):
        def upsert_report(self, **kwargs: Any) -> dict[str, Any]:
            if kwargs["display_name"] == "Report One":
                raise RuntimeError("boom")
            return super().upsert_report(**kwargs)

    connector = FailingUpsertConnector([_report("r1", "Report One"), _report("r2", "Report Two")])
    ReportBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)

    mapping_path = ReportBundleImporter(connector=connector).import_bundle(bundle_root=tmp_path, apply=True)

    mapping = json.loads(mapping_path.read_text())
    failed = mapping["reports"]["r1"]
    assert failed["applied"] is False
    assert failed["status"] == "error: RuntimeError: boom"
    imported = mapping["reports"]["r2"]
    assert imported["applied"] is True
    assert imported["status"] == "imported"
    assert len(connector._targets[TARGET]) == 1


def test_verify_lists_unmapped_target_reports(tmp_path: Path) -> None:
    connector = FakeConnector([_report("r1", "One")])
    ReportBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    ReportBundleImporter(connector=connector).import_bundle(bundle_root=tmp_path, apply=True)
    # An orphan view in the target project (pre-existing, or a duplicate from
    # an interrupted import) is listed but does not fail verification.
    orphan = connector.upsert_report(
        target_path=TARGET,
        display_name="Unrelated",
        description="",
        spec={"version": 5, "blocks": []},
    )

    report = ReportParityVerifier(connector=connector).verify(bundle_root=tmp_path)

    assert report["summary"]["ok"] is True
    assert report["summary"]["unmapped_target_report_ids"] == [orphan["id"]]


def test_roundtrip_verifies_ok(tmp_path: Path) -> None:
    connector = FakeConnector([_report("r1", "One"), _report("r2", "Two")])
    ReportBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    ReportBundleImporter(connector=connector).import_bundle(bundle_root=tmp_path, apply=True)

    report = ReportParityVerifier(connector=connector).verify(bundle_root=tmp_path)

    assert report["summary"]["ok"] is True
    assert report["summary"]["reports_checked"] == 2
    assert report["summary"]["reports_ok"] == 2
    assert (tmp_path / "target" / "report_verification.json").exists()


def test_verify_fails_without_applied_mapping(tmp_path: Path) -> None:
    connector = FakeConnector([_report("r1", "One")])
    ReportBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    ReportBundleImporter(connector=connector).import_bundle(bundle_root=tmp_path, apply=False)

    report = ReportParityVerifier(connector=connector).verify(bundle_root=tmp_path)

    assert report["summary"]["ok"] is False
    assert report["summary"]["failed_report_ids"] == ["r1"]
    assert "target report missing" in report["reports"][0]["mismatches"][0]


def test_verify_detects_content_tamper(tmp_path: Path) -> None:
    connector = FakeConnector([_report("r1", "One")])
    ReportBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    mapping = json.loads(
        ReportBundleImporter(connector=connector).import_bundle(bundle_root=tmp_path, apply=True).read_text()
    )
    target_id = mapping["reports"]["r1"]["target_id"]

    tampered = connector._targets[TARGET][target_id]
    tampered["spec"]["blocks"][0]["children"] = [{"text": "TAMPERED"}]
    report = ReportParityVerifier(connector=connector).verify(bundle_root=tmp_path)

    assert report["summary"]["ok"] is False
    assert any(
        "spec.blocks[0]" in mismatch for mismatch in report["reports"][0]["mismatches"]
    )


def test_verify_treats_empty_filterv2_as_legacy_empty_filter_tree(tmp_path: Path) -> None:
    connector = FakeConnector([_report("r1", "One")])
    ReportBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    mapping = json.loads(
        ReportBundleImporter(connector=connector).import_bundle(bundle_root=tmp_path, apply=True).read_text()
    )
    target_id = mapping["reports"]["r1"]["target_id"]

    # Newer servers migrate the imported legacy empty filter tree to filterV2 on
    # upsert, so verify reads back the other encoding of "no filters".
    runset = connector._targets[TARGET][target_id]["spec"]["blocks"][1]["metadata"]["runSets"][0]
    assert runset["filters"] == {"op": "OR", "filters": []}
    runset["filters"] = {"filterFormat": "filterV2", "filters": []}

    report = ReportParityVerifier(connector=connector).verify(bundle_root=tmp_path)

    assert report["summary"]["ok"] is True


def test_verify_still_flags_nonempty_filterv2_filters(tmp_path: Path) -> None:
    connector = FakeConnector([_report("r1", "One")])
    ReportBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    mapping = json.loads(
        ReportBundleImporter(connector=connector).import_bundle(bundle_root=tmp_path, apply=True).read_text()
    )
    target_id = mapping["reports"]["r1"]["target_id"]

    # A non-empty filterV2 set is content the typed round-trip cannot carry,
    # so it must surface as drift instead of being normalized away.
    runset = connector._targets[TARGET][target_id]["spec"]["blocks"][1]["metadata"]["runSets"][0]
    runset["filters"] = {
        "filterFormat": "filterV2",
        "filters": [{"key": {"section": "run", "name": "state"}, "op": "=", "value": "finished"}],
    }

    report = ReportParityVerifier(connector=connector).verify(bundle_root=tmp_path)

    assert report["summary"]["ok"] is False
    assert any(
        "spec.blocks[1]" in mismatch for mismatch in report["reports"][0]["mismatches"]
    )


def _report_with_created_at_filter(report_id: str, title: str) -> dict[str, Any]:
    record = _report(report_id, title)
    record["spec"]["blocks"][1]["metadata"]["runSets"][0]["filters"] = {
        "op": "OR",
        "filters": [
            {
                "op": "AND",
                "filters": [
                    {
                        "key": {"section": "run", "name": "createdAt"},
                        "op": ">=",
                        "value": "2026-07-01T00:00:00",
                    }
                ],
            }
        ],
    }
    return record


def test_time_anchored_filter_detection_covers_both_encodings() -> None:
    legacy = {
        "blocks": [
            {
                "metadata": {
                    "runSets": [
                        {
                            "filters": {
                                "op": "OR",
                                "filters": [
                                    {
                                        "key": {"section": "run", "name": "createdAt"},
                                        "op": ">=",
                                        "value": "2026-07-01",
                                    }
                                ],
                            }
                        }
                    ]
                }
            }
        ]
    }
    filter_v2 = {
        "blocks": [
            {
                "metadata": {
                    "runSets": [
                        {
                            "filters": {
                                "filterFormat": "filterV2",
                                "filters": [
                                    {
                                        "key": {"section": "run", "name": "heartbeatAt"},
                                        "op": "<=",
                                        "value": "2026-07-01",
                                    },
                                    {
                                        "key": {"section": "run", "name": "updatedAt"},
                                        "op": ">=",
                                        "value": "2026-07-01",
                                    }
                                ],
                            }
                        }
                    ]
                }
            }
        ]
    }
    # A time key used for *sorting* is fine — only filter clauses anchor what
    # the runset selects.
    sort_only = {
        "blocks": [
            {
                "metadata": {
                    "runSets": [
                        {
                            "filters": {"op": "OR", "filters": []},
                            "sort": {
                                "keys": [
                                    {
                                        "key": {"section": "run", "name": "createdAt"},
                                        "ascending": False,
                                    }
                                ]
                            },
                        }
                    ]
                }
            }
        ]
    }

    assert _time_anchored_filter_keys(legacy) == ["createdAt"]
    assert _time_anchored_filter_keys(filter_v2) == ["heartbeatAt", "updatedAt"]
    assert _time_anchored_filter_keys(sort_only) == []
    assert _time_anchored_filter_keys(_report("r1", "One")["spec"]) == []


def test_import_warns_about_time_anchored_filters_and_records_them(
    tmp_path: Path, capsys
) -> None:
    # The filter values are copied verbatim (there is no timestamp mapping),
    # but imported runs get new server-assigned timestamps — the report can
    # silently show different runs, so the import must say so per report.
    connector = FakeConnector([_report_with_created_at_filter("r1", "One")])
    ReportBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)

    mapping_path = ReportBundleImporter(connector=connector).import_bundle(
        bundle_root=tmp_path, apply=True
    )

    err = capsys.readouterr().err
    assert "time-anchored key(s) createdAt" in err
    assert "new server-assigned timestamps" in err
    entry = json.loads(mapping_path.read_text())["reports"]["r1"]
    assert entry["time_anchored_filter_keys"] == ["createdAt"]


def test_verify_surfaces_time_anchored_filters_informationally(tmp_path: Path) -> None:
    # The filter compares equal on both sides (values copied verbatim), so
    # this can never be a mismatch — but the report-level record and the
    # summary must carry it, or the divergence stays completely silent.
    connector = FakeConnector([_report_with_created_at_filter("r1", "One")])
    ReportBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    ReportBundleImporter(connector=connector).import_bundle(bundle_root=tmp_path, apply=True)

    report = ReportParityVerifier(connector=connector).verify(bundle_root=tmp_path)

    assert report["summary"]["ok"] is True
    assert report["summary"]["reports_with_time_anchored_filters"] == ["r1"]
    assert report["reports"][0]["time_anchored_filter_keys"] == ["createdAt"]


def test_clear_time_anchored_filters_directly() -> None:
    # Test legacy format nested empty parent pruning
    legacy_spec = {
        "filters": {
            "op": "OR",
            "filters": [
                {
                    "op": "AND",
                    "filters": [
                        {
                            "key": {"section": "run", "name": "createdAt"},
                            "op": ">=",
                            "value": "2026-07-01",
                        },
                        {
                            "key": {"section": "run", "name": "tag"},
                            "op": "==",
                            "value": "baseline",
                        }
                    ],
                }
            ],
        }
    }
    cleaned_legacy = _clear_time_anchored_filters(legacy_spec)
    # The createdAt filter should be removed, leaving only the tag filter
    assert cleaned_legacy == {
        "filters": {
            "op": "OR",
            "filters": [
                {
                    "op": "AND",
                    "filters": [
                        {
                            "key": {"section": "run", "name": "tag"},
                            "op": "==",
                            "value": "baseline",
                        }
                    ]
                }
            ]
        }
    }

    # Test full logical group deletion
    legacy_only_time = {
        "filters": {
            "op": "OR",
            "filters": [
                {
                    "op": "AND",
                    "filters": [
                        {
                            "key": {"section": "run", "name": "createdAt"},
                            "op": ">=",
                            "value": "2026-07-01",
                        }
                    ],
                }
            ],
        }
    }
    cleaned_only_time = _clear_time_anchored_filters(legacy_only_time)
    # Both the createdAt clause and the parent {"op": "AND", "filters": []} are pruned,
    # leaving {"op": "OR", "filters": []}
    assert cleaned_only_time == {
        "filters": {
            "op": "OR",
            "filters": []
        }
    }

    # Test filterV2 format
    v2_spec = {
        "filters": {
            "filterFormat": "filterV2",
            "filters": [
                {
                    "key": {"section": "run", "name": "heartbeatAt"},
                    "op": "<=",
                    "value": "2026-07-01",
                },
                {
                    "key": {"section": "run", "name": "tag"},
                    "op": "==",
                    "value": "v2",
                }
            ],
        }
    }
    cleaned_v2 = _clear_time_anchored_filters(v2_spec)
    assert cleaned_v2 == {
        "filters": {
            "filterFormat": "filterV2",
            "filters": [
                {
                    "key": {"section": "run", "name": "tag"},
                    "op": "==",
                    "value": "v2",
                }
            ]
        }
    }


def test_import_with_clear_time_filters_and_verify(tmp_path: Path, capsys) -> None:
    connector = FakeConnector([_report_with_created_at_filter("r1", "One")])
    ReportBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)

    mapping_path = ReportBundleImporter(connector=connector).import_bundle(
        bundle_root=tmp_path, apply=True, clear_time_filters=True
    )

    err = capsys.readouterr().err
    assert "cleared time-anchored filter key(s) createdAt on import" in err
    assert "warning: report" not in err  # Normal warning should be suppressed
    
    mapping_data = json.loads(mapping_path.read_text())
    entry = mapping_data["reports"]["r1"]
    assert entry["clear_time_filters"] is True
    assert entry["time_anchored_filter_keys"] == ["createdAt"]

    # Let's verify. The verifier should read clear_time_filters from the mapping
    # and verify successfully without mismatches, despite the target report
    # not having the createdAt filter clause.
    report = ReportParityVerifier(connector=connector).verify(bundle_root=tmp_path)
    assert report["summary"]["ok"] is True
    assert report["reports"][0]["ok"] is True
    assert not report["reports"][0]["mismatches"]


def test_export_includes_discussion_threads(tmp_path: Path) -> None:
    connector = FakeConnector([_report("r1", "One")], discussions={"r1": _threads("r1")})
    ReportBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)

    (record,) = [
        json.loads(line)
        for line in (tmp_path / "reports" / "reports.jsonl").read_text().strip().splitlines()
    ]
    assert [t["id"] for t in record["discussion_threads"]] == ["r1-thread-1", "r1-thread-2"]
    assert record["discussion_threads"][0]["comments"][1]["body"] == "Agreed!"


def test_import_apply_skips_comments_by_default(tmp_path: Path) -> None:
    connector = FakeConnector([_report("r1", "One")], discussions={"r1": _threads("r1")})
    ReportBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)

    mapping_path = ReportBundleImporter(connector=connector).import_bundle(bundle_root=tmp_path, apply=True)

    assert connector.comment_count == 0
    entry = json.loads(mapping_path.read_text())["reports"]["r1"]
    assert connector._target_discussions.get(entry["target_id"]) is None
    assert entry["threads"] == {}
    # Default verify ignores comments, so the report still verifies clean.
    report = ReportParityVerifier(connector=connector).verify(bundle_root=tmp_path)
    assert report["summary"]["ok"] is True


def test_import_apply_replays_comments_with_plain_name_prefix(tmp_path: Path) -> None:
    connector = FakeConnector([_report("r1", "One")], discussions={"r1": _threads("r1")})
    ReportBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)

    mapping_path = ReportBundleImporter(connector=connector).import_bundle(
        bundle_root=tmp_path, apply=True, include_comments=True
    )

    mapping = json.loads(mapping_path.read_text())
    entry = mapping["reports"]["r1"]
    threads = connector._target_discussions[entry["target_id"]]
    assert len(threads) == 2
    first, second = threads

    # Original poster carried as a plain display-name attribution line
    # (username-only posters fall back to the username); mention tokens
    # flattened so the target server never emails a same-username user and no
    # panel ref dangles.
    assert first["comments"][0]["body"] == (
        "Originally posted by Alice A on 2026-07-03 00:00 UTC:\n\n"
        "Nice results Bob B, see Loss plot"
    )
    assert first["comments"][1]["body"] == (
        "Originally posted by bob on 2026-07-03 01:00 UTC:\n\nAgreed!"
    )
    assert second["comments"][0]["body"] == (
        "Originally posted by bob on 2026-07-04 00:00 UTC:\n\nOne more question"
    )
    # The actual poster on the target is the importing identity.
    assert first["comments"][0]["poster"]["username"] == "import-bot"

    # Source thread ids map to created target thread ids.
    assert entry["threads"] == {
        "r1-thread-1": first["id"],
        "r1-thread-2": second["id"],
    }


def test_reimport_does_not_duplicate_comments(tmp_path: Path) -> None:
    connector = FakeConnector([_report("r1", "One")], discussions={"r1": _threads("r1")})
    ReportBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)

    importer = ReportBundleImporter(connector=connector)
    importer.import_bundle(bundle_root=tmp_path, apply=True, include_comments=True)
    comments_after_first = connector.comment_count
    mapping = json.loads(
        importer.import_bundle(bundle_root=tmp_path, apply=True, include_comments=True).read_text()
    )

    assert connector.comment_count == comments_after_first
    entry = mapping["reports"]["r1"]
    assert len(connector._target_discussions[entry["target_id"]]) == 2


def test_reimport_adopts_comment_thread_after_ambiguous_pressure(tmp_path: Path) -> None:
    class AmbiguousCommentConnector(FakeConnector):
        fail_next_comment = True

        def create_discussion_comment(
            self,
            *,
            view_id: str,
            body: str,
            thread_id: str | None = None,
        ) -> dict[str, Any]:
            result = super().create_discussion_comment(
                view_id=view_id, body=body, thread_id=thread_id
            )
            if self.fail_next_comment:
                self.fail_next_comment = False
                error = RuntimeError("HTTP 503 after comment write")
                error.response = SimpleNamespace(  # type: ignore[attr-defined]
                    status_code=503, headers={"Retry-After": "2"}
                )
                raise error
            return result

    connector = AmbiguousCommentConnector(
        [_report("r1", "One")], discussions={"r1": _threads("r1")}
    )
    ReportBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    importer = ReportBundleImporter(connector=connector)

    with pytest.raises(RuntimeError, match="HTTP 503"):
        importer.import_bundle(
            bundle_root=tmp_path, apply=True, include_comments=True
        )
    assert connector.comment_count == 1

    mapping = json.loads(
        importer.import_bundle(
            bundle_root=tmp_path, apply=True, include_comments=True
        ).read_text()
    )

    entry = mapping["reports"]["r1"]
    threads = connector._target_discussions[entry["target_id"]]
    assert connector.comment_count == 3
    assert len(threads) == 2
    assert [len(thread["comments"]) for thread in threads] == [2, 1]


def test_reexport_reimport_appends_only_new_comments(tmp_path: Path) -> None:
    """A comment posted on the source after the first clone lands on the next
    export + import pass, appended to the mapped target thread without
    duplicating the comments already replayed."""
    connector = FakeConnector([_report("r1", "One")], discussions={"r1": _threads("r1")})
    exporter = ReportBundleExporter(connector=connector)
    importer = ReportBundleImporter(connector=connector)
    exporter.export(spec=_spec(), bundle_root=tmp_path)
    importer.import_bundle(bundle_root=tmp_path, apply=True, include_comments=True)
    comments_after_first = connector.comment_count

    connector._source_discussions["r1"][0]["comments"].append(
        {
            "id": "r1-comment-4",
            "created_at": "2026-07-21T23:00:00",
            "body": "Hello",
            "poster": {"name": "Sam Author", "username": "sauthor"},
        }
    )
    exporter.export(spec=_spec(), bundle_root=tmp_path)
    mapping = json.loads(
        importer.import_bundle(bundle_root=tmp_path, apply=True, include_comments=True).read_text()
    )

    assert connector.comment_count == comments_after_first + 1
    entry = mapping["reports"]["r1"]
    threads = connector._target_discussions[entry["target_id"]]
    assert len(threads) == 2  # no new thread created
    assert [c["body"] for c in threads[0]["comments"]][-1] == (
        "Originally posted by Sam Author on 2026-07-21 23:00 UTC:\n\nHello"
    )


def test_replay_recreates_thread_deleted_on_target(tmp_path: Path) -> None:
    connector = FakeConnector([_report("r1", "One")], discussions={"r1": _threads("r1")})
    ReportBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    importer = ReportBundleImporter(connector=connector)
    mapping = json.loads(
        importer.import_bundle(bundle_root=tmp_path, apply=True, include_comments=True).read_text()
    )
    entry = mapping["reports"]["r1"]

    # Someone deleted the first replayed thread on the target.
    connector._target_discussions[entry["target_id"]].pop(0)
    mapping = json.loads(
        importer.import_bundle(bundle_root=tmp_path, apply=True, include_comments=True).read_text()
    )

    threads = connector._target_discussions[entry["target_id"]]
    assert len(threads) == 2
    # The recreated thread carries the full source thread again and the
    # mapping points at the new target thread id.
    recreated = threads[-1]
    assert len(recreated["comments"]) == 2
    assert mapping["reports"]["r1"]["threads"]["r1-thread-1"] == recreated["id"]


def test_verify_compares_replayed_comments(tmp_path: Path) -> None:
    connector = FakeConnector([_report("r1", "One")], discussions={"r1": _threads("r1")})
    ReportBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    mapping = json.loads(
        ReportBundleImporter(connector=connector)
        .import_bundle(bundle_root=tmp_path, apply=True, include_comments=True)
        .read_text()
    )

    verifier = ReportParityVerifier(connector=connector)
    report = verifier.verify(bundle_root=tmp_path, include_comments=True)
    assert report["summary"]["ok"] is True

    # Dropping a reply from the target thread is drift when comments are
    # included, and invisible when they are not.
    target_id = mapping["reports"]["r1"]["target_id"]
    connector._target_discussions[target_id][0]["comments"].pop()
    report = verifier.verify(bundle_root=tmp_path, include_comments=True)

    assert report["summary"]["ok"] is False
    assert any(
        "comments: thread 0 differs" in mismatch
        for mismatch in report["reports"][0]["mismatches"]
    )

    report = verifier.verify(bundle_root=tmp_path)
    assert report["summary"]["ok"] is True


def test_flatten_mention_tokens_and_body_prefix() -> None:
    assert _flatten_mention_tokens("hi @[Sam Author](sauthor) and @[](ghost)") == "hi Sam Author and ghost"
    assert _flatten_mention_tokens("see &[Accuracy](ref-9)") == "see Accuracy"

    body = _replayed_comment_body({"body": "hello", "poster": {"name": "Sam Author"}})
    assert body == "Originally posted by Sam Author:\n\nhello"
    body = _replayed_comment_body(
        {"body": "hello", "poster": {}, "created_at": "2026-01-01T09:30:00Z"}
    )
    assert body == "Originally posted by unknown user on 2026-01-01 09:30 UTC:\n\nhello"
    # Unparseable timestamps pass through rather than disappearing.
    body = _replayed_comment_body(
        {"body": "hello", "poster": {"name": "A"}, "created_at": "not-a-time"}
    )
    assert body == "Originally posted by A on not-a-time:\n\nhello"


def test_verify_detects_author_drift(tmp_path: Path) -> None:
    connector = FakeConnector([_report("r1", "One")])
    ReportBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    mapping = json.loads(
        ReportBundleImporter(connector=connector).import_bundle(bundle_root=tmp_path, apply=True).read_text()
    )
    target_id = mapping["reports"]["r1"]["target_id"]

    # A target whose byline lost (or changed) its authors is drift, not noise.
    connector._targets[TARGET][target_id]["spec"]["authors"] = []
    report = ReportParityVerifier(connector=connector).verify(bundle_root=tmp_path)

    assert report["summary"]["ok"] is False
    assert any("spec.authors" in mismatch for mismatch in report["reports"][0]["mismatches"])


def test_verify_detects_missed_project_rewrite(tmp_path: Path) -> None:
    connector = FakeConnector([_report("r1", "One")])
    ReportBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    mapping = json.loads(
        ReportBundleImporter(connector=connector).import_bundle(bundle_root=tmp_path, apply=True).read_text()
    )
    target_id = mapping["reports"]["r1"]["target_id"]

    # Simulate a target runset still pointing at the source project.
    runset = connector._targets[TARGET][target_id]["spec"]["blocks"][1]["metadata"]["runSets"][0]
    runset["project"] = {"entityName": "src", "name": "proj"}
    report = ReportParityVerifier(connector=connector).verify(bundle_root=tmp_path)

    assert report["summary"]["ok"] is False


def test_strict_verify_flags_foreign_view_ref(tmp_path: Path) -> None:
    connector = FakeConnector([_report("r1", "One")])
    ReportBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    mapping = json.loads(
        ReportBundleImporter(connector=connector).import_bundle(bundle_root=tmp_path, apply=True).read_text()
    )
    target_id = mapping["reports"]["r1"]["target_id"]
    verifier = ReportParityVerifier(connector=connector)

    # A ref regenerated by the target UI carries the target view's own id and
    # is legitimate UI state under strict.
    runset = connector._targets[TARGET][target_id]["spec"]["blocks"][1]["metadata"]["runSets"][0]
    runset["filtersRef"] = {"type": "filters", "viewID": target_id, "id": "tgt-filters-1"}
    report = verifier.verify(bundle_root=tmp_path, strict=True)
    assert report["summary"]["ok"] is True
    assert any(caveat.startswith("strict:") for caveat in report["caveats"])

    # A ref leaked from the source view is a dangling pointer that hangs the
    # report page: invisible to the default verify (strict=False), failed by strict.
    runset["filtersRef"] = {"type": "filters", "viewID": "r1", "id": "filters-ref-1"}
    assert verifier.verify(bundle_root=tmp_path, strict=False)["summary"]["ok"] is True
    report = verifier.verify(bundle_root=tmp_path)
    assert report["summary"]["ok"] is False
    assert any(
        "runSets[0].filtersRef: view ref points at foreign view(s) ['r1']" in mismatch
        for mismatch in report["reports"][0]["mismatches"]
    )


def test_strict_verify_compares_target_project_ids(tmp_path: Path) -> None:
    connector = FakeConnector([_report("r1", "One")])
    ReportBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    mapping = json.loads(
        ReportBundleImporter(connector=connector).import_bundle(bundle_root=tmp_path, apply=True).read_text()
    )
    target_id = mapping["reports"]["r1"]["target_id"]
    verifier = ReportParityVerifier(connector=connector)

    # Clean roundtrip verifies ok under strict: target-pointing project ids
    # match on both sides and third-project ids remain excluded.
    assert verifier.verify(bundle_root=tmp_path, strict=True)["summary"]["ok"] is True

    # A stale internal id on a target-pointing runset project is scrubbed
    # away by the default verify (strict=False) but is drift under strict.
    runset = connector._targets[TARGET][target_id]["spec"]["blocks"][1]["metadata"]["runSets"][0]
    runset["project"]["id"] = "stale-source-internal-id"
    assert verifier.verify(bundle_root=tmp_path, strict=False)["summary"]["ok"] is True
    report = verifier.verify(bundle_root=tmp_path)
    assert report["summary"]["ok"] is False
    assert any(
        "spec.blocks[1]" in mismatch for mismatch in report["reports"][0]["mismatches"]
    )


def test_prepare_import_spec_ignores_non_project_name_collisions() -> None:
    source, target = ProjectRef.parse(SOURCE), ProjectRef.parse(TARGET)
    spec = {
        "blocks": [
            # Same name as the source project but a different entity: untouched.
            {"project": {"entityName": "someone-else", "name": "proj"}},
            # A dict with a `name` key but no entityName: untouched.
            {"name": "proj", "value": 1},
        ]
    }
    prepared = _prepare_import_spec(spec, source, target)
    assert prepared == spec


def test_real_connector_normalize_spec_emits_self_describing_shape() -> None:
    """The typed round-trip must regenerate what the renderer needs.

    A raw exported spec minus its frontend refs has no `type`/`flowConfig`/
    `localPanelSettings` on panel-bank sections and no runset project internal
    id — the exact combination that makes a imported report hang. The project
    internal-id lookup the library performs inside `Runset._to_model` is
    mocked so the test stays offline.
    """
    from unittest.mock import MagicMock, patch

    from wandb_workspaces.reports.v2 import interface as reports_interface

    from wandb_migrate.reports import ReportConnector

    raw_spec = _report("r1", "One")["spec"]
    rewritten = _prepare_import_spec(
        raw_spec, ProjectRef.parse(SOURCE), ProjectRef.parse(TARGET)
    )

    fake_service_api = MagicMock()
    fake_service_api.execute_graphql.return_value = {
        "project": {"internalId": "internal-tgt-789"}
    }
    fake_api = MagicMock()
    fake_api._service_api = fake_service_api
    with patch.object(reports_interface, "_get_api", return_value=fake_api):
        normalized = ReportConnector().normalize_spec(
            display_name="One",
            description="a description",
            target_path=TARGET,
            spec=rewritten,
        )
        again = ReportConnector().normalize_spec(
            display_name="One",
            description="a description",
            target_path=TARGET,
            spec=normalized,
        )

    assert normalized["width"] == raw_spec["width"]
    # Blanked-username authors survive the typed round-trip untouched.
    assert normalized["authors"] == [
        {"name": "Alice A", "username": ""},
        {"name": "bob", "username": ""},
    ]
    panel_grid = next(b for b in normalized["blocks"] if b.get("type") == "panel-grid")
    section_config = panel_grid["metadata"]["panelBankSectionConfig"]
    assert section_config["type"] == "grid"
    assert "flowConfig" in section_config
    assert "localPanelSettings" in section_config
    bank_sections = panel_grid["metadata"]["panelBankConfig"]["sections"]
    assert all(section.get("type") for section in bank_sections)

    source_runset = next(
        rs for rs in panel_grid["metadata"]["runSets"] if rs["name"] == "Source runs"
    )
    assert source_runset["project"] == {
        "entityName": "tgt",
        "name": "proj",
        "id": "internal-tgt-789",
    }
    assert source_runset["id"] == "rs-1"  # runset identity survives the round-trip

    assert again == normalized  # idempotent, so verify can re-normalize safely


def test_merge_report_mapping_keeps_applied_over_dry_run() -> None:
    existing = {"reports": {"r1": {"target_id": "view-1", "applied": True, "status": "imported"}}}
    _merge_report_mapping(existing, {"r1": {"target_id": None, "applied": False, "status": "dry-run"}})
    assert existing["reports"]["r1"]["applied"] is True
    assert existing["reports"]["r1"]["target_id"] == "view-1"

    _merge_report_mapping(existing, {"r1": {"target_id": "view-1", "applied": True, "status": "updated"}})
    assert existing["reports"]["r1"]["status"] == "updated"


def test_real_report_connector_graphql_operations(monkeypatch) -> None:
    from types import SimpleNamespace

    from wandb_migrate import reports as reports_mod
    from wandb_migrate.reports import ReportConnector

    calls: list[tuple[str, dict[str, Any]]] = []

    class FakeServiceApi:
        def execute_graphql(
            self, query: str, variables: dict[str, Any] | None = None
        ) -> dict[str, Any]:
            calls.append((query, dict(variables or {})))
            if "upsertView" in query:
                return {"upsertView": {"view": {"id": "view-99", "name": "slug-99"}}}
            if "WandbMigrateViewDiscussionThreads" in query:
                return {
                    "view": {
                        "discussionThreads": {
                            "edges": [
                                {
                                    "node": {
                                        "id": "th-1",
                                        "createdAt": "2026-01-01T00:00:00Z",
                                        "poster": {"name": "Alice"},
                                        "comments": {
                                            "edges": [
                                                {
                                                    "node": {
                                                        "id": "c-1",
                                                        "createdAt": "2026-01-01T00:01:00Z",
                                                        "body": "hello",
                                                        "poster": {"name": "Bob"},
                                                    }
                                                }
                                            ]
                                        },
                                    }
                                }
                            ]
                        }
                    }
                }
            return {
                "createViewDiscussionComment": {
                    "discussionThread": {"id": "th-2"},
                    "discussionComment": {"id": "c-2"},
                }
            }

    fake_api = SimpleNamespace(_service_api=FakeServiceApi())
    monkeypatch.setattr(reports_mod, "default_wandb_api", lambda: fake_api)

    connector = ReportConnector()
    upserted = connector.upsert_report(
        target_path=TARGET,
        display_name="Title",
        description="Desc",
        spec={"version": 5, "blocks": []},
        target_name="slug-99",
    )
    assert upserted == {"id": "view-99", "name": "slug-99"}
    assert calls[0][1]["entityName"] == "tgt"
    assert calls[0][1]["projectName"] == "proj"

    threads = connector.fetch_discussion_threads("view-99")
    assert len(threads) == 1
    assert threads[0]["id"] == "th-1"
    assert threads[0]["comments"][0]["body"] == "hello"

    posted = connector.create_discussion_comment(
        view_id="view-99", body="replayed", thread_id="th-1"
    )
    assert posted == {"thread_id": "th-2", "comment_id": "c-2"}
    assert calls[2][1] == {
        "viewID": "view-99",
        "discussionThreadID": "th-1",
        "body": "replayed",
    }
