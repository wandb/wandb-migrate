from __future__ import annotations

import json
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import wandb_migrate.artifacts as artifacts_module
from wandb_migrate.artifacts import (
    ARTIFACTS_INDEX,
    ArtifactBundleExporter,
    ArtifactBundleImporter,
    ArtifactExportOptions,
    ArtifactLineageImporter,
    ArtifactLineageVerifier,
    ArtifactParityVerifier,
    ArtifactImportOptions,
    _artifact_for_import,
    _ephemeral_import_run_id,
    _reconcile_imported_artifact_metadata,
    _replace_target_sequence_for_record,
    _import_artifact,
    _import_run_payload,
    _validate_artifact_version_order,
)
from wandb_migrate.models import CloneSpec, ProjectRef


@pytest.fixture(autouse=True)
def empty_target_collections(monkeypatch):
    """Default target: no versions in any collection (tests that model
    existing target content override ``_TargetCollections._list``)."""
    monkeypatch.setattr(artifacts_module._TargetCollections, "_list", lambda self, record: {})


@pytest.fixture(autouse=True)
def offline_wandb_api(monkeypatch):
    """Never construct a real wandb.Api (it validates credentials over the
    network). Tests that need target reads/writes stub this themselves."""

    def _no_network():
        raise AssertionError("test reached the real wandb.Api; stub _default_wandb_api")

    monkeypatch.setattr(artifacts_module, "_default_wandb_api", _no_network)


@dataclass
class FakeEntry:
    path: str
    digest: str
    size: int
    ref: str | None = None
    birth_artifact_id: str | None = "artifact-id"
    extra: dict[str, Any] = field(default_factory=dict)

    def download(self, root: str | None = None, **kwargs) -> str:
        assert root is not None
        path = Path(root) / self.path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fake artifact bytes")
        return str(path)


class FakeManifest:
    def __init__(self, entries: dict[str, FakeEntry]) -> None:
        self.entries = entries


@dataclass
class FakeArtifact:
    name: str
    version: str
    type: str = "dataset"
    aliases: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    description: str | None = None
    digest: str = "artifact-digest"
    size: int = 12
    manifest: FakeManifest = field(
        default_factory=lambda: FakeManifest(
            {"data.txt": FakeEntry(path="data.txt", digest="entry-digest", size=12)}
        )
    )
    id: str = "artifact-id"
    created_at: str = "2026-06-02T00:00:00Z"
    state: str = "COMMITTED"
    commit_hash: str = "commit"

    def logged_by(self):
        # No producing run (the real SDK returns None); a fake that raised
        # here used to be swallowed into {"error": ...} by the exporter.
        return None

    @property
    def qualified_name(self) -> str:
        return f"source/project/{self.name}"

    @property
    def source_name(self) -> str:
        return self.name

    @property
    def source_version(self) -> str:
        return self.version

    def get_entry(self, name: str) -> FakeEntry:
        return self.manifest.entries[name]


class FakeCollection:
    name = "dataset"

    def artifacts(self):
        return [
            FakeArtifact(name="dataset:v1", version="v1", aliases=["latest"]),
            FakeArtifact(name="dataset:v0", version="v0"),
        ]


class FakeArtifactType:
    name = "dataset"

    def collections(self):
        return [FakeCollection()]


class FakeProject:
    def artifacts_types(self, per_page: int = 100):
        return [FakeArtifactType()]


class FakeApi:
    def __init__(self, target_artifact: FakeArtifact | None = None) -> None:
        self.target_artifact = target_artifact

    def project(self, name: str, entity: str):
        assert name == "project"
        assert entity == "source"
        return FakeProject()

    def artifact(self, ref: str) -> FakeArtifact:
        if ref.startswith("source/project/dataset:"):
            version = ref.rsplit(":", 1)[1]
            return FakeArtifact(name=f"dataset:{version}", version=version)
        assert ref.startswith("target/project/dataset:")
        if self.target_artifact is None:
            raise ValueError("missing")
        if ref != "target/project/dataset:v0":
            raise ValueError("missing")
        return self.target_artifact


def test_artifact_export_writes_versions_oldest_first(tmp_path) -> None:
    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )

    records = _read_jsonl(bundle / ARTIFACTS_INDEX)

    assert [record["version"] for record in records] == ["v0", "v1"]
    assert records[0]["collection"] == "dataset"
    assert records[0]["entry_count"] == 1
    # File bytes download by default now.
    assert records[0]["downloaded_entry_count"] == 1
    entries = _read_jsonl(bundle / records[0]["bundle_path"] / "entries.jsonl")
    assert (bundle / records[0]["bundle_path"] / entries[0]["local_path"]).exists()
    assert (bundle / records[0]["bundle_path"] / "metadata.json").exists()
    assert (bundle / records[0]["bundle_path"] / "entries.jsonl").exists()


def test_artifact_export_download_none_skips_bytes(tmp_path) -> None:
    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
        options=ArtifactExportOptions(download="none"),
    )

    records = _read_jsonl(bundle / ARTIFACTS_INDEX)

    assert records[0]["downloaded_entry_count"] == 0
    assert records[1]["downloaded_entry_count"] == 0


class BrokenManifestArtifact:
    name = "run-abc-history:v0"
    version = "v0"
    type = "wandb-history"
    aliases: list[str] = []
    tags: list[str] = []
    metadata: dict[str, Any] = {}
    description = None
    digest = "broken-digest"
    size = 0
    id = "broken-id"
    created_at = "2026-06-02T00:00:00Z"
    state = "COMMITTED"
    commit_hash = "commit"
    qualified_name = "source/project/run-abc-history:v0"
    source_name = "run-abc-history:v0"
    source_version = "v0"

    @property
    def manifest(self):
        raise RuntimeError("manifest missing contents")

    def logged_by(self):
        return None


class BrokenHistoryCollection:
    name = "run-abc-history"

    def artifacts(self):
        return [BrokenManifestArtifact()]


class BrokenHistoryArtifactType:
    name = "wandb-history"

    def collections(self):
        return [BrokenHistoryCollection()]


class MixedFakeProject:
    def artifacts_types(self, per_page: int = 100):
        return [BrokenHistoryArtifactType(), FakeArtifactType()]


class MixedFakeApi(FakeApi):
    def project(self, name: str, entity: str):
        assert name == "project"
        assert entity == "source"
        return MixedFakeProject()


@dataclass
class _GateEntry:
    """Entry whose download blocks until ``gate`` is set, then releases ``release``.

    v0 waits on v1's completion event: ``end-v1`` can only precede ``end-v0``
    when the two downloads actually overlap. The timeout keeps a serial
    (single-worker) run moving — the gate simply times out before v1 starts.
    """

    path: str
    digest: str
    size: int
    events: list[str]
    tag: str
    gate: threading.Event | None = None
    release: threading.Event | None = None
    ref: str | None = None
    birth_artifact_id: str | None = "artifact-id"
    extra: dict[str, Any] = field(default_factory=dict)

    def download(self, root: str | None = None, **kwargs) -> str:
        self.events.append(f"start-{self.tag}")
        if self.gate is not None:
            self.gate.wait(timeout=1.5)
        path = Path(root) / self.path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fake artifact bytes")
        self.events.append(f"end-{self.tag}")
        if self.release is not None:
            self.release.set()
        return str(path)


def _parallel_export_fakes(events: list[str], v1_done: threading.Event):
    class GateCollection:
        name = "dataset"

        def artifacts(self):
            return [
                FakeArtifact(
                    name="dataset:v0",
                    version="v0",
                    manifest=FakeManifest(
                        {"data.txt": _GateEntry("data.txt", "d0", 12, events, "v0", gate=v1_done)}
                    ),
                ),
                FakeArtifact(
                    name="dataset:v1",
                    version="v1",
                    manifest=FakeManifest(
                        {"data.txt": _GateEntry("data.txt", "d1", 12, events, "v1", release=v1_done)}
                    ),
                ),
            ]

    class GateType:
        name = "dataset"

        def collections(self):
            return [GateCollection()]

    class GateProject:
        def artifacts_types(self, per_page: int = 100):
            return [GateType()]

    class GateApi(FakeApi):
        def project(self, name: str, entity: str):
            return GateProject()

    return GateApi


def test_artifact_export_workers_overlap_and_keep_index_order(tmp_path) -> None:
    events: list[str] = []
    v1_done = threading.Event()
    bundle = ArtifactBundleExporter(
        api=_parallel_export_fakes(events, v1_done)()
    ).export(
        spec=_spec(),
        bundle_root=tmp_path,
        options=ArtifactExportOptions(workers=2),
    )

    records = _read_jsonl(bundle / ARTIFACTS_INDEX)

    # v0's download blocked until v1 finished, so only real overlap produces
    # this ordering — yet the index still records enumeration order.
    assert events.index("end-v1") < events.index("end-v0")
    assert [record["version"] for record in records] == ["v0", "v1"]


def test_artifact_export_workers_one_matches_serial_behavior(tmp_path) -> None:
    events: list[str] = []
    v1_done = threading.Event()
    bundle = ArtifactBundleExporter(
        api=_parallel_export_fakes(events, v1_done)()
    ).export(
        spec=_spec(),
        bundle_root=tmp_path,
        options=ArtifactExportOptions(workers=1),
    )

    records = _read_jsonl(bundle / ARTIFACTS_INDEX)

    # One worker executes tasks in submission order.
    assert events == ["start-v0", "end-v0", "start-v1", "end-v1"]
    assert [record["version"] for record in records] == ["v0", "v1"]


def test_artifact_export_raises_on_error_by_default(tmp_path) -> None:
    with pytest.raises(RuntimeError, match="manifest missing contents"):
        ArtifactBundleExporter(api=MixedFakeApi()).export(
            spec=_spec(),
            bundle_root=tmp_path,
            options=ArtifactExportOptions(include_internal_types=True),
        )


def test_artifact_export_skip_errors_records_failures_and_continues(tmp_path, capsys) -> None:
    bundle = ArtifactBundleExporter(api=MixedFakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
        options=ArtifactExportOptions(skip_errors=True, include_internal_types=True),
    )

    records = _read_jsonl(bundle / ARTIFACTS_INDEX)
    manifest = json.loads((bundle / "manifest.json").read_text())

    assert [record["type"] for record in records] == ["dataset", "dataset"]
    assert manifest["artifacts_exported"] == 2
    assert manifest["artifacts_export_failed"] == 1
    assert manifest["failed_artifact_exports"][0]["source_ref"] == "source/project/run-abc-history:v0"
    assert "RuntimeError" in manifest["failed_artifact_exports"][0]["error"]
    assert "1 artifact error(s)" in capsys.readouterr().err


def test_artifact_export_exclude_types_skips_broken_type_entirely(tmp_path) -> None:
    bundle = ArtifactBundleExporter(api=MixedFakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
        options=ArtifactExportOptions(exclude_types=("wandb-history",)),
    )

    records = _read_jsonl(bundle / ARTIFACTS_INDEX)
    manifest = json.loads((bundle / "manifest.json").read_text())

    assert [record["type"] for record in records] == ["dataset", "dataset"]
    assert manifest["artifacts_exported"] == 2
    assert manifest["artifacts_export_failed"] == 0


def test_artifact_export_excludes_internal_types_by_default(tmp_path) -> None:
    # The broken wandb-history artifact never gets exported, so no error fires.
    bundle = ArtifactBundleExporter(api=MixedFakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )

    records = _read_jsonl(bundle / ARTIFACTS_INDEX)
    manifest = json.loads((bundle / "manifest.json").read_text())

    assert [record["type"] for record in records] == ["dataset", "dataset"]
    assert manifest["artifacts_exported"] == 2
    assert manifest["artifacts_export_failed"] == 0


def test_artifact_export_explicit_type_selection_opts_internal_type_in(tmp_path) -> None:
    # Explicitly selecting wandb-history overrides the default exclusion, so
    # the broken artifact is reached and its export error surfaces.
    with pytest.raises(RuntimeError, match="manifest missing contents"):
        ArtifactBundleExporter(api=MixedFakeApi()).export(
            spec=_spec(),
            bundle_root=tmp_path,
            options=ArtifactExportOptions(artifact_types=("wandb-history",)),
        )


@dataclass
class ParentRequiringEntry(FakeEntry):
    """Mimics wandb's ArtifactManifestEntry: download() needs a parent artifact."""

    _parent_artifact: Any = None

    def download(self, root: str | None = None, **kwargs) -> str:
        if self._parent_artifact is None:
            raise NotImplementedError
        return super().download(root=root, **kwargs)


class ParentWiringArtifact(FakeArtifact):
    """Mimics wandb's public Artifact: get_entry() wires the parent artifact."""

    def get_entry(self, name: str) -> FakeEntry:
        entry = self.manifest.entries[name]
        entry._parent_artifact = self
        return entry


class ParentWiringCollection:
    name = "dataset"

    def artifacts(self):
        return [
            ParentWiringArtifact(
                name="dataset:v0",
                version="v0",
                manifest=FakeManifest(
                    {"data.txt": ParentRequiringEntry(path="data.txt", digest="entry-digest", size=12)}
                ),
            )
        ]


class ParentWiringArtifactType:
    name = "dataset"

    def collections(self):
        return [ParentWiringCollection()]


class ParentWiringApi(FakeApi):
    def project(self, name: str, entity: str):
        assert name == "project"
        assert entity == "source"
        project = FakeProject()
        project.artifacts_types = lambda per_page=100: [ParentWiringArtifactType()]
        return project


def test_artifact_export_download_all_wires_parent_via_get_entry(tmp_path) -> None:
    bundle = ArtifactBundleExporter(api=ParentWiringApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
        options=ArtifactExportOptions(download="all"),
    )

    records = _read_jsonl(bundle / ARTIFACTS_INDEX)

    assert len(records) == 1
    assert records[0]["downloaded_entry_count"] == 1
    entries = _read_jsonl(bundle / records[0]["bundle_path"] / "entries.jsonl")
    assert (bundle / records[0]["bundle_path"] / entries[0]["local_path"]).exists()
    assert entries[0]["local_sha256"]


def test_artifact_import_dry_run_honors_exclude_types(tmp_path) -> None:
    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )

    mapping_path = ArtifactBundleImporter().import_bundle(
        bundle_root=bundle,
        options=ArtifactImportOptions(exclude_types=("dataset",)),
    )
    mapping = json.loads(mapping_path.read_text())

    assert mapping["artifacts"] == {}


def test_artifact_import_dry_run_writes_mapping(tmp_path, monkeypatch) -> None:
    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )
    # Target already holds v0's content (by digest); v1 is not there yet.
    v0_digest = next(
        r["digest"] for r in _read_jsonl(bundle / ARTIFACTS_INDEX) if r["version"] == "v0"
    )
    monkeypatch.setattr(
        artifacts_module._TargetCollections, "_list", lambda self, record: {"v0": v0_digest}
    )

    mapping_path = ArtifactBundleImporter().import_bundle(bundle_root=bundle)
    mapping = json.loads(mapping_path.read_text())
    v0 = mapping["artifacts"]["source/project/dataset:v0"]
    v1 = mapping["artifacts"]["source/project/dataset:v1"]

    assert (v0["target_ref"], v0["applied"], v0["status"]) == ("target/project/dataset:v0", False, "dry-run")
    # Not on the target: its number is the server's to assign, never guessed.
    assert v1["target_ref"] is None and v1["status"] == "dry-run: would upload a new version"


def test_export_rerun_fills_bytes_into_descriptor_only_bundle(tmp_path) -> None:
    # The two-phase workflow: descriptor-only export first, then a plain
    # rerun with the default download stages the bytes (the old
    # download-artifacts).
    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
        options=ArtifactExportOptions(download="none"),
    )
    records = _read_jsonl(bundle / ARTIFACTS_INDEX)
    assert [record["downloaded_entry_count"] for record in records] == [0, 0]

    ArtifactBundleExporter(api=FakeApi()).export(spec=_spec(), bundle_root=bundle)
    records = _read_jsonl(bundle / ARTIFACTS_INDEX)

    assert [record["downloaded_entry_count"] for record in records] == [1, 1]
    entries = _read_jsonl(bundle / records[0]["bundle_path"] / "entries.jsonl")
    assert (bundle / records[0]["bundle_path"] / entries[0]["local_path"]).exists()
    assert entries[0]["local_sha256"]


def test_export_type_scoped_rerun_merges_into_existing_index(tmp_path) -> None:
    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
        options=ArtifactExportOptions(download="none"),
    )

    ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=bundle,
        options=ArtifactExportOptions(artifact_types=("dataset",), artifact_limit=1),
    )
    records = _read_jsonl(bundle / ARTIFACTS_INDEX)

    # The scoped pass staged v0's bytes and left v1's untouched record in
    # place instead of rebuilding the index down to the selection.
    assert [record["version"] for record in records] == ["v0", "v1"]
    assert records[0]["downloaded_entry_count"] == 1
    assert records[1]["downloaded_entry_count"] == 0


def test_export_artifact_ref_scopes_and_merges_index(tmp_path) -> None:
    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
        options=ArtifactExportOptions(download="none"),
    )

    ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=bundle,
        options=ArtifactExportOptions(artifact_refs=("source/project/dataset:v1",)),
    )
    records = _read_jsonl(bundle / ARTIFACTS_INDEX)

    assert [record["version"] for record in records] == ["v0", "v1"]
    assert records[0]["downloaded_entry_count"] == 0
    assert records[1]["downloaded_entry_count"] == 1


class WorkingEventsCollection:
    name = "run-events"

    def artifacts(self):
        return [FakeArtifact(name="run-events:v0", version="v0", type="wandb-events")]


class WorkingEventsArtifactType:
    name = "wandb-events"

    def collections(self):
        return [WorkingEventsCollection()]


class InternalMixProject:
    def artifacts_types(self, per_page: int = 100):
        return [WorkingEventsArtifactType(), FakeArtifactType()]


class InternalMixApi(FakeApi):
    def project(self, name: str, entity: str):
        assert name == "project"
        assert entity == "source"
        return InternalMixProject()


def test_export_artifact_ref_opts_internal_type_in(tmp_path) -> None:
    # A full export excludes the internal type by default ...
    bundle = ArtifactBundleExporter(api=InternalMixApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )
    records = _read_jsonl(bundle / ARTIFACTS_INDEX)
    assert [record["type"] for record in records] == ["dataset", "dataset"]

    # ... but an exact --artifact-ref is an explicit opt-in that also merges
    # the record into the existing index.
    ArtifactBundleExporter(api=InternalMixApi()).export(
        spec=_spec(),
        bundle_root=bundle,
        options=ArtifactExportOptions(artifact_refs=("source/project/run-events:v0",)),
    )
    records = _read_jsonl(bundle / ARTIFACTS_INDEX)

    assert [record["type"] for record in records] == ["dataset", "dataset", "wandb-events"]
    assert records[2]["downloaded_entry_count"] == 1


def test_export_rerun_reuses_staged_bytes(tmp_path) -> None:
    class CountingEntry(FakeEntry):
        downloads = 0

        def download(self, root: str | None = None, **kwargs) -> str:
            type(self).downloads += 1
            return super().download(root=root, **kwargs)

    class CountingCollection:
        name = "dataset"

        def artifacts(self):
            return [
                FakeArtifact(
                    name="dataset:v0",
                    version="v0",
                    manifest=FakeManifest(
                        {"data.txt": CountingEntry(path="data.txt", digest="entry-digest", size=12)}
                    ),
                )
            ]

    class CountingArtifactType:
        name = "dataset"

        def collections(self):
            return [CountingCollection()]

    class CountingProject:
        def artifacts_types(self, per_page: int = 100):
            return [CountingArtifactType()]

    class CountingApi(FakeApi):
        def project(self, name: str, entity: str):
            return CountingProject()

    exporter = ArtifactBundleExporter(api=CountingApi())
    exporter.export(spec=_spec(), bundle_root=tmp_path)
    assert CountingEntry.downloads == 1

    # A rerun reuses the staged bytes instead of re-downloading them.
    exporter.export(spec=_spec(), bundle_root=tmp_path)
    records = _read_jsonl(tmp_path / ARTIFACTS_INDEX)
    assert CountingEntry.downloads == 1
    assert records[0]["downloaded_entry_count"] == 1

    # Missing bytes (crashed download, pruned files) are re-fetched.
    entries = _read_jsonl(tmp_path / records[0]["bundle_path"] / "entries.jsonl")
    (tmp_path / records[0]["bundle_path"] / entries[0]["local_path"]).unlink()
    exporter.export(spec=_spec(), bundle_root=tmp_path)
    assert CountingEntry.downloads == 2
    entries = _read_jsonl(tmp_path / records[0]["bundle_path"] / "entries.jsonl")
    assert (tmp_path / records[0]["bundle_path"] / entries[0]["local_path"]).exists()


def test_artifact_import_dry_run_honors_type_filter(tmp_path) -> None:
    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )

    mapping_path = ArtifactBundleImporter().import_bundle(
        bundle_root=bundle,
        artifact_types=("missing-type",),
    )
    mapping = json.loads(mapping_path.read_text())

    assert mapping["artifacts"] == {}


def test_artifact_import_dry_run_honors_source_ref_filter(tmp_path) -> None:
    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )

    mapping_path = ArtifactBundleImporter().import_bundle(
        bundle_root=bundle,
        options=ArtifactImportOptions(
            artifact_refs=("source/project/dataset:v1",),
        ),
    )
    mapping = json.loads(mapping_path.read_text())

    assert set(mapping["artifacts"]) == {"source/project/dataset:v1"}


def test_artifact_import_skips_internal_types_by_default(tmp_path) -> None:
    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )
    records = _read_jsonl(bundle / ARTIFACTS_INDEX)
    records[0]["type"] = "run_table"
    _write_jsonl(bundle / ARTIFACTS_INDEX, records)

    mapping_path = ArtifactBundleImporter().import_bundle(bundle_root=bundle)
    mapping = json.loads(mapping_path.read_text())

    assert set(mapping["artifacts"]) == {"source/project/dataset:v1"}


def test_artifact_import_skips_incremental_table_type_by_default(tmp_path) -> None:
    # Run importing replays incremental tables natively, and the SDK recreates
    # their run-<id>-incr-<key> client artifacts on the target, so importing the
    # exported copies would only collide with "already exists" errors.
    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )
    records = _read_jsonl(bundle / ARTIFACTS_INDEX)
    records[0]["type"] = "wandb-run-incremental-table"
    _write_jsonl(bundle / ARTIFACTS_INDEX, records)

    mapping_path = ArtifactBundleImporter().import_bundle(bundle_root=bundle)
    mapping = json.loads(mapping_path.read_text())

    assert set(mapping["artifacts"]) == {"source/project/dataset:v1"}


def test_artifact_import_allow_internal_flag_opts_internal_types_in(tmp_path) -> None:
    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )
    records = _read_jsonl(bundle / ARTIFACTS_INDEX)
    records[0]["type"] = "run_table"
    _write_jsonl(bundle / ARTIFACTS_INDEX, records)

    mapping_path = ArtifactBundleImporter().import_bundle(
        bundle_root=bundle,
        options=ArtifactImportOptions(allow_internal_artifact_types=True),
    )
    mapping = json.loads(mapping_path.read_text())

    assert set(mapping["artifacts"]) == {
        "source/project/dataset:v0",
        "source/project/dataset:v1",
    }


def test_artifact_import_explicit_selection_opts_internal_type_in(tmp_path) -> None:
    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )
    records = _read_jsonl(bundle / ARTIFACTS_INDEX)
    records[0]["type"] = "run_table"
    _write_jsonl(bundle / ARTIFACTS_INDEX, records)

    by_type = ArtifactBundleImporter().import_bundle(
        bundle_root=bundle,
        artifact_types=("run_table",),
    )
    assert set(json.loads(by_type.read_text())["artifacts"]) == {"source/project/dataset:v0"}

    by_ref = ArtifactBundleImporter().import_bundle(
        bundle_root=bundle,
        options=ArtifactImportOptions(artifact_refs=("source/project/dataset:v0",)),
    )
    assert "source/project/dataset:v0" in set(json.loads(by_ref.read_text())["artifacts"])


def test_artifact_import_merges_mapping_across_passes(tmp_path, monkeypatch) -> None:
    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )
    records = _read_jsonl(bundle / ARTIFACTS_INDEX)
    records[1]["type"] = "model"
    _write_jsonl(bundle / ARTIFACTS_INDEX, records)
    # Dry-run target refs now come from the target listing (never predicted
    # from source numbers), so model a target that already holds each
    # version's content at the same number.
    monkeypatch.setattr(
        artifacts_module._TargetCollections,
        "_list",
        lambda self, record: {record["version"]: record["digest"]},
    )

    ArtifactBundleImporter().import_bundle(
        bundle_root=bundle,
        artifact_types=("dataset",),
    )
    mapping_path = ArtifactBundleImporter().import_bundle(
        bundle_root=bundle,
        artifact_types=("model",),
    )
    mapping = json.loads(mapping_path.read_text())

    assert mapping["artifacts"]["source/project/dataset:v0"]["target_ref"] == "target/project/dataset:v0"
    assert mapping["artifacts"]["source/project/dataset:v1"]["target_ref"] == "target/project/dataset:v1"


def test_artifact_import_dry_run_does_not_overwrite_applied_mapping(tmp_path) -> None:
    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )
    target_dir = bundle / "target"
    target_dir.mkdir()
    (target_dir / "artifact_mapping.json").write_text(
        json.dumps(
            {
                "artifacts": {
                    "source/project/dataset:v0": {
                        "target_ref": "target/project/dataset:v0",
                        "target_project": "target/project",
                        "applied": True,
                        "status": "imported",
                    }
                }
            }
        )
    )

    mapping_path = ArtifactBundleImporter().import_bundle(
        bundle_root=bundle,
        artifact_types=("dataset",),
    )
    mapping = json.loads(mapping_path.read_text())

    assert mapping["artifacts"]["source/project/dataset:v0"]["applied"] is True
    assert mapping["artifacts"]["source/project/dataset:v0"]["status"] == "imported"
    assert mapping["artifacts"]["source/project/dataset:v1"]["applied"] is False


def test_artifact_version_order_requires_previous_target_versions(tmp_path, monkeypatch) -> None:
    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )
    record = _read_jsonl(bundle / ARTIFACTS_INDEX)[1]
    # Default fixture: the target collection is empty, so v0 is not landed.

    with pytest.raises(ValueError, match="before previous source artifact versions are imported"):
        _validate_artifact_version_order(bundle, record, ProjectRef.parse("target/project"))


def test_artifact_version_order_passes_when_previous_versions_exist(tmp_path, monkeypatch) -> None:
    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )
    records = _read_jsonl(bundle / ARTIFACTS_INDEX)
    record = records[1]
    # "Previous version exists" is now read from the target collection
    # listing: v0's content (digest) sits at target v0.
    monkeypatch.setattr(
        artifacts_module._TargetCollections, "_list", lambda self, _r: {"v0": records[0]["digest"]}
    )

    _validate_artifact_version_order(bundle, record, ProjectRef.parse("target/project"))


def test_artifact_exists_does_not_treat_server_pressure_as_missing(monkeypatch) -> None:
    pressure = RuntimeError("HTTP 503 Service Unavailable")
    pressure.response = SimpleNamespace(  # type: ignore[attr-defined]
        status_code=503, headers={"Retry-After": "3"}
    )
    monkeypatch.setattr(
        artifacts_module,
        "_default_wandb_api",
        lambda: SimpleNamespace(
            artifact=lambda _ref: (_ for _ in ()).throw(pressure)
        ),
    )

    with pytest.raises(RuntimeError, match="HTTP 503"):
        artifacts_module._artifact_exists("target/project/dataset:v0")


def test_artifact_import_records_failure_and_continues(tmp_path, monkeypatch) -> None:
    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )

    def fake_import_artifact(bundle_root, record, target, options, context=None):
        if record["source_ref"] == "source/project/dataset:v1":
            raise RuntimeError("later failure")
        return f"target/project/{record['collection']}:{record['version']}", "imported"

    monkeypatch.setattr(artifacts_module, "_import_artifact", fake_import_artifact)

    # One unimportable artifact must not abort the rest of the pass.
    ArtifactBundleImporter().import_bundle(bundle_root=bundle, apply=True)

    mapping = json.loads((bundle / "target" / "artifact_mapping.json").read_text())["artifacts"]
    assert mapping["source/project/dataset:v0"]["applied"] is True
    assert mapping["source/project/dataset:v0"]["status"] == "imported"
    # the failed artifact is recorded (not silently dropped) and marked not-applied
    assert mapping["source/project/dataset:v1"]["applied"] is False
    assert "error" in mapping["source/project/dataset:v1"]["status"]


def test_artifact_import_stops_on_server_pressure(tmp_path, monkeypatch) -> None:
    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )
    calls: list[str] = []

    def pressured_import(bundle_root, record, target, options, context=None):
        calls.append(record["source_ref"])
        error = RuntimeError("HTTP 503 Service Unavailable")
        error.response = SimpleNamespace(  # type: ignore[attr-defined]
            status_code=503, headers={"Retry-After": "2"}
        )
        raise error

    monkeypatch.setattr(artifacts_module, "_import_artifact", pressured_import)

    with pytest.raises(RuntimeError, match="HTTP 503"):
        ArtifactBundleImporter().import_bundle(bundle_root=bundle, apply=True)

    assert calls == ["source/project/dataset:v0"]
    mapping = json.loads(
        (bundle / "target" / "artifact_mapping.json").read_text()
    )["artifacts"]
    assert mapping["source/project/dataset:v0"]["applied"] is False
    assert "error" in mapping["source/project/dataset:v0"]["status"]


def test_artifact_import_rerun_skips_already_applied_entries(tmp_path, monkeypatch) -> None:
    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )
    target_dir = bundle / "target"
    target_dir.mkdir()
    (target_dir / "artifact_mapping.json").write_text(
        json.dumps(
            {
                "artifacts": {
                    # applied to this target: a rerun must not re-attempt it
                    "source/project/dataset:v0": {
                        "target_ref": "target/project/dataset:v0",
                        "target_project": "target/project",
                        "applied": True,
                        "status": "imported",
                    },
                    # applied to a different target: not this pass's work,
                    # so it is still attempted
                    "source/project/dataset:v1": {
                        "target_ref": "other/project/dataset:v1",
                        "target_project": "other/project",
                        "applied": True,
                        "status": "imported",
                    },
                }
            }
        )
    )

    imported_refs: list[str] = []

    def fake_import_artifact(bundle_root, record, target, options, context=None):
        imported_refs.append(record["source_ref"])
        return f"target/project/{record['collection']}:{record['version']}", "imported"

    monkeypatch.setattr(artifacts_module, "_import_artifact", fake_import_artifact)
    # The target still holds v0's content, so its applied entry is trusted.
    v0_digest = next(
        r["digest"] for r in _read_jsonl(bundle / ARTIFACTS_INDEX) if r["version"] == "v0"
    )
    monkeypatch.setattr(
        artifacts_module._TargetCollections, "_list", lambda self, record: {"v0": v0_digest}
    )

    mapping_path = ArtifactBundleImporter().import_bundle(bundle_root=bundle, apply=True)
    mapping = json.loads(mapping_path.read_text())["artifacts"]

    assert imported_refs == ["source/project/dataset:v1"]
    assert mapping["source/project/dataset:v0"]["status"] == "imported"
    assert mapping["source/project/dataset:v0"]["target_ref"] == "target/project/dataset:v0"
    assert mapping["source/project/dataset:v1"]["target_project"] == "target/project"


def test_rerun_reimports_applied_entry_whose_collection_was_deleted_outside_the_tool(
    tmp_path, monkeypatch
) -> None:
    # An applied entry used to be skipped forever, even after someone deleted
    # the target collection by hand; only verify noticed. Now a rerun checks
    # the target still holds it.
    bundle = ArtifactBundleExporter(api=FakeApi()).export(spec=_spec(), bundle_root=tmp_path)
    (bundle / "target").mkdir()
    (bundle / "target" / "artifact_mapping.json").write_text(
        json.dumps(
            {
                "artifacts": {
                    "source/project/dataset:v0": {
                        "target_ref": "target/project/dataset:v0",
                        "target_project": "target/project",
                        "applied": True,
                        "status": "imported",
                    }
                }
            }
        )
    )
    imported_refs: list[str] = []
    monkeypatch.setattr(
        artifacts_module,
        "_import_artifact",
        lambda bundle_root, record, target, options, context=None: (
            imported_refs.append(record["source_ref"])
            or f"target/project/{record['collection']}:{record['version']}",
            "imported",
        ),
    )
    ArtifactBundleImporter().import_bundle(bundle_root=bundle, apply=True)  # target empty (fixture)
    assert "source/project/dataset:v0" in imported_refs


def test_artifact_import_replace_sequence_reattempts_applied_entries(tmp_path, monkeypatch) -> None:
    # --replace-target-sequence is an explicit repair of the target collection,
    # so already-applied mapping entries must be re-imported, not skipped.
    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )
    target_dir = bundle / "target"
    target_dir.mkdir()
    (target_dir / "artifact_mapping.json").write_text(
        json.dumps(
            {
                "artifacts": {
                    "source/project/dataset:v0": {
                        "target_ref": "target/project/dataset:v0",
                        "target_project": "target/project",
                        "applied": True,
                        "status": "imported",
                    }
                }
            }
        )
    )

    imported_refs: list[str] = []

    def fake_import_artifact(bundle_root, record, target, options, context=None):
        imported_refs.append(record["source_ref"])
        return f"target/project/{record['collection']}:{record['version']}", "imported"

    monkeypatch.setattr(artifacts_module, "_import_artifact", fake_import_artifact)
    monkeypatch.setattr(
        artifacts_module, "_replace_target_sequence_for_record", lambda *args: None
    )

    ArtifactBundleImporter().import_bundle(
        bundle_root=bundle,
        apply=True,
        options=ArtifactImportOptions(replace_target_sequence=True),
    )

    assert imported_refs == ["source/project/dataset:v0", "source/project/dataset:v1"]


def test_artifact_import_adopts_verified_existing_artifact_by_default(tmp_path, monkeypatch) -> None:
    # An existing target version holding this version's content (same digest)
    # is adopted into the mapping without re-uploading — no flag required.
    # Aliases/tags are reconciled onto the adopted ref.
    import wandb

    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )
    record = _read_jsonl(bundle / ARTIFACTS_INDEX)[0]
    monkeypatch.setattr(
        artifacts_module._TargetCollections, "_list", lambda self, _r: {"v0": record["digest"]}
    )
    reconciled: list[str] = []
    monkeypatch.setattr(
        artifacts_module,
        "_reconcile_imported_artifact_metadata",
        lambda target_ref, metadata: reconciled.append(target_ref),
    )
    monkeypatch.setattr(
        wandb, "init", lambda **_k: (_ for _ in ()).throw(AssertionError("must not upload"))
    )

    target_ref, status = _import_artifact(
        bundle,
        record,
        ProjectRef.parse("target/project"),
        ArtifactImportOptions(),
    )

    assert target_ref == "target/project/dataset:v0"
    assert status == "adopted-existing"
    assert reconciled == ["target/project/dataset:v0"]


def test_artifact_import_never_adopts_existing_target_version_with_other_content(
    tmp_path, monkeypatch
) -> None:
    # Replaces test_artifact_import_refuses_existing_artifact_that_does_not_verify:
    # the old guard probed the PREDICTED slot (source v0 == target v0) and
    # refused when it held other content. Under the new model a target version
    # with a different digest is simply not this version: it is never adopted,
    # and the upload records the version the server assigned (here v1).
    import wandb

    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )
    record = _read_jsonl(bundle / ARTIFACTS_INDEX)[0]
    monkeypatch.setattr(
        artifacts_module._TargetCollections, "_list", lambda self, _r: {"v0": "someone-elses-digest"}
    )
    reconciled: list[str] = []
    logged: list[Any] = []

    class Logged:
        version = "v1"

        def wait(self):
            return self

    class Run:
        def log_artifact(self, artifact, aliases=None, tags=None):
            logged.append(artifact)
            return Logged()

        def finish(self, exit_code=None):
            return None

    monkeypatch.setattr(artifacts_module, "_artifact_from_bundle", lambda *_a: object())
    monkeypatch.setattr(artifacts_module, "_import_run_payload", lambda *_a: {})
    monkeypatch.setattr(
        artifacts_module,
        "_reconcile_imported_artifact_metadata",
        lambda target_ref, metadata: reconciled.append(target_ref),
    )
    init_settings: list[Any] = []

    def fake_init(**kwargs):
        init_settings.append(kwargs["settings"])
        return Run()

    monkeypatch.setattr(wandb, "init", fake_init)

    target_ref, status = _import_artifact(
        bundle,
        record,
        ProjectRef.parse("target/project"),
        ArtifactImportOptions(allow_synthetic_run=True),
    )

    assert len(logged) == 1
    assert (target_ref, status) == ("target/project/dataset:v1", "imported")
    assert reconciled == ["target/project/dataset:v1"]  # never the foreign v0
    assert init_settings[0].x_application == "wandb-migrate"
    assert init_settings[0].x_disable_stats is True


def test_replace_target_sequence_requires_first_bundle_version(tmp_path) -> None:
    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )
    records = _read_jsonl(bundle / ARTIFACTS_INDEX)

    with pytest.raises(ValueError, match="must start from the collection's first bundle version"):
        _replace_target_sequence_for_record(
            records[1], ProjectRef.parse("target/project"), set(), records
        )


def test_replace_target_sequence_accepts_first_bundle_version_after_leading_gap(
    tmp_path, monkeypatch
) -> None:
    # A source whose v0..v10 were deleted starts its bundle at v11: the replay
    # must be allowed to start there (the old "selected v0" rule refused it).
    records = _gap_bundle(tmp_path, ["v11", "v12"])
    deleted: list[str] = []

    class Collection:
        name = "ckpt"

        def delete(self):
            deleted.append(self.name)

    class ArtifactType:
        name = "model"

        def collections(self):
            return [Collection()]

    class Project:
        def artifacts_types(self, per_page=100):
            return [ArtifactType()]

    monkeypatch.setattr(
        artifacts_module,
        "_default_wandb_api",
        lambda: SimpleNamespace(project=lambda project, entity: Project()),
    )
    replaced: set[tuple[str, str]] = set()
    target = ProjectRef.parse("target/project")

    with pytest.raises(ValueError, match="first bundle version"):
        _replace_target_sequence_for_record(records[1], target, set(), records)
    assert _replace_target_sequence_for_record(records[0], target, replaced, records) is True
    assert deleted == ["ckpt"]
    # Once per pass: the later version does not delete again.
    assert _replace_target_sequence_for_record(records[1], target, replaced, records) is False
    assert deleted == ["ckpt"]


def test_artifact_import_replaces_target_sequence_once(tmp_path, monkeypatch) -> None:
    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )
    replaced = []
    imported = []

    def fake_replace(record, target, replaced_sequences, collection_records=None):
        assert target.path == "target/project"
        sequence_key = (record["type"], record["collection"])
        if sequence_key in replaced_sequences:
            return False
        assert record["source_ref"] == collection_records[0]["source_ref"]
        replaced.append(record["source_ref"])
        replaced_sequences.add(sequence_key)
        return True

    def fake_import_artifact(bundle_root, record, target, options, context=None):
        imported.append(record["source_ref"])
        return f"target/project/dataset:{record['version']}", "imported"

    monkeypatch.setattr(artifacts_module, "_replace_target_sequence_for_record", fake_replace)
    monkeypatch.setattr(artifacts_module, "_import_artifact", fake_import_artifact)

    mapping_path = ArtifactBundleImporter().import_bundle(
        bundle_root=bundle,
        apply=True,
        options=ArtifactImportOptions(
            artifact_types=("dataset",),
            replace_target_sequence=True,
        ),
    )
    mapping = json.loads(mapping_path.read_text())

    assert replaced == ["source/project/dataset:v0"]
    assert imported == ["source/project/dataset:v0", "source/project/dataset:v1"]
    assert mapping["artifacts"]["source/project/dataset:v1"]["status"] == "imported"


def test_dry_run_with_replace_target_sequence_deletes_nothing(tmp_path, monkeypatch) -> None:
    # `--replace-target-sequence --dry-run` is reachable without --yes, so the
    # preview must never reach the collection-deleting helper (nor upload).
    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )
    calls: list[tuple[str, str]] = []

    def refuse_replace(record, target, replaced_sequences, collection_records=None):
        calls.append(("replace", record["source_ref"]))
        raise AssertionError("dry run must never replace a target sequence")

    def refuse_import(bundle_root, record, target, options, context=None):
        calls.append(("import", record["source_ref"]))
        raise AssertionError("dry run must never import an artifact")

    monkeypatch.setattr(artifacts_module, "_replace_target_sequence_for_record", refuse_replace)
    monkeypatch.setattr(artifacts_module, "_import_artifact", refuse_import)

    mapping_path = ArtifactBundleImporter().import_bundle(
        bundle_root=bundle,
        apply=False,
        options=ArtifactImportOptions(
            artifact_types=("dataset",),
            replace_target_sequence=True,
        ),
    )
    mapping = json.loads(mapping_path.read_text())

    # The importer records per-artifact exceptions in the mapping and carries
    # on, so the raises above cannot fail this test by themselves: the recorded
    # calls and the clean dry-run mapping entries are the real assertions.
    assert calls == []
    assert sorted(mapping["artifacts"]) == [
        "source/project/dataset:v0",
        "source/project/dataset:v1",
    ]
    # Empty target: nothing is landed, so each preview says it would upload
    # (and names no guessed target slot).
    assert all(
        entry["status"] == "dry-run: would upload a new version"
        and entry["target_ref"] is None
        for entry in mapping["artifacts"].values()
    )
    assert all(entry["applied"] is False for entry in mapping["artifacts"].values())


def test_import_run_payload_prefers_exported_run_metadata(tmp_path) -> None:
    run_dir = tmp_path / "runs" / "run-1"
    run_dir.mkdir(parents=True)
    (run_dir / "metadata.json").write_text(
        json.dumps(
            {
                "id": "run-1",
                "name": "source-name",
                "notes": "source notes",
                "tags": ["a"],
                "config": {"lr": 0.1},
                "group": "group",
                "job_type": "train",
                "state": "failed",
            }
        )
    )

    payload = _import_run_payload(
        tmp_path,
        "run-1",
        {"id": "run-1", "name": "stale", "job_type": "stale"},
    )

    assert payload["name"] == "source-name"
    assert payload["job_type"] == "train"
    assert payload["state"] == "failed"
    assert payload["config"] == {"lr": 0.1}


def test_code_artifacts_use_internal_artifact_for_import() -> None:
    import wandb
    from wandb.sdk.artifacts._internal_artifact import InternalArtifact

    code_artifact = _artifact_for_import(
        wandb,
        {
            "collection": "source-project-file.py",
            "type": "code",
            "description": "code snapshot",
            "metadata": {},
        },
    )
    job_artifact = _artifact_for_import(
        wandb,
        {
            "collection": "job-main.py",
            "type": "job",
            "description": None,
            "metadata": {},
        },
    )
    dataset_artifact = _artifact_for_import(
        wandb,
        {
            "collection": "dataset",
            "type": "dataset",
            "description": None,
            "metadata": {},
        },
    )
    run_table_artifact = _artifact_for_import(
        wandb,
        {
            "collection": "run-abc-summary",
            "type": "run_table",
            "description": None,
            "metadata": {},
        },
    )
    events_artifact = _artifact_for_import(
        wandb,
        {
            "collection": "run-abc-events",
            "type": "wandb-events",
            "description": None,
            "metadata": {},
        },
    )
    history_artifact = _artifact_for_import(
        wandb,
        {
            "collection": "run-abc-history",
            "type": "wandb-history",
            "description": None,
            "metadata": {},
        },
    )

    assert isinstance(code_artifact, InternalArtifact)
    assert code_artifact.type == "code"
    assert isinstance(job_artifact, InternalArtifact)
    assert job_artifact.type == "job"
    assert not isinstance(dataset_artifact, InternalArtifact)
    assert dataset_artifact.type == "dataset"
    assert isinstance(run_table_artifact, InternalArtifact)
    assert run_table_artifact.type == "run_table"
    assert isinstance(events_artifact, InternalArtifact)
    assert events_artifact.type == "wandb-events"
    assert isinstance(history_artifact, InternalArtifact)
    assert history_artifact.type == "wandb-history"


def test_ephemeral_import_run_id_is_stable_and_short() -> None:
    record = {"source_ref": "source/project/job:v0"}
    run_id = _ephemeral_import_run_id(record)
    next_run_id = _ephemeral_import_run_id(record)

    assert run_id != next_run_id
    assert run_id.startswith("wme")
    assert run_id[:7] == next_run_id[:7]
    assert len(run_id) == 15


def test_no_lineage_artifact_can_use_ephemeral_import_run(tmp_path, monkeypatch) -> None:
    import wandb

    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )
    record = _read_jsonl(bundle / ARTIFACTS_INDEX)[0]
    metadata_path = bundle / record["bundle_path"] / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["type"] = "job"
    metadata["logged_by"] = {}
    metadata_path.write_text(json.dumps(metadata))
    record["type"] = "job"

    class FakeImportArtifact:
        def __init__(self) -> None:
            self.files = []

        def add_file(self, path, name=None):
            self.files.append((path, name))

    class FakeLoggedArtifact:
        version = "v0"  # the server-assigned version (empty target collection)

        def wait(self):
            return None

    class FakeRun:
        def __init__(self) -> None:
            self.logged = []
            self.finished = False

        def log_artifact(self, artifact, aliases=None, tags=None):
            self.logged.append((artifact, aliases, tags))
            return FakeLoggedArtifact()

        def finish(self, exit_code=None):
            self.finished = True

    fake_run = FakeRun()
    deleted = []
    init_kwargs = {}

    def fake_init(**kwargs):
        init_kwargs.update(kwargs)
        return fake_run

    monkeypatch.setattr(artifacts_module, "_artifact_exists", lambda ref: False)
    monkeypatch.setattr(artifacts_module, "_artifact_for_import", lambda wandb, metadata: FakeImportArtifact())
    monkeypatch.setattr(artifacts_module, "_reconcile_imported_artifact_metadata", lambda target_ref, metadata: None)
    monkeypatch.setattr(wandb, "init", fake_init)
    monkeypatch.setattr(
        artifacts_module,
        "_delete_ephemeral_import_run",
        lambda target, run_id: deleted.append((target.path, run_id)),
    )

    target_ref, status = _import_artifact(
        bundle,
        record,
        ProjectRef.parse("target/project"),
        ArtifactImportOptions(allow_ephemeral_import_run=True),
    )

    assert target_ref == "target/project/dataset:v0"
    assert status == "imported-ephemeral-run"
    assert init_kwargs["id"].startswith(_ephemeral_import_run_id(record)[:7])
    assert init_kwargs["tags"] == ["wandb-migrate-ephemeral-artifact-import"]
    assert fake_run.finished is True
    assert deleted == [("target/project", init_kwargs["id"])]


def test_internal_artifact_type_requires_explicit_opt_in(tmp_path, monkeypatch) -> None:
    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )
    record = _read_jsonl(bundle / ARTIFACTS_INDEX)[0]
    metadata_path = bundle / record["bundle_path"] / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["type"] = "run_table"
    metadata["logged_by"] = {}
    metadata_path.write_text(json.dumps(metadata))
    record["type"] = "run_table"
    monkeypatch.setattr(artifacts_module, "_artifact_exists", lambda ref: False)

    with pytest.raises(ValueError, match="allow-internal-artifact-types"):
        _import_artifact(
            bundle,
            record,
            ProjectRef.parse("target/project"),
            ArtifactImportOptions(allow_ephemeral_import_run=True),
        )


def test_artifact_import_pressure_does_not_issue_a_finish_write(
    tmp_path, monkeypatch
) -> None:
    import wandb

    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(), bundle_root=tmp_path
    )
    record = _read_jsonl(bundle / ARTIFACTS_INDEX)[0]
    pressure = RuntimeError("HTTP 503 Service Unavailable")
    pressure.response = SimpleNamespace(  # type: ignore[attr-defined]
        status_code=503, headers={"Retry-After": "3"}
    )
    finish_calls: list[int | None] = []

    class PressuredLoggedArtifact:
        def wait(self):
            raise pressure

    class FakeRun:
        def log_artifact(self, *_args, **_kwargs):
            return PressuredLoggedArtifact()

        def finish(self, exit_code=None):
            finish_calls.append(exit_code)

    monkeypatch.setattr(artifacts_module, "_artifact_exists", lambda _ref: False)
    monkeypatch.setattr(
        artifacts_module, "_validate_artifact_version_order", lambda *_args: None
    )
    monkeypatch.setattr(
        artifacts_module, "_artifact_from_bundle", lambda *_args: object()
    )
    monkeypatch.setattr(artifacts_module, "_import_run_payload", lambda *_args: {})
    monkeypatch.setattr(wandb, "init", lambda **_kwargs: FakeRun())

    with pytest.raises(RuntimeError, match="HTTP 503"):
        _import_artifact(
            bundle,
            record,
            ProjectRef.parse("target/project"),
            ArtifactImportOptions(allow_synthetic_run=True),
        )

    assert finish_calls == []


def test_internal_artifact_type_can_use_explicit_ephemeral_import_run(tmp_path, monkeypatch) -> None:
    import wandb

    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )
    record = _read_jsonl(bundle / ARTIFACTS_INDEX)[0]
    metadata_path = bundle / record["bundle_path"] / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["type"] = "run_table"
    metadata["logged_by"] = {}
    metadata_path.write_text(json.dumps(metadata))
    record["type"] = "run_table"

    class FakeImportArtifact:
        def __init__(self) -> None:
            self.files = []

        def add_file(self, path, name=None):
            self.files.append((path, name))

    class FakeLoggedArtifact:
        version = "v0"  # the server-assigned version (empty target collection)

        def wait(self):
            return None

    class FakeRun:
        def __init__(self) -> None:
            self.logged = []

        def log_artifact(self, artifact, aliases=None, tags=None):
            self.logged.append((artifact, aliases, tags))
            return FakeLoggedArtifact()

        def finish(self, exit_code=None):
            return None

    fake_run = FakeRun()
    seen_metadata = {}
    deleted = []

    def fake_artifact_for_import(wandb_module, metadata):
        seen_metadata.update(metadata)
        return FakeImportArtifact()

    monkeypatch.setattr(artifacts_module, "_artifact_exists", lambda ref: False)
    monkeypatch.setattr(artifacts_module, "_artifact_for_import", fake_artifact_for_import)
    monkeypatch.setattr(artifacts_module, "_reconcile_imported_artifact_metadata", lambda target_ref, metadata: None)
    monkeypatch.setattr(wandb, "init", lambda **kwargs: fake_run)
    monkeypatch.setattr(
        artifacts_module,
        "_delete_ephemeral_import_run",
        lambda target, run_id: deleted.append((target.path, run_id)),
    )

    target_ref, status = _import_artifact(
        bundle,
        record,
        ProjectRef.parse("target/project"),
        ArtifactImportOptions(
            allow_ephemeral_import_run=True,
            allow_internal_artifact_types=True,
        ),
    )

    assert target_ref == "target/project/dataset:v0"
    assert status == "imported-ephemeral-run"
    assert seen_metadata["type"] == "run_table"
    assert fake_run.logged
    assert deleted


def test_reconcile_imported_artifact_metadata_updates_aliases_and_tags(monkeypatch) -> None:
    class FakeTargetArtifact:
        def __init__(self) -> None:
            self.aliases = ["latest"]
            self.tags = ["stale"]
            self.saved = False

        def save(self):
            self.saved = True

    class FakeApi:
        def __init__(self, artifact) -> None:
            self._artifact = artifact

        def artifact(self, target_ref):
            assert target_ref == "target/project/job:v0"
            return self._artifact

    target_artifact = FakeTargetArtifact()
    monkeypatch.setattr(
        artifacts_module,
        "_default_wandb_api",
        lambda: FakeApi(target_artifact),
    )

    _reconcile_imported_artifact_metadata(
        "target/project/job:v0",
        {
            "aliases": [],
            "tags": ["expected"],
        },
    )

    assert target_artifact.aliases == []
    assert target_artifact.tags == ["expected"]
    assert target_artifact.saved is True


def test_artifact_verifier_compares_manifest_entries(tmp_path) -> None:
    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )

    report = ArtifactParityVerifier(
        api=FakeApi(target_artifact=FakeArtifact(name="dataset:v0", version="v0"))
    ).verify(bundle_root=bundle)

    assert report["summary"]["artifacts_checked"] == 2
    assert report["summary"]["artifacts_ok"] == 1
    assert report["summary"]["artifacts_missing"] == 1


def test_artifact_verifier_honors_exclude_types(tmp_path) -> None:
    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )

    report = ArtifactParityVerifier(
        api=FakeApi(target_artifact=FakeArtifact(name="dataset:v0", version="v0"))
    ).verify(
        bundle_root=bundle,
        out=tmp_path / "scoped.json",
        exclude_types=("dataset",),
    )

    assert report["summary"]["artifacts_checked"] == 0
    assert report["summary"]["ok"] is True


def test_artifact_verifier_honors_source_ref_filter(tmp_path) -> None:
    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )

    report = ArtifactParityVerifier(
        api=FakeApi(target_artifact=FakeArtifact(name="dataset:v0", version="v0"))
    ).verify(
        bundle_root=bundle,
        out=tmp_path / "scoped.json",
        artifact_refs=("source/project/dataset:v0",),
    )

    assert report["summary"]["artifacts_checked"] == 1
    assert report["summary"]["artifacts_ok"] == 1
    assert report["summary"]["per_type"]["dataset"]["checked"] == 1


def test_artifact_verifier_fails_regular_artifact_digest_mismatch(tmp_path) -> None:
    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )

    report = ArtifactParityVerifier(
        api=FakeApi(
            target_artifact=FakeArtifact(
                name="dataset:v0",
                version="v0",
                digest="different-digest",
            )
        )
    ).verify(
        bundle_root=bundle,
        out=tmp_path / "scoped.json",
        artifact_refs=("source/project/dataset:v0",),
    )

    assert report["summary"]["artifacts_ok"] == 0
    assert report["summary"]["artifacts_failed"] == 1
    assert "digest:" in report["artifacts"][0]["mismatches"][0]


def test_artifact_verifier_uses_manifest_entries_for_internal_artifact_digest(tmp_path) -> None:
    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )
    record = _read_jsonl(bundle / ARTIFACTS_INDEX)[0]
    metadata_path = bundle / record["bundle_path"] / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["type"] = "run_table"
    metadata_path.write_text(json.dumps(metadata))
    records = _read_jsonl(bundle / ARTIFACTS_INDEX)
    records[0]["type"] = "run_table"
    _write_jsonl(bundle / ARTIFACTS_INDEX, records)

    report = ArtifactParityVerifier(
        api=FakeApi(
            target_artifact=FakeArtifact(
                name="dataset:v0",
                version="v0",
                type="run_table",
                digest="server-digest-can-drift",
            )
        )
    ).verify(
        bundle_root=bundle,
        out=tmp_path / "scoped.json",
        artifact_refs=("source/project/dataset:v0",),
    )

    assert report["summary"]["artifacts_ok"] == 1
    assert report["summary"]["unsupported_artifact_type_mismatches"] == 0


def test_artifact_verifier_reports_reserved_type_as_unsupported(tmp_path) -> None:
    # Descriptor-only export keeps the missing_local_bytes blocker scenario alive.
    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
        options=ArtifactExportOptions(download="none"),
    )
    record = _read_jsonl(bundle / ARTIFACTS_INDEX)[0]
    metadata_path = bundle / record["bundle_path"] / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["type"] = "run_table"
    metadata_path.write_text(json.dumps(metadata))
    records = _read_jsonl(bundle / ARTIFACTS_INDEX)
    records[0]["type"] = "run_table"
    _write_jsonl(bundle / ARTIFACTS_INDEX, records)

    report = ArtifactParityVerifier(api=FakeApi()).verify(
        bundle_root=bundle,
        include_internal_types=True,
    )

    assert report["summary"]["unsupported_artifact_type_mismatches"] == 1
    assert report["summary"]["blocker_counts"]["reserved_internal_type"] == 1
    assert report["summary"]["blocker_counts"]["missing_local_bytes"] == 2
    assert report["summary"]["blocker_counts"]["missing_logged_by"] == 2
    assert report["summary"]["blocker_counts"]["target_artifact_missing"] == 2
    assert report["summary"]["per_type"]["run_table"]["checked"] == 1
    assert report["summary"]["per_type"]["run_table"]["unsupported"] == 1
    assert report["artifacts"][0]["unsupported"] == ["type:run_table"]
    assert report["artifacts"][0]["blockers"] == [
        "reserved_internal_type",
        "missing_local_bytes",
        "missing_logged_by",
        "target_artifact_missing",
    ]


def test_artifact_verifier_skips_internal_types_by_default(tmp_path) -> None:
    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )
    records = _read_jsonl(bundle / ARTIFACTS_INDEX)
    records[0]["type"] = "run_table"
    _write_jsonl(bundle / ARTIFACTS_INDEX, records)

    report = ArtifactParityVerifier(api=FakeApi()).verify(bundle_root=bundle)

    assert report["summary"]["artifacts_checked"] == 1
    assert "run_table" not in report["summary"]["per_type"]


def test_artifact_verifier_rechecks_missing_artifacts_within_settle_window(
    monkeypatch, tmp_path
) -> None:
    # A version imported moments ago can be absent from the first target
    # lookup (backend registration lag); the verifier must re-check within
    # the settle window instead of reporting it missing.
    sleeps: list[float] = []
    monkeypatch.setattr("wandb_migrate.artifacts.time.sleep", lambda s: sleeps.append(s))
    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )

    class SettlingApi(FakeApi):
        def __init__(self) -> None:
            super().__init__(target_artifact=FakeArtifact(name="dataset:v0", version="v0"))
            self.target_lookups = 0

        def artifact(self, ref: str) -> FakeArtifact:
            if ref.startswith("target/"):
                self.target_lookups += 1
                if self.target_lookups == 1:
                    raise ValueError("not registered yet")
            return super().artifact(ref)

    report = ArtifactParityVerifier(api=SettlingApi()).verify(
        bundle_root=bundle,
        out=tmp_path / "scoped.json",
        artifact_refs=("source/project/dataset:v0",),
    )

    assert report["summary"]["artifacts_ok"] == 1
    assert report["summary"]["artifacts_missing"] == 0
    assert sleeps  # it waited rather than reporting the first lookup miss


def test_artifact_verifier_propagates_server_pressure(tmp_path) -> None:
    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(), bundle_root=tmp_path
    )
    pressure = RuntimeError("HTTP 503 Service Unavailable")
    pressure.response = SimpleNamespace(  # type: ignore[attr-defined]
        status_code=503, headers={"Retry-After": "2"}
    )

    class PressuredApi(FakeApi):
        def artifact(self, ref):
            if ref.startswith("target/"):
                raise pressure
            return super().artifact(ref)

    with pytest.raises(RuntimeError, match="HTTP 503"):
        ArtifactParityVerifier(api=PressuredApi()).verify(
            bundle_root=bundle,
            out=tmp_path / "scoped.json",
            artifact_refs=("source/project/dataset:v0",),
        )


def test_artifact_verifier_field_mismatch_is_never_retried(monkeypatch, tmp_path) -> None:
    # The settle re-check only fires for artifacts *missing* from the target;
    # an artifact the target returned with differing fields is real drift.
    sleeps: list[float] = []
    monkeypatch.setattr("wandb_migrate.artifacts.time.sleep", lambda s: sleeps.append(s))
    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )

    report = ArtifactParityVerifier(
        api=FakeApi(
            target_artifact=FakeArtifact(
                name="dataset:v0", version="v0", digest="different-digest"
            )
        )
    ).verify(
        bundle_root=bundle,
        out=tmp_path / "scoped.json",
        artifact_refs=("source/project/dataset:v0",),
    )

    assert report["summary"]["artifacts_failed"] == 1
    assert sleeps == []


def _lineage_bundle(
    bundle: Path,
    mapping_entries: dict[str, Any],
    runs: list[dict[str, Any]],
    artifact_records: list[dict[str, Any]] | None = None,
) -> Path:
    (bundle / "clone_spec.json").write_text(_spec().model_dump_json())
    index_lines = []
    for run in runs:
        run_dir = bundle / "runs" / run["id"]
        run_dir.mkdir(parents=True)
        (run_dir / "metadata.json").write_text(json.dumps(run))
        index_lines.append(json.dumps({"id": run["id"], "bundle_path": f"runs/{run['id']}"}))
    (bundle / "runs" / "index.jsonl").write_text("\n".join(index_lines) + "\n")
    if artifact_records:
        artifact_lines = []
        for record in artifact_records:
            artifact_dir = bundle / record["bundle_path"]
            artifact_dir.mkdir(parents=True)
            (artifact_dir / "metadata.json").write_text(
                json.dumps({"logged_by": {"id": record["logged_by"]}})
            )
            artifact_lines.append(
                json.dumps(
                    {"source_ref": record["source_ref"], "bundle_path": record["bundle_path"]}
                )
            )
        (bundle / "artifacts").mkdir(exist_ok=True)
        (bundle / "artifacts" / "index.jsonl").write_text("\n".join(artifact_lines) + "\n")
    target_dir = bundle / "target"
    target_dir.mkdir(exist_ok=True)
    (target_dir / "artifact_mapping.json").write_text(json.dumps({"artifacts": mapping_entries}))
    return bundle


def test_artifact_lineage_importer_dry_run_plans_and_skips_unmapped(tmp_path) -> None:
    bundle = _lineage_bundle(
        tmp_path,
        mapping_entries={
            "source/project/dataset:v0": {
                "target_ref": "target/project/dataset:v0",
                "applied": True,
            }
        },
        runs=[
            {
                "id": "r1",
                "used_artifacts": [
                    {"ref": "source/project/dataset:v0", "type": "dataset"},
                    {"ref": "source/project/run-r1-history:v0", "type": "wandb-history"},
                ],
            }
        ],
    )

    report = ArtifactLineageImporter().import_bundle(bundle_root=bundle)

    assert report["summary"]["runs_with_lineage"] == 1
    assert report["summary"]["use_edges"] == 1
    assert report["summary"]["skipped_refs"] == 1
    assert report["runs"][0]["use_refs"] == ["target/project/dataset:v0"]
    assert report["runs"][0]["applied"] is False
    assert json.loads((bundle / "target" / "artifact_lineage.json").read_text())["applied"] is False


def test_artifact_lineage_importer_refuses_duplicate_run_index_before_target_access(
    monkeypatch, tmp_path
) -> None:
    bundle = _lineage_bundle(
        tmp_path,
        mapping_entries={},
        runs=[{"id": "r1"}],
    )
    with (bundle / "runs" / "index.jsonl").open("a") as handle:
        handle.write(json.dumps({"id": "r1", "bundle_path": "runs/r1"}) + "\n")

    monkeypatch.setattr(
        artifacts_module.target_precheck,
        "ensure_target_project",
        lambda target: pytest.fail("target precheck ran before bundle validation"),
    )

    with pytest.raises(ValueError, match="duplicate run id"):
        ArtifactLineageImporter().import_bundle(bundle_root=bundle, apply=True)

    assert not (bundle / "target" / "artifact_lineage.json").exists()


def test_artifact_lineage_importer_apply_replays_mapped_refs(monkeypatch, tmp_path) -> None:
    bundle = _lineage_bundle(
        tmp_path,
        mapping_entries={
            "source/project/dataset:v0": {
                "target_ref": "target/project/dataset:v0",
                "applied": True,
            }
        },
        runs=[
            {
                "id": "r1",
                "used_artifacts": [{"ref": "source/project/dataset:v0", "type": "dataset"}],
            }
        ],
    )
    calls: list[tuple[str, list[str], list[dict[str, str]]]] = []
    monkeypatch.setattr(
        artifacts_module,
        "_apply_artifact_lineage",
        lambda bundle_root, target, run_id, use_refs, log_refs, source_state=None: calls.append(
            (run_id, use_refs, log_refs)
        ),
    )

    report = ArtifactLineageImporter().import_bundle(bundle_root=bundle, apply=True)

    assert calls == [("r1", ["target/project/dataset:v0"], [])]
    assert report["summary"]["ok"] is True
    assert report["runs"][0]["applied"] is True


def test_artifact_lineage_importer_stops_on_server_pressure(
    monkeypatch, tmp_path
) -> None:
    bundle = _lineage_bundle(
        tmp_path,
        mapping_entries={
            "source/project/dataset:v0": {
                "target_ref": "target/project/dataset:v0",
                "applied": True,
            }
        },
        runs=[
            {
                "id": run_id,
                "used_artifacts": [
                    {"ref": "source/project/dataset:v0", "type": "dataset"}
                ],
            }
            for run_id in ("r1", "r2")
        ],
    )
    calls: list[str] = []

    def pressured_lineage(
        bundle_root, target, run_id, use_refs, log_refs, source_state=None
    ):
        calls.append(run_id)
        error = RuntimeError("HTTP 503 Service Unavailable")
        error.response = SimpleNamespace(  # type: ignore[attr-defined]
            status_code=503, headers={"Retry-After": "2"}
        )
        raise error

    monkeypatch.setattr(
        artifacts_module, "_apply_artifact_lineage", pressured_lineage
    )

    with pytest.raises(RuntimeError, match="HTTP 503"):
        ArtifactLineageImporter().import_bundle(bundle_root=bundle, apply=True)

    assert calls == ["r1"]


def test_artifact_lineage_importer_skips_dry_run_mappings(tmp_path) -> None:
    bundle = _lineage_bundle(
        tmp_path,
        mapping_entries={
            "source/project/dataset:v0": {
                "target_ref": "target/project/dataset:v0",
                "applied": False,
            }
        },
        runs=[
            {
                "id": "r1",
                "used_artifacts": [{"ref": "source/project/dataset:v0", "type": "dataset"}],
            }
        ],
    )

    report = ArtifactLineageImporter().import_bundle(bundle_root=bundle)

    assert report["summary"]["use_edges"] == 0
    assert report["summary"]["skipped_refs"] == 1


def test_artifact_lineage_importer_relogs_shared_output_edges(monkeypatch, tmp_path) -> None:
    # Two runs share the same deduplicated output version; only the non-creator
    # run needs a re-log to restore its output edge on the target.
    logged = [{"ref": "source/project/model:v0", "type": "model"}]
    bundle = _lineage_bundle(
        tmp_path,
        mapping_entries={
            "source/project/model:v0": {
                "target_ref": "target/project/model:v0",
                "applied": True,
            }
        },
        runs=[
            {"id": "creator", "logged_artifacts": logged},
            {"id": "sharer", "logged_artifacts": logged},
        ],
        artifact_records=[
            {
                "source_ref": "source/project/model:v0",
                "bundle_path": "artifacts/model/model/v0",
                "logged_by": "creator",
            }
        ],
    )
    calls: list[tuple[str, list[str], list[dict[str, str]]]] = []
    monkeypatch.setattr(
        artifacts_module,
        "_apply_artifact_lineage",
        lambda bundle_root, target, run_id, use_refs, log_refs, source_state=None: calls.append(
            (run_id, use_refs, log_refs)
        ),
    )

    report = ArtifactLineageImporter().import_bundle(bundle_root=bundle, apply=True)

    assert calls == [
        (
            "sharer",
            [],
            [
                {
                    "source_ref": "source/project/model:v0",
                    "target_ref": "target/project/model:v0",
                    "bundle_path": "artifacts/model/model/v0",
                }
            ],
        )
    ]
    assert report["summary"]["log_edges"] == 1
    by_id = {plan["id"]: plan for plan in report["runs"]}
    assert by_id["sharer"]["applied"] is True
    assert "creator" not in by_id  # creator's edge came from version importing


def test_artifact_lineage_importer_passes_source_state_for_refinish(monkeypatch, tmp_path) -> None:
    bundle = _lineage_bundle(
        tmp_path,
        mapping_entries={
            "source/project/dataset:v0": {
                "target_ref": "target/project/dataset:v0",
                "applied": True,
            }
        },
        runs=[
            {
                "id": "r1",
                "state": "killed",
                "used_artifacts": [{"ref": "source/project/dataset:v0", "type": "dataset"}],
            }
        ],
    )
    states: list[str | None] = []
    monkeypatch.setattr(
        artifacts_module,
        "_apply_artifact_lineage",
        lambda bundle_root, target, run_id, use_refs, log_refs, source_state=None: states.append(
            source_state
        ),
    )

    ArtifactLineageImporter().import_bundle(bundle_root=bundle, apply=True)

    assert states == ["killed"]


@pytest.mark.parametrize(
    ("history_import_path", "expected_uploads"),
    [("direct_copy", 1), ("sdk_replay", 0)],
)
def test_artifact_lineage_importer_reuploads_bookkeeping_after_direct_copy_resume(
    monkeypatch, tmp_path, history_import_path, expected_uploads
) -> None:
    # The lineage resume session regenerates the run's config.yaml and
    # wandb-metadata.json, so a native direct-copy run's preserved source
    # bookkeeping files must be re-uploaded as the run's last write.
    bundle = _lineage_bundle(
        tmp_path,
        mapping_entries={
            "source/project/dataset:v0": {
                "target_ref": "target/project/dataset:v0",
                "applied": True,
            }
        },
        runs=[
            {
                "id": "r1",
                "used_artifacts": [
                    {"ref": "source/project/dataset:v0", "type": "dataset"}
                ],
            }
        ],
    )
    run_dir = bundle / "runs" / "r1"
    (run_dir / "bookkeeping_files_manifest.json").write_text(
        json.dumps({"downloaded": 0, "errors": 0, "files": []})
    )
    calls: list[tuple[str, tuple]] = []
    monkeypatch.setattr(
        artifacts_module,
        "_apply_artifact_lineage",
        lambda bundle_root, target, run_id, use_refs, log_refs, source_state=None: calls.append(
            ("lineage", (run_id,))
        ),
    )
    monkeypatch.setattr(
        artifacts_module,
        "native_submission_info",
        lambda bundle_root, project, run_name: {
            "history_import_path": history_import_path
        },
        raising=False,
    )
    monkeypatch.setattr(
        artifacts_module,
        "upload_bookkeeping_files",
        lambda run_dir, project, run_name: calls.append(
            ("bookkeeping", (run_dir, project, run_name))
        ),
        raising=False,
    )

    report = ArtifactLineageImporter().import_bundle(bundle_root=bundle, apply=True)

    uploads = [args for kind, args in calls if kind == "bookkeeping"]
    assert uploads == [(run_dir, "target/project", "r1")] * expected_uploads
    if expected_uploads:
        assert [kind for kind, _args in calls] == ["lineage", "bookkeeping"]
    assert report["runs"][0]["applied"] is True


def test_artifact_lineage_importer_bookkeeping_upload_failure_is_a_lineage_error(
    monkeypatch, tmp_path
) -> None:
    bundle = _lineage_bundle(
        tmp_path,
        mapping_entries={
            "source/project/dataset:v0": {
                "target_ref": "target/project/dataset:v0",
                "applied": True,
            }
        },
        runs=[
            {
                "id": "r1",
                "used_artifacts": [
                    {"ref": "source/project/dataset:v0", "type": "dataset"}
                ],
            }
        ],
    )
    run_dir = bundle / "runs" / "r1"
    (run_dir / "bookkeeping_files_manifest.json").write_text(
        json.dumps({"downloaded": 0, "errors": 0, "files": []})
    )
    monkeypatch.setattr(
        artifacts_module,
        "_apply_artifact_lineage",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        artifacts_module,
        "native_submission_info",
        lambda *args: {"history_import_path": "direct_copy"},
        raising=False,
    )

    def upload_fails(run_dir, project, run_name):
        raise RuntimeError("upload exploded")

    monkeypatch.setattr(
        artifacts_module, "upload_bookkeeping_files", upload_fails, raising=False
    )

    report = ArtifactLineageImporter().import_bundle(bundle_root=bundle, apply=True)

    assert report["summary"]["ok"] is False
    assert report["runs"][0]["applied"] is False
    assert "upload exploded" in report["runs"][0]["error"]


def test_artifact_lineage_importer_warns_on_missing_output_edge_bytes(tmp_path, capsys) -> None:
    logged = [{"ref": "source/project/model:v0", "type": "model"}]
    bundle = _lineage_bundle(
        tmp_path,
        mapping_entries={
            "source/project/model:v0": {
                "target_ref": "target/project/model:v0",
                "applied": True,
            }
        },
        runs=[
            {"id": "creator", "logged_artifacts": logged},
            {"id": "sharer", "logged_artifacts": logged},
        ],
        artifact_records=[
            {
                "source_ref": "source/project/model:v0",
                "bundle_path": "artifacts/model/model/v0",
                "logged_by": "creator",
            }
        ],
    )
    # File-backed entry without local bytes: the re-log path cannot rebuild it.
    (bundle / "artifacts/model/model/v0" / "entries.jsonl").write_text(
        json.dumps({"path": "model.pt", "ref": None, "local_path": None}) + "\n"
    )

    report = ArtifactLineageImporter().import_bundle(bundle_root=bundle)

    assert report["summary"]["missing_local_bytes_refs"] == 1
    err = capsys.readouterr().err
    assert "no local bytes" in err
    assert "export-artifacts" in err


def test_artifact_lineage_importer_records_unreadable_run_and_continues(
    tmp_path, capsys
) -> None:
    # An index record whose run dir is gone (manually deleted bundle files)
    # must not abort lineage replay for the other runs.
    bundle = _lineage_bundle(
        tmp_path,
        mapping_entries={
            "source/project/dataset:v0": {
                "target_ref": "target/project/dataset:v0",
                "applied": True,
            }
        },
        runs=[
            {
                "id": "r1",
                "used_artifacts": [{"ref": "source/project/dataset:v0", "type": "dataset"}],
            }
        ],
    )
    with (bundle / "runs" / "index.jsonl").open("a") as handle:
        handle.write(json.dumps({"id": "r-gone", "bundle_path": "runs/r-gone"}) + "\n")

    report = ArtifactLineageImporter().import_bundle(bundle_root=bundle)

    assert report["summary"]["ok"] is False
    assert report["summary"]["unreadable_runs"] == 1
    assert report["unreadable_runs"][0]["id"] == "r-gone"
    # The readable run's lineage was still planned.
    assert report["summary"]["runs_with_lineage"] == 1
    assert report["runs"][0]["id"] == "r1"
    err = capsys.readouterr().err
    assert "r-gone" in err
    assert "re-export" in err


def test_artifact_lineage_verifier_reports_unreadable_run_as_failed(
    tmp_path, capsys
) -> None:
    bundle = _lineage_bundle(tmp_path, mapping_entries={}, runs=[{"id": "r1"}])
    with (bundle / "runs" / "index.jsonl").open("a") as handle:
        handle.write(json.dumps({"id": "r-gone", "bundle_path": "runs/r-gone"}) + "\n")

    report = ArtifactLineageVerifier(api=object()).verify(bundle_root=bundle)

    assert report["summary"]["ok"] is False
    assert report["summary"]["runs_failed"] == 1
    assert report["summary"]["failed_run_ids"] == ["r-gone"]
    (result,) = report["runs"]
    assert result["ok"] is False
    assert "unreadable" in result["error"]
    assert "re-export" in capsys.readouterr().err


def test_artifact_lineage_verifier_refuses_duplicate_run_index_before_api_access(
    monkeypatch, tmp_path
) -> None:
    bundle = _lineage_bundle(tmp_path, mapping_entries={}, runs=[{"id": "r1"}])
    with (bundle / "runs" / "index.jsonl").open("a") as handle:
        handle.write(json.dumps({"id": "r1", "bundle_path": "runs/r1"}) + "\n")

    monkeypatch.setattr(
        artifacts_module,
        "_default_wandb_api",
        lambda: pytest.fail("target API initialized before bundle validation"),
    )

    with pytest.raises(ValueError, match="duplicate run id"):
        ArtifactLineageVerifier().verify(bundle_root=bundle)

    assert not (bundle / "target" / "artifact_lineage_verification.json").exists()


def test_artifact_lineage_verifier_reports_missing_edges(tmp_path) -> None:
    bundle = _lineage_bundle(
        tmp_path,
        mapping_entries={
            "source/project/dataset:v0": {
                "target_ref": "target/project/dataset:v0",
                "applied": True,
            },
            "source/project/dataset:v1": {
                "target_ref": "target/project/dataset:v1",
                "applied": True,
            },
            "source/project/model:v0": {
                "target_ref": "target/project/model:v0",
                "applied": True,
            },
        },
        runs=[
            {
                "id": "r1",
                "used_artifacts": [
                    {"ref": "source/project/dataset:v0", "type": "dataset"},
                    {"ref": "source/project/dataset:v1", "type": "dataset"},
                ],
                "logged_artifacts": [{"ref": "source/project/model:v0", "type": "model"}],
            }
        ],
    )

    @dataclass
    class EdgeArtifact:
        qualified_name: str

    class FakeTargetRun:
        def used_artifacts(self):
            return [EdgeArtifact(qualified_name="target/project/dataset:v0")]

        def logged_artifacts(self):
            return []

    class FakeLineageApi:
        def run(self, path):
            assert path == "target/project/r1"
            return FakeTargetRun()

    report = ArtifactLineageVerifier(api=FakeLineageApi()).verify(bundle_root=bundle)

    assert report["summary"]["runs_checked"] == 1
    assert report["summary"]["runs_failed"] == 1
    assert report["summary"]["failed_run_ids"] == ["r1"]
    assert report["runs"][0]["missing_used"] == ["target/project/dataset:v1"]
    assert report["runs"][0]["missing_logged"] == ["target/project/model:v0"]
    assert (bundle / "target" / "artifact_lineage_verification.json").exists()


def test_artifact_lineage_verifier_propagates_server_pressure(tmp_path) -> None:
    bundle = _lineage_bundle(
        tmp_path,
        mapping_entries={
            "source/project/dataset:v0": {
                "target_ref": "target/project/dataset:v0",
                "applied": True,
            }
        },
        runs=[
            {
                "id": "r1",
                "used_artifacts": [
                    {"ref": "source/project/dataset:v0", "type": "dataset"}
                ],
            }
        ],
    )
    pressure = RuntimeError("HTTP 429 Too Many Requests")
    pressure.response = SimpleNamespace(  # type: ignore[attr-defined]
        status_code=429, headers={"Retry-After": "2"}
    )

    class PressuredTargetRun:
        def used_artifacts(self):
            raise pressure

        def logged_artifacts(self):
            return []

    class PressuredApi:
        def run(self, _path):
            return PressuredTargetRun()

    with pytest.raises(RuntimeError, match="HTTP 429"):
        ArtifactLineageVerifier(api=PressuredApi()).verify(bundle_root=bundle)


def test_artifact_lineage_verifier_follows_repair_id_renames(tmp_path) -> None:
    # A run re-imported by `import --replace-existing-runs` lives under its
    # repair id (target/mapping.json); the lineage lookup must follow the
    # rename instead of chasing the deleted source id.
    bundle = _lineage_bundle(
        tmp_path,
        mapping_entries={
            "source/project/dataset:v0": {
                "target_ref": "target/project/dataset:v0",
                "applied": True,
            }
        },
        runs=[
            {
                "id": "r1",
                "used_artifacts": [{"ref": "source/project/dataset:v0", "type": "dataset"}],
            }
        ],
    )
    (bundle / "target" / "mapping.json").write_text(
        json.dumps(
            {
                "runs": {
                    "r1": {
                        "target_id": "r1-r1",
                        "target_project": "target/project",
                    }
                }
            }
        )
    )

    @dataclass
    class EdgeArtifact:
        qualified_name: str

    class RenamedTargetRun:
        def used_artifacts(self):
            return [EdgeArtifact(qualified_name="target/project/dataset:v0")]

        def logged_artifacts(self):
            return []

    class RenamedApi:
        def run(self, path):
            assert path == "target/project/r1-r1"
            return RenamedTargetRun()

    report = ArtifactLineageVerifier(api=RenamedApi()).verify(bundle_root=bundle)

    assert report["summary"]["ok"] is True
    assert report["runs"][0]["id"] == "r1"
    assert report["runs"][0]["target_id"] == "r1-r1"


def test_artifact_lineage_verifier_prints_which_run_failed(tmp_path, capsys) -> None:
    bundle = _lineage_bundle(
        tmp_path,
        mapping_entries={
            "source/project/dataset:v0": {
                "target_ref": "target/project/dataset:v0",
                "applied": True,
            }
        },
        runs=[
            {
                "id": "r1",
                "used_artifacts": [{"ref": "source/project/dataset:v0", "type": "dataset"}],
            }
        ],
    )

    class MissingRunApi:
        def run(self, path):
            raise ValueError("Could not find run target/project/r1")

    report = ArtifactLineageVerifier(api=MissingRunApi()).verify(bundle_root=bundle)

    assert report["summary"]["runs_failed"] == 1
    assert report["summary"]["failed_run_ids"] == ["r1"]
    stderr = capsys.readouterr().err
    assert "run r1 failed lineage verification" in stderr
    assert "Could not find run" in stderr


def test_artifact_lineage_verifier_rechecks_missing_edges_within_settle_window(
    monkeypatch, tmp_path
) -> None:
    # Freshly replayed edges appear in used_artifacts()/logged_artifacts() on
    # a backend delay; the verifier must re-check within the settle window
    # instead of reporting a false missing-edge failure.
    sleeps: list[float] = []
    monkeypatch.setattr("wandb_migrate.artifacts.time.sleep", lambda s: sleeps.append(s))
    bundle = _lineage_bundle(
        tmp_path,
        mapping_entries={
            "source/project/dataset:v0": {
                "target_ref": "target/project/dataset:v0",
                "applied": True,
            }
        },
        runs=[
            {
                "id": "r1",
                "used_artifacts": [{"ref": "source/project/dataset:v0", "type": "dataset"}],
            }
        ],
    )

    @dataclass
    class EdgeArtifact:
        qualified_name: str

    class LaggingTargetRun:
        def __init__(self, settled: bool) -> None:
            self.settled = settled

        def used_artifacts(self):
            if not self.settled:
                return []
            return [EdgeArtifact(qualified_name="target/project/dataset:v0")]

        def logged_artifacts(self):
            return []

    class SettlingApi:
        def __init__(self) -> None:
            self.calls = 0

        def run(self, path):
            assert path == "target/project/r1"
            self.calls += 1
            return LaggingTargetRun(settled=self.calls > 1)

    report = ArtifactLineageVerifier(api=SettlingApi()).verify(bundle_root=bundle)

    assert report["summary"]["ok"] is True
    assert report["summary"]["runs_failed"] == 0
    assert report["runs"][0]["ok"] is True
    assert "error" not in report["runs"][0]
    assert sleeps  # it waited rather than reporting the first short read


def test_artifact_lineage_importer_replays_onto_repair_id(monkeypatch, tmp_path) -> None:
    bundle = _lineage_bundle(
        tmp_path,
        mapping_entries={
            "source/project/dataset:v0": {
                "target_ref": "target/project/dataset:v0",
                "applied": True,
            }
        },
        runs=[
            {
                "id": "r1",
                "used_artifacts": [{"ref": "source/project/dataset:v0", "type": "dataset"}],
            }
        ],
    )
    (bundle / "target" / "mapping.json").write_text(
        json.dumps(
            {
                "runs": {
                    "r1": {
                        "target_id": "r1-r1",
                        "target_project": "target/project",
                    }
                }
            }
        )
    )
    calls: list[str] = []
    monkeypatch.setattr(
        artifacts_module,
        "_apply_artifact_lineage",
        lambda bundle_root, target, run_id, use_refs, log_refs, source_state=None: calls.append(
            run_id
        ),
    )

    report = ArtifactLineageImporter().import_bundle(bundle_root=bundle, apply=True)

    assert calls == ["r1-r1"]
    assert report["runs"][0]["id"] == "r1"
    assert report["runs"][0]["target_id"] == "r1-r1"


def test_apply_artifact_lineage_maps_deleted_id_error(monkeypatch, tmp_path) -> None:
    # Replaying lineage onto a tombstoned id must fail fast with the repair
    # instruction, not silently retry the backend 409 until init_timeout.
    captured: dict[str, Any] = {}

    class FakeSettings:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

    def failing_init(**kwargs):
        raise RuntimeError(
            "run r1 was previously created and deleted; try a new run id"
        )

    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(init=failing_init, Settings=FakeSettings),
    )

    with pytest.raises(ValueError, match="replace-existing-runs"):
        artifacts_module._apply_artifact_lineage(
            tmp_path,
            ProjectRef.parse("target/project"),
            "r1",
            [],
            [],
        )
    assert captured["x_disable_stats"] is True
    assert captured["x_application"] == "wandb-migrate"


def _spec() -> CloneSpec:
    return CloneSpec.default(
        source=ProjectRef.parse("source/project"),
        target=ProjectRef.parse("target/project"),
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")


def test_lineage_replays_output_edge_for_replaced_creator_run(tmp_path) -> None:
    # A creator run replaced by --replace-existing-runs lost its "logged by"
    # edge with the deleted run; its repair-id run must re-log the version
    # like any sharing run. An unreplaced creator still skips.
    bundle = _lineage_bundle(
        tmp_path,
        mapping_entries={
            "source/project/model:v0": {
                "target_ref": "target/project/model:v0",
                "applied": True,
            }
        },
        runs=[
            {
                "id": "creator1",
                "logged_artifacts": [{"ref": "source/project/model:v0", "type": "model"}],
            }
        ],
        artifact_records=[
            {
                "source_ref": "source/project/model:v0",
                "bundle_path": "artifacts/model/model/v0",
                "logged_by": "creator1",
            }
        ],
    )
    # no replacement recorded: creator keeps its edge, nothing to re-log
    report = ArtifactLineageImporter().import_bundle(bundle_root=bundle)
    assert report["summary"]["log_edges"] == 0

    # replacement recorded: the repair-id run must plan the re-log
    (bundle / "target" / "mapping.json").write_text(
        json.dumps(
            {
                "runs": {
                    "creator1": {
                        "target_id": "creator1-r1",
                        "target_project": "target/project",
                    }
                }
            }
        )
    )
    report = ArtifactLineageImporter().import_bundle(bundle_root=bundle)
    assert report["summary"]["log_edges"] == 1
    run_plan = report["runs"][0]
    assert run_plan["target_id"] == "creator1-r1"
    assert run_plan["log_refs"][0]["target_ref"] == "target/project/model:v0"


def test_import_artifact_resumes_replaced_creator_under_repair_id(tmp_path, monkeypatch) -> None:
    # The producing run was replaced by --replace-existing-runs: its source id
    # is deleted and reserved on the server, so the import must resume the
    # repair id recorded in target/mapping.json instead.
    import wandb

    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )
    record = _read_jsonl(bundle / ARTIFACTS_INDEX)[0]
    target_dir = bundle / "target"
    target_dir.mkdir(exist_ok=True)
    metadata_path = bundle / record["bundle_path"] / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    source_run_id = "srcrun1"
    metadata["logged_by"] = {"id": source_run_id}
    metadata_path.write_text(json.dumps(metadata))
    (target_dir / "mapping.json").write_text(
        json.dumps(
            {
                "runs": {
                    source_run_id: {
                        "target_id": f"{source_run_id}-r1",
                        "target_project": "target/project",
                    }
                }
            }
        )
    )

    class FakeLoggedArtifact:
        version = "v0"  # the server-assigned version (empty target collection)

        def wait(self):
            return None

    class FakeRun:
        def log_artifact(self, artifact, aliases=None, tags=None):
            return FakeLoggedArtifact()

        def finish(self, exit_code=None):
            return None

    init_kwargs = {}

    def fake_init(**kwargs):
        init_kwargs.update(kwargs)
        return FakeRun()

    class FakeImportArtifact:
        def add_file(self, path, name=None):
            return None

    monkeypatch.setattr(artifacts_module, "_artifact_exists", lambda ref: False)
    monkeypatch.setattr(artifacts_module, "_artifact_for_import", lambda wandb, metadata: FakeImportArtifact())
    monkeypatch.setattr(artifacts_module, "_reconcile_imported_artifact_metadata", lambda target_ref, metadata: None)
    monkeypatch.setattr(wandb, "init", fake_init)

    _import_artifact(
        bundle,
        record,
        ProjectRef.parse("target/project"),
        ArtifactImportOptions(),
    )

    assert init_kwargs["id"] == f"{source_run_id}-r1"


@pytest.mark.parametrize(
    "history_import_path,expected_uploads",
    [("direct_copy", 1), ("sdk_replay", 0)],
)
def test_import_artifact_reuploads_bookkeeping_after_direct_copy_resume(
    tmp_path, monkeypatch, history_import_path, expected_uploads
) -> None:
    # Logging the artifact resumes the producing run, whose session
    # regenerates config.yaml, wandb-metadata.json and wandb-summary.json —
    # replacing the source bytes a native direct-copy import preserved. The
    # staged source files must be re-uploaded as the run's last write.
    import wandb

    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(),
        bundle_root=tmp_path,
    )
    record = _read_jsonl(bundle / ARTIFACTS_INDEX)[0]
    metadata_path = bundle / record["bundle_path"] / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["logged_by"] = {"id": "srcrun1"}
    metadata_path.write_text(json.dumps(metadata))
    run_dir = bundle / "runs" / "srcrun1"
    run_dir.mkdir(parents=True)
    (run_dir / "bookkeeping_files_manifest.json").write_text(
        json.dumps({"downloaded": 0, "errors": 0, "files": []})
    )

    calls: list[tuple] = []

    class FakeLoggedArtifact:
        version = "v0"

        def wait(self):
            return None

    class FakeRun:
        def log_artifact(self, artifact, aliases=None, tags=None):
            calls.append(("log_artifact",))
            return FakeLoggedArtifact()

        def finish(self, exit_code=None):
            calls.append(("finish",))
            return None

    class FakeImportArtifact:
        def add_file(self, path, name=None):
            return None

    monkeypatch.setattr(artifacts_module, "_artifact_exists", lambda ref: False)
    monkeypatch.setattr(artifacts_module, "_artifact_for_import", lambda wandb, metadata: FakeImportArtifact())
    monkeypatch.setattr(artifacts_module, "_reconcile_imported_artifact_metadata", lambda target_ref, metadata: None)
    monkeypatch.setattr(
        artifacts_module,
        "native_submission_info",
        lambda bundle_root, project, run_name: {
            "history_import_path": history_import_path
        },
        raising=False,
    )
    monkeypatch.setattr(
        artifacts_module,
        "upload_bookkeeping_files",
        lambda run_dir, project, run_name: calls.append(
            ("bookkeeping", run_dir, project, run_name)
        ),
        raising=False,
    )
    monkeypatch.setattr(wandb, "init", lambda **_k: FakeRun())

    _import_artifact(
        bundle,
        record,
        ProjectRef.parse("target/project"),
        ArtifactImportOptions(),
    )

    uploads = [args for kind, *args in calls if kind == "bookkeeping"]
    assert uploads == [[run_dir, "target/project", "srcrun1"]] * expected_uploads
    if expected_uploads:
        kinds = [kind for kind, *_ in calls]
        assert kinds.index("bookkeeping") > kinds.index("finish")


# --- Deleted source versions: source vN is not target vN (field report) ---
#
# Where a source version landed is never predicted from numbers. The target
# collection is listed ({version: digest}) and the bundle's versions are
# aligned to it in source order (applied mapping entry while the listing
# still backs it, else the lowest later target version with the same digest).


def _gap_bundle(tmp_path, versions, mapped=None, digests=None):
    """Bundle index for one collection whose source versions have gaps."""
    digests = digests or {}
    records = [
        {
            "source_ref": f"source/project/ckpt:{version}",
            "type": "model",
            "collection": "ckpt",
            "version": version,
            "digest": digests.get(version, f"d-{version}"),
            "bundle_path": f"artifacts/model/ckpt/{version}",
        }
        for version in versions
    ]
    index = tmp_path / ARTIFACTS_INDEX
    index.parent.mkdir(parents=True, exist_ok=True)
    index.write_text("".join(json.dumps(record) + "\n" for record in records))
    if mapped:
        (tmp_path / "target").mkdir(exist_ok=True)
        (tmp_path / "target" / "artifact_mapping.json").write_text(
            json.dumps(
                {
                    "artifacts": {
                        f"source/project/ckpt:{src}": {
                            "target_ref": f"target/project/ckpt:{tgt}",
                            "target_project": "target/project",
                            "applied": True,
                            "status": "imported",
                        }
                        for src, tgt in mapped.items()
                    }
                }
            )
        )
    return records


def _gap_bundle_with_payload(tmp_path, versions, mapped=None, digests=None, run_state=None):
    """``_gap_bundle`` plus per-version metadata/entries and a clone spec, so
    the real importer/verifier can run over it. Every version is produced by
    source run ``run1``; ``run_state`` exports that run's terminal state."""
    records = _gap_bundle(tmp_path, versions, mapped=mapped, digests=digests)
    (tmp_path / "clone_spec.json").write_text(_spec().model_dump_json())
    for record in records:
        artifact_dir = tmp_path / record["bundle_path"]
        artifact_dir.mkdir(parents=True, exist_ok=True)
        (artifact_dir / "metadata.json").write_text(
            json.dumps(
                {
                    "type": "model",
                    "collection": "ckpt",
                    "digest": record["digest"],
                    "size": 1,
                    "metadata": {},
                    "logged_by": {"id": "run1"},
                }
            )
        )
        (artifact_dir / "entries.jsonl").write_text("")
    if run_state is not None:
        run_dir = tmp_path / "runs" / "run1"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "metadata.json").write_text(json.dumps({"name": "run1", "state": run_state}))
    return records


def _target_listing(monkeypatch, listing):
    monkeypatch.setattr(
        artifacts_module._TargetCollections, "_list", lambda self, record: dict(listing)
    )


class _FakeTarget:
    """A stateful target collection for end-to-end import tests.

    ``_TargetCollections._list`` reads ``listing``; an upload gets the next
    consecutive number like the server does (never the source number) and
    records its digest, so a later re-list sees it. Nothing touches the
    network: wandb.init, artifact construction and alias reconciliation are
    all faked.
    """

    def __init__(self, monkeypatch, listing=None, fail_uploads=()):
        import wandb

        self.listing: dict[str, str] = dict(listing or {})
        self.fail_uploads = set(fail_uploads)
        self.uploads: list[str] = []
        self.finishes: list[int | None] = []
        self.reconciled: list[str] = []
        fake = self

        class Run:
            def log_artifact(self, artifact, aliases=None, tags=None):
                fake.uploads.append(artifact.source_ref)
                if artifact.source_ref in fake.fail_uploads:
                    raise RuntimeError("upload rejected")
                numbers = [int(v[1:]) for v in fake.listing]
                version = f"v{max(numbers, default=-1) + 1}"
                fake.listing[version] = artifact.digest
                return SimpleNamespace(version=version, wait=lambda: None)

            def finish(self, exit_code=None):
                fake.finishes.append(exit_code)

        monkeypatch.setattr(
            artifacts_module._TargetCollections, "_list", lambda _self, _record: dict(fake.listing)
        )
        monkeypatch.setattr(
            artifacts_module,
            "_artifact_from_bundle",
            lambda _wandb, _dir, metadata, _entries, source_ref: SimpleNamespace(
                digest=metadata["digest"], source_ref=source_ref
            ),
        )
        monkeypatch.setattr(
            artifacts_module,
            "_reconcile_imported_artifact_metadata",
            lambda target_ref, metadata: fake.reconciled.append(target_ref),
        )
        monkeypatch.setattr(wandb, "init", lambda **_kwargs: Run())


def _mapping(bundle_root):
    return json.loads((bundle_root / "target" / "artifact_mapping.json").read_text())["artifacts"]


def _ckpt(version):
    return f"source/project/ckpt:{version}"


def test_resolve_collection_aligns_across_deleted_source_versions(tmp_path, monkeypatch) -> None:
    # Ported from test_target_refs_follow_the_mapping_across_deleted_source_versions,
    # which asserted a PREDICTED "previous slot + 1"; the alignment now comes
    # from the target's own listing.
    target = ProjectRef.parse("target/project")
    records = _gap_bundle(tmp_path, ["v0", "v1", "v8", "v9"], mapped={"v0": "v0", "v1": "v1"})
    # v2..v7 were deleted on the source; the target numbered consecutively.
    _target_listing(monkeypatch, {"v0": "d-v0", "v1": "d-v1", "v2": "d-v8", "v3": "d-v9"})
    context = artifacts_module._ImportContext(tmp_path, target)

    assert context.resolve_collection(records[0]) == {
        _ckpt("v0"): "target/project/ckpt:v0",
        _ckpt("v1"): "target/project/ckpt:v1",
        _ckpt("v8"): "target/project/ckpt:v2",
        _ckpt("v9"): "target/project/ckpt:v3",
    }
    assert context.landed_ref(records[2]) == "target/project/ckpt:v2"


def test_resolve_collection_ignores_applied_entry_the_target_no_longer_backs(
    tmp_path, monkeypatch
) -> None:
    # A stale applied entry (v8 -> v5) whose slot the target listing does not
    # hold must not count; v8 is found by its digest instead. And an entry
    # whose slot now holds OTHER content (v1 -> v1, but v1 has a different
    # digest) does not count either.
    target = ProjectRef.parse("target/project")
    records = _gap_bundle(
        tmp_path, ["v0", "v1", "v8"], mapped={"v0": "v0", "v1": "v1", "v8": "v5"}
    )
    _target_listing(monkeypatch, {"v0": "d-v0", "v1": "foreign", "v2": "d-v8"})
    context = artifacts_module._ImportContext(tmp_path, target)

    assert context.resolve_collection(records[0]) == {
        _ckpt("v0"): "target/project/ckpt:v0",
        _ckpt("v8"): "target/project/ckpt:v2",
    }
    assert context.landed_ref(records[1]) is None


def test_resolve_collection_never_reorders_versions(tmp_path, monkeypatch) -> None:
    # The target holds source v1's content BEFORE source v0's. Aligning by
    # digest alone would map v0 -> v1 and v1 -> v0; the alignment only moves
    # forward, so v1 (whose content sits below v0's slot) is not landed and
    # the import would upload it after v0 instead.
    target = ProjectRef.parse("target/project")
    records = _gap_bundle(tmp_path, ["v0", "v1"])
    _target_listing(monkeypatch, {"v0": "d-v1", "v1": "d-v0"})
    context = artifacts_module._ImportContext(tmp_path, target)

    assert context.resolve_collection(records[0]) == {_ckpt("v0"): "target/project/ckpt:v1"}
    assert context.landed_ref(records[1]) is None


def test_deleted_source_versions_land_at_next_target_version(tmp_path, monkeypatch) -> None:
    # Required (1): source v0, v1, v8 (v2..v7 deleted). v8 lands at the next
    # target version (v2) and is recorded with the server-assigned version.
    _gap_bundle_with_payload(tmp_path, ["v0", "v1", "v8"])
    fake = _FakeTarget(monkeypatch)

    importer = ArtifactBundleImporter()
    importer.import_bundle(bundle_root=tmp_path, apply=True)

    mapping = _mapping(tmp_path)
    assert importer.errors == []
    assert fake.uploads == [_ckpt("v0"), _ckpt("v1"), _ckpt("v8")]
    assert {ref: mapping[_ckpt(ref)]["target_ref"] for ref in ("v0", "v1", "v8")} == {
        "v0": "target/project/ckpt:v0",
        "v1": "target/project/ckpt:v1",
        "v8": "target/project/ckpt:v2",
    }
    assert all(mapping[_ckpt(ref)]["applied"] is True for ref in ("v0", "v1", "v8"))
    assert "target/project/ckpt:v8" not in fake.reconciled  # never reads back source v8


def test_collection_with_leading_gap_lands_from_target_v0(tmp_path, monkeypatch) -> None:
    # Required (2), ported from
    # test_collection_starting_after_deleted_versions_maps_from_the_first_landing
    # (which asserted a predicted slot via the removed _expected_import_ref):
    # source v0..v10 deleted, bundle holds v11, v12; an empty target assigns
    # v0, v1 and that is what the mapping records.
    _gap_bundle_with_payload(tmp_path, ["v11", "v12"])
    fake = _FakeTarget(monkeypatch)

    ArtifactBundleImporter().import_bundle(bundle_root=tmp_path, apply=True)

    mapping = _mapping(tmp_path)
    assert fake.uploads == [_ckpt("v11"), _ckpt("v12")]
    assert mapping[_ckpt("v11")]["target_ref"] == "target/project/ckpt:v0"
    assert mapping[_ckpt("v12")]["target_ref"] == "target/project/ckpt:v1"


def test_prefilled_target_is_adopted_by_digest_without_uploading(tmp_path, monkeypatch) -> None:
    # Required (3): the target already holds every version's content (e.g. an
    # interrupted pass uploaded them without recording a mapping, or an
    # earlier migration did). No mapping exists. Every version is adopted by
    # digest at the slot that holds it; nothing is uploaded.
    _gap_bundle_with_payload(tmp_path, ["v0", "v1", "v8"])
    fake = _FakeTarget(monkeypatch, listing={"v0": "d-v0", "v1": "d-v1", "v2": "d-v8"})

    importer = ArtifactBundleImporter()
    importer.import_bundle(bundle_root=tmp_path, apply=True)

    mapping = _mapping(tmp_path)
    assert importer.errors == []
    assert fake.uploads == []
    assert fake.finishes == []  # no producer run was even resumed
    for source, target_version in (("v0", "v0"), ("v1", "v1"), ("v8", "v2")):
        entry = mapping[_ckpt(source)]
        assert entry["target_ref"] == f"target/project/ckpt:{target_version}"
        assert (entry["applied"], entry["status"]) == (True, "adopted-existing")
    # Aliases/tags are reconciled onto the adopted versions.
    assert fake.reconciled == [
        "target/project/ckpt:v0",
        "target/project/ckpt:v1",
        "target/project/ckpt:v2",
    ]


def test_replace_target_sequence_refuses_v1_when_v0_reimport_fails(tmp_path, monkeypatch) -> None:
    # Required (4): the mapping says v0 and v1 are applied. With
    # --replace-target-sequence the collection is deleted, then v0's re-upload
    # fails. The (now stale) applied entry for v0 must NOT count as landed:
    # uploading v1 would give it target v0, v1's predecessor's slot.
    _gap_bundle_with_payload(tmp_path, ["v0", "v1"], mapped={"v0": "v0", "v1": "v1"})
    fake = _FakeTarget(
        monkeypatch, listing={"v0": "d-v0", "v1": "d-v1"}, fail_uploads={_ckpt("v0")}
    )
    deleted: list[str] = []

    class Collection:
        name = "ckpt"

        def delete(self):
            deleted.append(self.name)
            fake.listing.clear()

    class ArtifactType:
        name = "model"

        def collections(self):
            return [Collection()]

    class Project:
        def artifacts_types(self, per_page=100):
            return [ArtifactType()]

    monkeypatch.setattr(
        artifacts_module,
        "_default_wandb_api",
        lambda: SimpleNamespace(project=lambda project, entity: Project()),
    )

    importer = ArtifactBundleImporter()
    importer.import_bundle(
        bundle_root=tmp_path,
        apply=True,
        options=ArtifactImportOptions(replace_target_sequence=True),
    )

    mapping = _mapping(tmp_path)
    assert deleted == ["ckpt"]  # once per pass
    assert fake.uploads == [_ckpt("v0")]  # v1 was never uploaded
    assert mapping[_ckpt("v0")]["applied"] is False
    assert mapping[_ckpt("v0")]["target_ref"] is None
    v1 = mapping[_ckpt("v1")]
    assert v1["applied"] is False and v1["target_ref"] is None
    assert "before previous source artifact versions are imported" in v1["status"]
    assert f"{_ckpt('v0')} is not on the target" in v1["status"]
    assert [e["source_ref"] for e in importer.errors] == [_ckpt("v0"), _ckpt("v1")]


def test_failed_earlier_export_blocks_later_versions(tmp_path, monkeypatch) -> None:
    # Required (5): v1 failed to export (it is absent from the index, like a
    # source deletion would be, but manifest.json records the failure). v0
    # imports; v2 is refused rather than silently taking v1's target slot.
    _gap_bundle_with_payload(tmp_path, ["v0", "v2"])
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "failed_artifact_exports": [
                    {"source_ref": _ckpt("v1"), "error": "boom"},
                    # another collection's failure is irrelevant here
                    {"source_ref": "source/project/other:v0", "error": "boom"},
                ]
            }
        )
    )
    fake = _FakeTarget(monkeypatch)

    ArtifactBundleImporter().import_bundle(bundle_root=tmp_path, apply=True)

    mapping = _mapping(tmp_path)
    assert fake.uploads == [_ckpt("v0")]
    assert mapping[_ckpt("v0")]["target_ref"] == "target/project/ckpt:v0"
    v2 = mapping[_ckpt("v2")]
    assert v2["applied"] is False and v2["target_ref"] is None
    assert "earlier source version(s) failed to export" in v2["status"]
    assert _ckpt("v1") in v2["status"]

    # The guard is the version-order check itself, not only the import loop.
    records = _read_jsonl(tmp_path / ARTIFACTS_INDEX)
    with pytest.raises(ValueError, match="earlier source version\\(s\\) failed to export"):
        _validate_artifact_version_order(tmp_path, records[1], ProjectRef.parse("target/project"))


def test_identical_digests_align_to_distinct_target_versions_in_order(
    tmp_path, monkeypatch
) -> None:
    # Required (6): source v0 and v2 hold identical content (log_artifact
    # dedupes only against `latest`, so the source can have this). They must
    # land at distinct target versions, in order — v2 must never be "adopted"
    # as target v0.
    digests = {"v0": "dA", "v1": "dB", "v2": "dA"}
    records = _gap_bundle_with_payload(tmp_path, ["v0", "v1", "v2"], digests=digests)
    fake = _FakeTarget(monkeypatch)

    ArtifactBundleImporter().import_bundle(bundle_root=tmp_path, apply=True)

    expected = {
        _ckpt("v0"): "target/project/ckpt:v0",
        _ckpt("v1"): "target/project/ckpt:v1",
        _ckpt("v2"): "target/project/ckpt:v2",
    }
    mapping = _mapping(tmp_path)
    assert fake.uploads == list(expected)
    assert {ref: mapping[ref]["target_ref"] for ref in expected} == expected
    assert fake.listing == {"v0": "dA", "v1": "dB", "v2": "dA"}

    # Same alignment from the listing alone (no mapping): a rerun after the
    # mapping was lost adopts each at its own slot and uploads nothing.
    context = artifacts_module._ImportContext(
        tmp_path, ProjectRef.parse("target/project"), mapping={"artifacts": {}}
    )
    assert context.resolve_collection(records[0]) == expected
    (tmp_path / "target" / "artifact_mapping.json").unlink()
    ArtifactBundleImporter().import_bundle(bundle_root=tmp_path, apply=True)
    mapping = _mapping(tmp_path)
    assert fake.uploads == list(expected)  # unchanged
    assert {ref: mapping[ref]["target_ref"] for ref in expected} == expected
    assert all(mapping[ref]["status"] == "adopted-existing" for ref in expected)


def test_version_order_accepts_post_gap_version_once_earlier_sources_landed(
    tmp_path, monkeypatch
) -> None:
    target = ProjectRef.parse("target/project")
    records = _gap_bundle(tmp_path, ["v0", "v1", "v8", "v9"], mapped={"v0": "v0", "v1": "v1"})
    # Target v7 never exists; the old guard demanded it and refused v8 forever.
    # Now only the immediately previous bundle version (v1) must be landed.
    _target_listing(monkeypatch, {"v0": "d-v0", "v1": "d-v1"})
    _validate_artifact_version_order(tmp_path, records[2], target)
    with pytest.raises(ValueError, match="source/project/ckpt:v8 is not on the target"):
        _validate_artifact_version_order(tmp_path, records[3], target)


def test_import_records_the_version_the_server_assigned(tmp_path, monkeypatch) -> None:
    import wandb

    target = ProjectRef.parse("target/project")
    records = _gap_bundle(tmp_path, ["v0", "v2"], mapped={"v0": "v0"})
    # v0 is landed (the listing backs its applied entry); v2 is not.
    _target_listing(monkeypatch, {"v0": "d-v0"})
    artifact_dir = tmp_path / records[1]["bundle_path"]
    artifact_dir.mkdir(parents=True)
    (artifact_dir / "metadata.json").write_text(
        json.dumps({"type": "model", "collection": "ckpt", "logged_by": {"id": "run1"}})
    )
    (artifact_dir / "entries.jsonl").write_text("")

    class Logged:
        version = "v1"  # server's next free number, not the source's v2

        def wait(self):
            return self

    class Run:
        def log_artifact(self, *_args, **_kwargs):
            return Logged()

        def finish(self, exit_code=None):
            pass

    reconciled = []
    monkeypatch.setattr(artifacts_module, "_artifact_for_import", lambda wandb, metadata: object())
    monkeypatch.setattr(artifacts_module, "_import_run_payload", lambda *a: {})
    monkeypatch.setattr(
        artifacts_module,
        "_reconcile_imported_artifact_metadata",
        lambda target_ref, metadata: reconciled.append(target_ref),
    )
    monkeypatch.setattr(wandb, "init", lambda **kwargs: Run())

    target_ref, status = _import_artifact(tmp_path, records[1], target, ArtifactImportOptions())

    assert (target_ref, status) == ("target/project/ckpt:v1", "imported")
    assert reconciled == ["target/project/ckpt:v1"]  # never reads back ckpt:v2


def test_import_refuses_to_guess_when_server_reports_no_version(tmp_path, monkeypatch) -> None:
    # A logged artifact without a version must fail, never fall back to the
    # source number (that would record the wrong slot after a gap).
    _gap_bundle_with_payload(tmp_path, ["v0"])
    _FakeTarget(monkeypatch)
    import wandb

    class Run:
        def log_artifact(self, *_a, **_k):
            return SimpleNamespace(wait=lambda: None)

        def finish(self, exit_code=None):
            pass

    monkeypatch.setattr(wandb, "init", lambda **_k: Run())
    record = _read_jsonl(tmp_path / ARTIFACTS_INDEX)[0]

    with pytest.raises(ValueError, match="did not report the version it assigned"):
        _import_artifact(tmp_path, record, ProjectRef.parse("target/project"), ArtifactImportOptions())


def _target_artifact(version, digest="d"):
    return SimpleNamespace(
        type="model", version=version, size=1, description=None, digest=digest,
        aliases=[], tags=[], metadata={}, manifest=SimpleNamespace(entries={}),
    )


def test_verify_resolves_the_mapped_slot_and_accepts_the_renumbered_version(tmp_path) -> None:
    target = ProjectRef.parse("target/project")
    records = _gap_bundle_with_payload(
        tmp_path, ["v0", "v8"], mapped={"v0": "v0", "v8": "v1"}, digests={"v0": "d", "v8": "d"}
    )
    looked_up = []

    class Api:
        def artifact(self, ref):
            looked_up.append(ref)
            return _target_artifact(ref.rsplit(":", 1)[1])

    result = artifacts_module._verify_artifact(Api(), tmp_path, records[1], target)
    assert looked_up == ["target/project/ckpt:v1"]  # mapped slot, never source v8
    assert result["ok"] is True, result["mismatches"]


def test_check_target_version_order_flags_a_version_that_does_not_increase() -> None:
    # Required (7). Replaces test_verify_flags_a_target_version_at_the_wrong_slot,
    # which asserted the removed per-version "version: expected X, got Y"
    # check — a tautology, since a version fetched by its own ref always
    # reports that ref's number. The real invariant is order: within a
    # collection, target numbers must increase in source order.
    def outcome(source_version, target_version, collection="ckpt"):
        record = {"type": "model", "collection": collection, "version": source_version}
        result = {
            "target_ref": f"target/project/{collection}:{target_version}",
            "ok": True,
            "missing": False,
            "mismatches": [],
        }
        return record, result

    outcomes = [
        outcome("v0", "v1"),
        outcome("v8", "v0"),  # later source version at an EARLIER target slot
        outcome("v9", "v2"),
        outcome("v0", "v5", collection="other"),  # other collection: independent
    ]
    artifacts_module._check_target_version_order(outcomes)

    results = [result for _, result in outcomes]
    assert results[0]["ok"] is True
    assert results[1]["ok"] is False
    assert any("target version order" in m for m in results[1]["mismatches"])
    assert results[3]["ok"] is True
    # Equal target numbers are a violation too (two source versions, one slot).
    same = [outcome("v0", "v3"), outcome("v1", "v3")]
    artifacts_module._check_target_version_order(same)
    assert same[1][1]["ok"] is False


def test_verifier_fails_mapped_version_whose_target_number_does_not_increase(tmp_path) -> None:
    # Required (7), end to end: content parity alone passes for both versions,
    # but the mapping put source v8 BEFORE source v0 on the target.
    _gap_bundle_with_payload(tmp_path, ["v0", "v8"], mapped={"v0": "v1", "v8": "v0"})
    target_digest = {"v1": "d-v0", "v0": "d-v8"}

    class Api:
        def artifact(self, ref):
            version = ref.rsplit(":", 1)[1]
            return _target_artifact(version, digest=target_digest[version])

    report = ArtifactParityVerifier(api=Api()).verify(bundle_root=tmp_path)

    by_ref = {item["source_ref"]: item for item in report["artifacts"]}
    assert by_ref[_ckpt("v0")]["ok"] is True
    assert by_ref[_ckpt("v8")]["ok"] is False
    assert any("target version order" in m for m in by_ref[_ckpt("v8")]["mismatches"])
    assert report["summary"]["ok"] is False


def test_killed_producer_is_finished_with_its_source_exit_code(tmp_path, monkeypatch) -> None:
    # Required (8a): resuming the producer run to upload must not flip its
    # state — a killed source run is closed with 255, not 0.
    _gap_bundle_with_payload(tmp_path, ["v0"], run_state="killed")
    fake = _FakeTarget(monkeypatch)

    ArtifactBundleImporter().import_bundle(bundle_root=tmp_path, apply=True)

    assert fake.uploads == [_ckpt("v0")]
    assert _mapping(tmp_path)[_ckpt("v0")]["target_ref"] == "target/project/ckpt:v0"
    assert fake.finishes == [255]


def test_finished_producer_is_not_marked_failed_when_upload_fails(tmp_path, monkeypatch) -> None:
    # Required (8b): an artifact upload failure is not the producer run's
    # failure. A finished source run is closed with 0 (its source state),
    # never 1.
    _gap_bundle_with_payload(tmp_path, ["v0"], run_state="finished")
    fake = _FakeTarget(monkeypatch, fail_uploads={_ckpt("v0")})

    importer = ArtifactBundleImporter()
    importer.import_bundle(bundle_root=tmp_path, apply=True)

    assert [e["source_ref"] for e in importer.errors] == [_ckpt("v0")]
    assert _mapping(tmp_path)[_ckpt("v0")]["target_ref"] is None
    assert fake.finishes == [0]


# The real listing implementation, captured at import time — before the
# autouse ``empty_target_collections`` fixture replaces it per test.
_REAL_TARGET_LIST = artifacts_module._TargetCollections._list


def test_new_target_collection_404_is_an_empty_listing_not_an_error() -> None:
    # Found by the live suite on a real server: the first version of every NEW
    # collection failed, because listing a collection that does not exist yet
    # answers with this exact message, which the not-found check missed.
    from wandb.errors import CommError

    class Missing:
        def artifact_collection(self, type_name, name):
            raise CommError("HTTP 404: can't find artifact collection with name early")

    class Broken:
        def artifact_collection(self, type_name, name):
            raise CommError("HTTP 500: internal error")

    record = {"type": "model", "collection": "early"}
    target = ProjectRef.parse("t/p")
    assert _REAL_TARGET_LIST(artifacts_module._TargetCollections(target, api=Missing()), record) == {}
    with pytest.raises(CommError):  # anything else fails closed, never "no versions"
        _REAL_TARGET_LIST(artifacts_module._TargetCollections(target, api=Broken()), record)


def test_not_found_is_keyed_on_http_404_and_other_errors_fail_closed() -> None:
    from wandb.errors import CommError

    assert artifacts_module._is_not_found(CommError("HTTP 404: can't find artifact collection with name early"))
    assert artifacts_module._is_not_found(CommError("artifact collection not found"))
    assert not artifacts_module._is_not_found(CommError("HTTP 500: internal error"))
    assert not artifacts_module._is_not_found(CommError("HTTP 403: permission denied"))


def test_transient_logged_by_failure_is_retried_not_stored(monkeypatch) -> None:
    # Seen on a real server: logged_by() raised a transient SDK error under
    # parallel export and {"error": ...} was written as the producer, so the
    # import refused the artifact.
    from types import SimpleNamespace

    monkeypatch.setattr(artifacts_module.time, "sleep", lambda s: None)
    calls = []
    producer = SimpleNamespace(id="producer", name="n", path=["e", "p", "producer"], state="finished")

    def logged_by():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("WandbApiFailedError: WandbAPI is not initialized")
        return producer

    payload = artifacts_module._read_logged_by(SimpleNamespace(logged_by=logged_by))
    assert payload["id"] == "producer" and len(calls) == 2


def test_persistent_logged_by_failure_fails_the_export() -> None:
    from types import SimpleNamespace

    def broken():
        raise RuntimeError("boom")

    import pytest as _pytest

    original_sleep = artifacts_module.time.sleep
    artifacts_module.time.sleep = lambda s: None
    try:
        with _pytest.raises(RuntimeError, match="boom"):
            artifacts_module._read_logged_by(SimpleNamespace(logged_by=broken))
    finally:
        artifacts_module.time.sleep = original_sleep


def test_latest_alias_is_restored_after_a_later_version_takes_it(tmp_path, monkeypatch) -> None:
    # Seen on a real server: the source's `latest` sat on v0 (old content
    # re-logged), importing v1 afterwards moved `latest` to v1 on the target.
    bundle = ArtifactBundleExporter(api=FakeApi()).export(spec=_spec(), bundle_root=tmp_path)
    records = _read_jsonl(bundle / ARTIFACTS_INDEX)
    v0 = next(r for r in records if r["version"] == "v0")
    meta_path = bundle / v0["bundle_path"] / "metadata.json"
    meta = json.loads(meta_path.read_text())
    meta["aliases"] = ["latest"]
    meta_path.write_text(json.dumps(meta))
    for r in records:
        if r["version"] != "v0":
            p = bundle / r["bundle_path"] / "metadata.json"
            m = json.loads(p.read_text())
            m["aliases"] = []
            p.write_text(json.dumps(m))

    order = []
    monkeypatch.setattr(
        artifacts_module,
        "_import_artifact",
        lambda bundle_root, record, target, options, context=None: (
            order.append(("import", record["version"]))
            or f"target/project/{record['collection']}:{record['version']}",
            "imported",
        ),
    )
    monkeypatch.setattr(
        artifacts_module,
        "_reconcile_imported_artifact_metadata",
        lambda target_ref, metadata: order.append(("reconcile", target_ref)),
    )
    ArtifactBundleImporter().import_bundle(bundle_root=bundle, apply=True)

    assert order[-1] == ("reconcile", "target/project/dataset:v0")  # after every import
    assert ("import", "v1") in order and order.index(("import", "v1")) < len(order) - 1


def _bookkeeping_pruned_bundle(tmp_path, payload_pruned: bool) -> Path:
    # A direct-copy run whose bookkeeping manifest survives but whose
    # payload bytes were freed by --prune-verified.
    bundle = tmp_path / "bundle"
    run_dir = bundle / "runs" / "r1"
    (run_dir / "bookkeeping_files").mkdir(parents=True)
    (run_dir / "bookkeeping_files_manifest.json").write_text(
        json.dumps(
            {
                "files": [
                    {
                        "name": "config.yaml",
                        "size": 4,
                        "sha256": "0" * 64,
                    }
                ]
            }
        )
    )
    index = {"id": "r1", "bundle_path": "runs/r1"}
    if payload_pruned:
        index["payload_pruned"] = True
    (bundle / "runs" / "index.jsonl").write_text(json.dumps(index) + "\n")
    return bundle


def test_restore_native_bookkeeping_skips_pruned_payload(tmp_path, monkeypatch, capsys) -> None:
    # --prune-verified keeps the manifest but frees the bytes; the files
    # already landed with the run's original import, so the restore must
    # note and skip rather than fail the artifact/lineage import.
    bundle = _bookkeeping_pruned_bundle(tmp_path, payload_pruned=True)
    monkeypatch.setattr(
        artifacts_module,
        "native_submission_info",
        lambda bundle_root, project, run_name: {"history_import_path": "direct_copy"},
        raising=False,
    )
    calls: list[tuple] = []
    monkeypatch.setattr(
        artifacts_module,
        "upload_bookkeeping_files",
        lambda *args: calls.append(args),
        raising=False,
    )

    artifacts_module._restore_native_bookkeeping_files(
        bundle, ProjectRef.parse("target/project"), "import-run", "r1"
    )

    assert calls == []
    assert "payload pruned" in capsys.readouterr().err


def test_restore_native_bookkeeping_missing_payload_without_prune_raises(
    tmp_path, monkeypatch
) -> None:
    # A missing payload that --prune-verified did not acknowledge is a real
    # export defect and must still fail.
    bundle = _bookkeeping_pruned_bundle(tmp_path, payload_pruned=False)
    monkeypatch.setattr(
        artifacts_module,
        "native_submission_info",
        lambda bundle_root, project, run_name: {"history_import_path": "direct_copy"},
        raising=False,
    )

    with pytest.raises(ValueError):
        artifacts_module._restore_native_bookkeeping_files(
            bundle, ProjectRef.parse("target/project"), "import-run", "r1"
        )


def test_adopted_artifact_still_restores_native_bookkeeping(tmp_path, monkeypatch) -> None:
    # A pass that landed the artifact but failed the bookkeeping re-upload
    # must retry the upload even when the artifact is adopted on the rerun.
    bundle = ArtifactBundleExporter(api=FakeApi()).export(
        spec=_spec(), bundle_root=tmp_path
    )
    record = _read_jsonl(bundle / ARTIFACTS_INDEX)[0]
    artifact_dir = bundle / record["bundle_path"]
    metadata = json.loads((artifact_dir / "metadata.json").read_text())
    metadata["logged_by"] = {"id": "r1"}
    (artifact_dir / "metadata.json").write_text(json.dumps(metadata))
    monkeypatch.setattr(
        artifacts_module._TargetCollections, "_list", lambda self, _r: {"v0": record["digest"]}
    )
    monkeypatch.setattr(
        artifacts_module, "_reconcile_imported_artifact_metadata", lambda *a: None
    )
    monkeypatch.setattr(artifacts_module, "_target_run_ids", lambda *a: {"r1": "r1"})
    restored = []
    monkeypatch.setattr(
        artifacts_module,
        "_restore_native_bookkeeping_files",
        lambda *args: restored.append(args),
    )
    target_ref, status = _import_artifact(
        bundle, record, ProjectRef.parse("target/project"), ArtifactImportOptions()
    )
    assert status == "adopted-existing"
    assert restored == [(bundle, ProjectRef.parse("target/project"), "r1", "r1")]
