"""Exercise real SDK table serialization without a server or credentials."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import wandb

from wandb_migrate import media


TABLE_PATH = "media/table/source.table.json"
REF = "wandb-client-artifact://target-id/t.table.json"


class LocalArtifact:
    def __init__(self, root, data=None):
        self.root = root
        self.downloads = 0
        root.mkdir(parents=True, exist_ok=True)
        if data is not None:
            table = wandb.Table(columns=["i", "array"], data=data)
            artifact = wandb.Artifact("array-fixture", type="run_table")
            payload = table.to_json(artifact)
            for name, entry in artifact.manifest.entries.items():
                dest = root / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(entry.local_path, dest)
            (root / "t.table.json").write_text(json.dumps(payload))
        self.manifest = SimpleNamespace(entries={
            p.relative_to(root).as_posix(): None for p in root.rglob("*") if p.is_file()
        })

    def download(self, root=None):
        self.downloads += 1
        if root is None:
            return str(self.root)
        shutil.copytree(self.root, root, dirs_exist_ok=True)
        return str(root)

    def get_entry(self, name):
        return SimpleNamespace(download=lambda: str(self.root / name))


@pytest.fixture
def arrays():
    return [[i, np.array([[i, i + 1], [i + 2, i + 3]], dtype=np.float32)] for i in range(3)]


def _stage(artifact, root):
    entries = media._stage_one_table_artifact(artifact, TABLE_PATH, root, record_rows=True)
    (root.parent / media.MEDIA_MANIFEST).write_text(json.dumps({"files": entries}))
    return entries


def _placeholder(**extra):
    return {"_type": "table-file", "path": TABLE_PATH, "nrows": 3, "ncols": 2, **extra}


def _verify(root, target=None, *, ref=REF):
    return media.verify_media_content(
        target_run=target or SimpleNamespace(), files_root=root,
        expected_summary={"t": _placeholder()}, actual_summary={"t": _placeholder(artifact_path=ref)},
        expected_history=[{"_step": 0, "t": _placeholder()}],
        actual_history=[{"_step": 0, "t": _placeholder(artifact_path=ref)}],
    )


def _target(monkeypatch, artifact):
    monkeypatch.setattr(media, "_resolve_table_artifact_ref", lambda ref: "e/p/t:v0")
    monkeypatch.setattr("wandb_migrate.source_reads.default_wandb_api",
                        lambda: SimpleNamespace(artifact=lambda ref: artifact))


@pytest.mark.parametrize("optional", [True, False])
def test_rebuild_restores_sdk_array_cells(tmp_path, arrays, optional):
    artifact = LocalArtifact(tmp_path / "source", arrays)
    payload_path = artifact.root / "t.table.json"
    payload = json.loads(payload_path.read_text())
    assert payload["data"] == [[0, None], [1, None], [2, None]]
    if not optional:
        # Cover the direct ndarray type as well as the SDK default union.
        col = payload["column_types"]["params"]["type_map"]["array"]
        payload["column_types"]["params"]["type_map"]["array"] = next(
            t for t in col["params"]["allowed_types"] if t["wb_type"] == "ndarray"
        )
        payload_path.write_text(json.dumps(payload))
    root = tmp_path / "bundle/files"
    artifact.download(root)
    (root / TABLE_PATH).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(root / "t.table.json", root / TABLE_PATH)
    rebuilt, unresolved = media.rebuild_media_values(_placeholder(), root)
    assert unresolved == []
    assert isinstance(rebuilt, wandb.Table)
    for original, restored in zip(arrays, rebuilt.data):
        assert original[0] == restored[0]
        np.testing.assert_array_equal(original[1], restored[1])
        assert restored[1].dtype == np.float32
    # Serialize the rebuilt table again and let the SDK read its sidecars.
    target = LocalArtifact(tmp_path / "target", rebuilt.data)
    decoded = wandb.Table.from_json(json.loads((target.root / "t.table.json").read_text()), target)
    np.testing.assert_array_equal(decoded.data[2][1], arrays[2][1])


@pytest.mark.parametrize("damage", ["missing", "corrupt", "short", "wrong_key", "object", "escape"])
def test_bad_array_sidecars_never_rebuild_as_nulls(tmp_path, arrays, damage):
    artifact = LocalArtifact(tmp_path / "source", arrays)
    root = tmp_path / "bundle/files"
    _stage(artifact, root)
    path = root / TABLE_PATH
    payload = json.loads(path.read_text())
    col = payload["column_types"]["params"]["type_map"]["array"]
    ref = next(t for t in col["params"]["allowed_types"] if t["wb_type"] == "ndarray")["params"]["serialization_path"]
    sidecar = root / ref["path"]
    if damage == "missing":
        sidecar.unlink()
    elif damage == "corrupt":
        sidecar.write_bytes(b"not a zip archive")
    elif damage == "short":
        np.savez(sidecar, array=np.zeros((1, 2, 2)))
    elif damage == "wrong_key":
        ref["key"] = "absent"
    elif damage == "object":
        np.savez(sidecar, array=np.array([{}] * 3, dtype=object))
    else:
        ref["path"] = "../../outside.npz"
    path.write_text(json.dumps(payload))
    rebuilt, unresolved = media.rebuild_media_values(_placeholder(), root)
    assert unresolved
    assert rebuilt == _placeholder()


def test_capped_array_sidecar_restores_only_stored_rows(tmp_path, arrays, monkeypatch):
    monkeypatch.setattr(wandb.Table, "MAX_ARTIFACT_ROWS", 2)
    artifact = LocalArtifact(tmp_path / "source", arrays)
    root = tmp_path / "bundle/files"
    entries = _stage(artifact, root)
    assert entries[0]["rows"] == 2
    rebuilt, unresolved = media.rebuild_media_values(_placeholder(), root)
    assert unresolved == []
    assert len(rebuilt.data) == 2
    np.testing.assert_array_equal(rebuilt.data[1][1], arrays[1][1])


@pytest.mark.parametrize("damage", [None, "changed_array", "nulls", "missing_sidecar", "missing_table"])
def test_deep_verification_checks_full_artifact_and_array_values(tmp_path, arrays, monkeypatch, damage):
    source = LocalArtifact(tmp_path / "source", arrays)
    target = LocalArtifact(tmp_path / "target", arrays)
    root = tmp_path / "bundle/files"
    _stage(source, root)
    if damage == "changed_array":
        arrays[2][1][0][0] = 999
        target = LocalArtifact(tmp_path / "changed", arrays)
    elif damage == "nulls":
        target = LocalArtifact(tmp_path / "nulls", [[i, None] for i in range(3)])
    elif damage == "missing_sidecar":
        next(target.root.rglob("*.npz")).unlink()
    elif damage == "missing_table":
        (target.root / "t.table.json").unlink()
    _target(monkeypatch, target)
    # A run-file read must not replace the full artifact with its short preview.
    def forbidden(path):
        raise AssertionError("deep verification must read the artifact")
    mismatches, skipped = _verify(root, SimpleNamespace(file=forbidden))
    assert bool(mismatches) == (damage is not None), mismatches
    assert skipped == []
    assert target.downloads == 1  # shared by summary and history


@pytest.mark.parametrize("replacement", [float("nan"), 0.0, float("inf")])
def test_deep_array_nan_matches_only_nan(tmp_path, monkeypatch, replacement):
    source = LocalArtifact(tmp_path / "source", [[0, np.array([[np.nan, 1.0]])]])
    target = LocalArtifact(tmp_path / "target", [[0, np.array([[replacement, 1.0]])]])
    root = tmp_path / "bundle/files"
    _stage(source, root)
    _target(monkeypatch, target)
    mismatches, skipped = _verify(root)
    assert bool(mismatches) == (not np.isnan(replacement)), mismatches
    assert skipped == []


@pytest.mark.parametrize("ref", [None, "wandb-artifact://unsupported/t", "wandb-client-artifact://missing/t"])
def test_deep_artifact_read_failure_does_not_fall_back_to_run_file(tmp_path, arrays, monkeypatch, ref):
    source = LocalArtifact(tmp_path / "source", arrays)
    root = tmp_path / "bundle/files"
    _stage(source, root)
    monkeypatch.setattr(media, "_resolve_table_artifact_ref", lambda ref: None)
    mismatches, skipped = _verify(root, ref=ref)
    assert mismatches and all("target table artifact" in m for m in mismatches)
    assert skipped == []


def test_deep_artifact_pressure_reaches_retry_policy(tmp_path, arrays, monkeypatch):
    source = LocalArtifact(tmp_path / "source", arrays)
    root = tmp_path / "bundle/files"
    _stage(source, root)
    error = RuntimeError("HTTP 429 Too Many Requests")
    error.response = SimpleNamespace(status_code=429, headers={"Retry-After": "5"})
    def resolve(ref):
        raise error
    monkeypatch.setattr(media, "_resolve_table_artifact_ref", resolve)
    with pytest.raises(RuntimeError, match="HTTP 429"):
        _verify(root)


def test_staging_rejects_bad_arrays_before_overwriting_run_file(tmp_path, arrays):
    source = LocalArtifact(tmp_path / "source", arrays)
    next(source.root.rglob("*.npz")).write_bytes(b"broken")
    root = tmp_path / "bundle/files"
    path = root / TABLE_PATH
    path.parent.mkdir(parents=True)
    original = json.dumps({"columns": ["i", "array"], "data": [[0, [[1, 2], [3, 4]]]]})
    path.write_text(original)
    with pytest.raises(ValueError):
        _stage(source, root)
    assert path.read_text() == original


def test_deep_run_file_only_bundle_keeps_run_file_comparison(tmp_path):
    root = tmp_path / "bundle/files"
    path = root / TABLE_PATH
    path.parent.mkdir(parents=True)
    data = {"columns": ["i"], "data": [[0], [1]]}
    path.write_text(json.dumps(data))
    def file(name):
        def download(root, replace):
            dest = Path(root) / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(data))
        return SimpleNamespace(name=name, download=download)
    assert _verify(root, SimpleNamespace(file=file)) == ([], [])
    data["data"][1][0] = 999
    assert _verify(root, SimpleNamespace(file=file))[0]


def test_deep_plain_table_uses_full_artifact_beyond_preview(tmp_path, monkeypatch):
    root = tmp_path / "bundle/files"
    artifact = LocalArtifact(tmp_path / "source")
    (artifact.root / "t.table.json").write_text(json.dumps({
        "columns": ["i"], "data": [[i] for i in range(10_001)],
    }))
    artifact.download(root)
    (root / TABLE_PATH).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(root / "t.table.json", root / TABLE_PATH)
    (root.parent / media.MEDIA_MANIFEST).write_text(json.dumps({"files": [{
        "path": TABLE_PATH, "status": "downloaded", "source": "run_table_artifact",
    }]}))
    _target(monkeypatch, artifact)
    def preview(name):
        raise AssertionError("run-file preview would truncate the last row")
    assert _verify(root, SimpleNamespace(file=preview)) == ([], [])
    payload_path = artifact.root / "t.table.json"
    payload = json.loads(payload_path.read_text())
    payload["data"][-1][0] = -1
    payload_path.write_text(json.dumps(payload))
    assert "row 10000" in _verify(root)[0][0]
