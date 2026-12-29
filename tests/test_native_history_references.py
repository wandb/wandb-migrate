import base64
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from wandb_migrate.native_history_references import (
    IneligibleReferences,
    collect_references,
    reference_uploads,
    referenced_files,
    remap_for_destination,
    stage_referenced_artifacts,
    taken_client_ids,
)


def table_cell(cid="client1", sid="sequence1"):
    return {
        "_type": "table-file", "path": "media/table/preds.table.json",
        "artifact_path": f"wandb-client-artifact://{cid}/preds.table.json",
        "_latest_artifact_path": f"wandb-client-artifact://{sid}/preds.table.json",
    }


def test_collect_references_from_nested_cells_and_summary(tmp_path):
    path = tmp_path / "history.parquet"
    image = {"_type": "image-file", "path": "media/images/a.png"}
    table = table_cell()
    pq.write_table(pa.Table.from_pylist([
        {"_step": 0, "image": image, "tables": [table]},
        {"_step": 1, "image": None, "tables": None},
    ]), path)
    media, placeholders, ids = collect_references([path], {"predictions": table, "again": table})
    assert "media/images/a.png" in media
    assert ids == {"client1": "sequence1"}
    assert placeholders["predictions"] == ["media/table/preds.table.json"]
    assert placeholders["again"] == ["media/table/preds.table.json"]


@pytest.mark.parametrize("cells", [
    {"table": {**table_cell(), "_latest_artifact_path": None}},
    {"a": table_cell(), "b": table_cell(sid="other-sequence")},
])
def test_incomplete_table_identity_is_rejected(cells):
    with pytest.raises(IneligibleReferences, match="sequence") as error:
        collect_references([], cells)
    assert error.value.reason == "table_reference_incomplete"


def test_only_downloaded_media_can_be_declared(tmp_path):
    path = tmp_path / "files/media/a.png"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"image content")
    manifest = {"files": [{"path": "media/a.png", "status": "downloaded"},
                          {"path": "media/missing.png", "status": "error"}]}
    refs = referenced_files(tmp_path, {"media/a.png"}, manifest)
    assert refs == [{"path": "media/a.png", "size": 13,
                     "md5": hashlib.md5(b"image content").hexdigest(),
                     "sha256": hashlib.sha256(b"image content").hexdigest()}]
    assert reference_uploads({"references": {"files": refs}}, tmp_path) == [
        ("files/media/a.png", path, refs[0])
    ]
    with pytest.raises(IneligibleReferences) as error:
        referenced_files(tmp_path, {"media/a.png", "media/missing.png"}, manifest)
    assert error.value.reason == "referenced_file_missing"


@pytest.mark.parametrize("problem", [None, "unresolved", "empty", "external", "digest", "duplicate"])
def test_table_artifact_staging_validates_downloaded_bytes(tmp_path, monkeypatch, problem):
    import wandb

    content = b'{"columns":["score"],"data":[[1]]}'
    digest = base64.b64encode(hashlib.md5(content).digest()).decode()
    entry = SimpleNamespace(digest=digest, ref=None)
    entries = {"preds.table.json": entry}
    if problem == "empty":
        entries = {}
    elif problem == "external":
        entry.ref = "https://example.com/remote"
    elif problem == "digest":
        entry.digest = base64.b64encode(bytes(16)).decode()
    elif problem == "duplicate":
        entries["duplicate.table.json"] = entry

    def download(root):
        Path(root).mkdir(parents=True)
        for name in entries:
            (Path(root) / name).write_bytes(content)

    artifact = SimpleNamespace(manifest=SimpleNamespace(entries=entries), download=download)

    def get_artifact(name):
        assert name == "source/project/run-source-preds:v2"
        return artifact

    monkeypatch.setattr(wandb, "Api", lambda **kwargs: SimpleNamespace(artifact=get_artifact))

    def execute(query, variable_values):
        assert variable_values == {"id": "client1"}
        return {"clientIDMapping": {"entry": None if problem == "unresolved" else {
            "__typename": "Artifact", "versionIndex": 2, "artifactType": {"name": "run_table"},
            "artifactSequence": {"name": "run-source-preds", "project": {"entityName": "source", "name": "project"}},
        }}}

    run = SimpleNamespace(client=SimpleNamespace(execute=execute))
    if problem:
        with pytest.raises(IneligibleReferences) as error:
            stage_referenced_artifacts(run, {"client1": "sequence1"}, tmp_path)
        expected = "table_artifact_unresolved" if problem == "unresolved" else "table_artifact_unsupported"
        assert error.value.reason == expected
    else:
        (ref,) = stage_referenced_artifacts(run, {"client1": "sequence1"}, tmp_path)
        assert ref["client_id"] == "client1" and ref["sequence_client_id"] == "sequence1"
        assert ref["type"] == "run_table" and ref["collection"] == "run-source-preds"
        assert ref["files"][0]["md5"] == hashlib.md5(content).hexdigest()
        assert ref["files"][0]["size"] == len(content)
        (name, path, _), = reference_uploads({"references": {"artifacts": [ref]}}, tmp_path)
        assert name == "artifacts/client1/preds.table.json"
        assert path.read_bytes() == content


def test_repeated_table_collection_is_ineligible_before_any_download(tmp_path, monkeypatch):
    import wandb

    calls = []

    def get_artifact(name):
        calls.append(name)
        raise AssertionError("no download may start once a collection repeats")

    monkeypatch.setattr(wandb, "Api", lambda **kwargs: SimpleNamespace(artifact=get_artifact))

    def execute(query, variable_values):
        version = {"client1": 0, "client2": 1}[variable_values["id"]]
        return {"clientIDMapping": {"entry": {
            "__typename": "Artifact", "versionIndex": version,
            "artifactType": {"name": "run_table"},
            "artifactSequence": {"name": "run-run-t", "project": {"entityName": "e", "name": "p"}},
        }}}

    run = SimpleNamespace(client=SimpleNamespace(execute=execute))
    with pytest.raises(IneligibleReferences) as error:
        stage_referenced_artifacts(
            run, {"client1": "sequence1", "client2": "sequence2"}, tmp_path
        )
    assert error.value.reason == "table_collection_repeated"
    assert calls == []


def test_taken_client_ids_are_checked_independently():
    calls = []

    def execute(query, variable_values):
        cid = variable_values["id"]
        calls.append(cid)
        return {"clientIDMapping": {"clientID": cid} if cid == "taken" else None}

    assert taken_client_ids(SimpleNamespace(execute=execute), ["free", "taken"]) == {"taken"}
    assert calls == ["free", "taken"]


def test_remapping_preserves_media_values_and_is_repeatable(tmp_path):
    partition_dir = tmp_path / "native_history"
    partition_dir.mkdir()
    path = partition_dir / "part.parquet"
    cell = table_cell()
    original = pa.table({
        "_step": [0, 1, 2],
        "score": [1.5, None, 3.0],
        "table": [cell, None, cell],
        "tables": [[cell], None, []],
        "texts": [["ordinary"], [], ["wandb-client-artifact://client1/preds.table.json"]],
        "plain": ["keep", "these", "strings"],
        "empty": pa.array([None, None, None], type=pa.string()),
    })
    pq.write_table(original, path)
    raw_partition = path.read_bytes()
    (partition_dir / "keys_info.json").write_bytes(b'{"keys":{}}')
    spec = {"summary": {"table": cell, "nested": [cell, 3]},
            "snapshot": {"partitions": [{"name": "part.parquet", "rows": 3}]},
            "references": {"artifacts": [{"client_id": "client1", "sequence_client_id": "sequence1", "files": []}]}}
    frozen = json.dumps(spec, sort_keys=True)
    assert remap_for_destination(spec, tmp_path, partition_dir, "target1", set()) == (spec, partition_dir)
    mapped, out = remap_for_destination(spec, tmp_path, partition_dir, "target1", {"client1"})
    ref = mapped["references"]["artifacts"][0]
    cid, sid = ref["client_id"], ref["sequence_client_id"]
    assert cid != "client1" and sid != "sequence1" and cid != sid
    rewritten = pq.read_table(out / "part.parquet").to_pylist()
    expected_cell = table_cell(cid, sid)
    expected = original.to_pylist()
    for row in (0, 2):
        expected[row]["table"] = expected_cell
    expected[0]["tables"] = [expected_cell]
    expected[2]["texts"] = [f"wandb-client-artifact://{cid}/preds.table.json"]
    assert rewritten == expected
    assert mapped["summary"] == {"table": expected_cell, "nested": [expected_cell, 3]}
    assert (out / "keys_info.json").read_bytes() == b'{"keys":{}}'
    contents = (out / "part.parquet").read_bytes()
    part = mapped["snapshot"]["partitions"][0]
    assert part["size"] == len(contents)
    assert part["md5"] == hashlib.md5(contents).hexdigest()
    assert part["sha256"] == hashlib.sha256(contents).hexdigest()
    repeated, again = remap_for_destination(spec, tmp_path, partition_dir, "target1", {"*"})
    assert repeated == mapped and (again / "part.parquet").read_bytes() == contents
    other, _ = remap_for_destination(spec, tmp_path, partition_dir, "target2", {"*"})
    assert other["references"]["artifacts"][0]["client_id"] != cid
    assert path.read_bytes() == raw_partition and json.dumps(spec, sort_keys=True) == frozen


def test_client_artifact_cell_outside_table_file_is_rejected():
    cells = {
        "table": {
            "_type": "joined-table",
            "artifact_path": "wandb-client-artifact://abc123:latest/t.table.json",
        }
    }
    with pytest.raises(IneligibleReferences, match="client artifact") as error:
        collect_references([], cells)
    assert error.value.reason == "unsupported_artifact_reference_cell"


def test_nested_client_artifact_string_is_rejected():
    cells = {"metrics": {"_type": "panel", "refs": ["wandb-client-artifact://x:1"]}}
    with pytest.raises(IneligibleReferences) as error:
        collect_references([], cells)
    assert error.value.reason == "unsupported_artifact_reference_cell"


def test_remap_rejects_traversal_partition_name(tmp_path):
    """A bundle-supplied partition name must not escape the remap dir (unsafe input)."""
    from wandb_migrate.native_history_references import remap_for_destination
    from wandb_migrate.paths import UnsafePathError

    run_dir = tmp_path / "run"
    part = run_dir / "native_history"
    part.mkdir(parents=True)
    spec = {
        "snapshot": {"partitions": [{"name": "../escape.parquet"}]},
        "references": {"artifacts": [{"client_id": "cid_1", "sequence_client_id": "seq_1", "files": []}]},
    }
    with pytest.raises(UnsafePathError):
        remap_for_destination(spec, run_dir, part, "dest", {"cid_1"})
