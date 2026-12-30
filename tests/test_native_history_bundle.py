import base64
import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from wandb_migrate.native_history_bundle import (
    KEYS_INFO_FILE,
    PARTITION_DIR,
    SPEC_FILE,
    IneligibleSnapshot,
    NativeSourceProbe,
    _has_typed_value,
    finalize_native_snapshot,
    inspect_snapshot,
    latest_history_artifact,
    reason_category,
    source_lineage,
    stage_native_snapshot,
    summarize_history_import_paths,
    summarize_native_eligibility,
    value_has_reference,
)
from wandb_migrate.native_history_client import (
    SourceKeysInfo,
    SourceKeysInfoRouteMissing,
)

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

ROWS = [
    {"_step": 0.0, "loss": 4.0},
    {"_step": 7.0, "loss": 2.0},
    {"_step": 19.0, "loss": 3.0},
]


def keys_info_for(rows, *, extra=None, count=None, first=None, last=None):
    steps = [row["_step"] for row in rows]
    keys = {
        "_step": {
            "typeCounts": [{"type": "number", "count": len(rows) if count is None else count}],
            "monotonic": True,
            "min": steps[0] if first is None else first,
            "max": steps[-1] if last is None else last,
        }
    }
    for row in rows:
        for key in row:
            keys.setdefault(key, {"typeCounts": [{"type": "number", "count": 1}]})
    keys.update(extra or {})
    return {"keys": keys, "lastStep": int(steps[-1] if last is None else last)}


def write_partition(directory, rows, name="0000.parquet", table=None):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    pq.write_table(table if table is not None else pa.Table.from_pylist(rows), path)
    return path


def test_footer_checks_and_visible_rows(tmp_path):
    path = write_partition(tmp_path, ROWS)
    result = inspect_snapshot([path], keys_info_for(ROWS), include_internal=False)
    (partition,) = result.partitions
    assert result.rows == 3
    assert result.visible_rows == 3
    assert partition["min_step"] == 0 and partition["max_step"] == 19
    assert partition["size"] == path.stat().st_size
    assert partition["md5"] == hashlib.md5(path.read_bytes()).hexdigest()
    assert len(partition["sha256"]) == 64


@pytest.mark.parametrize(
    ("keys_info", "reason"),
    [
        # A column KeysInfo never recorded (schema widening).
        (keys_info_for([{"_step": 0.0}]), "keys_info_column_mismatch"),
        # A key with no column.
        (keys_info_for(ROWS, extra={"acc": {}}), "keys_info_column_mismatch"),
        (keys_info_for(ROWS, count=4), "keys_info_row_count_mismatch"),
        # The same last step does not admit missing interior rows.
        (keys_info_for(ROWS, first=1.0), "keys_info_step_range_mismatch"),
        (keys_info_for(ROWS, last=20.0), "keys_info_step_range_mismatch"),
    ],
)
def test_keys_info_mismatch_is_scenario_three(tmp_path, keys_info, reason):
    path = write_partition(tmp_path, ROWS)
    if reason == "keys_info_column_mismatch" and "acc" not in keys_info["keys"]:
        keys_info["lastStep"] = 19
    with pytest.raises(IneligibleSnapshot) as error:
        inspect_snapshot([path], keys_info, include_internal=False)
    assert error.value.reason == reason
    assert reason_category(reason) == "history_mismatch"


def test_overlapping_partitions_are_rejected(tmp_path):
    first = write_partition(tmp_path, ROWS[:2], "a.parquet")
    second = write_partition(tmp_path, [{"_step": 7.0, "loss": 1.0}], "b.parquet")
    with pytest.raises(IneligibleSnapshot) as error:
        inspect_snapshot([first, second], keys_info_for(ROWS), include_internal=False)
    assert error.value.reason == "partitions_overlap"


def test_multiple_partitions_are_ordered_by_step(tmp_path):
    late = write_partition(tmp_path, ROWS[2:], "a.parquet")
    early = write_partition(tmp_path, ROWS[:2], "b.parquet")
    result = inspect_snapshot([late, early], keys_info_for(ROWS), include_internal=False)
    assert [p["name"] for p in result.partitions] == ["b.parquet", "a.parquet"]


def test_artifact_reference_in_decoded_values(tmp_path):
    union = pa.struct(
        [pa.field("_type_float64", pa.float64()), pa.field("_type_utf8", pa.string())]
    )
    table = pa.table(
        {
            "_step": [0.0, 1.0],
            "ref": pa.array(
                [
                    {"_type_float64": 1.0, "_type_utf8": None},
                    {"_type_float64": None, "_type_utf8": "wandb-artifact://abc/x.png"},
                ],
                type=union,
            ),
        }
    )
    path = write_partition(tmp_path, None, table=table)
    rows = [{"_step": 0.0, "ref": 1}, {"_step": 1.0}]
    with pytest.raises(IneligibleSnapshot) as error:
        inspect_snapshot([path], keys_info_for(rows), include_internal=False)
    assert error.value.reason == "artifact_reference_in_history"
    assert reason_category(error.value.reason) == "artifact_reference"


def test_reference_scan_reads_nested_media_cells(tmp_path):
    rows = [{"_step": 0.0, "img": {"_type": "image-file", "path": "wandb-artifact://x"}}]
    path = write_partition(tmp_path, rows)
    with pytest.raises(IneligibleSnapshot) as error:
        inspect_snapshot([path], keys_info_for(rows), include_internal=False)
    # Scenario 2 is recorded before "media is not supported yet".
    assert error.value.reason == "artifact_reference_in_history"


def test_media_cells_are_eligible_for_direct_copy(tmp_path):
    rows = [{"_step": 0.0, "img": {"_type": "image-file", "path": "media/a.png"}}]
    path = write_partition(tmp_path, rows)
    result = inspect_snapshot([path], keys_info_for(rows), include_internal=False)
    assert result.rows == result.visible_rows == 1


def test_mixed_type_union_counts_visible_rows(tmp_path):
    union = pa.struct(
        [pa.field("_type_float64", pa.float64()), pa.field("_type_utf8", pa.string())]
    )
    table = pa.table(
        {
            "_step": [0.0, 7.0, 8.0],
            "phase": pa.array(
                [
                    {"_type_float64": 1.0, "_type_utf8": None},
                    {"_type_float64": None, "_type_utf8": "train"},
                    {"_type_float64": None, "_type_utf8": None},
                ],
                type=union,
            ),
        }
    )
    path = write_partition(tmp_path, None, table=table)
    rows = [{"_step": 0.0, "phase": 1}, {"_step": 7.0}, {"_step": 8.0}]
    result = inspect_snapshot([path], keys_info_for(rows), include_internal=False)
    assert result.visible_rows == 2
    assert inspect_snapshot([path], keys_info_for(rows), include_internal=True).visible_rows == 3


def test_steps_must_be_exact(tmp_path):
    rows = [{"_step": 0.5, "loss": 1.0}]
    path = write_partition(tmp_path, rows)
    with pytest.raises(IneligibleSnapshot):
        inspect_snapshot([path], keys_info_for(rows, first=0.5, last=0.5), include_internal=False)


# -- staging ---------------------------------------------------------------------


class KeysInfoClient:
    def __init__(self, result):
        self.result = result
        self.calls = 0

    def fetch(self, run_name):
        self.calls += 1
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def probe_for(result):
    client = KeysInfoClient(result)
    return NativeSourceProbe("src/project", client_factory=lambda _: client), client


def source_run(tmp_path, rows=ROWS, *, branch_point=None, query_error=False, summary=None):
    source = tmp_path / "artifact"
    path = write_partition(source, rows)
    digest = base64.b64encode(hashlib.md5(path.read_bytes()).digest()).decode()
    artifact = SimpleNamespace(
        type="wandb-history",
        name="run-source-history:v0",
        version="v0",
        id="immutable-source",
        manifest=SimpleNamespace(
            entries={path.name: SimpleNamespace(digest=digest, size=path.stat().st_size)}
        ),
    )
    downloads = []

    def download(root):
        downloads.append(root)
        shutil.copyfile(path, Path(root) / path.name)
        return root

    artifact.download = download

    class Client:
        def execute(self, query, variable_values):
            if query_error:
                raise RuntimeError("Cannot query field branchPoint")
            return {"project": {"run": {"branchPoint": branch_point}}}

    run = SimpleNamespace(
        id="source",
        entity="src",
        project="project",
        state="finished",
        client=Client(),
        rawconfig={"lr": 0.1, "_wandb": {"m": [{"1": "loss", "6": [1]}]}},
        tags=["imported"],
        display_name="Source",
        summary_metrics=summary if summary is not None else {"loss": 2},
        notes=None,
        group=None,
        job_type=None,
        sweep_name=None,
        _attrs={},
    )
    run.logged_artifacts = lambda: [artifact]
    run.load = lambda force: None
    metadata = {
        "state": "finished",
        "display_name": "Source",
        "config": {"lr": 0.1},
        "summary": dict(run.summary_metrics),
        "tags": ["imported"],
        "logged_artifacts": [{"type": "wandb-history"}],
    }
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    return run, metadata, run_dir, artifact, downloads


def stage(run, run_dir, metadata, probe):
    return stage_native_snapshot(run, run_dir, metadata, probe=probe, include_internal=False)


@pytest.mark.parametrize("receipt", [None, "v1.test.signature"])
def test_candidate_stages_partitions_and_keys_info_without_history_jsonl(tmp_path, receipt):
    run, metadata, run_dir, _, downloads = source_run(tmp_path)
    keys_info = keys_info_for(ROWS)
    raw_keys_info = json.dumps(keys_info, indent=2).encode() if receipt else None
    probe, _ = probe_for(SourceKeysInfo(keys_info, export_receipt=receipt, raw_keys_info=raw_keys_info))
    staging = stage(run, run_dir, metadata, probe)
    try:
        assert staging.eligible, staging.eligibility
        assert staging.eligibility["source_lineage"] == "no_branch_point"
        assert len(downloads) == 1
        assert json.loads((run_dir / PARTITION_DIR / KEYS_INFO_FILE).read_bytes()) == keys_info
        assert finalize_native_snapshot(
            run, run_dir, metadata, {}, staging, include_internal=False
        )
    finally:
        staging.cleanup()
    spec = json.loads((run_dir / SPEC_FILE).read_text())
    raw = (run_dir / PARTITION_DIR / KEYS_INFO_FILE).read_bytes()
    if receipt:
        assert spec["export_receipt"] == receipt
        assert raw == raw_keys_info
    else:
        assert "export_receipt" not in spec
    assert spec["keys_info"] == {"size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    assert spec["summary"] == {"loss": 2}
    assert spec["config"]["_wandb"]["value"]["m"][0]["1"] == "loss"
    assert spec["config"]["lr"] == {"value": 0.1}
    snapshot = spec["snapshot"]
    assert snapshot["complete"] is True and snapshot["materialized"] is True
    assert snapshot["rows"] == 3
    assert snapshot["partitions"][0]["md5"]
    assert not (run_dir / "history.jsonl").exists()


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"branch_point": {"step": 7}}, "branch_point_reported"),
        ({"query_error": True}, "fork_status_unknown"),
    ],
)
def test_fork_or_unknown_lineage_is_scenario_one(tmp_path, kwargs, reason):
    run, metadata, run_dir, _, downloads = source_run(tmp_path, **kwargs)
    probe, client = probe_for(SourceKeysInfo(keys_info_for(ROWS)))
    staging = stage(run, run_dir, metadata, probe)
    assert staging.eligibility["reason"] == reason
    assert staging.eligibility["category"] == "fork_or_rewind"
    assert downloads == [] and client.calls == 0


@pytest.mark.parametrize("field", ["notes", "group", "job_type"])
@pytest.mark.parametrize("value", ["experiment α\nnotes", ""])
def test_native_metadata_is_copied_and_source_changes_are_rejected(tmp_path, field, value):
    run, metadata, run_dir, _, _ = source_run(tmp_path)
    setattr(run, field, value)
    metadata[field] = value
    probe, _ = probe_for(SourceKeysInfo(keys_info_for(ROWS)))
    staging = stage(run, run_dir, metadata, probe)
    try:
        assert staging.eligible, staging.eligibility
        assert finalize_native_snapshot(run, run_dir, metadata, {}, staging, include_internal=False)
        spec = json.loads((run_dir / SPEC_FILE).read_text())
        assert spec[field] == value
        setattr(run, field, "changed")
        assert not finalize_native_snapshot(run, run_dir, metadata, {}, staging, include_internal=False)
        assert staging.eligibility["reason"] == "metadata_changed"
        assert not (run_dir / SPEC_FILE).exists()
    finally:
        staging.cleanup()


@pytest.mark.parametrize("field,value", [("sweep", "sweep1")])
def test_relationship_metadata_still_uses_sdk(tmp_path, field, value):
    run, metadata, run_dir, _, _ = source_run(tmp_path)
    metadata[field] = value
    probe, _ = probe_for(SourceKeysInfo(keys_info_for(ROWS)))
    staging = stage(run, run_dir, metadata, probe)
    staging.cleanup()
    assert staging.eligibility["reason"] == "unsupported_metadata"


def test_two_versions_of_one_table_collection_use_sdk(tmp_path, monkeypatch):
    import wandb

    def cell(cid, sid):
        return {
            "_type": "table-file", "path": "media/table/t.table.json",
            "artifact_path": f"wandb-client-artifact://{cid}/t.table.json",
            "_latest_artifact_path": f"wandb-client-artifact://{sid}/t.table.json",
        }

    rows = [
        {"_step": 0, "t": cell("client1", "seq1")},
        {"_step": 1, "t": cell("client2", "seq2")},
    ]
    run, metadata, run_dir, _, _ = source_run(tmp_path, rows=rows)
    calls = []

    def execute(query, variable_values):
        if "id" in variable_values:
            version = {"client1": 0, "client2": 1}[variable_values["id"]]
            return {"clientIDMapping": {"entry": {
                "__typename": "Artifact", "versionIndex": version,
                "artifactType": {"name": "run_table"},
                "artifactSequence": {"name": "run-source-t",
                                     "project": {"entityName": "src", "name": "project"}},
            }}}
        return {"project": {"run": {"branchPoint": None}}}

    run.client = SimpleNamespace(execute=execute)

    def artifact(name):
        calls.append(name)
        raise AssertionError("no download may start once a collection repeats")

    monkeypatch.setattr(wandb, "Api", lambda **kwargs: SimpleNamespace(artifact=artifact))
    probe, _ = probe_for(SourceKeysInfo(keys_info_for(rows)))
    staging = stage(run, run_dir, metadata, probe)
    table_copy = run_dir / "files" / "media" / "table" / "t.table.json"
    table_copy.parent.mkdir(parents=True)
    table_copy.write_bytes(b'{"columns":["i","v"],"data":[[0,"a"]]}')
    (run_dir / "media_manifest.json").write_text(
        json.dumps({"files": [{"path": "media/table/t.table.json", "status": "downloaded"}]})
    )
    try:
        assert staging.eligible, staging.eligibility
        assert staging.table_ids == {"client1": "seq1", "client2": "seq2"}
        assert not finalize_native_snapshot(
            run, run_dir, metadata, {}, staging, include_internal=False
        )
        assert staging.eligibility["reason"] == "table_collection_repeated"
        assert calls == []
    finally:
        staging.cleanup()


def test_used_artifacts_stay_eligible_for_native_import(tmp_path):
    # Used artifacts are not history: import-lineage reconnects each run's
    # "used" links after import, as it does after SDK replay.
    run, metadata, run_dir, _, _ = source_run(tmp_path)
    metadata["used_artifacts"] = [{"ref": "src/project/dataset:v0", "type": "dataset"}]
    run.used_artifacts = lambda: [SimpleNamespace(name="dataset:v0")]
    probe, _ = probe_for(SourceKeysInfo(keys_info_for(ROWS)))
    staging = stage(run, run_dir, metadata, probe)
    try:
        assert staging.eligible, staging.eligibility
        assert staging.eligibility["reason"] == "keys_info_matches_footers"
        assert finalize_native_snapshot(run, run_dir, metadata, {}, staging, include_internal=False)
        assert staging.eligibility["reason"] == "keys_info_matches_footers"
        assert (run_dir / SPEC_FILE).exists()
    finally:
        staging.cleanup()


def test_used_artifact_run_with_artifact_reference_still_uses_sdk(tmp_path):
    # The reference check still guards server-ID strings inside the summary;
    # used artifacts alone do not weaken it.
    run, metadata, run_dir, _, _ = source_run(
        tmp_path, summary={"best": "wandb-artifact://id/table.json"}
    )
    metadata["used_artifacts"] = [{"ref": "src/project/dataset:v0", "type": "dataset"}]
    run.used_artifacts = lambda: [SimpleNamespace(name="dataset:v0")]
    probe, _ = probe_for(SourceKeysInfo(keys_info_for(ROWS)))
    staging = stage(run, run_dir, metadata, probe)
    staging.cleanup()
    assert staging.eligibility["reason"] == "artifact_reference_in_summary"


def test_lineage_without_a_query_client_is_unknown():
    assert source_lineage(SimpleNamespace(id="r", _attrs={})) == "unknown"
    assert (
        source_lineage(SimpleNamespace(id="r", _attrs={"branchPoint": {"step": 1}}))
        == "branch_point_reported"
    )


def test_lineage_service_api_failure_is_unknown(capsys):
    """wandb 0.31's ``_service_api.execute_graphql`` raises ``WandbApiFailedError``
    for every failure, including an older source rejecting ``branchPoint``; the
    fork probe must treat it as unknown lineage, not crash the export."""
    from wandb.sdk.lib.service.service_connection import WandbApiFailedError

    class ServiceApi:
        def execute_graphql(self, query, variables):
            raise WandbApiFailedError('Cannot query field "branchPoint"')

    run = SimpleNamespace(
        id="r", _attrs={}, entity="e", project="p", _service_api=ServiceApi()
    )
    assert source_lineage(run) == "unknown"
    assert "fork status unknown" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("result", "reason"),
    [
        (SourceKeysInfo(None, "keys_info_overflow_unreadable"), "keys_info_overflow_unreadable"),
        (SourceKeysInfo(None, "keys_info_not_stored"), "keys_info_not_stored"),
    ],
)
def test_unreadable_keys_info_keeps_sdk_replay_for_that_run(tmp_path, result, reason):
    run, metadata, run_dir, _, _ = source_run(tmp_path)
    probe, _ = probe_for(result)
    staging = stage(run, run_dir, metadata, probe)
    staging.cleanup()
    assert staging.eligibility["reason"] == reason
    assert probe.unavailable_reason is None


def test_missing_source_route_disables_direct_copy_once(tmp_path):
    run, metadata, run_dir, _, _ = source_run(tmp_path)
    probe, client = probe_for(SourceKeysInfoRouteMissing("old source"))
    first = stage(run, run_dir, metadata, probe)
    first.cleanup()
    assert first.eligibility["reason"] == "source_keys_info_route_missing"
    second = stage(run, run_dir, metadata, probe)
    assert second.eligibility["reason"] == "source_keys_info_route_missing"
    assert second.eligibility["category"] == "native_unavailable"
    assert client.calls == 1


def test_manifest_digest_mismatch_is_scenario_three(tmp_path):
    run, metadata, run_dir, artifact, _ = source_run(tmp_path)
    (entry,) = artifact.manifest.entries.values()
    entry.digest = base64.b64encode(b"0" * 16).decode()
    probe, _ = probe_for(SourceKeysInfo(keys_info_for(ROWS)))
    staging = stage(run, run_dir, metadata, probe)
    try:
        assert staging.eligibility["reason"] == "snapshot_manifest_mismatch"
        # SDK replay converts this download instead of fetching again.
        assert staging.downloaded and staging.downloaded[0].exists()
    finally:
        staging.cleanup()


def test_missing_manifest_partition_is_scenario_three(tmp_path):
    run, metadata, run_dir, artifact, _ = source_run(tmp_path)
    artifact.manifest.entries["0001.parquet"] = SimpleNamespace(digest="", size=1)
    probe, _ = probe_for(SourceKeysInfo(keys_info_for(ROWS)))
    staging = stage(run, run_dir, metadata, probe)
    staging.cleanup()
    assert staging.eligibility["reason"] == "snapshot_manifest_mismatch"


@pytest.mark.parametrize(
    ("summary", "reason"),
    [
        ({"best": "wandb-artifact://id/table.json"}, "artifact_reference_in_summary"),
        ({"img": {"_type": "image-file", "path": "media/a.png"}}, "keys_info_matches_footers"),
    ],
)
def test_summary_checks(tmp_path, summary, reason):
    run, metadata, run_dir, _, _ = source_run(tmp_path, summary=summary)
    probe, _ = probe_for(SourceKeysInfo(keys_info_for(ROWS)))
    staging = stage(run, run_dir, metadata, probe)
    assert staging.eligibility["reason"] == reason
    if staging.eligible:
        assert staging.media_paths == {"media/a.png"}
        # A typed value is eligible only when its backing file was staged.
        assert not finalize_native_snapshot(run, run_dir, metadata, {}, staging, include_internal=False)
        assert staging.eligibility["reason"] == "referenced_file_missing"
    staging.cleanup()


def test_config_references_are_not_checked(tmp_path):
    run, metadata, run_dir, _, _ = source_run(tmp_path)
    run.rawconfig["dataset"] = "wandb-artifact://id/data"
    probe, _ = probe_for(SourceKeysInfo(keys_info_for(ROWS)))
    staging = stage(run, run_dir, metadata, probe)
    staging.cleanup()
    assert staging.eligible


def test_extra_surfaces_and_source_changes_reject_after_staging(tmp_path):
    run, metadata, run_dir, artifact, _ = source_run(tmp_path)
    probe, _ = probe_for(SourceKeysInfo(keys_info_for(ROWS)))
    # Failed media exports and loose run files need SDK replay; console logs and
    # system events are replayed through the filestream after a native commit.
    for surface in ("media_errors", "run_files"):
        staging = stage(run, run_dir, metadata, probe)
        staging.cleanup()
        assert not finalize_native_snapshot(
            run, run_dir, metadata, {surface: 1}, staging, include_internal=False
        ), surface
        assert staging.eligibility["reason"] == "unsupported_surfaces", surface
        assert not (run_dir / SPEC_FILE).exists()
    staging = stage(run, run_dir, metadata, probe)
    staging.cleanup()
    assert finalize_native_snapshot(
        run, run_dir, metadata, {"events_rows": 1, "logs_rows": 2}, staging, include_internal=False
    )
    assert staging.eligibility["status"] == "native_candidate"

    staging = stage(run, run_dir, metadata, probe)
    staging.cleanup()
    newer = SimpleNamespace(**{**vars(artifact), "id": "different-source", "version": "v1"})
    run.logged_artifacts = lambda: [artifact, newer]
    assert not finalize_native_snapshot(run, run_dir, metadata, {}, staging, include_internal=False)
    assert staging.eligibility["reason"] == "source_changed"


def test_lazy_listed_run_refreshes_full_metadata(tmp_path):
    run, metadata, run_dir, _, _ = source_run(tmp_path)
    full = (dict(run.rawconfig), dict(run.summary_metrics))

    def lightweight_load(force):
        run.rawconfig, run.summary_metrics = {}, {}

    def load_full_data(force):
        assert force is True
        run.rawconfig, run.summary_metrics = dict(full[0]), dict(full[1])

    run.load = lightweight_load
    run.load_full_data = load_full_data
    probe, _ = probe_for(SourceKeysInfo(keys_info_for(ROWS)))
    staging = stage(run, run_dir, metadata, probe)
    staging.cleanup()
    assert finalize_native_snapshot(run, run_dir, metadata, {}, staging, include_internal=False)


def test_own_events_export_does_not_block_native_snapshot(tmp_path):
    run, metadata, run_dir, _, _ = source_run(tmp_path)
    metadata["logged_artifacts"].append({"type": "wandb-events", "ref": "e/p/run-source-events:v0"})
    probe, _ = probe_for(SourceKeysInfo(keys_info_for(ROWS)))
    staging = stage(run, run_dir, metadata, probe)
    staging.cleanup()
    assert staging.eligible


def test_summaries_count_scenarios_separately():
    def record(reason, status="sdk_required"):
        return {
            "native_history_eligibility": {
                "status": status,
                "reason": reason,
                "category": reason_category(reason),
                "source_lineage": "unknown",
            }
        }

    summary = summarize_native_eligibility(
        [
            record("keys_info_matches_footers", "native_candidate"),
            record("fork_status_unknown"),
            record("branch_point_reported"),
            record("artifact_reference_in_history"),
            record("keys_info_row_count_mismatch"),
            record("source_keys_info_route_missing"),
            {},
        ]
    )
    assert summary["parquet_candidates"] == 1
    assert summary["fallback_scenarios"] == {
        "fork_or_rewind": 2,
        "artifact_reference": 1,
        "history_mismatch": 1,
    }
    assert summary["unavailable_reasons"] == {"source_keys_info_route_missing": 1}
    assert summary["reasons"]["not_recorded"] == 1

    paths = summarize_history_import_paths(
        [
            {"mode": "NATIVE", "state": "SUCCEEDED"},
            {"mode": "SDK", "reason": "fork_status_unknown"},
            {"mode": "SDK", "reason": "target_unavailable"},
        ]
    )
    assert paths["parquet"] == 1 and paths["relog"] == 2
    assert paths["fallback_scenarios"]["fork_or_rewind"] == 1
    assert paths["unavailable_reasons"] == {"target_unavailable": 1}


# -- export integration ------------------------------------------------------------


def export_run(tmp_path, monkeypatch, *, run_kwargs=None, history_source="auto"):
    from wandb_migrate import runs
    from wandb_migrate import native_history_bundle as bundle_module

    run, _, _, artifact, downloads = source_run(tmp_path, **(run_kwargs or {}))
    run.name = "source"
    run.created_at = "2026-09-01T00:00:00Z"
    run.url = "http://test"
    run.config = dict(run.rawconfig)
    run.lastHistoryStep = 19
    run.used_artifacts = lambda: []

    def no_scan(**kwargs):
        raise AssertionError("direct copy and its fallback must not scan history")

    run.scan_history = no_scan
    probe, _ = probe_for(SourceKeysInfo(keys_info_for(ROWS)))
    monkeypatch.setattr(bundle_module, "_PROBES", {("", "src/project"): probe})
    monkeypatch.delenv("WANDB_BASE_URL", raising=False)
    options = runs.RunExportOptions(
        history_import="parquet",
        history_source=history_source,
        download_system_events=False,
        download_console_logs=False,
        run_files="none",
    )
    bundle = tmp_path / "bundle"
    record = runs._export_run(run, bundle, options)
    return bundle, record, downloads, run


def test_export_candidate_defers_history_jsonl(tmp_path, monkeypatch):
    from wandb_migrate import runs

    bundle, record, downloads, _ = export_run(tmp_path, monkeypatch)
    run_dir = bundle / "runs" / "source"
    assert record["native_history_eligibility"]["status"] == "native_candidate"
    assert record["history_rows"] == 3
    assert record["history_digest"] is None
    assert not (run_dir / "history.jsonl").exists()
    assert len(downloads) == 1
    assert not list(run_dir.glob(".native-staging-*"))
    # SDK replay or verification builds history.jsonl from the staged files.
    path = runs.ensure_history_jsonl(bundle, record)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["_step"] for row in rows] == [0, 7, 19]
    assert rows[1]["loss"] == 2


def test_export_rejected_after_staging_converts_the_single_download(tmp_path, monkeypatch):
    from wandb_migrate import runs

    # A media export failure is only known after the history download, so the
    # rejection lands after staging; the staged download must still feed
    # history.jsonl instead of a second fetch.
    monkeypatch.setattr(
        runs, "_export_run_media",
        lambda run, run_dir, media_paths, placeholders, options, table_refs=None: {"downloaded": 0, "errors": 1},
    )
    bundle, record, downloads, _ = export_run(tmp_path, monkeypatch)
    run_dir = bundle / "runs" / "source"
    assert record["native_history_eligibility"]["reason"] == "unsupported_surfaces"
    assert (run_dir / "history.jsonl").exists()
    assert record["history_rows"] == 3
    assert record["history_digest"]
    assert not (run_dir / PARTITION_DIR).exists()
    assert len(downloads) == 1


def test_export_scenario_three_reuses_download_for_sdk_history(tmp_path, monkeypatch):
    from wandb_migrate import runs

    def short_keys_info(self, run_name):
        return SourceKeysInfo(keys_info_for(ROWS, count=99))

    monkeypatch.setattr(KeysInfoClient, "fetch", short_keys_info)
    bundle, record, downloads, _ = export_run(tmp_path, monkeypatch)
    assert record["native_history_eligibility"]["reason"] == "keys_info_row_count_mismatch"
    assert record["history_rows"] == 3
    assert (bundle / "runs" / "source" / "history.jsonl").exists()
    assert len(downloads) == 1
    assert runs.ensure_history_jsonl(bundle, record).exists()


# -- error-path coverage -----------------------------------------------------------


def test_native_source_probe_caches_per_project(monkeypatch):
    from wandb_migrate import native_history_bundle as bundle_module

    monkeypatch.delenv("WANDB_BASE_URL", raising=False)
    monkeypatch.setattr(bundle_module, "_PROBES", {})
    first = bundle_module.native_source_probe("e/p")
    assert bundle_module.native_source_probe("e/p") is first
    assert bundle_module.native_source_probe("e/q") is not first


def test_probe_reports_missing_credentials_once():
    calls = []

    def factory(project):
        calls.append(project)
        raise ValueError("WANDB_API_KEY unset")

    probe = NativeSourceProbe("e/p", client_factory=factory)
    assert probe.fetch("r") is None
    assert probe.unavailable_reason == "source_credentials_unavailable"
    assert probe.fetch("r") is None
    assert len(calls) == 1


def test_unavailable_probe_short_circuits_staging(tmp_path):
    run, metadata, run_dir, _, downloads = source_run(tmp_path)
    probe = NativeSourceProbe("e/p", client_factory=lambda _: KeysInfoClient(None))
    probe.unavailable_reason = "source_credentials_unavailable"
    staging = stage(run, run_dir, metadata, probe)
    assert staging.eligibility["reason"] == "source_credentials_unavailable"
    assert staging.eligibility["source_lineage"] == "not_checked"
    assert downloads == []


def test_source_lineage_empty_query_result_is_unknown():
    class Client:
        def execute(self, query, variable_values):
            return {"project": {"run": {}}}

    run = SimpleNamespace(id="r", _attrs={}, entity="e", project="p", client=Client())
    assert source_lineage(run) == "unknown"


def test_null_arm_struct_column_is_rejected(tmp_path):
    struct = pa.struct([pa.field("v", pa.float64()), pa.field("n", pa.null())])
    table = pa.table(
        {"_step": [0.0], "col": pa.array([{"v": 1.0, "n": None}], type=struct)}
    )
    path = write_partition(tmp_path, None, table=table)
    with pytest.raises(IneligibleSnapshot) as error:
        inspect_snapshot(
            [path], keys_info_for([{"_step": 0.0, "col": 1}]), include_internal=False
        )
    assert error.value.reason == "null_typed_column"


def test_dictionary_encoded_reference_is_caught(tmp_path):
    table = pa.table(
        {
            "_step": [0.0, 1.0],
            "ref": pa.DictionaryArray.from_arrays(
                [0, 1], ["fine", "wandb-artifact://id/x.png"]
            ),
        }
    )
    path = write_partition(tmp_path, None, table=table)
    rows = [{"_step": 0.0, "ref": "fine"}, {"_step": 1.0}]
    with pytest.raises(IneligibleSnapshot) as error:
        inspect_snapshot([path], keys_info_for(rows), include_internal=False)
    assert error.value.reason == "artifact_reference_in_history"


def test_nested_value_references_and_typed_lists():
    assert value_has_reference({"outer": {"inner": "wandb-artifact://id/x"}})
    assert value_has_reference(("a", "wandb-artifact://id/y"))
    assert not value_has_reference({"a": ["b", {"c": 1}]})
    assert _has_typed_value([{"_type": "image-file"}])
    assert not _has_typed_value([{"key": "v"}])


def test_step_beyond_exact_range_is_rejected(tmp_path):
    rows = [{"_step": float(1 << 60), "loss": 1.0}]
    path = write_partition(tmp_path, rows)
    with pytest.raises(IneligibleSnapshot) as error:
        inspect_snapshot([path], keys_info_for(rows), include_internal=False)
    assert error.value.reason == "partition_step_statistics_missing"


@pytest.mark.parametrize(
    "payload",
    [
        b"x" * 10,  # under the 12-byte minimum
        b"PAR1" + b"\x00" * 30 + b"\x05\x00\x00\x00NOPE",  # bad trailer magic
        b"\x00" * 30 + b"\x05\x00\x00\x00PAR1",  # valid trailer, unreadable body
    ],
)
def test_invalid_partition_footers_are_rejected(tmp_path, payload):
    path = tmp_path / "p.parquet"
    path.write_bytes(payload)
    with pytest.raises(IneligibleSnapshot) as error:
        inspect_snapshot([path], {}, include_internal=False)
    assert error.value.reason == "partition_footer_invalid"


def test_partition_without_step_column_is_rejected(tmp_path):
    path = write_partition(tmp_path, [{"loss": 1.0}])
    with pytest.raises(IneligibleSnapshot) as error:
        inspect_snapshot([path], {}, include_internal=False)
    assert error.value.reason == "partition_footer_invalid"


def test_empty_partition_is_rejected(tmp_path):
    path = write_partition(tmp_path, None, table=pa.table({"_step": pa.array([], type=pa.float64())}))
    with pytest.raises(IneligibleSnapshot) as error:
        inspect_snapshot([path], {}, include_internal=False)
    assert error.value.reason == "partition_footer_invalid"


def test_snapshot_without_partitions_is_rejected():
    with pytest.raises(IneligibleSnapshot) as error:
        inspect_snapshot([], {}, include_internal=False)
    assert error.value.reason == "unsupported_partition_layout"


def test_partitions_sharing_a_manifest_md5_are_rejected(tmp_path):
    first = write_partition(tmp_path / "a", ROWS[:2], "a.parquet")
    second = write_partition(tmp_path / "b", [{"_step": 30.0, "loss": 1.0}], "b.parquet")
    with pytest.raises(IneligibleSnapshot) as error:
        inspect_snapshot(
            [first, second],
            keys_info_for(ROWS),
            md5s={"a.parquet": "same", "b.parquet": "same"},
            include_internal=False,
        )
    assert error.value.reason == "snapshot_manifest_mismatch"


def test_non_increasing_steps_are_rejected(tmp_path):
    rows = [{"_step": 0.0, "loss": 1.0}, {"_step": 0.0, "loss": 2.0}]
    path = write_partition(tmp_path, rows)
    with pytest.raises(IneligibleSnapshot) as error:
        inspect_snapshot([path], keys_info_for(rows), include_internal=False)
    assert error.value.reason == "partition_steps_not_increasing"


def test_unavailable_manifest_is_scenario_three(tmp_path):
    run, metadata, run_dir, artifact, _ = source_run(tmp_path)
    artifact.manifest = SimpleNamespace(entries=None)
    probe, _ = probe_for(SourceKeysInfo(keys_info_for(ROWS)))
    staging = stage(run, run_dir, metadata, probe)
    staging.cleanup()
    assert staging.eligibility["reason"] == "snapshot_manifest_mismatch"


def test_history_artifact_selection_tolerates_odd_versions():
    def artifact(version):
        return SimpleNamespace(
            type="wandb-history", name=f"run-r-history:{version}", version=version
        )

    run = SimpleNamespace(id="r")
    run.logged_artifacts = lambda: [artifact("v0"), artifact("odd"), artifact("v2")]
    assert latest_history_artifact(run).version == "v2"


def test_missing_parquet_reader_is_scenario_unavailable(tmp_path, monkeypatch):
    import sys

    run, metadata, run_dir, _, _ = source_run(tmp_path)
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    probe, _ = probe_for(SourceKeysInfo(keys_info_for(ROWS)))
    staging = stage(run, run_dir, metadata, probe)
    assert staging.eligibility["reason"] == "native_reader_unavailable"


def test_run_without_artifact_api_is_scenario_unavailable(tmp_path):
    run, metadata, run_dir, _, _ = source_run(tmp_path)
    del run.logged_artifacts
    probe, _ = probe_for(SourceKeysInfo(keys_info_for(ROWS)))
    staging = stage(run, run_dir, metadata, probe)
    assert staging.eligibility["reason"] == "source_api_unavailable"


def test_download_failure_cleans_staging_dir(tmp_path):
    run, metadata, run_dir, artifact, _ = source_run(tmp_path)

    def broken(root):
        raise RuntimeError("source read failed")

    artifact.download = broken
    probe, _ = probe_for(SourceKeysInfo(keys_info_for(ROWS)))
    with pytest.raises(RuntimeError, match="source read failed"):
        stage(run, run_dir, metadata, probe)
    assert not list(run_dir.glob(".native-staging-*"))


def test_non_parquet_download_is_rejected(tmp_path):
    run, metadata, run_dir, artifact, _ = source_run(tmp_path)
    original = artifact.download

    def download(root):
        original(root)
        (Path(root) / "notes.txt").write_text("not parquet")
        return root

    artifact.download = download
    probe, _ = probe_for(SourceKeysInfo(keys_info_for(ROWS)))
    staging = stage(run, run_dir, metadata, probe)
    staging.cleanup()
    assert staging.eligibility["reason"] == "unsupported_partition_layout"


@pytest.mark.parametrize(
    ("kwargs", "patch", "reason"),
    [
        (
            {},
            lambda run, metadata: setattr(run, "id", "NOT-A-RUN"),
            "unsupported_run_name",
        ),
    ],
)
def test_staging_rejects_unsupported_run_surfaces(tmp_path, kwargs, patch, reason):
    run, metadata, run_dir, artifact, _ = source_run(tmp_path, **kwargs)
    patch(run, metadata)
    artifact.name = f"run-{run.id}-history:v0"
    probe, _ = probe_for(SourceKeysInfo(keys_info_for(ROWS)))
    staging = stage(run, run_dir, metadata, probe)
    staging.cleanup()
    assert staging.eligibility["reason"] == reason


def test_oversized_keys_info_is_rejected(tmp_path, monkeypatch):
    from wandb_migrate import native_history_bundle as bundle_module

    run, metadata, run_dir, _, _ = source_run(tmp_path)
    monkeypatch.setattr(bundle_module, "MAX_KEYS_INFO_BYTES", 10)
    probe, _ = probe_for(SourceKeysInfo(keys_info_for(ROWS)))
    staging = stage(run, run_dir, metadata, probe)
    staging.cleanup()
    assert staging.eligibility["reason"] == "keys_info_too_large"


def test_finalize_rejects_source_changes_and_broken_state(tmp_path):
    run, metadata, run_dir, _, _ = source_run(tmp_path)
    probe, _ = probe_for(SourceKeysInfo(keys_info_for(ROWS)))

    def staged():
        staging = stage(run, run_dir, metadata, probe)
        assert staging.eligible, staging.eligibility
        return staging

    # A fork discovered only on the fresh read is still rejected.
    staging = staged()
    staging.cleanup()
    run._attrs = {"branchPoint": {"step": 3}}
    assert not finalize_native_snapshot(run, run_dir, metadata, {}, staging, include_internal=False)
    assert staging.eligibility["reason"] == "branch_point_reported"
    run._attrs = {}

    staging = staged()
    staging.cleanup()
    run.notes = "edited after export"
    assert not finalize_native_snapshot(run, run_dir, metadata, {}, staging, include_internal=False)
    assert staging.eligibility["reason"] == "metadata_changed"
    run.notes = None

    staging = staged()
    staging.cleanup()
    run.rawconfig = None
    assert not finalize_native_snapshot(run, run_dir, metadata, {}, staging, include_internal=False)
    assert staging.eligibility["reason"] == "raw_config_unavailable"
    run.rawconfig = {"lr": 0.1, "_wandb": {"m": [{"1": "loss", "6": [1]}]}}

    staging = staged()
    staging.cleanup()
    run.summary_metrics["loss"] = 9
    assert not finalize_native_snapshot(run, run_dir, metadata, {}, staging, include_internal=False)
    assert staging.eligibility["reason"] == "metadata_changed"
    run.summary_metrics["loss"] = 2

    staging = staged()
    staging.cleanup()
    staging.inspection.rows = float("nan")  # unserializable spec
    assert not finalize_native_snapshot(run, run_dir, metadata, {}, staging, include_internal=False)
    assert staging.eligibility["reason"] == "snapshot_inspection_failed"


def test_export_with_unavailable_source_uses_sdk_replay(tmp_path, monkeypatch):
    from wandb_migrate import runs

    run, _, _, artifact, _ = source_run(tmp_path)
    run.name = "source"
    run.created_at = "2026-09-01T00:00:00Z"
    run.url = "http://test"
    run.config = dict(run.rawconfig)
    run.lastHistoryStep = 19
    run.used_artifacts = lambda: []
    options = runs.RunExportOptions(
        history_import="parquet",
        native_unavailable_reason="source_keys_info_route_missing",
        download_system_events=False,
        download_console_logs=False,
        run_files="none",
    )
    bundle = tmp_path / "bundle"
    record = runs._export_run(run, bundle, options)
    eligibility = record["native_history_eligibility"]
    assert eligibility["reason"] == "source_keys_info_route_missing"
    assert eligibility["category"] == "native_unavailable"
    assert (bundle / "runs" / "source" / "history.jsonl").exists()
    assert record["history_rows"] == 3


def test_materialize_without_staged_partitions_errors(tmp_path):
    from wandb_migrate import runs

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    with pytest.raises(ValueError, match="no staged native history"):
        runs._materialize_staged_history(run_dir, tmp_path / "history.jsonl", False)


def test_delete_run_payload_frees_staged_native_partitions(tmp_path):
    from wandb_migrate import runs

    run_dir = tmp_path / "run"
    native_dir = run_dir / runs.NATIVE_PARTITION_DIR
    native_dir.mkdir(parents=True)
    (native_dir / "0000.parquet").write_bytes(b"x" * 100)
    freed = runs._delete_run_payload(run_dir, delete=False)
    assert freed >= 100 and native_dir.exists()
    freed = runs._delete_run_payload(run_dir)
    assert freed >= 100 and not native_dir.exists()


def test_export_scan_source_bypasses_native_staging(tmp_path, monkeypatch):
    # --history-source scan must not be silently rerouted through the
    # artifact staging path; the run exports via scan_history as SDK replay.
    from wandb_migrate import runs
    from wandb_migrate import native_history_bundle as bundle_module

    run, _, _, _, downloads = source_run(tmp_path)
    run.name = "source"
    run.created_at = "2026-09-01T00:00:00Z"
    run.url = "http://test"
    run.config = dict(run.rawconfig)
    run.lastHistoryStep = 19
    run.used_artifacts = lambda: []
    run.scan_history = lambda page_size=1000, **kw: iter(
        [{"_step": 0, "loss": 1}, {"_step": 1, "loss": 2}]
    )
    probe, _ = probe_for(SourceKeysInfo(keys_info_for(ROWS)))
    monkeypatch.setattr(bundle_module, "_PROBES", {("", "src/project"): probe})
    monkeypatch.delenv("WANDB_BASE_URL", raising=False)
    options = runs.RunExportOptions(
        history_import="parquet",
        history_source="scan",
        download_system_events=False,
        download_console_logs=False,
        run_files="none",
    )
    record = runs._export_run(run, tmp_path / "bundle", options)
    assert record["native_history_eligibility"]["reason"] == "history_source_scan"
    assert record["history_rows"] == 2
    assert downloads == []
    rows = [
        json.loads(line)
        for line in (tmp_path / "bundle" / "runs" / "source" / "history.jsonl")
        .read_text()
        .splitlines()
    ]
    assert [row["_step"] for row in rows] == [0, 1]


def test_export_source_changed_fails_instead_of_stale_replay(tmp_path, monkeypatch):
    # When finalization rejects as source_changed, the staged snapshot is
    # stale; the run must fail, not replay it as SDK history.
    from wandb_migrate import runs

    run, _, _, artifact, _ = source_run(tmp_path)
    run.name = "source"
    run.created_at = "2026-09-01T00:00:00Z"
    run.url = "http://test"
    run.config = dict(run.rawconfig)
    run.lastHistoryStep = 19
    run.used_artifacts = lambda: []
    run.scan_history = lambda page_size=1000, **kw: iter([])
    newer = SimpleNamespace(id="newer-artifact", type="wandb-history",
                            name="run-source-history:v1", version="v1")
    state = {"reloaded": False}

    def load(force):
        state["reloaded"] = True

    run.load = load
    # Staging sees only v0; the finalize-time reload surfaces v1.
    run.logged_artifacts = lambda: [artifact, newer] if state["reloaded"] else [artifact]
    probe, _ = probe_for(SourceKeysInfo(keys_info_for(ROWS)))
    from wandb_migrate import native_history_bundle as bundle_module
    monkeypatch.setattr(bundle_module, "_PROBES", {("", "src/project"): probe})
    monkeypatch.delenv("WANDB_BASE_URL", raising=False)
    options = runs.RunExportOptions(
        history_import="parquet",
        download_system_events=False,
        download_console_logs=False,
        run_files="none",
    )
    with pytest.raises(RuntimeError, match="source history changed"):
        runs._export_run(run, tmp_path / "bundle", options)


def test_export_run_passes_table_refs_to_media_staging(tmp_path, monkeypatch):
    # Exact artifact refs collected during history export must reach
    # _export_run_media so capped run-file tables restore from the artifact.
    from wandb_migrate import runs

    captured = {}

    def fake_media(run, run_dir, media_paths, placeholders, options, table_refs=None):
        captured["table_refs"] = table_refs
        captured["placeholders"] = placeholders
        return {"downloaded": 0, "errors": 0}

    monkeypatch.setattr(runs, "_export_run_media", fake_media)
    table_row = {
        "_step": 0,
        "tbl": {
            "_type": "table-file",
            "path": "media/table/t_0.table.json",
            "artifact_path": "wandb-client-artifact://abc/t_0.table.json",
        },
    }
    run, _, _, _, _ = source_run(tmp_path, rows=ROWS)
    run.name = "source"
    run.created_at = "2026-09-01T00:00:00Z"
    run.url = "http://test"
    run.config = dict(run.rawconfig)
    run.lastHistoryStep = 19
    run.used_artifacts = lambda: []
    run.scan_history = lambda page_size=1000, **kw: iter([table_row])
    options = runs.RunExportOptions(
        history_import="relog",
        history_source="scan",
        download_system_events=False,
        download_console_logs=False,
        run_files="none",
    )
    runs._export_run(run, tmp_path / "bundle", options)
    assert captured["placeholders"] == {"tbl": ["media/table/t_0.table.json"]}
    assert captured["table_refs"] == {
        "media/table/t_0.table.json": "wandb-client-artifact://abc/t_0.table.json"
    }
@pytest.mark.parametrize("field,value,reason", [
    ("display_name", "changed", "metadata_changed"),
    ("tags", ["changed"], "metadata_changed"),
    ("rawconfig", None, "raw_config_unavailable"),
    ("_attrs", {"branchPoint": {"step": 1}}, "branch_point_reported"),
])
def test_native_metadata_refresh_keeps_eligibility_guards(tmp_path, field, value, reason):
    run, metadata, run_dir, _, _ = source_run(tmp_path)
    probe, _ = probe_for(SourceKeysInfo(keys_info_for(ROWS)))
    staging = stage(run, run_dir, metadata, probe)
    try:
        assert staging.eligible
        setattr(run, field, value)
        assert not finalize_native_snapshot(run, run_dir, metadata, {}, staging, include_internal=False)
        assert staging.eligibility["reason"] == reason
        assert not (run_dir / SPEC_FILE).exists()
    finally:
        staging.cleanup()


def test_spec_carries_source_provenance_like_sdk_replay(tmp_path):
    run, metadata, run_dir, _, _ = source_run(tmp_path)
    metadata["url"] = "https://src.example.com/team/project/runs/source"
    metadata["created_at"] = 1718000000.0
    keys_info = keys_info_for(ROWS)
    probe, _ = probe_for(SourceKeysInfo(keys_info))
    staging = stage(run, run_dir, metadata, probe)
    try:
        assert finalize_native_snapshot(
            run, run_dir, metadata, {}, staging, include_internal=False
        )
    finally:
        staging.cleanup()
    spec = json.loads((run_dir / SPEC_FILE).read_text())
    assert spec["config"]["wandb_migrate_source_created_at"] == {"value": 1718000000.0}
    assert (
        spec["summary"]["wandb_migrate_source_project"]
        == "https://src.example.com/team/project/runs/source"
    )


def test_finalize_rejects_oversized_spec(tmp_path):
    # A spec that would exceed the importer's sidecar limit must be rejected
    # at export so the run falls back to SDK replay instead of failing.
    run, metadata, run_dir, _, _ = source_run(tmp_path)
    metadata["config"]["big"] = "x" * (3 * 1024 * 1024)
    run.rawconfig = dict(run.rawconfig, big="x" * (3 * 1024 * 1024))
    keys_info = keys_info_for(ROWS)
    probe, _ = probe_for(SourceKeysInfo(keys_info))
    staging = stage(run, run_dir, metadata, probe)
    try:
        assert staging.eligible, staging.eligibility
        assert not finalize_native_snapshot(
            run, run_dir, metadata, {}, staging, include_internal=False
        )
        assert staging.eligibility["reason"] == "snapshot_spec_too_large"
        assert not (run_dir / SPEC_FILE).exists()
    finally:
        staging.cleanup()
def test_finalize_native_snapshot_attributes_recheck_and_reference_staging(tmp_path):
    # The export-side reload/recheck and reference staging used to land in
    # the untimed "other" bucket; they now report their own phases.
    from collections import Counter

    from wandb_migrate import timing

    run, metadata, run_dir, _, _ = source_run(tmp_path)
    probe, _ = probe_for(SourceKeysInfo(keys_info_for(ROWS)))
    staging = stage(run, run_dir, metadata, probe)
    timer = {"seconds": Counter(), "calls": Counter()}
    token = timing._active.set(timer)
    try:
        assert finalize_native_snapshot(
            run, run_dir, metadata, {}, staging, include_internal=False
        )
    finally:
        timing._active.reset(token)
        staging.cleanup()

    assert timer["calls"]["native_snapshot_recheck"] == 1
    assert timer["calls"]["native_reference_staging"] == 1
    assert timer["seconds"]["native_snapshot_recheck"] > 0
    assert timer["seconds"]["native_reference_staging"] >= 0
