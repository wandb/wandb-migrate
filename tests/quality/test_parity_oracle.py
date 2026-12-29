"""Offline tests for the independent parity oracle (tests/live/parity.py).

The oracle decides "source and target are identical" in the live suite, so a
bug in it would be a false all-clear. These tests pin both directions: real
drift is reported, and only the documented by-design differences are not.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("parity", ROOT / "tests" / "live" / "parity.py")
parity = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(parity)


# --- fakes ------------------------------------------------------------------


class _Summary(SimpleNamespace):
    pass


def _run(run_id="r1", **overrides):
    fields = dict(
        id=run_id, name="n", notes="", group="g", job_type="train", tags=["a"], state="finished",
        config={"lr": 0.1, "_wandb": {"x": 1}},
        summary=_Summary(_json_dict={"loss": 0.5, "_runtime": 3}),
        rows=[{"_step": 0, "loss": 1.0, "_timestamp": 1.0}],
        events=[], files=[], used=[], logged=[],
    )
    fields.update(overrides)
    run = SimpleNamespace(**fields)
    run.scan_history = lambda page_size=1000: list(run.rows)
    run.history = lambda **_: list(run.events)
    files = list(fields["files"])
    run.files = lambda per_page=1000: files
    run.used_artifacts = lambda: list(run.used)
    run.logged_artifacts = lambda: list(run.logged)
    return run


class _Api:
    def __init__(self, runs=(), types=()):
        self._runs = {r.id: r for r in runs}
        self._types = list(types)

    def runs(self, path, per_page=200):
        return list(self._runs.values())

    def run(self, path):
        return self._runs[path.rsplit("/", 1)[1]]

    def artifact_types(self, project):
        return self._types


def _artifact(version, digest, aliases=(), atype="model", name="ckpt"):
    return SimpleNamespace(
        version=version, digest=digest, size=1, description=None, metadata={}, aliases=list(aliases),
        tags=[], type=atype, name=f"{name}:{version}",
        manifest=SimpleNamespace(entries={"w.txt": SimpleNamespace(digest=digest, size=1, ref=None)}),
    )


def _types(versions, atype="model"):
    collection = SimpleNamespace(name="ckpt", artifacts=lambda: list(versions))
    return [SimpleNamespace(name=atype, collections=lambda: [collection])]


def _no_logs(monkeypatch):
    monkeypatch.setattr(parity, "_logs", lambda run: [])


# --- runs -------------------------------------------------------------------


def test_identical_runs_report_no_diff(monkeypatch) -> None:
    _no_logs(monkeypatch)
    result = parity.compare_runs(_Api([_run()]), _Api([_run()]), "s/p", "t/p", None)
    assert not any(result.values()), result


def test_source_creation_date_is_required_and_preserved_across_migrations(monkeypatch):
    _no_logs(monkeypatch)
    field = "wandb_migrate_source_created_at"
    original = "2026-09-01T12:34:56.123456Z"
    intermediate = "2026-11-01T00:00:00Z"
    source = _run(created_at=original, config={"lr": 0.1})
    target = _run(created_at=intermediate, config={"lr": 0.1, field: original})

    def diffs():
        return parity.compare_runs(_Api([source]), _Api([target]), "s/p", "t/p", None)["runs"]

    assert not diffs()
    target.config.pop(field)
    assert diffs(), "missing source date must fail independently of bundle verification"
    target.config[field] = intermediate
    assert diffs(), "a target creation date is not the source date"
    target.config[field] = original
    source.config[field] = original
    source.created_at = intermediate
    assert not diffs(), "repeat migration must keep the original date"
    target.config[field] = intermediate
    assert diffs(), "an intermediate migration date must not replace the original"
    target.config[field] = original
    target.config["lr"] = 0.2
    assert diffs(), "allowing the provenance field must not hide other config drift"


def test_dropped_group_job_type_and_tags_are_reported(monkeypatch) -> None:
    # Field report: a subset of runs landed with group/job_type/tags missing.
    _no_logs(monkeypatch)
    target = _run(group=None, job_type=None, tags=[])
    diffs = parity.compare_runs(_Api([_run()]), _Api([target]), "s/p", "t/p", None)["runs"]
    assert {d.split(":")[0] for d in diffs} == {"run r1.group", "run r1.job_type", "run r1.tags"}


def test_state_flip_is_reported_but_crashed_is_allowed(monkeypatch) -> None:
    _no_logs(monkeypatch)
    flipped = parity.compare_runs(
        _Api([_run(state="failed")]), _Api([_run(state="finished")]), "s/p", "t/p", None
    )["runs"]
    assert flipped and "state" in flipped[0]
    crashed = parity.compare_runs(
        _Api([_run(state="crashed")]), _Api([_run(state="finished")]), "s/p", "t/p", None
    )["runs"]
    assert not crashed


def test_history_row_loss_is_reported_but_import_timestamps_are_not(monkeypatch) -> None:
    _no_logs(monkeypatch)
    source = _run(rows=[{"_step": 0, "loss": 1.0, "_timestamp": 1.0}, {"_step": 1, "loss": 0.5}])
    shadowed = _run(rows=[{"_step": 0, "loss": 1.0, "_timestamp": 99.0}])
    assert parity.compare_runs(_Api([source]), _Api([shadowed]), "s/p", "t/p", None)["history"]
    restamped = _run(rows=[{"_step": 0, "loss": 1.0, "_timestamp": 99.0}, {"_step": 1, "loss": 0.5}])
    assert not parity.compare_runs(_Api([source]), _Api([restamped]), "s/p", "t/p", None)["history"]


def test_history_null_placeholders_are_allowed_but_dropped_values_are_reported(monkeypatch) -> None:
    _no_logs(monkeypatch)
    parquet_source = _run(rows=[
        {"_step": 0, "loss": 1.0, "sample": None, "weights_hist": None},
        {"_step": 1, "loss": None, "sample": {"_type": "image-file", "sha256": "abc", "size": 10, "path": "media/images/a.png"}},
    ])
    live_target = _run(rows=[
        {"_step": 0, "loss": 1.0},
        {"_step": 1, "sample": {"_type": "image-file", "sha256": "abc", "size": 10, "path": "media/images/b.png"}},
    ])
    assert not parity.compare_runs(_Api([parquet_source]), _Api([live_target]), "s/p", "t/p", None)["history"]

    # A real value turned into None (or omitted) on the target must still fail.
    dropped_value = _run(rows=[
        {"_step": 0, "loss": None},
        {"_step": 1, "sample": {"_type": "image-file", "sha256": "abc", "size": 10, "path": "media/images/b.png"}},
    ])
    assert parity.compare_runs(_Api([parquet_source]), _Api([dropped_value]), "s/p", "t/p", None)["history"]


def test_missing_target_run_is_reported(monkeypatch) -> None:
    _no_logs(monkeypatch)
    result = parity.compare_runs(_Api([_run()]), _Api([]), "s/p", "t/p", None)
    assert "missing on target" in result["runs"][0]


def test_summary_histogram_trim_is_the_only_allowed_summary_difference() -> None:
    full = {"_type": "histogram", "bins": [0, 1], "values": [3]}
    assert not parity._summary_diff({"h": full}, {"h": {"_type": "histogram"}})
    assert parity._summary_diff({"h": full}, {"h": {"_type": "histogram", "bins": [0, 1], "values": [4]}})
    assert parity._summary_diff({"acc": 0.9}, {"acc": 0.8})
    assert not parity._summary_diff({"_runtime": 1}, {"_runtime": 2})


def test_media_compared_by_content_not_path() -> None:
    a = {"_type": "image-file", "sha256": "abc", "size": 10, "path": "media/images/x_1.png"}
    b = {"_type": "image-file", "sha256": "abc", "size": 10, "path": "media/images/y_9.png"}
    assert parity._norm(a) == parity._norm(b)
    assert parity._norm(a) != parity._norm({**b, "sha256": "def"})


# --- artifacts / lineage ----------------------------------------------------


def test_deleted_source_version_matches_renumbered_target_version() -> None:
    # PR #61: source v0, v2 must equal target v0, v1 (matched in order).
    source = _types([_artifact("v0", "d0"), _artifact("v2", "d2", aliases=["latest", "v2"])])
    target = _types([_artifact("v0", "d0"), _artifact("v1", "d2", aliases=["latest", "v1"])])
    assert not parity.compare_artifacts(_Api(types=source), _Api(types=target), "s/p", "t/p", None)["artifacts"]


def test_missing_or_changed_artifact_version_is_reported() -> None:
    source = _types([_artifact("v0", "d0"), _artifact("v1", "d1")])
    missing = _types([_artifact("v0", "d0")])
    changed = _types([_artifact("v0", "d0"), _artifact("v1", "dX")])
    assert parity.compare_artifacts(_Api(types=source), _Api(types=missing), "s/p", "t/p", None)["artifacts"]
    assert parity.compare_artifacts(_Api(types=source), _Api(types=changed), "s/p", "t/p", None)["artifacts"]


def test_dropped_alias_is_reported() -> None:
    source = _types([_artifact("v0", "d0", aliases=["best", "latest"])])
    target = _types([_artifact("v0", "d0", aliases=["latest"])])
    diffs = parity.compare_artifacts(_Api(types=source), _Api(types=target), "s/p", "t/p", None)["artifacts"]
    assert diffs and "aliases" in diffs[0]


def test_internal_artifact_types_are_ignored() -> None:
    source = _types([_artifact("v0", "d0", atype="wandb-history")], atype="wandb-history")
    assert not parity.compare_artifacts(_Api(types=source), _Api(), "s/p", "t/p", None)["artifacts"]


def test_lineage_reports_a_missing_target_run_instead_of_crashing() -> None:
    result = parity.compare_lineage(_Api([_run()]), _Api([]), "s/p", "t/p", None)
    assert "missing on target" in result["lineage"][0]


def test_lineage_edges_compare_by_content_and_report_a_lost_edge() -> None:
    edge = _artifact("v2", "d2")
    renumbered = _artifact("v1", "d2")
    same = parity.compare_lineage(
        _Api([_run(used=[edge])]), _Api([_run(used=[renumbered])]), "s/p", "t/p", None
    )
    assert not same["lineage"]
    lost = parity.compare_lineage(_Api([_run(used=[edge])]), _Api([_run()]), "s/p", "t/p", None)
    assert lost["lineage"] and "used_artifacts" in lost["lineage"][0]


# --- reports ----------------------------------------------------------------


def test_report_shape_abstracts_the_project_and_drops_ids() -> None:
    src = {"blocks": [{"type": "panel-grid", "id": "a1", "runSets": [{"project": {"entityName": "s", "name": "p"}}]}]}
    dst = {"blocks": [{"type": "panel-grid", "id": "zz", "runSets": [{"project": {"entityName": "t", "name": "q"}}]}]}
    assert parity._report_shape(src, "s/p") == parity._report_shape(dst, "t/q")
    lost = {"blocks": []}
    assert parity._report_shape(src, "s/p") != parity._report_shape(lost, "t/q")


def test_report_shape_entity_named_like_project_is_not_confused() -> None:
    src = {"blocks": [{"runSets": [{"project": {"entityName": "lab", "name": "lab"}}]}]}
    dst = {"blocks": [{"runSets": [{"project": {"entityName": "team", "name": "lab2"}}]}]}
    assert parity._report_shape(src, "lab/lab") == parity._report_shape(dst, "team/lab2")


def test_run_files_are_compared_and_regenerated_files_ignored(monkeypatch) -> None:
    _no_logs(monkeypatch)
    f = lambda name, md5: SimpleNamespace(name=name, md5=md5)  # noqa: E731
    source = _run(files=[f("code/a.py", "x"), f("config.yaml", "1")])
    same = _run(files=[f("code/a.py", "x"), f("config.yaml", "2")])
    changed = _run(files=[f("code/a.py", "y")])
    assert not parity.compare_runs(_Api([source]), _Api([same]), "s/p", "t/p", None)["run files"]
    assert parity.compare_runs(_Api([source]), _Api([changed]), "s/p", "t/p", None)["run files"]


def test_extra_target_run_is_reported(monkeypatch) -> None:
    _no_logs(monkeypatch)
    result = parity.compare_runs(_Api([_run()]), _Api([_run(), _run("stray")]), "s/p", "t/p", None)
    assert any("stray" in d and "not on source" in d for d in result["runs"])


def test_allowlist_is_explicit() -> None:
    # Every by-design difference must be named; an empty or missing reason
    # would make a silent tolerance.
    assert parity.ALLOWED and all(reason.strip() for reason in parity.ALLOWED.values())


def test_injected_provenance_key_is_allowed_only_on_the_target() -> None:
    assert not parity._summary_diff({"loss": 1}, {"loss": 1, "wandb_migrate_source_project": "u"})
    original = {"loss": 1, "wandb_migrate_source_project": "original"}
    assert not parity._summary_diff(original, dict(original))
    assert parity._summary_diff(original, {**original, "wandb_migrate_source_project": "intermediate"})
    assert parity._summary_diff(original, {"loss": 1})
    # A user key of the same shape that went MISSING is still a diff.
    assert parity._summary_diff({"loss": 1, "other": 2}, {"loss": 1})


def test_rebuilt_table_bytes_are_not_a_diff_but_image_bytes_are() -> None:
    table = {"_type": "table-file", "sha256": "a", "size": 1, "ncols": 2, "nrows": 3}
    assert parity._norm(table) == parity._norm({**table, "sha256": "b", "size": 9})
    assert parity._norm({**table, "nrows": 3}) != parity._norm({**table, "nrows": 4})
    image = {"_type": "image-file", "sha256": "a", "size": 1}
    assert parity._norm(image) != parity._norm({**image, "sha256": "b"})


def test_report_shape_handles_separate_entity_and_project_keys() -> None:
    src = {"blocks": [{"runSets": [{"project": {"entityName": "se", "name": "sp"}}]}]}
    dst = {"blocks": [{"runSets": [{"project": {"entityName": "te", "name": "tp"}}]}]}
    assert parity._report_shape(src, "se/sp") == parity._report_shape(dst, "te/tp")
    # A runset left pointing at the SOURCE project is a real diff.
    stale = {"blocks": [{"runSets": [{"project": {"entityName": "se", "name": "sp"}}]}]}
    assert parity._report_shape(src, "se/sp") != parity._report_shape(stale, "te/tp")


def test_sdk_bookkeeping_and_artifact_manifest_files_are_allowed(monkeypatch) -> None:
    # Seen live: _wandb.runtime (importer's runtime) and artifact/<id>/
    # wandb_manifest.json run files (regenerated ids) differ by design.
    assert not parity._summary_diff({"_wandb.runtime": 6, "loss": 1}, {"_wandb.runtime": 0, "loss": 1})
    assert parity._summary_diff({"loss": 1}, {"loss": 2})
    _no_logs(monkeypatch)
    f = lambda name, md5: SimpleNamespace(name=name, md5=md5)  # noqa: E731
    source = _run(files=[f("code/a.py", "x"), f("artifact/32644/wandb_manifest.json", "m1")])
    target = _run(files=[f("code/a.py", "x"), f("artifact/99/wandb_manifest.json", "m2")])
    assert not parity.compare_runs(_Api([source]), _Api([target]), "s/p", "t/p", None)["run files"]


# --- source-capped table nrows tolerance (run-table-artifact-row-limit) -------


def _table_placeholder(nrows, ref):
    return {
        "_type": "table-file",
        "ncols": 2,
        "nrows": nrows,
        "path": "media/table/t.table.json",
        "artifact_path": ref,
    }


def _fake_table_data(monkeypatch, data_by_ref):
    monkeypatch.setattr(parity, "_table_data", lambda api, ref, cache: data_by_ref.get(ref))


def test_source_capped_table_nrows_is_not_a_diff(monkeypatch) -> None:
    # Source logged 1000 rows, stored 50 (constant patched to 50): the stored
    # rows are what both sides hold; nrows 1000 vs 50 is by-design.
    _no_logs(monkeypatch)
    monkeypatch.setattr(parity, "SDK_DEFAULT_TABLE_ARTIFACT_ROWS", 50)
    s_ref, t_ref = "wandb-client-artifact://s1/t", "wandb-client-artifact://t1/t"
    rows = [[i, f"r{i}"] for i in range(50)]
    _fake_table_data(monkeypatch, {s_ref: rows, t_ref: rows})
    source = _run(
        summary=_Summary(_json_dict={"t": _table_placeholder(1000, s_ref)}),
        rows=[{"_step": 0, "t": _table_placeholder(1000, s_ref)}],
    )
    target = _run(
        summary=_Summary(_json_dict={"t": _table_placeholder(50, t_ref)}),
        rows=[{"_step": 0, "t": _table_placeholder(50, t_ref)}],
    )
    result = parity.compare_runs(_Api([source]), _Api([target]), "s/p", "t/p", None)
    assert not any(result.values()), result


def test_truncated_target_table_is_reported_even_when_source_capped(monkeypatch) -> None:
    # Same capped source, but the target stored only 40 of the 50 rows: the
    # tolerance rewrites nrows, never the row data.
    _no_logs(monkeypatch)
    monkeypatch.setattr(parity, "SDK_DEFAULT_TABLE_ARTIFACT_ROWS", 50)
    s_ref, t_ref = "wandb-client-artifact://s1/t", "wandb-client-artifact://t1/t"
    src_rows = [[i, f"r{i}"] for i in range(50)]
    tgt_rows = src_rows[:40]
    _fake_table_data(monkeypatch, {s_ref: src_rows, t_ref: tgt_rows})
    source = _run(summary=_Summary(_json_dict={"t": _table_placeholder(1000, s_ref)}))
    target = _run(summary=_Summary(_json_dict={"t": _table_placeholder(40, t_ref)}))
    result = parity.compare_runs(_Api([source]), _Api([target]), "s/p", "t/p", None)
    assert any("table data differs" in d for d in result["history"]), result


def test_incremental_table_nrows_is_not_source_capped(monkeypatch) -> None:
    # A later increment's placeholder nrows is cumulative while its artifact
    # stores only that increment's rows; the cap tolerance must not rewrite it
    # or a complete large delta would be excused as truncation.
    _no_logs(monkeypatch)
    monkeypatch.setattr(parity, "SDK_DEFAULT_TABLE_ARTIFACT_ROWS", 50)
    s_ref, t_ref = "wandb-client-artifact://s1/t", "wandb-client-artifact://t1/t"
    rows = [[i, f"r{i}"] for i in range(50)]
    _fake_table_data(monkeypatch, {s_ref: rows, t_ref: rows})
    incremental = {
        "_type": "incremental-table-file",
        "ncols": 2,
        "nrows": 1000,
        "path": "media/table/t.table.json",
        "artifact_path": s_ref,
    }
    source = _run(summary=_Summary(_json_dict={"t": incremental}))
    target = _run(
        summary=_Summary(
            _json_dict={"t": {**incremental, "nrows": 50, "artifact_path": t_ref}}
        )
    )
    result = parity.compare_runs(_Api([source]), _Api([target]), "s/p", "t/p", None)
    assert any("summary['t']" in d for d in result["runs"]), result


def test_sub_cap_source_artifact_keeps_nrows_a_diff(monkeypatch) -> None:
    # Source artifact stored only 40 rows (< the 50 cap) with nrows 1000: that
    # gap is not the SDK cap's doing, so the nrows mismatch stays a diff.
    _no_logs(monkeypatch)
    monkeypatch.setattr(parity, "SDK_DEFAULT_TABLE_ARTIFACT_ROWS", 50)
    s_ref, t_ref = "wandb-client-artifact://s1/t", "wandb-client-artifact://t1/t"
    rows = [[i, f"r{i}"] for i in range(40)]
    _fake_table_data(monkeypatch, {s_ref: rows, t_ref: rows})
    source = _run(summary=_Summary(_json_dict={"t": _table_placeholder(1000, s_ref)}))
    target = _run(summary=_Summary(_json_dict={"t": _table_placeholder(40, t_ref)}))
    result = parity.compare_runs(_Api([source]), _Api([target]), "s/p", "t/p", None)
    assert any("summary['t']" in d for d in result["runs"]), result


def test_longer_source_run_file_copy_is_the_expected_count(monkeypatch) -> None:
    # Source artifact stored 50 rows (cap 50) but its run-file copy kept 250:
    # the importer stages the run-file copy, so the oracle expects 250 on the
    # target — not the artifact's 50.
    _no_logs(monkeypatch)
    monkeypatch.setattr(parity, "SDK_DEFAULT_TABLE_ARTIFACT_ROWS", 50)
    s_ref, t_ref = "wandb-client-artifact://s1/t", "wandb-client-artifact://t1/t"
    s_art = [[i, f"a{i}"] for i in range(50)]
    run_file = [[i, f"r{i}"] for i in range(250)]
    _fake_table_data(monkeypatch, {s_ref: s_art, t_ref: run_file})
    monkeypatch.setattr(
        parity, "_run_file_table_data", lambda run, path, cache: run_file
    )
    source = _run(
        summary=_Summary(_json_dict={"t": _table_placeholder(1000, s_ref)}),
        rows=[{"_step": 0, "t": _table_placeholder(1000, s_ref)}],
    )
    target = _run(
        summary=_Summary(_json_dict={"t": _table_placeholder(250, t_ref)}),
        rows=[{"_step": 0, "t": _table_placeholder(250, t_ref)}],
    )
    result = parity.compare_runs(_Api([source]), _Api([target]), "s/p", "t/p", None)
    assert not any(result.values()), result


def test_media_table_longer_run_file_keeps_logged_expectation(monkeypatch) -> None:
    # Source media table: artifact stored 50 rows (cap 50) but the run file
    # kept 250 with class-name strings for cells. The importer stages the
    # artifact AND records no rows (the run file's extra rows were dropped),
    # so the oracle must keep expecting the logged nrows AND the artifact
    # data — the run file must not become the truth on either axis.
    _no_logs(monkeypatch)
    monkeypatch.setattr(parity, "SDK_DEFAULT_TABLE_ARTIFACT_ROWS", 50)
    s_ref, t_ref = "wandb-client-artifact://s1/t", "wandb-client-artifact://t1/t"
    s_art = [[i, {"_type": "image-file", "path": "media/images/x.png"}] for i in range(50)]
    run_file = [[i, "Image"] for i in range(250)]
    _fake_table_data(monkeypatch, {s_ref: s_art, t_ref: s_art})
    monkeypatch.setattr(
        parity, "_run_file_table_data", lambda run, path, cache: run_file
    )
    monkeypatch.setattr(
        parity, "_table_artifact_traits", lambda api, ref, cache: (True, False)
    )
    source = _run(
        summary=_Summary(_json_dict={"t": _table_placeholder(1000, s_ref)}),
        rows=[{"_step": 0, "t": _table_placeholder(1000, s_ref)}],
    )
    target = _run(
        summary=_Summary(_json_dict={"t": _table_placeholder(50, t_ref)}),
        rows=[{"_step": 0, "t": _table_placeholder(50, t_ref)}],
    )
    result = parity.compare_runs(_Api([source]), _Api([target]), "s/p", "t/p", None)
    assert any("summary['t']" in d for d in result["runs"]), result
    assert not any("table data differs" in d for d in result["history"]), result


def test_serialized_table_artifact_is_expected_with_logged_nrows(monkeypatch) -> None:
    # A longer run-file copy still prevents a count waiver, even though
    # serialized arrays in the shorter artifact can now be restored.
    _no_logs(monkeypatch)
    monkeypatch.setattr(parity, "SDK_DEFAULT_TABLE_ARTIFACT_ROWS", 50)
    s_ref, t_ref = "wandb-client-artifact://s1/t", "wandb-client-artifact://t1/t"
    s_art = [[i, None] for i in range(50)]
    run_file = [[i, [[1, 2], [3, 4]]] for i in range(250)]
    _fake_table_data(monkeypatch, {s_ref: s_art, t_ref: s_art})
    monkeypatch.setattr(
        parity, "_run_file_table_data", lambda run, path, cache: run_file
    )
    monkeypatch.setattr(
        parity, "_table_artifact_traits", lambda api, ref, cache: (True, True)
    )
    source = _run(
        summary=_Summary(_json_dict={"t": _table_placeholder(1000, s_ref)}),
        rows=[{"_step": 0, "t": _table_placeholder(1000, s_ref)}],
    )
    target = _run(
        summary=_Summary(_json_dict={"t": _table_placeholder(50, t_ref)}),
        rows=[{"_step": 0, "t": _table_placeholder(50, t_ref)}],
    )
    result = parity.compare_runs(_Api([source]), _Api([target]), "s/p", "t/p", None)
    assert any("summary['t']" in d for d in result["runs"]), result
    assert not any("table data differs" in d for d in result["history"]), result


def test_artifact_traits_read_the_manifest_not_a_download(monkeypatch) -> None:
    # Traits must come from manifest paths: a shared download dir can hold
    # stale files from another version. Here download() would fail outright —
    # the manifest alone must be enough.
    monkeypatch.setattr(parity, "_table_ref_target", lambda api, ref: "e/p/t:v0")
    fake = SimpleNamespace(
        manifest=SimpleNamespace(
            entries={"t.table.json": object(), "media/images/x.png": object()}
        ),
        download=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no download")),
    )
    api = SimpleNamespace(artifact=lambda name: fake)
    assert parity._table_artifact_traits(api, "wandb-client-artifact://c/t", {}) == (
        True,
        False,
    )


@pytest.mark.parametrize('damage', [None, 'changed', 'nulls', 'missing_on_both'])
def test_oracle_decodes_real_sdk_arrays(tmp_path, monkeypatch, damage):
    import numpy as np
    import wandb

    def artifact(name, values):
        table = wandb.Table(columns=['i', 'array'], data=values)
        art = wandb.Artifact(name, type='run_table')
        payload = table.to_json(art)
        root = tmp_path / name
        root.mkdir()
        (root / 't.table.json').write_text(json.dumps(payload))
        entries = {name: entry.local_path for name, entry in art.manifest.entries.items()}
        def get_entry(name):
            if damage == 'missing_on_both':
                raise FileNotFoundError('array sidecar missing')
            return SimpleNamespace(download=lambda: entries[name])
        return SimpleNamespace(download=lambda: str(root), get_entry=get_entry)

    source = [[0, np.array([[1, 2], [3, 4]])]]
    target = [[0, None]] if damage == 'nulls' else [[0, np.array([[1, 2], [3, 4]])]]
    if damage == 'changed':
        target[0][1][0][0] = 999
    src = artifact('source', source)
    dst = artifact('target', target)
    monkeypatch.setattr(parity, '_table_ref_target', lambda api, ref: ref)
    s_ref, t_ref = 'wandb-client-artifact://s/t.table.json', 'wandb-client-artifact://t/t.table.json'
    def rows(ref):
        return [{'t': _table_placeholder(1, ref)}]
    diffs = parity._table_diffs(rows(s_ref), rows(t_ref),
                               SimpleNamespace(artifact=lambda ref: src),
                               SimpleNamespace(artifact=lambda ref: dst), 'history')
    assert bool(diffs) == (damage is not None), diffs
