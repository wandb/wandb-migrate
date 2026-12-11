"""Guards for whole CLASSES of bugs, across every component.

Each guard here generalizes a bug that already reached a customer or an
audit, so the same mistake is caught in ANY module — including ones written
later — not just at the site that was fixed. The catalog of past bugs and the
guard that now covers each lives in docs/bug-catalog.md.

Guards scan the source statically (fast, no server). Where a class already
has sites in the code, today's sites are frozen in
tests/quality/bug_class_baseline.json: that list may only SHRINK. A new site fails
the test until it is fixed or reviewed into the baseline with a reason.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "wandb_migrate"
BASELINE = json.loads((ROOT / "tests" / "quality" / "bug_class_baseline.json").read_text())


@pytest.mark.parametrize("consumer", ["prune", "partition-resume"])
@pytest.mark.parametrize("contract", ["unversioned", "previous-version"])
def test_run_proof_consumers_reject_old_verification_contracts(
    tmp_path, monkeypatch, consumer, contract
):
    """Unchanged data cannot make an older set of checks authorize skip/delete."""
    import hashlib
    from types import SimpleNamespace

    import wandb_migrate.runs as runs
    from wandb_migrate.cli import main
    from wandb_migrate.migrate import MigrateOptions, _partition_already_verified
    from wandb_migrate.models import CloneSpec, ProjectRef

    source, target = ProjectRef.parse("s/p"), ProjectRef.parse("t/p")
    spec = CloneSpec.default(source=source, target=target)
    (tmp_path / "clone_spec.json").write_text(spec.model_dump_json())
    run_dir = tmp_path / "runs/r1"
    run_dir.mkdir(parents=True)
    metadata = dict(name="run", state="finished", tags=[], group=None,
                    job_type=None, config={}, summary={}, created_at=None)
    (run_dir / "metadata.json").write_text(json.dumps(metadata))
    history = [{"_step": 0, "loss": 1}]
    history_path = run_dir / "history.jsonl"
    history_path.write_text(json.dumps(history[0]) + "\n")
    record = {"id": "r1", "bundle_path": "runs/r1", "history_rows": 1}
    (tmp_path / "runs/index.jsonl").write_text(json.dumps(record) + "\n")
    target_run = SimpleNamespace(**metadata, summary_metrics={},
                                scan_history=lambda **kwargs: iter(history))
    verifier = runs.RunParityVerifier(api=SimpleNamespace(run=lambda path: target_run))
    old_path = tmp_path / "old-report.json"
    report = verifier.verify(bundle_root=tmp_path, out=old_path, run_ids=("r1",))
    assert report["summary"]["ok"] is True
    if contract == "unversioned":
        # The exact proof format used before source-date verification existed.
        old_payload = {"record": record, "target_id": "r1", "mapping_entry": None}
        report["runs"][0]["verification_input_sha256"] = hashlib.sha256(
            json.dumps(old_payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        old_path.write_text(json.dumps(report))
    else:
        monkeypatch.setattr(runs, "RUN_VERIFICATION_CONTRACT_VERSION",
                            getattr(runs, "RUN_VERIFICATION_CONTRACT_VERSION", 0) + 1,
                            raising=False)

    partition = tmp_path / "partition_001.txt"
    partition.write_text("r1\n")
    options = MigrateOptions(source=source.path, target=target.path, bundle=tmp_path)

    def accepts(path):
        if consumer == "partition-resume":
            return _partition_already_verified(options, partition, path)
        return main(["prune-runs", str(tmp_path), "--run-id", "r1",
                     "--verification-report", str(path)]) == 0

    assert accepts(old_path) is False
    assert history_path.read_text() == json.dumps(history[0]) + "\n"
    fresh_path = tmp_path / "fresh-report.json"
    assert verifier.verify(bundle_root=tmp_path, out=fresh_path,
                           run_ids=("r1",))["summary"]["ok"] is True
    assert accepts(fresh_path) is True
    assert history_path.exists() is (consumer == "partition-resume")
    assert (run_dir / "metadata.json").exists()


@pytest.mark.parametrize("other_mismatch", ["config differs", "history differs", "summary differs"])
def test_metadata_only_repair_exception_keeps_other_failures(tmp_path, other_mismatch):
    """A non-destructive exception must be per-run and require no other mismatch."""
    import shlex

    from wandb_migrate.migrate import MigrateOptions, _repair_verify_runs

    missing = "config.wandb_migrate_source_created_at missing"
    repair = _repair_verify_runs(
        MigrateOptions(source="s/p", target="t/p", bundle=tmp_path), None,
        failed_ids=("metadata-only", "also-data"),
        run_results=[
            {"id": "metadata-only", "ok": False, "mismatches": [missing]},
            {"id": "also-data", "ok": False, "mismatches": [missing, other_mismatch]},
        ],
    )
    (command,) = re.findall(r"`(uv run wandb-migrate import-runs[^`]+)`", repair)
    args = shlex.split(command)
    assert [arg for arg in args if arg.startswith("--run-id=")] == ["--run-id=also-data"]
@pytest.mark.parametrize("field,value", [("size", 0), ("md5", None), ("md5", "different")])
def test_native_file_verifier_checks_each_reference_independently(tmp_path, field, value):
    """Equal history cells and one intact file must not hide another file's missing metadata."""
    from types import SimpleNamespace

    from wandb_migrate.native_history_references import verify_native_run_files

    paths = ["media/images/first.png", "media/audio/second.wav"]
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"references": {"files": [
        {"path": path, "size": 4, "md5": "8d777f385d3dfec8815d20f7496026dc"}
        for path in paths
    ]}}))
    files = [SimpleNamespace(name=path, size=4, md5="jXd/OF09/siBXSD3SWAm3A==") for path in paths]
    run = SimpleNamespace(files=lambda: iter(files))
    assert verify_native_run_files(spec, run) == []
    setattr(files[1], field, value)
    differences = verify_native_run_files(spec, run)
    assert differences and all(paths[1] in message for message in differences)




@pytest.mark.parametrize("changed", ["missing", "value", "duplicate", "timestamp"])
def test_event_parity_does_not_hide_measurement_drift(changed):
    from wandb_migrate.runs import _event_points

    expected = [{"_timestamp": 1, "cpu": 0}, {"_timestamp": 2, "gpu": 5}]
    padded = [{"_timestamp": 1, "cpu": 0, "gpu": None},
              {"_timestamp": 2, "cpu": None, "gpu": 5}]
    assert _event_points(expected) == _event_points(padded)
    if changed == "missing":
        padded[1].pop("gpu")
    elif changed == "value":
        padded[1]["gpu"] = 6
    elif changed == "duplicate":
        padded.append(dict(padded[1]))
    else:
        padded[1]["_timestamp"] = 3
    assert _event_points(expected) != _event_points(padded)

def _modules():
    for path in sorted(SRC.glob("*.py")):
        yield path.name, ast.parse(path.read_text())


def _scoped_nodes(tree):
    """Yield (qualified function name, node) with each node credited to its
    INNERMOST enclosing function, so a nested helper's handler is never
    counted against (or hidden inside) its parent, and same-named methods of
    different classes stay distinct (``Class.method``)."""

    def visit(node, scope):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                yield from visit(child, [*scope, child.name])
                if not isinstance(child, ast.ClassDef):
                    continue
            else:
                if scope:
                    yield ".".join(scope), child
                yield from visit(child, scope)

    yield from visit(tree, [])


def _functions(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node


def _ratchet(found, key: str, what: str) -> None:
    """``found`` is a set of sites or a {site: count} map; either may only shrink."""
    known = BASELINE[key]
    if isinstance(found, dict):
        grew = sorted(k for k, v in found.items() if v > known.get(k, 0))
        fixed = sorted(k for k, v in known.items() if found.get(k, 0) < v)
    else:
        grew, fixed = sorted(set(found) - set(known)), sorted(set(known) - set(found))
    assert not grew, (
        f"new {what}: {grew}. Fix it — adding a site to {key} in "
        "tests/quality/bug_class_baseline.json is a ratchet violation."
    )
    assert not fixed, (
        f"{fixed}: fewer {what} than recorded — lower {key} in "
        "tests/quality/bug_class_baseline.json so the fix stays fixed."
    )


# --- Class: swallowed exception -> silent data loss ---------------------------
# Learned from: sweep config read error stored as {} and verified {} == {};
# lineage listing error returned [] and verify passed; media rebuild exception
# re-logged a dead placeholder that verify accepted (gap audit 2026-10-15).


def _broad(handler: ast.ExceptHandler) -> bool:
    names = []
    if handler.type is None:
        return True
    for node in ast.walk(handler.type):
        if isinstance(node, ast.Name):
            names.append(node.id)
    return bool({"Exception", "BaseException"} & set(names))


def _swallowing_handlers() -> dict[str, int]:
    """{module:Qualified.func: number of broad handlers that never re-raise}."""
    counts: dict[str, int] = {}
    for name, tree in _modules():
        for scope, node in _scoped_nodes(tree):
            if isinstance(node, ast.ExceptHandler) and _broad(node):
                reraises = any(isinstance(n, ast.Raise) for n in ast.walk(node))
                if not reraises:
                    key = f"{name}:{scope}"
                    counts[key] = counts.get(key, 0) + 1
    return counts


def test_no_new_broad_except_that_swallows_the_error() -> None:
    """A broad ``except`` that does not re-raise must record the failure where
    verify or the operator will see it (ledger, manifest error list, per-run
    errors), never just default a value."""
    _ratchet(_swallowing_handlers(), "swallowing_handlers", "broad except that swallows the error")


# --- Class: export records a failure that verify/audit never reads -----------
# Learned from: --skip-errors artifacts vanished from verify and audit;
# manifest.failed_runs invisible to verify-runs; console-log export errors
# deleted the file and verify skipped the run (gap audit 2026-10-15).

VERIFY_SIDE = ("verify.py", "audit.py")
VERIFY_FUNCTION = re.compile(r"^_?verify|^check|Verifier|_blockers")


def _failure_keys_written() -> set[str]:
    keys = set()
    for name, tree in _modules():
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Subscript)
                and isinstance(node.ctx, ast.Store)
                and isinstance(node.slice, ast.Constant)
                and isinstance(node.slice.value, str)
                and re.search(r"fail|error", node.slice.value)
            ):
                keys.add(node.slice.value)
    return keys


def _keys_read_by_verify() -> set[str]:
    read = set()
    for name, tree in _modules():
        for func in _functions(tree):
            if name not in VERIFY_SIDE and not VERIFY_FUNCTION.search(func.name):
                continue
            for node in ast.walk(func):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    read.add(node.value)
    return read


def test_every_failure_export_records_is_consumed_by_verify_or_audit() -> None:
    unread = {key for key in _failure_keys_written() if key not in _keys_read_by_verify()}
    _ratchet(unread, "failure_keys_not_read_by_verify", "failure record that verify/audit never reads")


# --- Class: unpaginated GraphQL connection -> silent truncation ---------------
# Learned from: registry queries first:100/200/500 with no cursor dropped
# memberships beyond the page and verify passed (gap audit 2026-10-15).


def _unpaginated_queries() -> set[str]:
    found = set()
    for name, tree in _modules():
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for field in re.findall(r"(\w+)\(\s*first:\s*\d+", node.value):
                    if "pageInfo" not in node.value or "after" not in node.value:
                        found.add(f"{name}:{field}")
    return found


def test_no_new_graphql_connection_without_pagination() -> None:
    _ratchet(_unpaginated_queries(), "unpaginated_graphql", "GraphQL connection read with first:N and no cursor")


# --- Class: command reports success while items failed -----------------------
# Learned from: import-artifacts exited 0 with 130 versions failed (#61);
# import-registry exited 0 on failed memberships (a365a0d).

CLI = SRC / "cli.py"


def _handlers_that_cannot_fail() -> set[str]:
    tree = ast.parse(CLI.read_text())
    returns_by_handler: dict[str, list[ast.Return]] = {}
    for scope, node in _scoped_nodes(tree):
        if scope.startswith("_handle_") and "." not in scope and isinstance(node, ast.Return):
            returns_by_handler.setdefault(scope, []).append(node)
    return {
        handler
        for handler, returns in returns_by_handler.items()
        if all(isinstance(r.value, ast.Constant) and r.value.value in (0, 2) for r in returns)
    }


def test_no_new_command_that_can_only_exit_zero() -> None:
    """Every command that does work must be able to exit nonzero when that
    work partly failed, so chained workflows and migrate stop at the gap."""
    _ratchet(_handlers_that_cannot_fail(), "handlers_that_cannot_fail", "command handler that can only exit 0/2")


# --- Class: verify tolerance that hides drift ---------------------------------
# Learned from: absolute round(v, 6) verified 1e-7 == 4e-7 AND failed float32
# noise on large values. Every tolerance must be tested in both directions.


@pytest.mark.parametrize(
    "a, b, equal",
    [
        ({"lr": 0.1}, {"lr": 0.1 + 1e-12}, True),  # serialization noise
        ({"lr": 0.1}, {"lr": 0.1001}, False),  # real drift
        ({"lr": 1e-7}, {"lr": 4e-7}, False),  # small values stay distinct
        ({"a": [1.0, 2.0]}, {"a": [1.0, 2.0, 3.0]}, False),  # shape change
        ({"a": 1}, {"a": "1"}, False),  # type change
        ({"a": 1.0}, {"b": 1.0}, False),  # key change
        # Tool-added metadata must not become an exemption from config parity.
        ({"wandb_migrate_source_created_at": "2020-01-01T00:00:00Z"}, {}, False),
        ({"wandb_migrate_source_created_at": "2020-01-01T00:00:00Z"},
         {"wandb_migrate_source_created_at": "2026-11-25T00:00:00Z"}, False),
    ],
)
def test_config_float_tolerance_in_both_directions(a, b, equal) -> None:
    from wandb_migrate.runs import _approx_equal_json

    assert _approx_equal_json(a, b) is equal


# --- Class: table rebuild that silently drops rows at the artifact cap -------
# Learned from: a source run_table artifact holding more than
# Table.MAX_ARTIFACT_ROWS re-logged under the default cap and lost rows while
# verify passed (prod gap analysis). Every Table built from bundled row data
# must go through _table_for_import, which raises the cap to fit.


def _table_constructions_with_data_outside_import_helper() -> set[str]:
    sites = set()
    for name, tree in _modules():
        for scope, node in _scoped_nodes(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "Table"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "wandb"
                and any(kw.arg == "data" for kw in node.keywords)
                and not scope.endswith("_table_for_import")
            ):
                sites.add(f"{name}:{scope}")
    return sites


def test_table_with_data_is_built_through_import_helper() -> None:
    """A ``wandb.Table(columns=..., data=...)`` outside ``_table_for_import``
    re-logs under the default artifact row cap and silently drops rows."""
    assert not _table_constructions_with_data_outside_import_helper(), (
        _table_constructions_with_data_outside_import_helper()
    )


@pytest.mark.parametrize("serialized", [False, True])
def test_equal_json_nulls_do_not_prove_serialized_table_parity(tmp_path, serialized):
    """Table content checks must distinguish real nulls from missing sidecars."""
    from wandb_migrate.media import _deep_compare_table_files

    payload = {"columns": ["array"], "data": [[None]]}
    if serialized:
        payload["column_types"] = {"params": {"type_map": {"array": {
            "wb_type": "ndarray", "params": {
                "serialization_path": {"path": "missing.npz", "key": "array"},
            },
        }}}}
    source, target = tmp_path / "source.json", tmp_path / "target.json"
    source.write_text(json.dumps(payload))
    target.write_text(json.dumps(payload))
    differences = _deep_compare_table_files("t", source, target)
    assert bool(differences) == serialized


@pytest.mark.parametrize("wrap", [lambda v: v, lambda v: [[v]], lambda v: {"a": [v]}])
@pytest.mark.parametrize("actual", [float("nan"), 0.0, "NaN", None])
def test_table_nan_tolerance_preserves_real_differences(wrap, actual):
    """Equal missing numeric values pass; finite, string and null replacements fail."""
    import math
    from wandb_migrate.media import _deep_compare_table_payloads

    expected = {"columns": ["value"], "data": [[wrap(float("nan"))]]}
    target = {"columns": ["value"], "data": [[wrap(actual)]]}
    differences = _deep_compare_table_payloads("t", expected, target)
    equal = isinstance(actual, float) and math.isnan(actual)
    assert bool(differences) == (not equal)
