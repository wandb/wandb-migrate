from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import pytest

from wandb_migrate.models import CloneSpec, ProductArea, ProjectRef
from wandb_migrate.sweeps import (
    SweepBundleExporter,
    SweepBundleImporter,
    SweepConnector,
    SweepExportOptions,
    SweepParityVerifier,
    _transient_mismatches_only,
)


SOURCE = "src/proj"
TARGET = "tgt/proj"


def _pressure_error(status_code: int = 503) -> RuntimeError:
    error = RuntimeError(f"HTTP {status_code}")
    error.response = SimpleNamespace(  # type: ignore[attr-defined]
        status_code=status_code, headers={"Retry-After": "2"}
    )
    return error


def test_find_sweep_does_not_treat_server_pressure_as_missing(monkeypatch) -> None:
    import wandb

    class PressuredApi:
        def sweep(self, path: str) -> None:
            raise _pressure_error()

    monkeypatch.setattr(wandb, "Api", PressuredApi)

    with pytest.raises(RuntimeError, match="HTTP 503"):
        SweepConnector().find_sweep(TARGET, "s1")


def _write_run_mapping(bundle: Path, runs: dict[str, Any]) -> None:
    """Write the shared run mapping (owned by runs.py) the way import-runs does."""
    path = bundle / "target" / "mapping.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"runs": runs}))


def _read_run_mapping(bundle: Path) -> dict[str, Any]:
    return json.loads((bundle / "target" / "mapping.json").read_text())["runs"]


def _sweep(
    sweep_id: str,
    *,
    state: str = "FINISHED",
    display_name: str | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": sweep_id,
        "obj_id": f"obj-src-{sweep_id}",
        "display_name": display_name,
        "config": config
        or {
            "method": "bayes",
            "metric": {"name": "loss", "goal": "minimize"},
            "parameters": {"lr": {"min": 0.001, "max": 0.1}},
        },
        "state": state,
        "expected_run_count": None,
        "created_at": "2026-07-01T00:00:00",
        "url": f"https://wandb.example/src/proj/sweeps/{sweep_id}",
    }


class FakeConnector:
    """In-memory stand-in for the W&B sweep APIs, mirroring server semantics.

    Serves source sweeps and run memberships, stores created target sweeps
    (with server-generated ids and PENDING initial state, like upsertSweep),
    and enforces the server rules that shape the importer: prior runs attach
    only at sweep creation and never set the run's sweepName (they live on a
    separate edge), existing runs cannot become native members, deleteSweeps
    with deleteRuns only removes native members, and only pending/running/
    paused sweeps can change state.
    """

    def __init__(
        self,
        source_sweeps: list[dict[str, Any]],
        source_memberships: dict[str, list[str]] | None = None,
        target_run_ids: list[str] | None = None,
        *,
        state_machine: bool = False,
    ) -> None:
        # state_machine mirrors servers that route upsertSweep state changes
        # through the sweep state machine: from PENDING a user request may
        # only cancel.
        self.state_machine = state_machine
        self.started: list[str] = []
        self._source = [copy.deepcopy(record) for record in source_sweeps]
        self._source_memberships = copy.deepcopy(source_memberships or {})
        self._targets: dict[str, dict[str, dict[str, Any]]] = {}
        # Native membership (run.sweepName) and prior-run edges are distinct
        # server concepts and are modeled separately.
        self._native: dict[str, dict[str, list[str]]] = {}
        self._prior: dict[str, dict[str, list[str]]] = {}
        self.target_runs: dict[str, set[str]] = {TARGET: set(target_run_ids or [])}
        self.create_count = 0
        self.create_prior_calls: list[list[str]] = []
        self.state_calls: list[tuple[str, str]] = []
        self.deleted_sweeps: list[str] = []
        self.deleted_runs: list[str] = []

    def iter_sweeps(self, project_path: str) -> Iterator[dict[str, Any]]:
        if project_path == SOURCE:
            yield from (copy.deepcopy(record) for record in self._source)
            return
        yield from (
            copy.deepcopy(record)
            for record in self._targets.get(project_path, {}).values()
        )

    def find_sweep(self, project_path: str, sweep_id: str) -> dict[str, Any] | None:
        record = self._targets.get(project_path, {}).get(sweep_id)
        return copy.deepcopy(record) if record else None

    def run_memberships(self, project_path: str) -> dict[str, list[str]]:
        if project_path == SOURCE:
            return copy.deepcopy(self._source_memberships)
        return copy.deepcopy(self._native.get(project_path, {}))

    def existing_run_ids(self, project_path: str, run_ids: list[str]) -> set[str]:
        return set(run_ids) & self.target_runs.get(project_path, set())

    def prior_run_ids(self, project_path: str, sweep_id: str) -> list[str]:
        return sorted(self._prior.get(project_path, {}).get(sweep_id, []))

    def create_sweep(
        self,
        *,
        target_path: str,
        config: dict[str, Any],
        display_name: str | None,
        prior_run_ids: list[str],
    ) -> str:
        assert set(prior_run_ids) <= self.target_runs.get(target_path, set()), (
            "prior runs must already exist in the target project"
        )
        self.create_count += 1
        self.create_prior_calls.append(list(prior_run_ids))
        sweep_id = f"tsw-{self.create_count}"
        self._targets.setdefault(target_path, {})[sweep_id] = {
            "id": sweep_id,
            "obj_id": f"obj-{sweep_id}",
            "display_name": display_name,
            "config": copy.deepcopy(config),
            "state": "PENDING",
            "expected_run_count": None,
            "created_at": "2026-07-22T00:00:00",
            "url": f"https://wandb.example/{target_path}/sweeps/{sweep_id}",
        }
        self._native.setdefault(target_path, {})[sweep_id] = []
        self._prior.setdefault(target_path, {})[sweep_id] = list(prior_run_ids)
        return sweep_id

    def delete_sweep(self, *, target_path: str, sweep_obj_id: str) -> None:
        sweep_id = next(
            record["id"]
            for record in self._targets.get(target_path, {}).values()
            if record["obj_id"] == sweep_obj_id
        )
        self.deleted_sweeps.append(sweep_id)
        # deleteRuns=true removes native members only (matched by sweepName).
        for run_id in self._native.get(target_path, {}).pop(sweep_id, []):
            self.target_runs[target_path].discard(run_id)
        self._prior.get(target_path, {}).pop(sweep_id, None)
        del self._targets[target_path][sweep_id]

    def delete_run(self, project_path: str, run_id: str) -> None:
        self.deleted_runs.append(run_id)
        self.target_runs.get(project_path, set()).discard(run_id)
        for members in self._prior.get(project_path, {}).values():
            if run_id in members:
                members.remove(run_id)
        for members in self._native.get(project_path, {}).values():
            if run_id in members:
                members.remove(run_id)

    def set_sweep_state(self, *, target_path: str, sweep_id: str, state: str) -> None:
        self.state_calls.append((sweep_id, state))
        record = self._targets[target_path][sweep_id]
        current = record["state"]
        # The SDK's own checks in wandb.apis.public.sweeps._set_sweep_state.
        if state == "PAUSED" and current not in ("PAUSED", "RUNNING"):
            raise Exception(f"Cannot pause {current.lower()} sweep.")
        if state != "RUNNING" and current not in ("RUNNING", "PAUSED", "PENDING"):
            raise Exception(f"Sweep already {current.lower()}.")
        if self.state_machine and current == "PENDING" and state != "CANCELED":
            raise Exception(
                f"cannot change sweep {sweep_id} from PENDING to {state}: "
                "PENDING sweeps cannot be stopped"
            )
        record["state"] = state

    def start_sweep(self, *, target_path: str, sweep_id: str) -> None:
        """createAgent: starts a PENDING sweep on every server version."""
        self.started.append(sweep_id)
        record = self._targets[target_path][sweep_id]
        if record["state"] == "PENDING":
            record["state"] = "RUNNING"
        if record["state"] not in ("RUNNING", "PAUSED"):
            raise Exception(f"Sweep {sweep_id} is not running")

    def simulate_run_import(self, bundle: Path, target_path: str = TARGET) -> None:
        """Mimic a real `import-runs`: bundle members become native members."""
        mapping = json.loads(
            (bundle / "target" / "sweep_mapping.json").read_text()
        )["sweeps"]
        for record in _read_index(bundle):
            entry = mapping.get(record["id"]) or {}
            target_id = entry.get("target_id")
            for run_id in record["run_ids"]:
                if run_id in self.target_runs.setdefault(target_path, set()):
                    continue  # resumed runs cannot change sweep membership
                self.target_runs[target_path].add(run_id)
                if entry.get("applied") and target_id:
                    members = self._native.setdefault(target_path, {}).setdefault(
                        target_id, []
                    )
                    members.append(run_id)


def _spec() -> CloneSpec:
    return CloneSpec.default(
        source=ProjectRef.parse(SOURCE),
        target=ProjectRef.parse(TARGET),
        areas=[ProductArea.SWEEPS],
    )


def _read_index(bundle: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in (bundle / "sweeps" / "index.jsonl").read_text().strip().splitlines()
    ]


def test_export_writes_index_with_membership_and_manifest(tmp_path: Path) -> None:
    connector = FakeConnector(
        [_sweep("sw1"), _sweep("sw2", state="RUNNING")],
        source_memberships={"sw1": ["r2", "r1"], "sw2": ["r3"]},
    )
    bundle = SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)

    records = _read_index(bundle)
    assert [record["id"] for record in records] == ["sw1", "sw2"]
    assert records[0]["run_ids"] == ["r1", "r2"]  # sorted
    assert records[1]["run_ids"] == ["r3"]
    assert records[0]["config"]["method"] == "bayes"

    manifest = json.loads((bundle / "manifest.json").read_text())
    assert manifest["surface"] == "sweeps"
    assert manifest["sweeps_exported"] == 2


def test_export_merges_into_existing_bundle_manifest(tmp_path: Path) -> None:
    (tmp_path / "manifest.json").write_text(
        json.dumps({"surface": "runs", "runs_exported": 7})
    )
    connector = FakeConnector([_sweep("sw1")], source_memberships={"sw1": ["r1"]})
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["surface"] == "runs+sweeps"
    assert manifest["runs_exported"] == 7
    assert manifest["sweeps_exported"] == 1


def test_export_sweep_id_selection_and_limit(tmp_path: Path) -> None:
    connector = FakeConnector([_sweep("sw1"), _sweep("sw2"), _sweep("sw3")])
    SweepBundleExporter(connector=connector).export(
        spec=_spec(),
        bundle_root=tmp_path,
        options=SweepExportOptions(sweep_ids=("sw2", "sw3"), sweep_limit=1),
    )

    assert [record["id"] for record in _read_index(tmp_path)] == ["sw2"]


def test_dry_run_import_writes_mapping_without_creates(tmp_path: Path) -> None:
    connector = FakeConnector([_sweep("sw1")], source_memberships={"sw1": ["r1"]})
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)

    mapping_path = SweepBundleImporter(connector=connector).import_bundle(bundle_root=tmp_path, apply=False)

    assert connector.create_count == 0
    mapping = json.loads(mapping_path.read_text())
    assert mapping["sweeps"]["sw1"]["applied"] is False
    assert mapping["sweeps"]["sw1"]["status"] == "dry-run"
    assert mapping["sweeps"]["sw1"]["target_id"] is None


def test_import_apply_native_flow_creates_sweep_then_finalizes_state(tmp_path: Path) -> None:
    # Recommended order: import-sweeps (create) -> import (native runs) ->
    # import-sweeps (finalize state).
    connector = FakeConnector(
        [_sweep("sw1", display_name="LR search")],
        source_memberships={"sw1": ["r1", "r2"]},
    )
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    importer = SweepBundleImporter(connector=connector)

    first = json.loads(importer.import_bundle(bundle_root=tmp_path, apply=True).read_text())
    entry = first["sweeps"]["sw1"]
    assert entry["applied"] is True
    assert entry["status"] == "imported-awaiting-runs"
    assert entry["prior_run_ids"] == []
    assert entry["pending_run_ids"] == ["r1", "r2"]
    imported = connector._targets[TARGET][entry["target_id"]]
    assert imported["display_name"] == "LR search"
    assert imported["config"]["method"] == "bayes"
    # Members are not in the target yet, so the sweep stays PENDING.
    assert imported["state"] == "PENDING"
    assert connector.state_calls == []

    connector.simulate_run_import(tmp_path)
    second = json.loads(importer.import_bundle(bundle_root=tmp_path, apply=True).read_text())

    entry = second["sweeps"]["sw1"]
    assert entry["status"] == "unchanged"
    assert entry["attached_run_ids"] == ["r1", "r2"]
    assert entry["prior_run_ids"] == []
    assert entry["pending_run_ids"] == []
    assert connector._targets[TARGET][entry["target_id"]]["state"] == "FINISHED"
    assert connector.state_calls == [(entry["target_id"], "FINISHED")]
    assert connector.create_count == 1


def test_import_apply_attaches_existing_target_runs_as_prior_fallback(tmp_path: Path) -> None:
    # Legacy order (runs imported first): existing runs can only attach as
    # prior runs, and only at sweep creation; the state finalizes immediately
    # because membership is already complete.
    connector = FakeConnector(
        [_sweep("sw1")],
        source_memberships={"sw1": ["r1", "r2"]},
        target_run_ids=["r1", "r2"],
    )
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)

    mapping = json.loads(
        SweepBundleImporter(connector=connector).import_bundle(bundle_root=tmp_path, apply=True).read_text()
    )

    entry = mapping["sweeps"]["sw1"]
    assert entry["status"] == "imported"
    assert entry["prior_run_ids"] == ["r1", "r2"]
    assert entry["pending_run_ids"] == []
    assert connector.create_prior_calls == [["r1", "r2"]]
    assert connector._targets[TARGET][entry["target_id"]]["state"] == "FINISHED"


def test_import_apply_skips_state_replay_for_pending_source(tmp_path: Path) -> None:
    connector = FakeConnector([_sweep("sw1", state="PENDING")])
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)

    SweepBundleImporter(connector=connector).import_bundle(bundle_root=tmp_path, apply=True)

    assert connector.state_calls == []
    (record,) = connector._targets[TARGET].values()
    assert record["state"] == "PENDING"


def test_reimport_is_idempotent_and_reports_new_runs_as_pending(tmp_path: Path) -> None:
    connector = FakeConnector([_sweep("sw1")], source_memberships={"sw1": ["r1", "r2"]})
    exporter = SweepBundleExporter(connector=connector)
    importer = SweepBundleImporter(connector=connector)
    exporter.export(spec=_spec(), bundle_root=tmp_path)
    first = json.loads(importer.import_bundle(bundle_root=tmp_path, apply=True).read_text())
    connector.simulate_run_import(tmp_path)
    importer.import_bundle(bundle_root=tmp_path, apply=True)

    # Unchanged re-import: no new sweep, no state call beyond the finalization.
    state_calls_after_finalize = len(connector.state_calls)
    second = json.loads(importer.import_bundle(bundle_root=tmp_path, apply=True).read_text())
    assert connector.create_count == 1
    assert len(connector.state_calls) == state_calls_after_finalize
    assert second["sweeps"]["sw1"]["status"] == "unchanged"
    assert second["sweeps"]["sw1"]["target_id"] == first["sweeps"]["sw1"]["target_id"]

    # A new source run lands on re-export as pending, then attaches natively
    # on the next `import-runs` pass.
    connector._source_memberships["sw1"].append("r3")
    exporter.export(spec=_spec(), bundle_root=tmp_path)
    third = json.loads(importer.import_bundle(bundle_root=tmp_path, apply=True).read_text())
    entry = third["sweeps"]["sw1"]
    assert connector.create_count == 1
    assert entry["status"] == "awaiting-runs"
    assert entry["pending_run_ids"] == ["r3"]

    connector.simulate_run_import(tmp_path)
    fourth = json.loads(importer.import_bundle(bundle_root=tmp_path, apply=True).read_text())
    entry = fourth["sweeps"]["sw1"]
    assert entry["status"] == "unchanged"
    assert entry["attached_run_ids"] == ["r1", "r2", "r3"]


def test_import_stops_when_existing_sweep_lookup_is_pressured(
    tmp_path: Path, monkeypatch
) -> None:
    connector = FakeConnector([_sweep("sw1")])
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    importer = SweepBundleImporter(connector=connector)
    importer.import_bundle(bundle_root=tmp_path, apply=True)

    def pressured_lookup(project_path: str, sweep_id: str) -> None:
        raise _pressure_error()

    monkeypatch.setattr(connector, "find_sweep", pressured_lookup)

    with pytest.raises(RuntimeError, match="HTTP 503"):
        importer.import_bundle(bundle_root=tmp_path, apply=True)
    assert connector.create_count == 1


def test_reimport_flags_unattachable_runs_from_legacy_import_order(tmp_path: Path) -> None:
    # Runs imported before the sweep existed (legacy order) are in the target
    # but attached to nothing; they cannot join an existing sweep, so the
    # importer reports needs-recreate instead of silently dropping them.
    connector = FakeConnector([_sweep("sw1")], source_memberships={"sw1": ["r1", "r2"]})
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    importer = SweepBundleImporter(connector=connector)
    importer.import_bundle(bundle_root=tmp_path, apply=True)

    # Runs land in the target without sweep membership (e.g. import-runs ran
    # with a stale bundle that had no sweep mapping).
    connector.target_runs[TARGET] |= {"r1", "r2"}
    mapping = json.loads(importer.import_bundle(bundle_root=tmp_path, apply=True).read_text())

    entry = mapping["sweeps"]["sw1"]
    assert entry["status"] == "needs-recreate"
    assert entry["unattachable_run_ids"] == ["r1", "r2"]
    assert connector.state_calls == []

    # --recreate deletes the unattached member runs too, so the next
    # import-runs can recreate them as native members.
    repaired = json.loads(
        importer.import_bundle(bundle_root=tmp_path, apply=True, recreate=True).read_text()
    )
    entry = repaired["sweeps"]["sw1"]
    assert sorted(connector.deleted_runs) == ["r1", "r2"]
    assert entry["status"] == "imported-awaiting-runs"
    assert entry["pending_run_ids"] == ["r1", "r2"]


def test_recreate_deletes_sweep_and_runs_for_native_reimport(tmp_path: Path) -> None:
    # Repair path for a legacy prior-runs clone: --recreate deletes the target
    # sweep and its member runs, then the normal native flow rebuilds it.
    connector = FakeConnector(
        [_sweep("sw1")],
        source_memberships={"sw1": ["r1", "r2"]},
        target_run_ids=["r1", "r2"],
    )
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    importer = SweepBundleImporter(connector=connector)
    first = json.loads(importer.import_bundle(bundle_root=tmp_path, apply=True).read_text())
    old_target_id = first["sweeps"]["sw1"]["target_id"]
    assert first["sweeps"]["sw1"]["prior_run_ids"] == ["r1", "r2"]

    second = json.loads(
        importer.import_bundle(bundle_root=tmp_path, apply=True, recreate=True).read_text()
    )

    entry = second["sweeps"]["sw1"]
    assert connector.deleted_sweeps == [old_target_id]
    assert sorted(connector.deleted_runs) == ["r1", "r2"]
    assert entry["target_id"] != old_target_id
    assert entry["status"] == "imported-awaiting-runs"
    assert entry["prior_run_ids"] == []
    assert entry["pending_run_ids"] == ["r1", "r2"]

    connector.simulate_run_import(tmp_path)
    third = json.loads(importer.import_bundle(bundle_root=tmp_path, apply=True).read_text())
    entry = third["sweeps"]["sw1"]
    assert entry["status"] == "unchanged"
    assert entry["prior_run_ids"] == []
    assert connector._targets[TARGET][entry["target_id"]]["state"] == "FINISHED"


def test_recreate_marks_deleted_member_runs_in_run_mapping(tmp_path: Path) -> None:
    # The deleted ids are tombstoned server-side, so the next plain
    # import-runs must know to land these runs under repair ids: --recreate
    # records each deletion in the shared run mapping.
    connector = FakeConnector(
        [_sweep("sw1")],
        source_memberships={"sw1": ["r1", "r2"]},
        target_run_ids=["r1", "r2"],
    )
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    importer = SweepBundleImporter(connector=connector)
    importer.import_bundle(bundle_root=tmp_path, apply=True)  # prior-run attach

    importer.import_bundle(bundle_root=tmp_path, apply=True, recreate=True)

    run_mapping = _read_run_mapping(tmp_path)
    for run_id in ("r1", "r2"):
        entry = run_mapping[run_id]
        assert entry["target_id"] is None
        assert entry["status"] == "deleted-by-recreate"
        assert entry["prior_target_id"] == run_id
        assert entry["target_project"] == TARGET


def test_recreate_marks_native_members_deleted_with_the_sweep(tmp_path: Path) -> None:
    # Native members are deleted implicitly by deleteSweeps(deleteRuns=true),
    # not by per-run deletes; they must be recorded all the same.
    connector = FakeConnector([_sweep("sw1")], source_memberships={"sw1": ["r1"]})
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    importer = SweepBundleImporter(connector=connector)
    importer.import_bundle(bundle_root=tmp_path, apply=True)
    connector.simulate_run_import(tmp_path)
    importer.import_bundle(bundle_root=tmp_path, apply=True)  # finalize

    importer.import_bundle(bundle_root=tmp_path, apply=True, recreate=True)

    entry = _read_run_mapping(tmp_path)["r1"]
    assert entry["target_id"] is None
    assert entry["status"] == "deleted-by-recreate"
    assert entry["prior_target_id"] == "r1"


def test_recreate_marks_renamed_members_under_their_source_ids(tmp_path: Path) -> None:
    # r1 was previously re-imported under a repair id (r1-r1). The recreate
    # deletes the *target* run r1-r1 but must record the mark under the
    # source id r1, because that is the key import-runs looks up.
    connector = FakeConnector(
        [_sweep("sw1")],
        source_memberships={"sw1": ["r1"]},
        target_run_ids=["r1-r1"],
    )
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    _write_run_mapping(
        tmp_path, {"r1": {"target_id": "r1-r1", "target_project": TARGET}}
    )
    importer = SweepBundleImporter(connector=connector)
    first = json.loads(importer.import_bundle(bundle_root=tmp_path, apply=True).read_text())
    # The repaired run attaches as a prior member under its mapped target id,
    # while the mapping entry keeps reporting the source id.
    assert connector.create_prior_calls == [["r1-r1"]]
    assert first["sweeps"]["sw1"]["prior_run_ids"] == ["r1"]
    assert first["sweeps"]["sw1"]["status"] == "imported"

    importer.import_bundle(bundle_root=tmp_path, apply=True, recreate=True)

    entry = _read_run_mapping(tmp_path)["r1"]
    assert entry["target_id"] is None
    assert entry["status"] == "deleted-by-recreate"
    assert entry["prior_target_id"] == "r1-r1"
    assert sorted(connector.deleted_runs) == ["r1-r1"]


def test_membership_checks_follow_run_mapping_after_repair(tmp_path: Path) -> None:
    # A member re-imported under a repair id exists in the target only as
    # r1-r1; the finalization pass must count it attached instead of
    # reporting the source id as missing forever.
    connector = FakeConnector([_sweep("sw1")], source_memberships={"sw1": ["r1"]})
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    importer = SweepBundleImporter(connector=connector)
    first = json.loads(importer.import_bundle(bundle_root=tmp_path, apply=True).read_text())
    target_id = first["sweeps"]["sw1"]["target_id"]

    # import-runs landed r1 as the native member r1-r1 and recorded the rename.
    connector.target_runs[TARGET].add("r1-r1")
    connector._native.setdefault(TARGET, {}).setdefault(target_id, []).append("r1-r1")
    _write_run_mapping(
        tmp_path, {"r1": {"target_id": "r1-r1", "target_project": TARGET}}
    )

    second = json.loads(importer.import_bundle(bundle_root=tmp_path, apply=True).read_text())

    entry = second["sweeps"]["sw1"]
    assert entry["status"] == "unchanged"
    assert entry["attached_run_ids"] == ["r1"]
    assert entry["pending_run_ids"] == []
    assert connector._targets[TARGET][target_id]["state"] == "FINISHED"


def test_dry_run_with_recreate_deletes_nothing(tmp_path: Path) -> None:
    # `--recreate --dry-run` is reachable without --yes, so the preview must
    # leave the mapped target sweep and its member runs intact. The apply=True
    # call at the end runs the *same* arguments and proves the fixture would
    # have recorded deletions, so this cannot pass on an inert setup.
    connector = FakeConnector(
        [_sweep("sw1")],
        source_memberships={"sw1": ["r1", "r2"]},
        target_run_ids=["r1", "r2"],
    )
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    importer = SweepBundleImporter(connector=connector)
    first = json.loads(importer.import_bundle(bundle_root=tmp_path, apply=True).read_text())
    old_target_id = first["sweeps"]["sw1"]["target_id"]

    preview = json.loads(
        importer.import_bundle(
            bundle_root=tmp_path, apply=False, recreate=True
        ).read_text()
    )

    assert connector.deleted_sweeps == []
    assert connector.deleted_runs == []
    assert connector.target_runs[TARGET] == {"r1", "r2"}
    assert connector.find_sweep(TARGET, old_target_id) is not None
    entry = preview["sweeps"]["sw1"]
    assert entry["status"] == "dry-run"
    assert entry["target_id"] == old_target_id

    importer.import_bundle(bundle_root=tmp_path, apply=True, recreate=True)

    assert connector.deleted_sweeps == [old_target_id]
    assert sorted(connector.deleted_runs) == ["r1", "r2"]


def test_reimport_recreates_sweep_deleted_on_target(tmp_path: Path) -> None:
    connector = FakeConnector([_sweep("sw1")], source_memberships={"sw1": ["r1"]})
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    importer = SweepBundleImporter(connector=connector)
    first = json.loads(importer.import_bundle(bundle_root=tmp_path, apply=True).read_text())
    old_target_id = first["sweeps"]["sw1"]["target_id"]

    del connector._targets[TARGET][old_target_id]
    second = json.loads(importer.import_bundle(bundle_root=tmp_path, apply=True).read_text())

    entry = second["sweeps"]["sw1"]
    assert entry["status"] == "imported-awaiting-runs"
    assert entry["target_id"] != old_target_id
    assert entry["target_id"] in connector._targets[TARGET]


def test_import_sweep_ids_filter_scopes_the_pass(tmp_path: Path) -> None:
    connector = FakeConnector([_sweep("sw1"), _sweep("sw2")])
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)

    mapping = json.loads(
        SweepBundleImporter(connector=connector)
        .import_bundle(bundle_root=tmp_path, apply=True, sweep_ids=("sw2",))
        .read_text()
    )

    assert connector.create_count == 1
    assert set(mapping["sweeps"]) == {"sw2"}
    assert mapping["sweeps"]["sw2"]["applied"] is True


def test_reimport_adopts_orphan_sweep_when_mapping_entry_was_lost(tmp_path: Path) -> None:
    # Crash window: create_sweep succeeded but the process died before the
    # applied mapping entry was written, leaving only the write-ahead marker.
    # The rerun must adopt the orphan instead of creating a duplicate.
    connector = FakeConnector([_sweep("sw1", display_name="LR search")])
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    importer = SweepBundleImporter(connector=connector)
    first = json.loads(importer.import_bundle(bundle_root=tmp_path, apply=True).read_text())
    target_id = first["sweeps"]["sw1"]["target_id"]

    (tmp_path / "target" / "sweep_mapping.json").write_text(
        json.dumps(
            {
                "sweeps": {
                    "sw1": {
                        "target_id": None,
                        "target_project": TARGET,
                        "applied": False,
                        "status": "creating",
                        "attached_run_ids": [],
                    }
                }
            }
        )
    )
    second = json.loads(importer.import_bundle(bundle_root=tmp_path, apply=True).read_text())

    entry = second["sweeps"]["sw1"]
    assert connector.create_count == 1  # no duplicate sweep
    assert entry["adopted"] is True
    assert entry["applied"] is True
    assert entry["target_id"] == target_id
    assert len(connector._targets[TARGET]) == 1


def test_import_does_not_adopt_target_sweep_with_different_content(tmp_path: Path) -> None:
    connector = FakeConnector([_sweep("sw1")])
    # An unmapped target sweep exists, but with a different config: it is not
    # ours to claim, so the importer must create a fresh sweep.
    connector.create_sweep(
        target_path=TARGET,
        config={"method": "random"},
        display_name=None,
        prior_run_ids=[],
    )
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)

    mapping = json.loads(
        SweepBundleImporter(connector=connector).import_bundle(bundle_root=tmp_path, apply=True).read_text()
    )

    entry = mapping["sweeps"]["sw1"]
    assert connector.create_count == 2
    assert entry["target_id"] != "tsw-1"
    assert "adopted" not in entry


def test_import_records_error_and_continues(tmp_path: Path) -> None:
    class FailingConnector(FakeConnector):
        def create_sweep(self, *, target_path, config, display_name, prior_run_ids):
            if display_name == "boom":
                raise RuntimeError("server exploded")
            return super().create_sweep(
                target_path=target_path,
                config=config,
                display_name=display_name,
                prior_run_ids=prior_run_ids,
            )

    connector = FailingConnector(
        [_sweep("sw1", display_name="boom"), _sweep("sw2", display_name="fine")]
    )
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)

    mapping = json.loads(
        SweepBundleImporter(connector=connector).import_bundle(bundle_root=tmp_path, apply=True).read_text()
    )

    # sw1's failure is recorded; sw2 still imports in the same pass.
    assert mapping["sweeps"]["sw1"]["applied"] is False
    assert mapping["sweeps"]["sw1"]["status"].startswith("error: RuntimeError")
    assert mapping["sweeps"]["sw2"]["applied"] is True
    assert connector.create_count == 1

    # A rerun after the failure is fixed converges without duplicating sw2.
    fixed = [_sweep("sw1", display_name="fixed"), _sweep("sw2", display_name="fine")]
    connector._source = [copy.deepcopy(record) for record in fixed]
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    mapping = json.loads(
        SweepBundleImporter(connector=connector).import_bundle(bundle_root=tmp_path, apply=True).read_text()
    )
    assert mapping["sweeps"]["sw1"]["applied"] is True
    assert mapping["sweeps"]["sw2"]["applied"] is True
    assert connector.create_count == 2


def test_verify_lists_unmapped_target_sweeps(tmp_path: Path) -> None:
    connector = FakeConnector([_sweep("sw1")])
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    SweepBundleImporter(connector=connector).import_bundle(bundle_root=tmp_path, apply=True)
    # A pre-existing (or orphaned) target sweep no mapping entry points at.
    orphan_id = connector.create_sweep(
        target_path=TARGET,
        config={"method": "grid"},
        display_name="pre-existing",
        prior_run_ids=[],
    )

    report = SweepParityVerifier(connector=connector).verify(bundle_root=tmp_path)

    # Informational only: verification still passes.
    assert report["summary"]["ok"] is True
    assert report["summary"]["unmapped_target_sweep_ids"] == [orphan_id]


def test_roundtrip_verifies_ok(tmp_path: Path) -> None:
    connector = FakeConnector(
        [_sweep("sw1", display_name="LR search"), _sweep("sw2", state="RUNNING")],
        source_memberships={"sw1": ["r1", "r2"], "sw2": ["r3"]},
    )
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    importer = SweepBundleImporter(connector=connector)
    importer.import_bundle(bundle_root=tmp_path, apply=True)
    connector.simulate_run_import(tmp_path)
    importer.import_bundle(bundle_root=tmp_path, apply=True)

    report = SweepParityVerifier(connector=connector).verify(bundle_root=tmp_path)

    assert report["summary"]["ok"] is True
    assert report["summary"]["sweeps_checked"] == 2
    assert report["summary"]["sweeps_ok"] == 2
    assert (tmp_path / "target" / "sweep_verification.json").exists()


def test_verify_counts_prior_runs_as_membership(tmp_path: Path) -> None:
    # Fallback attachment (prior runs) never sets the run's sweepName, so the
    # verifier must union the priorRuns edge into membership.
    connector = FakeConnector(
        [_sweep("sw1")],
        source_memberships={"sw1": ["r1", "r2"]},
        target_run_ids=["r1", "r2"],
    )
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    SweepBundleImporter(connector=connector).import_bundle(bundle_root=tmp_path, apply=True)

    report = SweepParityVerifier(connector=connector).verify(bundle_root=tmp_path)

    assert report["summary"]["ok"] is True


def test_verify_fails_without_applied_mapping(tmp_path: Path) -> None:
    connector = FakeConnector([_sweep("sw1")])
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    SweepBundleImporter(connector=connector).import_bundle(bundle_root=tmp_path, apply=False)

    report = SweepParityVerifier(connector=connector).verify(bundle_root=tmp_path)

    assert report["summary"]["ok"] is False
    assert report["summary"]["failed_sweep_ids"] == ["sw1"]
    assert "target sweep missing" in report["sweeps"][0]["mismatches"][0]


def test_verify_detects_membership_state_and_config_drift(tmp_path: Path) -> None:
    connector = FakeConnector([_sweep("sw1")], source_memberships={"sw1": ["r1", "r2"]})
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    importer = SweepBundleImporter(connector=connector)
    mapping = json.loads(importer.import_bundle(bundle_root=tmp_path, apply=True).read_text())
    target_id = mapping["sweeps"]["sw1"]["target_id"]
    connector.simulate_run_import(tmp_path)
    importer.import_bundle(bundle_root=tmp_path, apply=True)

    connector._native[TARGET][target_id].remove("r2")
    connector._targets[TARGET][target_id]["state"] = "CANCELED"
    connector._targets[TARGET][target_id]["config"]["method"] = "random"
    report = SweepParityVerifier(connector=connector).verify(bundle_root=tmp_path)

    assert report["summary"]["ok"] is False
    mismatches = report["sweeps"][0]["mismatches"]
    assert any("membership differs" in item and "'r2'" in item for item in mismatches)
    assert any("state: expected 'FINISHED', got 'CANCELED'" in item for item in mismatches)
    assert any("config differs" in item for item in mismatches)


def test_verify_skips_display_name_when_source_has_none(tmp_path: Path) -> None:
    # The title fallback for a sweep without a display name is its id, which
    # is server-generated on the target and can never match the source's.
    connector = FakeConnector([_sweep("sw1", display_name=None)])
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    SweepBundleImporter(connector=connector).import_bundle(bundle_root=tmp_path, apply=True)

    report = SweepParityVerifier(connector=connector).verify(bundle_root=tmp_path)

    assert report["summary"]["ok"] is True


def test_verify_detects_display_name_drift(tmp_path: Path) -> None:
    connector = FakeConnector([_sweep("sw1", display_name="LR search")])
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    mapping = json.loads(
        SweepBundleImporter(connector=connector).import_bundle(bundle_root=tmp_path, apply=True).read_text()
    )
    target_id = mapping["sweeps"]["sw1"]["target_id"]

    connector._targets[TARGET][target_id]["display_name"] = "renamed"
    report = SweepParityVerifier(connector=connector).verify(bundle_root=tmp_path)

    assert report["summary"]["ok"] is False
    assert any(
        "display_name: expected 'LR search'" in item
        for item in report["sweeps"][0]["mismatches"]
    )


def test_verify_membership_follows_run_mapping(tmp_path: Path) -> None:
    # After a repair, the target knows the member only as r1-r1; the verifier
    # must translate through the run mapping and pass instead of reporting
    # the source id missing and the repair id extra.
    connector = FakeConnector([_sweep("sw1")], source_memberships={"sw1": ["r1"]})
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    importer = SweepBundleImporter(connector=connector)
    first = json.loads(importer.import_bundle(bundle_root=tmp_path, apply=True).read_text())
    target_id = first["sweeps"]["sw1"]["target_id"]
    connector.target_runs[TARGET].add("r1-r1")
    connector._native.setdefault(TARGET, {}).setdefault(target_id, []).append("r1-r1")
    _write_run_mapping(
        tmp_path, {"r1": {"target_id": "r1-r1", "target_project": TARGET}}
    )
    importer.import_bundle(bundle_root=tmp_path, apply=True)  # finalize state

    report = SweepParityVerifier(connector=connector).verify(bundle_root=tmp_path)

    assert report["summary"]["ok"] is True


def test_verify_retries_lagging_membership_until_settled(tmp_path: Path) -> None:
    # Right after import-runs the runs listing behind membership can lag;
    # a mismatch that is only missing members (no extras) is re-checked for
    # up to a minute instead of failing the report on backend lag.
    class LaggingConnector(FakeConnector):
        lag_reads_remaining = 0

        def run_memberships(self, project_path: str) -> dict[str, list[str]]:
            memberships = super().run_memberships(project_path)
            if project_path != SOURCE and self.lag_reads_remaining > 0:
                self.lag_reads_remaining -= 1
                return {}
            return memberships

    connector = LaggingConnector([_sweep("sw1")], source_memberships={"sw1": ["r1"]})
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    importer = SweepBundleImporter(connector=connector)
    importer.import_bundle(bundle_root=tmp_path, apply=True)
    connector.simulate_run_import(tmp_path)
    importer.import_bundle(bundle_root=tmp_path, apply=True)  # finalize

    # The settle window's sleeps are no-oped by the conftest fixture; the
    # loop's attempt count is exercised for real.
    connector.lag_reads_remaining = 2
    report = SweepParityVerifier(connector=connector).verify(bundle_root=tmp_path)

    assert connector.lag_reads_remaining == 0  # the retry loop re-read the listing
    assert report["summary"]["ok"] is True


def test_verify_does_not_retry_real_drift(tmp_path: Path, monkeypatch) -> None:
    # Config drift cannot settle on its own: the verifier must fail
    # immediately without burning the settle window.
    connector = FakeConnector([_sweep("sw1")], source_memberships={"sw1": ["r1"]})
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    importer = SweepBundleImporter(connector=connector)
    mapping = json.loads(importer.import_bundle(bundle_root=tmp_path, apply=True).read_text())
    target_id = mapping["sweeps"]["sw1"]["target_id"]
    connector.simulate_run_import(tmp_path)
    importer.import_bundle(bundle_root=tmp_path, apply=True)
    connector._targets[TARGET][target_id]["config"]["method"] = "random"

    sleeps: list[float] = []
    monkeypatch.setattr("wandb_migrate.sweeps.time.sleep", lambda s: sleeps.append(s))
    report = SweepParityVerifier(connector=connector).verify(bundle_root=tmp_path)

    assert report["summary"]["ok"] is False
    assert sleeps == []


def test_transient_mismatch_classifier() -> None:
    ok = {"ok": True, "mismatches": []}
    pending_state = {
        "ok": False,
        "mismatches": ["state: expected 'FINISHED', got 'PENDING'"],
        "actual_state": "PENDING",
    }
    lagging_members = {
        "ok": False,
        "mismatches": ["membership differs: 1 missing run(s) ['r1'], 0 extra run(s) []"],
        "missing_run_ids": ["r1"],
        "extra_run_ids": [],
    }
    extra_members = {
        "ok": False,
        "mismatches": ["membership differs: 0 missing run(s) [], 1 extra run(s) ['x1']"],
        "missing_run_ids": [],
        "extra_run_ids": ["x1"],
    }
    canceled_state = {
        "ok": False,
        "mismatches": ["state: expected 'FINISHED', got 'CANCELED'"],
        "actual_state": "CANCELED",
    }
    config_drift = {"ok": False, "mismatches": ["config differs"]}
    missing_sweep = {
        "ok": False,
        "mismatches": ["target sweep missing (no applied mapping or not found)"],
    }

    assert not _transient_mismatches_only(ok)
    assert _transient_mismatches_only(pending_state)
    assert _transient_mismatches_only(lagging_members)
    assert not _transient_mismatches_only(extra_members)
    assert not _transient_mismatches_only(canceled_state)
    assert not _transient_mismatches_only(config_drift)
    assert not _transient_mismatches_only(missing_sweep)


def test_verify_reports_missing_member_diagnostics_and_prior_members(
    tmp_path: Path,
) -> None:
    # The two missing-member cases need opposite repairs, so the report
    # distinguishes them: r1 exists in the target unattached (needs the
    # --recreate cycle), r2 is not imported yet (needs import-runs). r3 is
    # attached as a prior run — a member, but hidden by default in the UI,
    # so it is surfaced informationally.
    connector = FakeConnector(
        [_sweep("sw1")],
        source_memberships={"sw1": ["r1", "r2", "r3"]},
        target_run_ids=["r3"],
    )
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    SweepBundleImporter(connector=connector).import_bundle(bundle_root=tmp_path, apply=True)
    # r1 lands in the target attached to nothing (legacy import order).
    connector.target_runs[TARGET].add("r1")

    report = SweepParityVerifier(connector=connector).verify(bundle_root=tmp_path)

    (sweep,) = report["sweeps"]
    assert sweep["ok"] is False
    assert sweep["prior_member_run_ids"] == ["r3"]
    assert sweep["missing_run_details"] == [
        {"id": "r1", "target_id": "r1", "exists_in_target": True},
        {"id": "r2", "target_id": "r2", "exists_in_target": False},
    ]


def test_audit_folds_in_sweep_report(tmp_path: Path) -> None:
    from wandb_migrate.audit import audit_exact_parity

    ok_sweeps = {"summary": {"ok": True, "sweeps_checked": 2, "sweeps_ok": 2, "sweeps_failed": 0}}
    audit = audit_exact_parity(sweeps_report=ok_sweeps)
    assert audit["exact"] is True
    assert audit["summary"]["sweeps_report_ok"] is True
    assert audit["summary"]["sweeps_checked"] == 2

    failed_sweeps = {
        "summary": {
            "ok": False,
            "sweeps_checked": 2,
            "sweeps_ok": 1,
            "sweeps_failed": 1,
            "failed_sweep_ids": ["sw1"],
        }
    }
    audit = audit_exact_parity(sweeps_report=failed_sweeps)
    assert audit["exact"] is False
    (blocker,) = audit["blockers"]
    assert blocker["surface"] == "sweeps"
    assert blocker["kind"] == "sweep_mismatch"
    assert blocker["failed_sweep_ids"] == ["sw1"]
    assert blocker["remediation"]["status"] == "pipeline_actionable"


def test_real_sweep_connector_graphql_and_sweep_mutations(monkeypatch) -> None:
    import os
    import wandb.apis.public.sweeps as public_sweeps
    from wandb_migrate import sweeps as sweeps_mod

    gql_calls: list[tuple[str, dict[str, Any]]] = []

    class FakeServiceApi:
        def execute_graphql(self, query: str, variables: dict[str, Any] | None = None) -> dict:
            gql_calls.append((query, dict(variables or {})))
            if "SweepPriorRuns" in query:
                return {
                    "project": {
                        "sweep": {
                            "priorRuns": {
                                "edges": [
                                    {"node": {"name": "r2"}},
                                    {"node": {"name": "r1"}},
                                ]
                            }
                        }
                    }
                }
            return {"deleteSweeps": {"affectedRuns": 1}}

    fake_api = SimpleNamespace(_service_api=FakeServiceApi())
    monkeypatch.setattr(sweeps_mod, "_sweeps_api", lambda: fake_api)

    upsert_calls: list[dict[str, Any]] = []
    state_calls: list[dict[str, Any]] = []

    def fake_upsert(api, config, **kwargs):
        # Mirror wandb's real side effect on WANDB_ENTITY / WANDB_PROJECT.
        os.environ["WANDB_ENTITY"] = kwargs["entity"]
        os.environ["WANDB_PROJECT"] = kwargs["project"]
        upsert_calls.append({"api": api, "config": config, **kwargs})
        return {"name": "sw-new"}, []

    def fake_set_state(api, sweep, state, **kwargs):
        state_calls.append({"api": api, "sweep": sweep, "state": state, **kwargs})

    monkeypatch.setattr(public_sweeps, "_upsert_sweep", fake_upsert)
    monkeypatch.setattr(public_sweeps, "_set_sweep_state", fake_set_state)

    connector = SweepConnector()
    assert connector.prior_run_ids(TARGET, "sw1") == ["r1", "r2"]

    monkeypatch.delenv("WANDB_ENTITY", raising=False)
    monkeypatch.setenv("WANDB_PROJECT", "existing-proj")
    created_id = connector.create_sweep(
        target_path=TARGET,
        config={"method": "grid"},
        display_name="Grid",
        prior_run_ids=["r1"],
    )
    assert created_id == "sw-new"
    assert "WANDB_ENTITY" not in os.environ
    assert os.environ["WANDB_PROJECT"] == "existing-proj"
    assert upsert_calls == [
        {
            "api": fake_api,
            "config": {"method": "grid"},
            "entity": "tgt",
            "project": "proj",
            "display_name": "Grid",
            "prior_runs": ["r1"],
        }
    ]

    connector.delete_sweep(target_path=TARGET, sweep_obj_id="obj-1")
    connector.set_sweep_state(target_path=TARGET, sweep_id="sw-new", state="FINISHED")
    assert state_calls == [
        {
            "api": fake_api,
            "sweep": "sw-new",
            "state": "FINISHED",
            "entity": "tgt",
            "project": "proj",
        }
    ]
    assert gql_calls[-1][1] == {"ids": ["obj-1"], "deleteRuns": True}


def test_import_pass2_waits_for_lagging_runs_listing_before_finalizing_state(
    tmp_path: Path, monkeypatch
) -> None:
    # Mirrors api.wandb.ai's ~60s runs-listing cache between import-sweeps
    # pass 1 and pass 2: import-runs already created the member runs (recorded
    # in target/mapping.json), so pass 2's first runs() listing can still
    # return empty. Pass 2 must wait out the settle window and finalize states
    # once the listing reflects the imported members.
    sleeps: list[float] = []
    monkeypatch.setattr("wandb_migrate.sweeps.time.sleep", lambda s: sleeps.append(s))

    connector = FakeConnector(
        [_sweep("sw1", state="CANCELED"), _sweep("sw2", state="FINISHED")],
        source_memberships={"sw1": ["r1", "r2"], "sw2": ["r3", "r4"]},
    )
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    importer = SweepBundleImporter(connector=connector)

    # Pass 1: create target sweeps before import-runs (must not sleep).
    first = json.loads(importer.import_bundle(bundle_root=tmp_path, apply=True).read_text())
    t1 = first["sweeps"]["sw1"]["target_id"]
    t2 = first["sweeps"]["sw2"]["target_id"]
    assert sleeps == []

    # Re-running pass 2 before import-runs has recorded any runs must also not sleep.
    before_runs = json.loads(importer.import_bundle(bundle_root=tmp_path, apply=True).read_text())
    assert before_runs["sweeps"]["sw1"]["status"] == "awaiting-runs"
    assert sleeps == []

    # import-runs creates all four runs natively and records target/mapping.json.
    connector.simulate_run_import(tmp_path)
    _write_run_mapping(
        tmp_path,
        {
            rid: {"target_id": rid, "target_project": TARGET}
            for rid in ("r1", "r2", "r3", "r4")
        },
    )

    # Simulate stale runs() listing: first 2 pass-2 reads return empty, 3rd returns real members.
    real_memberships = connector.run_memberships
    real_existing = connector.existing_run_ids
    membership_calls = 0

    def lagging_memberships(project_path: str) -> dict[str, list[str]]:
        nonlocal membership_calls
        membership_calls += 1
        if membership_calls <= 2:
            return {}
        return real_memberships(project_path)

    def lagging_existing(project_path: str, run_ids: list[str]) -> set[str]:
        if membership_calls <= 2:
            return set()
        return real_existing(project_path, run_ids)

    connector.run_memberships = lagging_memberships  # type: ignore[method-assign]
    connector.existing_run_ids = lagging_existing  # type: ignore[method-assign]

    second = json.loads(importer.import_bundle(bundle_root=tmp_path, apply=True).read_text())

    assert len(sleeps) == 2
    assert second["sweeps"]["sw1"]["status"] == "unchanged"
    assert second["sweeps"]["sw1"]["attached_run_ids"] == ["r1", "r2"]
    assert second["sweeps"]["sw1"]["pending_run_ids"] == []
    assert second["sweeps"]["sw2"]["status"] == "unchanged"
    assert second["sweeps"]["sw2"]["attached_run_ids"] == ["r3", "r4"]
    assert second["sweeps"]["sw2"]["pending_run_ids"] == []
    assert connector._targets[TARGET][t1]["state"] == "CANCELED"
    assert connector._targets[TARGET][t2]["state"] == "FINISHED"


def _service_timeout() -> Exception:
    """What a wandb-core call raises when the Python wait expires mid-retry.

    wandb-core retries 429/5xx for minutes; the SDK stops waiting after the
    Api timeout and raises this status-less error, wrapped by
    ``normalize_exceptions`` the way ``Api.sweep`` raises it.
    """
    from wandb.errors import CommError
    from wandb.sdk.lib.service.service_connection import WandbApiFailedError

    inner = WandbApiFailedError(
        "Failed to execute API request: the service process is busy and did "
        "not respond in time."
    )
    return CommError(str(inner), inner)


@pytest.mark.parametrize(
    ("failure", "missing"),
    [
        ("not-found", True),
        ("http-404", True),
        ("service-timeout", False),
        ("unrecognized", False),
    ],
)
def test_find_sweep_reports_missing_only_for_a_definite_not_found(
    monkeypatch, failure: str, missing: bool
) -> None:
    # The importer treats None as "the mapped sweep is gone" and creates a
    # replacement, so a timed-out read reported as missing would leave a
    # duplicate target sweep and repoint the mapping at it.
    import wandb
    from wandb.errors import CommError
    from wandb.proto import wandb_api_pb2
    from wandb.sdk.lib.service.service_connection import WandbApiFailedError

    errors = {
        "not-found": CommError(
            "Could not find sweep <Sweep tgt/proj/s1 (Unknown State)>",
            ValueError("Could not find sweep <Sweep tgt/proj/s1 (Unknown State)>"),
        ),
        "http-404": WandbApiFailedError(
            "not found",
            response=wandb_api_pb2.ApiErrorResponse(message="not found", http_status=404),
        ),
        "service-timeout": _service_timeout(),
        "unrecognized": RuntimeError("connection reset by peer"),
    }

    class FailingApi:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def sweep(self, path: str) -> None:
            raise errors[failure]

    monkeypatch.setattr(wandb, "Api", FailingApi)

    if missing:
        assert SweepConnector().find_sweep(TARGET, "s1") is None
    else:
        with pytest.raises(type(errors[failure])):
            SweepConnector().find_sweep(TARGET, "s1")


def test_import_stops_on_a_wandb_core_timeout_without_recreating_the_sweep(
    tmp_path: Path,
) -> None:
    # A rate-limited lookup used to reach the importer as an ordinary error:
    # the real find_sweep reported the mapped sweep missing (a duplicate got
    # created), and the pass moved on to hammer the next sweep.
    connector = FakeConnector([_sweep("sw1"), _sweep("sw2")])
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    importer = SweepBundleImporter(connector=connector)
    first = json.loads(importer.import_bundle(bundle_root=tmp_path, apply=True).read_text())

    def timed_out_lookup(project_path: str, sweep_id: str) -> None:
        raise _service_timeout()

    connector.find_sweep = timed_out_lookup  # type: ignore[method-assign]

    with pytest.raises(Exception, match="did not respond in time"):
        importer.import_bundle(bundle_root=tmp_path, apply=True)

    mapping = json.loads((tmp_path / "target" / "sweep_mapping.json").read_text())
    entry = mapping["sweeps"]["sw1"]
    assert connector.create_count == 2  # only pass 1's creations
    assert entry["status"].startswith("error:")
    assert entry["target_id"] == first["sweeps"]["sw1"]["target_id"]
    assert entry["applied"] is True
    assert mapping["sweeps"]["sw2"]["status"] != "error"  # the pass stopped at sw1


def _pass2_ready(
    tmp_path: Path,
    sweeps: list[dict[str, Any]],
    memberships: dict[str, list[str]],
    *,
    target_run_ids: list[str] | None = None,
) -> tuple[FakeConnector, SweepBundleImporter, dict[str, int]]:
    """Pass 1, import-runs, and a runs listing that lags by one read.

    The first target ``run_memberships`` read after this returns the stale
    pre-import listing; later reads return the real one.
    """
    connector = FakeConnector(
        sweeps, source_memberships=memberships, target_run_ids=target_run_ids
    )
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    importer = SweepBundleImporter(connector=connector)
    importer.import_bundle(bundle_root=tmp_path, apply=True)
    connector.simulate_run_import(tmp_path)
    _write_run_mapping(
        tmp_path,
        {
            run_id: {"target_id": run_id, "target_project": TARGET}
            for members in memberships.values()
            for run_id in members
        },
    )
    reads = {"memberships": 0}
    real_memberships = connector.run_memberships

    def lagging_memberships(project_path: str) -> dict[str, list[str]]:
        reads["memberships"] += 1
        return {} if reads["memberships"] == 1 else real_memberships(project_path)

    connector.run_memberships = lagging_memberships  # type: ignore[method-assign]
    return connector, importer, reads


def test_pass2_settle_records_a_failing_sweep_and_finalizes_the_rest(
    tmp_path: Path,
) -> None:
    # The settle loop runs after the main pass's per-sweep error handling, so
    # an error re-checking one sweep used to abort import-sweeps and leave
    # every other settling sweep unfinalized.
    connector, importer, _reads = _pass2_ready(
        tmp_path,
        [_sweep("sw1"), _sweep("sw2")],
        {"sw1": ["r1"], "sw2": ["r2"]},
    )
    real_existing = connector.existing_run_ids
    connector.existing_run_ids = (  # type: ignore[method-assign]
        lambda project_path, run_ids: set()
        if _reads["memberships"] <= 1
        else real_existing(project_path, run_ids)
    )
    first_mapping = json.loads((tmp_path / "target" / "sweep_mapping.json").read_text())
    t1 = first_mapping["sweeps"]["sw1"]["target_id"]
    real_set_state = connector.set_sweep_state

    def failing_for_sw1(*, target_path: str, sweep_id: str, state: str) -> None:
        if sweep_id == t1:
            raise RuntimeError("upsertSweep rejected the state change")
        real_set_state(target_path=target_path, sweep_id=sweep_id, state=state)

    connector.set_sweep_state = failing_for_sw1  # type: ignore[method-assign]

    mapping = json.loads(importer.import_bundle(bundle_root=tmp_path, apply=True).read_text())

    sw1, sw2 = mapping["sweeps"]["sw1"], mapping["sweeps"]["sw2"]
    assert sw1["status"].startswith("error: RuntimeError: upsertSweep rejected")
    assert sw1["target_id"] == t1 and sw1["applied"] is True  # next pass re-checks, never recreates
    assert sw2["status"] == "unchanged"
    assert connector._targets[TARGET][sw2["target_id"]]["state"] == "FINISHED"
    errors = (tmp_path / "ledgers" / "sweeps" / "error.jsonl").read_text()
    assert "sw1" in errors and "sw2" not in errors


def test_pass2_settle_pressure_records_the_sweep_then_stops(tmp_path: Path) -> None:
    connector, importer, reads = _pass2_ready(tmp_path, [_sweep("sw1")], {"sw1": ["r1"]})
    real_existing = connector.existing_run_ids
    connector.existing_run_ids = (  # type: ignore[method-assign]
        lambda project_path, run_ids: set()
        if reads["memberships"] <= 1
        else real_existing(project_path, run_ids)
    )

    def pressured(**_kwargs: Any) -> None:
        raise _pressure_error(429)

    connector.set_sweep_state = pressured  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="HTTP 429"):
        importer.import_bundle(bundle_root=tmp_path, apply=True)
    mapping = json.loads((tmp_path / "target" / "sweep_mapping.json").read_text())
    assert mapping["sweeps"]["sw1"]["status"].startswith("error:")
    assert mapping["sweeps"]["sw1"]["applied"] is True


def test_pass2_settles_imported_native_members_a_stale_listing_shows_unattached(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    # r1 predates the sweep (attached as a prior run in pass 1); r2 is created
    # natively by import-runs. If the unfiltered runs listing behind native
    # membership is still stale while the name-filtered existence check is
    # fresh, r2 reads as "exists but unattached" — needs-recreate, whose
    # advice is the destructive --recreate cycle. It must settle like
    # awaiting-runs does.
    sleeps: list[float] = []
    monkeypatch.setattr("wandb_migrate.sweeps.time.sleep", lambda s: sleeps.append(s))
    connector, importer, _reads = _pass2_ready(
        tmp_path,
        [_sweep("sw1", state="FINISHED")],
        {"sw1": ["r1", "r2"]},
        target_run_ids=["r1"],
    )
    capsys.readouterr()

    mapping = json.loads(importer.import_bundle(bundle_root=tmp_path, apply=True).read_text())

    entry = mapping["sweeps"]["sw1"]
    assert entry["status"] == "unchanged"
    assert entry["attached_run_ids"] == ["r1", "r2"]
    assert entry["unattachable_run_ids"] == []
    assert connector._targets[TARGET][entry["target_id"]]["state"] == "FINISHED"
    assert len(sleeps) == 1
    # The main pass warns once; settle attempts do not repeat it.
    assert capsys.readouterr().err.count("cannot be attached") == 1


def test_pass2_names_sweeps_still_lagging_instead_of_sending_to_import_runs(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("WANDB_MIGRATE_VERIFY_SETTLE_SECONDS", "10")
    connector, importer, _reads = _pass2_ready(tmp_path, [_sweep("sw1")], {"sw1": ["r1"]})
    connector.run_memberships = lambda project_path: {}  # type: ignore[method-assign]
    connector.existing_run_ids = lambda project_path, run_ids: set()  # type: ignore[method-assign]
    capsys.readouterr()

    mapping = json.loads(importer.import_bundle(bundle_root=tmp_path, apply=True).read_text())

    assert mapping["sweeps"]["sw1"]["status"] == "awaiting-runs"
    err = capsys.readouterr().err
    assert "still do not list member run(s)" in err
    assert "run `import-runs`" not in err


def test_verify_fails_an_unreadable_target_sweep_under_its_real_cause(
    tmp_path: Path,
) -> None:
    # find_sweep re-raises anything that is not a definite not-found; verify
    # must fail that sweep with the read error, not crash the whole report.
    connector = FakeConnector([_sweep("sw1"), _sweep("sw2")], source_memberships={})
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    SweepBundleImporter(connector=connector).import_bundle(bundle_root=tmp_path, apply=True)
    mapping = json.loads((tmp_path / "target" / "sweep_mapping.json").read_text())
    unreadable = mapping["sweeps"]["sw1"]["target_id"]
    real_find = connector.find_sweep

    def find(project_path: str, sweep_id: str) -> dict[str, Any] | None:
        if sweep_id == unreadable:
            raise RuntimeError("connection reset by peer")
        return real_find(project_path, sweep_id)

    connector.find_sweep = find  # type: ignore[method-assign]

    report = SweepParityVerifier(connector=connector).verify(bundle_root=tmp_path)

    by_id = {result["id"]: result for result in report["sweeps"]}
    assert by_id["sw1"]["ok"] is False
    assert by_id["sw1"]["mismatches"] == [
        "target sweep could not be read: RuntimeError: connection reset by peer"
    ]
    assert by_id["sw2"]["ok"] is True
    assert report["summary"]["failed_sweep_ids"] == ["sw1"]

    # Pressure (including a wandb-core timeout) still aborts, so migrate can
    # back off and retry the verify stage.
    def timed_out(project_path: str, sweep_id: str) -> None:
        raise _service_timeout()

    connector.find_sweep = timed_out  # type: ignore[method-assign]
    with pytest.raises(Exception, match="did not respond in time"):
        SweepParityVerifier(connector=connector).verify(bundle_root=tmp_path)


@pytest.mark.parametrize(
    ("state_machine", "source_state", "needs_agent"),
    [
        # Servers routing upsertSweep through the sweep state machine let a
        # user request move a PENDING sweep only to CANCELED; found migrating
        # a FINISHED sweep, which the target kept PENDING ("PENDING sweeps
        # cannot be stopped").
        (True, "FINISHED", True),
        (True, "RUNNING", True),
        (True, "PAUSED", True),
        (True, "CANCELED", False),
        # Older servers take the direct change, except that the SDK itself
        # refuses to pause a PENDING sweep, so PAUSED never replayed.
        (False, "FINISHED", False),
        (False, "RUNNING", False),
        (False, "PAUSED", True),
        (False, "CANCELED", False),
    ],
)
def test_finalize_starts_a_pending_sweep_with_an_agent_only_when_refused(
    tmp_path: Path, state_machine: bool, source_state: str, needs_agent: bool
) -> None:
    connector = FakeConnector(
        [_sweep("sw1", state=source_state)],
        source_memberships={"sw1": ["r1", "r2"]},
        state_machine=state_machine,
    )
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    importer = SweepBundleImporter(connector=connector)
    importer.import_bundle(bundle_root=tmp_path, apply=True)
    connector.simulate_run_import(tmp_path)

    mapping = json.loads(importer.import_bundle(bundle_root=tmp_path, apply=True).read_text())

    entry = mapping["sweeps"]["sw1"]
    target_id = entry["target_id"]
    assert entry["status"] == "unchanged"
    assert connector._targets[TARGET][target_id]["state"] == source_state
    assert connector.started == ([target_id] if needs_agent else [])

    # Re-running finds the sweep already in its state: no second agent.
    importer.import_bundle(bundle_root=tmp_path, apply=True)
    assert connector.started == ([target_id] if needs_agent else [])
    assert SweepParityVerifier(connector=connector).verify(bundle_root=tmp_path)[
        "summary"
    ]["ok"] is True


def test_finalize_after_an_interrupted_start_registers_no_second_agent(
    tmp_path: Path,
) -> None:
    connector = FakeConnector(
        [_sweep("sw1", state="FINISHED")],
        source_memberships={"sw1": ["r1"]},
        state_machine=True,
    )
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    importer = SweepBundleImporter(connector=connector)
    importer.import_bundle(bundle_root=tmp_path, apply=True)
    connector.simulate_run_import(tmp_path)
    real_set_state = connector.set_sweep_state
    calls = {"n": 0}

    def flaky_after_start(*, target_path: str, sweep_id: str, state: str) -> None:
        calls["n"] += 1
        if calls["n"] == 2:  # the change right after the agent started the sweep
            raise RuntimeError("connection reset by peer")
        real_set_state(target_path=target_path, sweep_id=sweep_id, state=state)

    connector.set_sweep_state = flaky_after_start  # type: ignore[method-assign]
    interrupted = json.loads(
        importer.import_bundle(bundle_root=tmp_path, apply=True).read_text()
    )
    target_id = interrupted["sweeps"]["sw1"]["target_id"]
    assert interrupted["sweeps"]["sw1"]["status"].startswith("error:")
    assert connector._targets[TARGET][target_id]["state"] == "RUNNING"

    connector.set_sweep_state = real_set_state  # type: ignore[method-assign]
    resumed = json.loads(importer.import_bundle(bundle_root=tmp_path, apply=True).read_text())

    assert resumed["sweeps"]["sw1"]["status"] == "unchanged"
    assert connector._targets[TARGET][target_id]["state"] == "FINISHED"
    assert connector.started == [target_id]


def test_finalize_accepts_a_state_change_that_landed_despite_an_error(
    tmp_path: Path,
) -> None:
    connector = FakeConnector(
        [_sweep("sw1", state="FINISHED")], source_memberships={"sw1": ["r1"]}
    )
    SweepBundleExporter(connector=connector).export(spec=_spec(), bundle_root=tmp_path)
    importer = SweepBundleImporter(connector=connector)
    importer.import_bundle(bundle_root=tmp_path, apply=True)
    connector.simulate_run_import(tmp_path)
    real_set_state = connector.set_sweep_state

    def applied_then_failed(*, target_path: str, sweep_id: str, state: str) -> None:
        real_set_state(target_path=target_path, sweep_id=sweep_id, state=state)
        raise RuntimeError("connection reset by peer")

    connector.set_sweep_state = applied_then_failed  # type: ignore[method-assign]
    mapping = json.loads(importer.import_bundle(bundle_root=tmp_path, apply=True).read_text())

    target_id = mapping["sweeps"]["sw1"]["target_id"]
    assert mapping["sweeps"]["sw1"]["status"] == "unchanged"
    assert connector._targets[TARGET][target_id]["state"] == "FINISHED"
    assert connector.started == []


def test_real_sweep_connector_starts_a_sweep_by_registering_an_agent(monkeypatch) -> None:
    import wandb.apis.public.sweeps as public_sweeps

    from wandb_migrate import sweeps as sweeps_mod

    fake_api = SimpleNamespace()
    monkeypatch.setattr(sweeps_mod, "_sweeps_api", lambda: fake_api)
    calls: list[dict[str, Any]] = []

    def fake_register_agent(api: Any, host: str, **kwargs: Any) -> dict[str, Any]:
        calls.append({"api": api, "host": host, **kwargs})
        return {"id": "agent-1"}

    monkeypatch.setattr(public_sweeps, "_register_agent", fake_register_agent)

    SweepConnector().start_sweep(target_path=TARGET, sweep_id="sw-new")

    assert calls == [
        {
            "api": fake_api,
            "host": sweeps_mod.MIGRATION_AGENT_HOST,
            "sweep_id": "sw-new",
            "project": "proj",
            "entity": "tgt",
        }
    ]
