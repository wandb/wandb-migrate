"""Clone W&B Sweeps through a local bundle.

Sweeps are recreated *before* the run surface is imported: the server only
honors run-to-sweep membership at run creation (``UpsertBucket``'s ``sweep``
argument is ignored on the update path), so ``import-sweeps`` first
creates each target sweep and records source-id -> target-id in
``target/sweep_mapping.json``, then ``import-runs`` passes the mapped
target sweep id through ``wandb.Settings(sweep_id=...)`` when it creates
each member run. Runs created that way are *native* sweep members — exactly
what a sweep
agent produces — so the sweep workspace shows them by default.

The fallback for member runs that already exist in the target (bundles imported
in the legacy runs-first order) is ``priorRunsFilters``: the server accepts
prior runs only at sweep creation, stores them on a separate ``priorRuns``
edge that never sets the run's ``sweepName``, and the sweep workspace hides
prior runs from the default view. An existing run can never be converted to a
native member, which is what ``import-sweeps --recreate --yes`` is for: it
deletes the mapped target sweep *and its member runs* so the next
``import-runs`` recreates them natively.

What replays deterministically: the sweep config (method, parameters, metric,
...), display name, terminal state, and run membership. What cannot replay is
server-owned identity: the target server generates the sweep's short id (and
with it the URL), creator, and timestamps, so this surface verifies as
structural rather than exact.

State replay goes through a second mutation: a sweep is created ``PENDING``
and is only moved to the source's terminal state (``FINISHED``/``CANCELED``/
...) once every expected member run is attached — member runs imported later
would otherwise land in a finished sweep. With the recommended order that
finalization happens on a second ``import-sweeps`` pass after
``import-runs``; re-importing is idempotent, so extra passes are no-ops.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from wandb_migrate import __version__
from wandb_migrate import target_precheck
from wandb_migrate.bundle_io import locked_update_json
from wandb_migrate.ledger import JsonlLedger
from wandb_migrate.pressure import (
    http_status_from_exception,
    server_pressure_from_exception,
)
from wandb_migrate.redaction import describe_exception
from wandb_migrate.progress import Stopwatch, emit, format_progress
from wandb_migrate.settle import SETTLE_DELAY_SECONDS, verify_settle_attempts
from wandb_migrate.source_reads import execute_graphql
from wandb_migrate.models import (
    CloneSpec,
    LedgerEvent,
    LedgerStatus,
    ProductArea,
    ProjectRef,
    utc_now_iso,
)


SWEEPS_INDEX = "sweeps/index.jsonl"
SWEEP_MAPPING = "target/sweep_mapping.json"
# The run mapping is owned by runs.py; sweeps read it to translate member run
# ids (source ids in sweep records) into the ids the target actually knows,
# and --recreate writes deletion markers into it (see
# _record_recreate_deletions).
RUN_MAPPING = "target/mapping.json"

# upsertSweep accepts these state transitions from a pending/running sweep
# (see wandb's _set_sweep_state). A source sweep in any other state
# (e.g. PENDING) needs no transition.
_SETTABLE_SWEEP_STATES = ("RUNNING", "PAUSED", "CANCELED", "FINISHED")

# Host name of the agent import-sweeps registers to start a PENDING target
# sweep when the server refuses a direct state change (see start_sweep). A
# fixed label rather than the importing machine's hostname.
MIGRATION_AGENT_HOST = "wandb-migrate"


@dataclass(frozen=True)
class SweepExportOptions:
    sweep_ids: tuple[str, ...] = ()
    sweep_limit: int | None = None


# --------------------------------------------------------------------------- #
# Sweep connector: the only network boundary, injectable for tests.
# --------------------------------------------------------------------------- #


class SweepConnector:
    """Thin wrapper over the W&B sweep APIs.

    Reads go through the public API (project sweep paginator plus a
    lightweight runs listing for membership); writes go through W&B's
    ``upsertSweep``/``setSweepState`` GraphQL mutations — the same mutations
    ``wandb sweep`` uses — because the public API is read-only for sweeps.
    All API specifics live here so the exporter, importer, and verifier operate
    on plain dict records and stay unit-testable with a fake connector.
    """

    def iter_sweeps(self, project_path: str) -> Iterator[dict[str, Any]]:

        api = _sweeps_api()
        ref = ProjectRef.parse(project_path)
        project = api.project(ref.project, entity=ref.entity)
        for sweep in project.sweeps():
            yield _sweep_to_record(sweep)

    def find_sweep(self, project_path: str, sweep_id: str) -> dict[str, Any] | None:
        """The target sweep's record, or ``None`` only when it does not exist.

        Every other read failure re-raises. The importer treats ``None`` as
        "the mapped sweep is gone" and creates a replacement, so a timeout or
        rate-limited read misreported as missing would leave a duplicate
        target sweep and repoint the mapping at it, orphaning the original
        and its native members. wandb-core retries 429/5xx past the Python
        wait, so such failures arrive without a status and must not be
        mistaken for not-found.
        """
        ref = ProjectRef.parse(project_path)
        try:
            sweep = _sweeps_api().sweep(f"{ref.path}/{sweep_id}")
        except Exception as exc:
            if _is_sweep_not_found(exc):
                return None
            raise
        return _sweep_to_record(sweep) if sweep is not None else None

    def run_memberships(self, project_path: str) -> dict[str, list[str]]:
        """Map sweep short id -> native member run ids, from one runs listing.

        ``sweepName`` is part of the runs query's lightweight fragment, so
        membership for every sweep costs a single paginated listing;
        ``include_sweeps=False`` stops the client from hydrating a full Sweep
        object per run. Only *native* members carry ``sweepName``; prior runs
        live on a separate sweep edge and are read by :meth:`prior_run_ids`.
        """
        import wandb

        memberships: dict[str, list[str]] = {}
        runs = wandb.Api().runs(project_path, per_page=100, include_sweeps=False)
        for run in runs:
            sweep_id = getattr(run, "sweep_name", None)
            if sweep_id:
                memberships.setdefault(sweep_id, []).append(run.id)
        return memberships

    def existing_run_ids(self, project_path: str, run_ids: list[str]) -> set[str]:
        """Which of ``run_ids`` already exist in the target project."""
        import wandb

        if not run_ids:
            return set()
        runs = wandb.Api().runs(
            project_path,
            filters={"name": {"$in": list(run_ids)}},
            per_page=100,
            include_sweeps=False,
        )
        return {run.id for run in runs}

    def prior_run_ids(self, project_path: str, sweep_id: str) -> list[str]:
        """Run ids attached to the sweep as prior runs (fallback membership)."""
        ref = ProjectRef.parse(project_path)
        response = execute_graphql(
            _sweeps_api(),
            _SWEEP_PRIOR_RUNS_QUERY,
            {
                "entity": ref.entity,
                "project": ref.project,
                "sweep": sweep_id,
            },
        )
        sweep = (response.get("project") or {}).get("sweep") or {}
        edges = (sweep.get("priorRuns") or {}).get("edges") or []
        return sorted(edge["node"]["name"] for edge in edges if edge.get("node"))

    def create_sweep(
        self,
        *,
        target_path: str,
        config: dict[str, Any],
        display_name: str | None,
        prior_run_ids: list[str],
    ) -> str:
        """Create a target sweep; returns its server-generated short id.

        ``prior_runs`` is the fallback attachment for member runs that already
        exist in the target project: the server accepts prior runs only at
        creation time (``upsertSweep`` rejects ``priorRunsFilters`` on an
        existing sweep), and an existing run can never become a native member
        (``UpsertBucket`` ignores ``sweep`` on the update path). Member runs
        that do not exist yet are attached natively later, when
        ``import-runs`` creates them with this sweep's id.
        """
        from wandb.apis.public.sweeps import _upsert_sweep

        target = ProjectRef.parse(target_path)
        # _upsert_sweep mutates WANDB_ENTITY / WANDB_PROJECT as process
        # defaults; restore them so migrate-batch projects stay isolated.
        saved = {name: os.environ.get(name) for name in ("WANDB_ENTITY", "WANDB_PROJECT")}
        try:
            sweep_obj, _warnings = _upsert_sweep(
                _sweeps_api(),
                config,
                entity=target.entity,
                project=target.project,
                display_name=display_name,
                prior_runs=prior_run_ids or None,
            )
        finally:
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
        return str(sweep_obj["name"])

    def delete_sweep(self, *, target_path: str, sweep_obj_id: str) -> None:
        """Delete a target sweep and its native member runs (--recreate).

        ``deleteRuns=true`` removes only runs whose ``sweepName`` matches —
        prior runs never carry ``sweepName``, so the importer deletes those
        separately via :meth:`delete_run`. Recreating the runs is the only way
        to convert prior-run membership to native membership: existing runs
        cannot be re-attached, so they must be recreated by the next
        ``import-runs`` with the recreated sweep's id.
        """
        del target_path  # the sweep's GraphQL object id is globally unique
        execute_graphql(
            _sweeps_api(),
            _DELETE_SWEEPS_MUTATION,
            {"ids": [sweep_obj_id], "deleteRuns": True},
        )

    def delete_run(self, project_path: str, run_id: str) -> None:
        import wandb

        wandb.Api().run(f"{project_path}/{run_id}").delete(delete_artifacts=False)

    def set_sweep_state(self, *, target_path: str, sweep_id: str, state: str) -> None:
        from wandb.apis.public.sweeps import _set_sweep_state

        target = ProjectRef.parse(target_path)
        _set_sweep_state(
            _sweeps_api(),
            sweep=sweep_id,
            state=state,
            entity=target.entity,
            project=target.project,
        )

    def start_sweep(self, *, target_path: str, sweep_id: str) -> None:
        """Move a PENDING target sweep to RUNNING by registering one agent.

        Servers that route ``upsertSweep`` state changes through the sweep
        state machine accept only a cancel from PENDING; ``createAgent`` is
        the one call that starts a PENDING sweep (it sets RUNNING directly on
        every server version). The agent is registered under the host name
        :data:`MIGRATION_AGENT_HOST` and never heartbeats.
        """
        from wandb.apis.public.sweeps import _register_agent

        target = ProjectRef.parse(target_path)
        _register_agent(
            _sweeps_api(),
            MIGRATION_AGENT_HOST,
            sweep_id=sweep_id,
            project=target.project,
            entity=target.entity,
        )


_SWEEP_PRIOR_RUNS_QUERY = """
query SweepPriorRuns($entity: String!, $project: String!, $sweep: String!) {
    project(name: $project, entityName: $entity) {
        sweep(sweepName: $sweep) {
            priorRuns {
                edges {
                    node {
                        name
                    }
                }
            }
        }
    }
}
"""

_DELETE_SWEEPS_MUTATION = """
mutation DeleteSweeps($ids: [ID!]!, $deleteRuns: Boolean!) {
    deleteSweeps(input: {ids: $ids, deleteRuns: $deleteRuns}) {
        affectedAgents
        affectedRuns
    }
}
"""


def _sweeps_api():
    from wandb_migrate.source_reads import default_wandb_api

    return default_wandb_api()


def _is_sweep_not_found(exc: BaseException) -> bool:
    """Whether a sweep lookup failed because the sweep does not exist.

    The pinned SDK reports a missing sweep (or a project that cannot hold it)
    as ``CommError("Could not find sweep ...")``; an HTTP 404 means the same.
    Server pressure and anything unrecognized are *not* not-found.
    """
    if server_pressure_from_exception(exc) is not None:
        return False
    if http_status_from_exception(exc) == 404:
        return True
    return "could not find sweep" in str(exc).lower()


def _sweep_to_record(sweep: Any) -> dict[str, Any]:
    attrs = getattr(sweep, "_attrs", None) or {}
    try:
        config = sweep.config
    except Exception:
        config = None
    if not isinstance(config, dict):
        config = {}
    return {
        "id": sweep.id,
        "obj_id": attrs.get("id"),
        "display_name": attrs.get("displayName"),
        "config": config,
        "state": getattr(sweep, "state", None),
        "expected_run_count": getattr(sweep, "expected_run_count", None),
        "created_at": _json_safe(attrs.get("createdAt")),
        "url": getattr(sweep, "url", None),
    }


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #


class SweepBundleExporter:
    def __init__(self, connector: SweepConnector | None = None) -> None:
        self._connector = connector or SweepConnector()

    def export(
        self,
        *,
        spec: CloneSpec,
        bundle_root: Path,
        options: SweepExportOptions | None = None,
    ) -> Path:
        options = options or SweepExportOptions()
        bundle_root.mkdir(parents=True, exist_ok=True)
        ledger = JsonlLedger(bundle_root)
        _ensure_clone_spec(bundle_root, spec)

        emit(
            f"listing run memberships from {spec.source.path} "
            "(one pass over all runs) ..."
        )
        memberships = self._connector.run_memberships(spec.source.path)

        emit(
            f"listing sweeps from {spec.source.path} ..."
        )
        wanted = set(options.sweep_ids)
        index_path = bundle_root / SWEEPS_INDEX
        _reset_file(index_path)
        exported = 0
        # Resolve the selected set before the loop so progress can report a
        # real denominator.
        selected = [
            record
            for record in self._connector.iter_sweeps(spec.source.path)
            if not wanted or record["id"] in wanted
        ]
        total = len(selected)
        if options.sweep_limit is not None:
            total = min(total, options.sweep_limit)
        for record in selected:
            record["run_ids"] = sorted(memberships.get(record["id"], []))
            emit(
                f"exporting sweep "
                f"{format_progress(exported + 1, total)}: {record['id']} "
                f"({len(record['run_ids'])} member run(s)) ..."
            )
            _append_jsonl(index_path, record)
            exported += 1
            ledger.append(
                LedgerEvent(
                    stage="export",
                    area=ProductArea.SWEEPS,
                    status=LedgerStatus.SUCCESS,
                    source_id=record["id"],
                    target_id=record["id"],
                    payload={
                        "display_name": record.get("display_name"),
                        "state": record.get("state"),
                        "run_count": len(record["run_ids"]),
                    },
                )
            )
            if options.sweep_limit is not None and exported >= options.sweep_limit:
                break

        manifest_path = bundle_root / "manifest.json"
        manifest = _read_json(manifest_path) if manifest_path.exists() else _base_manifest(spec)
        manifest["surface"] = _append_surface(manifest.get("surface"), "sweeps")
        manifest["sweeps_exported"] = exported
        _write_json(manifest_path, manifest)
        emit(
            f"sweep export complete ({exported} sweep(s) exported)"
        )
        return bundle_root


# --------------------------------------------------------------------------- #
# Import
# --------------------------------------------------------------------------- #


class SweepBundleImporter:
    def __init__(self, connector: SweepConnector | None = None) -> None:
        self._connector = connector or SweepConnector()

    def import_bundle(
        self,
        *,
        bundle_root: Path,
        target: ProjectRef | None = None,
        apply: bool = False,
        recreate: bool = False,
        sweep_ids: tuple[str, ...] = (),
    ) -> Path:
        spec = CloneSpec.model_validate_json((bundle_root / "clone_spec.json").read_text())
        target = target or spec.target
        # upsertSweep is the one importing mutation that cannot create a missing
        # project, and import-sweeps is the first command in the recommended
        # order — so the shared precheck matters most here.
        if apply:
            target_precheck.ensure_target_project(target)
        ledger = JsonlLedger(bundle_root)

        mapping_path = bundle_root / SWEEP_MAPPING
        mapping = _read_json(mapping_path) if mapping_path.exists() else {"sweeps": {}}
        mapping.setdefault("sweeps", {})

        # Sweep records carry member runs as *source* ids; runs re-imported
        # under -rN repair ids exist in the target only under the mapped id,
        # so every target-side membership check below translates first.
        translation = _run_id_translation(bundle_root, target)

        records = _read_jsonl(bundle_root / SWEEPS_INDEX)
        if sweep_ids:
            wanted = set(sweep_ids)
            records = [record for record in records if record["id"] in wanted]
            missing = sorted(wanted - {record["id"] for record in records})
            if missing:
                emit(
                    f"warning: --sweep-id matched nothing in the bundle "
                    f"for: {', '.join(missing)}"
                )
        emit(
            f"importing {len(records)} sweep(s) into {target.path} "
            f"({'writing' if apply else 'dry-run'}"
            f"{', recreate' if recreate and apply else ''}) ..."
        )
        # One lightweight pass over the target's runs covers native membership
        # for every sweep this import touches.
        target_memberships: dict[str, list[str]] = (
            self._connector.run_memberships(target.path) if apply and records else {}
        )
        # Lazily fetched target sweep listing, shared by every adoption scan
        # in this pass (only sweeps without an applied mapping entry need it).
        target_sweeps: list[dict[str, Any]] | None = None
        errors: list[dict[str, Any]] = []
        for position, record in enumerate(records, start=1):
            source_id = record["id"]
            existing = mapping["sweeps"].get(source_id) or {}
            applied_before = bool(existing.get("applied"))
            try:
                if apply:
                    emit(
                        f"importing sweep {format_progress(position, len(records))}: {source_id} "
                        f"({len(record.get('run_ids') or [])} member run(s)) ..."
                    )
                    entry = None
                    if not applied_before:
                        if target_sweeps is None:
                            target_sweeps = list(
                                self._connector.iter_sweeps(target.path)
                            )
                        candidate = _adoptable_target_sweep(
                            target_sweeps, mapping["sweeps"], record
                        )
                        if candidate is not None:
                            # A matching unmapped sweep already exists on the
                            # target — almost certainly created by a import pass
                            # that died before recording its mapping entry.
                            # Claim it instead of creating a duplicate.
                            emit(
                                f"  adopting existing target sweep "
                                f"{candidate['id']} for {source_id} (matching "
                                "unmapped sweep, likely from an interrupted "
                                "import)"
                            )
                            entry = self._update_sweep(
                                record,
                                target,
                                candidate,
                                sorted(record.get("run_ids") or []),
                                target_memberships,
                                translation,
                            )
                            entry["adopted"] = True
                        else:
                            # Write-ahead marker: if the create below succeeds
                            # but the process dies before the applied entry is
                            # written, the rerun sees no applied entry and the
                            # adoption scan above picks the orphan up.
                            mapping["sweeps"][source_id] = {
                                "target_id": None,
                                "target_project": target.path,
                                "applied": False,
                                "status": "creating",
                                "attached_run_ids": [],
                            }
                            _write_json(mapping_path, mapping)
                    if entry is None:
                        entry = self._import_sweep(
                            bundle_root,
                            record,
                            target,
                            existing,
                            applied_before,
                            target_memberships,
                            recreate,
                            translation,
                        )
                    emit(
                        f"  sweep {source_id} -> {entry['target_id']} "
                        f"({entry['status']})"
                    )
                    status, message = LedgerStatus.SUCCESS, entry["status"]
                else:
                    entry = {
                        "target_id": existing.get("target_id"),
                        "target_project": target.path,
                        "applied": applied_before,
                        "status": "dry-run",
                        "attached_run_ids": list(existing.get("attached_run_ids") or []),
                    }
                    status, message = LedgerStatus.SKIP, "dry-run"
                mapping["sweeps"][source_id] = entry
                _write_json(mapping_path, mapping)
                ledger.append(
                    LedgerEvent(
                        stage="import",
                        area=ProductArea.SWEEPS,
                        status=status,
                        source_id=source_id,
                        target_id=entry.get("target_id"),
                        message=message,
                        payload={"attached_runs": len(entry.get("attached_run_ids") or [])},
                    )
                )
            except Exception as exc:
                # One broken sweep must not abort the rest of the pass.
                # Record it and continue; verify is the gate (matching the
                # runs/artifacts/reports importers).
                _record_sweep_error(
                    exc,
                    source_id=source_id,
                    existing=existing,
                    target=target,
                    mapping=mapping,
                    mapping_path=mapping_path,
                    ledger=ledger,
                    errors=errors,
                    announce=apply,
                )
                if server_pressure_from_exception(exc) is not None:
                    raise
                continue

        imported_runs = (
            _imported_run_ids(bundle_root, target) if apply and records else set()
        )
        if imported_runs:
            self._settle_awaiting_sweeps(
                records=records,
                target=target,
                mapping=mapping,
                mapping_path=mapping_path,
                ledger=ledger,
                translation=translation,
                imported_runs=imported_runs,
                errors=errors,
            )

        emit(
            f"sweep import complete ({len(records) - len(errors)}/{len(records)} "
            f"sweep(s) {'imported' if apply else 'planned'}"
            f"{f', {len(errors)} failed' if errors else ''})"
        )
        # Members target/mapping.json already records as imported are the
        # settle loop's to report; only members never imported need import-runs.
        if apply and any(
            run_id not in imported_runs
            for entry in mapping["sweeps"].values()
            for run_id in entry.get("pending_run_ids") or ()
        ):
            emit(
                "some member runs are not in the target yet; run "
                "`import-runs` to create them as native sweep members, then "
                "`import-sweeps` again to finalize sweep states"
            )
        return mapping_path

    def _settle_awaiting_sweeps(
        self,
        *,
        records: list[dict[str, Any]],
        target: ProjectRef,
        mapping: dict[str, Any],
        mapping_path: Path,
        ledger: JsonlLedger,
        translation: dict[str, str],
        imported_runs: set[str],
        errors: list[dict[str, Any]],
    ) -> None:
        """Re-check sweeps whose already-imported members the target does not show yet.

        On multi-tenant backends the runs listing can lag or stay cached for
        ~60s, so pass 2 right after ``import-runs`` can still read a member
        that was created natively as missing — absent from the target
        (``awaiting-runs``) or present but not attached (``needs-recreate``),
        depending on which of the two runs queries is stale. Wait up to the
        shared settle window only while ``target/mapping.json`` confirms those
        members were imported into this target; every other sweep is final
        after the main pass. A genuinely unattached imported member therefore
        costs one settle window before it is reported ``needs-recreate``.

        Each re-check runs under the main pass's error contract: a failing
        sweep is recorded as an error and the others keep settling; only
        server pressure aborts the pass.
        """
        settling = [
            record
            for record in records
            if _awaits_imported_members(
                mapping["sweeps"].get(record["id"]) or {}, imported_runs
            )
        ]
        settle_attempts = verify_settle_attempts() if settling else 0
        if not settling or settle_attempts <= 0:
            return
        emit(
            f"{len(settling)} sweep(s) awaiting target runs listing to reflect "
            f"imported member run(s); re-checking for up to "
            f"{int(settle_attempts * SETTLE_DELAY_SECONDS)}s ..."
        )
        for _attempt in range(settle_attempts):
            if not settling:
                break
            time.sleep(SETTLE_DELAY_SECONDS)
            try:
                target_memberships = self._connector.run_memberships(target.path)
            except Exception as exc:
                if server_pressure_from_exception(exc) is not None:
                    raise
                # Every settling sweep keeps the classification the main pass
                # recorded; the next import-sweeps pass re-checks them.
                emit(
                    f"  could not re-list target runs while settling "
                    f"({describe_exception(exc)}); stopping the re-check"
                )
                break
            still_settling: list[dict[str, Any]] = []
            for record in settling:
                source_id = record["id"]
                existing = mapping["sweeps"].get(source_id) or {}
                try:
                    target_sweep = self._connector.find_sweep(
                        target.path, existing["target_id"]
                    )
                    if target_sweep is None:
                        # Deleted on the target meanwhile; the next pass
                        # recreates it from the mapping.
                        continue
                    entry = self._update_sweep(
                        record,
                        target,
                        target_sweep,
                        sorted(record.get("run_ids") or []),
                        target_memberships,
                        translation,
                        announce=False,
                    )
                except Exception as exc:
                    _record_sweep_error(
                        exc,
                        source_id=source_id,
                        existing=existing,
                        target=target,
                        mapping=mapping,
                        mapping_path=mapping_path,
                        ledger=ledger,
                        errors=errors,
                        announce=True,
                    )
                    if server_pressure_from_exception(exc) is not None:
                        raise
                    continue
                mapping["sweeps"][source_id] = entry
                _write_json(mapping_path, mapping)
                if _awaits_imported_members(entry, imported_runs):
                    still_settling.append(record)
                else:
                    emit(
                        f"  sweep {source_id} -> {entry['target_id']} "
                        f"({entry['status']})"
                    )
                    ledger.append(
                        LedgerEvent(
                            stage="import",
                            area=ProductArea.SWEEPS,
                            status=LedgerStatus.SUCCESS,
                            source_id=source_id,
                            target_id=entry.get("target_id"),
                            message=entry["status"],
                            payload={
                                "attached_runs": len(
                                    entry.get("attached_run_ids") or []
                                )
                            },
                        )
                    )
            settling = still_settling

        # A sweep still settling keeps its main-pass classification; say why
        # instead of letting the closing hint send the operator to import-runs
        # for members the run mapping already records as imported.
        still_absent = [
            record["id"]
            for record in settling
            if mapping["sweeps"][record["id"]].get("status") == "awaiting-runs"
        ]
        still_unattached = [
            record["id"]
            for record in settling
            if mapping["sweeps"][record["id"]].get("status") == "needs-recreate"
        ]
        if still_absent:
            emit(
                f"{len(still_absent)} sweep(s) still do not list member run(s) "
                "that target/mapping.json records as imported "
                f"({', '.join(still_absent[:10])}); re-run import-sweeps once "
                "the target catches up, or raise WANDB_MIGRATE_VERIFY_SETTLE_SECONDS"
            )
        if still_unattached:
            emit(
                f"{len(still_unattached)} sweep(s) still show imported member "
                f"run(s) as unattached ({', '.join(still_unattached[:10])}); if "
                "a later import-sweeps pass still reports needs-recreate, "
                "re-import them natively with `import-sweeps --recreate --yes` "
                "then `import-runs`"
            )

    def _import_sweep(
        self,
        bundle_root: Path,
        record: dict[str, Any],
        target: ProjectRef,
        existing: dict[str, Any],
        applied_before: bool,
        target_memberships: dict[str, list[str]],
        recreate: bool,
        translation: dict[str, str],
    ) -> dict[str, Any]:
        run_ids = sorted(record.get("run_ids") or [])

        if applied_before:
            target_id = existing["target_id"]
            target_sweep = self._connector.find_sweep(target.path, target_id)
            if target_sweep is not None and recreate:
                emit(
                    f"  deleting target sweep {target_id} and its member "
                    "run(s) for native re-importing ..."
                )
                deleted_target_ids: set[str] = set()
                # deleteSweeps(deleteRuns=true) only removes native members
                # (runs whose sweepName matches); prior runs must go one by
                # one, before the sweep that references them is deleted.
                for run_id in self._connector.prior_run_ids(target.path, target_id):
                    self._connector.delete_run(target.path, run_id)
                    deleted_target_ids.add(run_id)
                deleted_target_ids.update(target_memberships.get(target_id, []))
                self._connector.delete_sweep(
                    target_path=target.path, sweep_obj_id=target_sweep["obj_id"]
                )
                # Expected members that were in the target but attached to
                # nothing (legacy import order) must go too, or the recreated
                # sweep would just re-attach them as prior runs.
                for run_id in sorted(
                    self._connector.existing_run_ids(
                        target.path,
                        sorted({translation.get(run_id, run_id) for run_id in run_ids}),
                    )
                ):
                    self._connector.delete_run(target.path, run_id)
                    deleted_target_ids.add(run_id)
                # The server reserves deleted run ids, so none of these can be
                # recreated as-is (wandb.init would hang on silent 409 retries
                # until its timeout). Mark them in the shared run mapping: the
                # next plain `import-runs` sees the marks and lands each run
                # under a fresh -rN repair id.
                _record_recreate_deletions(bundle_root, target, deleted_target_ids)
                target_sweep = None
            if target_sweep is None:
                # The mapped sweep is gone on the target (deleted there, or
                # just deleted by --recreate): create it from scratch.
                return self._create_sweep(record, target, run_ids, translation)
            return self._update_sweep(
                record, target, target_sweep, run_ids, target_memberships, translation
            )

        return self._create_sweep(record, target, run_ids, translation)

    def _create_sweep(
        self,
        record: dict[str, Any],
        target: ProjectRef,
        run_ids: list[str],
        translation: dict[str, str],
    ) -> dict[str, Any]:
        # Member runs that already exist in the target can only ever attach as
        # prior runs, and only at creation time. Runs not in the target yet
        # attach natively later, when `import-runs` creates them with
        # this sweep's id from the mapping. Existence is checked under the
        # *mapped* target ids (repaired members live under -rN ids); the
        # mapping entry keeps reporting source ids.
        translated = {run_id: translation.get(run_id, run_id) for run_id in run_ids}
        already_in_target = self._connector.existing_run_ids(
            target.path, sorted(set(translated.values()))
        )
        prior_source_ids = sorted(
            run_id for run_id in run_ids if translated[run_id] in already_in_target
        )
        prior_target_run_ids = sorted(
            translated[run_id] for run_id in prior_source_ids
        )
        pending_run_ids = [
            run_id for run_id in run_ids if translated[run_id] not in already_in_target
        ]
        if prior_source_ids:
            emit(
                f"  {len(prior_source_ids)} member run(s) already exist in "
                f"{target.path}; attaching as prior runs (hidden by default in "
                "the sweep workspace). For native membership, re-import with "
                "`import-sweeps --recreate --yes` then `import-runs`."
            )

        target_id = self._connector.create_sweep(
            target_path=target.path,
            config=record.get("config") or {},
            display_name=record.get("display_name"),
            prior_run_ids=prior_target_run_ids,
        )
        # A fresh sweep is PENDING; it moves to the source's terminal state
        # only once every expected member run is attached — otherwise the
        # second import-sweeps pass (after `import-runs`) finalizes it.
        if not pending_run_ids:
            self._replay_state(record, target, "PENDING", target_id)
        return {
            "target_id": target_id,
            "target_project": target.path,
            "applied": True,
            "status": "imported" if not pending_run_ids else "imported-awaiting-runs",
            "attached_run_ids": prior_source_ids,
            "prior_run_ids": prior_source_ids,
            "pending_run_ids": pending_run_ids,
        }

    def _update_sweep(
        self,
        record: dict[str, Any],
        target: ProjectRef,
        target_sweep: dict[str, Any],
        run_ids: list[str],
        target_memberships: dict[str, list[str]],
        translation: dict[str, str],
        *,
        announce: bool = True,
    ) -> dict[str, Any]:
        """Reconcile an existing target sweep against expected membership.

        Attachment itself is not possible here — prior runs only attach at
        sweep creation and existing runs cannot become native members — so
        this pass classifies each expected member (attached / pending native
        creation / unattachable) and finalizes the sweep state once membership
        is complete. Expected member ids are source ids; the target knows a
        repaired member only under its mapped -rN id, so every check
        translates through the run mapping first (the entry keeps reporting
        source ids).
        """
        target_id = target_sweep["id"]
        native = set(target_memberships.get(target_id, []))
        prior = set(self._connector.prior_run_ids(target.path, target_id))
        attached = native | prior
        translated = {run_id: translation.get(run_id, run_id) for run_id in run_ids}
        missing = [run_id for run_id in run_ids if translated[run_id] not in attached]
        # Missing runs that already exist in the target cannot be attached by
        # any mutation; only deleting and recreating them (--recreate) helps.
        in_target = self._connector.existing_run_ids(
            target.path, sorted({translated[run_id] for run_id in missing})
        )
        unattachable = sorted(
            run_id for run_id in missing if translated[run_id] in in_target
        )
        pending = [run_id for run_id in missing if translated[run_id] not in in_target]
        # The settle loop re-reads the same sweep every few seconds and
        # reports once at the end, so it passes announce=False.
        if unattachable and announce:
            emit(
                f"  sweep {target_id}: {len(unattachable)} member run(s) "
                "exist in the target but cannot be attached to an existing sweep "
                f"({', '.join(unattachable[:10])}). Re-import natively with "
                "`import-sweeps --recreate --yes` then `import-runs`."
            )

        complete = not missing
        if complete:
            self._replay_state(record, target, target_sweep.get("state"), target_id)

        if unattachable:
            status = "needs-recreate"
        elif pending:
            status = "awaiting-runs"
        else:
            status = "unchanged"
        return {
            "target_id": target_id,
            "target_project": target.path,
            "applied": True,
            "status": status,
            "attached_run_ids": sorted(
                run_id for run_id in run_ids if translated[run_id] in attached
            ),
            "prior_run_ids": sorted(
                run_id for run_id in run_ids if translated[run_id] in prior
            ),
            "pending_run_ids": pending,
            "unattachable_run_ids": unattachable,
        }

    def _replay_state(
        self,
        record: dict[str, Any],
        target: ProjectRef,
        target_state: str | None,
        target_id: str,
    ) -> None:
        desired = _normalized_state(record.get("state"))
        current = _normalized_state(target_state)
        if desired == current or desired not in _SETTABLE_SWEEP_STATES:
            return
        # setSweepState only transitions out of pending/running/paused; a
        # target sweep already in another terminal state stays as-is and
        # verify reports the drift.
        if current not in (None, "PENDING", "RUNNING", "PAUSED"):
            return
        try:
            self._connector.set_sweep_state(
                target_path=target.path, sweep_id=target_id, state=desired
            )
            return
        except Exception as exc:
            # A fresh target sweep is PENDING, and servers that route
            # upsertSweep through the sweep state machine let a user request
            # move it only to CANCELED ("PENDING sweeps cannot be stopped" /
            # "cannot be resumed"); the SDK itself refuses to pause a PENDING
            # sweep. Only an agent registering starts it. Decide on the
            # sweep's re-read state rather than the server's wording.
            if (
                current != "PENDING"
                or desired == "CANCELED"
                or server_pressure_from_exception(exc) is not None
            ):
                raise
            refreshed = self._connector.find_sweep(target.path, target_id)
            refreshed_state = _normalized_state((refreshed or {}).get("state"))
            if refreshed_state == desired:
                return  # the change landed despite the error response
            if refreshed_state != "PENDING":
                raise
        # Re-runs are safe: once started, the sweep reads RUNNING, so the next
        # pass goes straight to the direct change above without a new agent.
        self._connector.start_sweep(target_path=target.path, sweep_id=target_id)
        if desired != "RUNNING":
            self._connector.set_sweep_state(
                target_path=target.path, sweep_id=target_id, state=desired
            )


def _adoptable_target_sweep(
    target_sweeps: list[dict[str, Any]],
    mapping_entries: dict[str, Any],
    record: dict[str, Any],
) -> dict[str, Any] | None:
    """A target sweep an interrupted import created but never recorded.

    Matches on the full replayed identity — config and display name — and
    only among sweeps no mapping entry points at, so pre-existing target
    sweeps and already-mapped ones are never claimed. Deliberately
    conservative: any difference means "not ours", and the importer creates a
    fresh sweep instead.
    """
    mapped_ids = {
        entry.get("target_id")
        for entry in mapping_entries.values()
        if entry.get("target_id")
    }
    for candidate in sorted(target_sweeps, key=lambda item: str(item.get("id"))):
        if not candidate.get("id") or candidate["id"] in mapped_ids:
            continue
        if (candidate.get("display_name") or None) != (
            record.get("display_name") or None
        ):
            continue
        if (candidate.get("config") or {}) != (record.get("config") or {}):
            continue
        return candidate
    return None


def _run_id_translation(bundle_root: Path, target: ProjectRef) -> dict[str, str]:
    """Applied source-run-id -> target-run-id renames from run-import passes.

    Mirrors ``runs._target_run_ids``: read from the shared run mapping, only
    entries imported into *this* target project apply, and identity entries
    are dropped so an absent key means "target id equals source id". Sweep
    records carry member runs as source ids, so every target-side membership
    check must look for the mapped id — a member re-imported under a ``-rN``
    repair id (``--replace-existing-runs``, or the re-import after
    ``--recreate``) would otherwise count as missing forever.
    """
    path = bundle_root / RUN_MAPPING
    if not path.exists():
        return {}
    runs = json.loads(path.read_text()).get("runs") or {}
    return {
        source_id: entry["target_id"]
        for source_id, entry in runs.items()
        if entry.get("target_id")
        and entry["target_id"] != source_id
        and entry.get("target_project") == target.path
    }


def _imported_run_ids(bundle_root: Path, target: ProjectRef) -> set[str]:
    """Source run ids recorded as imported into ``target`` in target/mapping.json."""
    path = bundle_root / RUN_MAPPING
    if not path.exists():
        return set()
    runs = json.loads(path.read_text()).get("runs") or {}
    return {
        source_id
        for source_id, entry in runs.items()
        if isinstance(entry, dict)
        and entry.get("target_id")
        and entry.get("target_project") == target.path
        and not entry.get("status")
    }


def _awaits_imported_members(entry: dict[str, Any], imported_runs: set[str]) -> bool:
    """Whether a sweep entry's only gap may be members the target lists late.

    ``awaiting-runs`` names members the target does not show at all, and
    ``needs-recreate`` names members it shows but not as attached. A lagging
    runs listing produces either shape for members ``import-runs`` just
    created natively, so both are worth re-checking — but only while the run
    mapping confirms at least one of those members was imported.
    """
    status = entry.get("status")
    if status == "awaiting-runs":
        candidates = entry.get("pending_run_ids") or ()
    elif status == "needs-recreate":
        candidates = entry.get("unattachable_run_ids") or ()
    else:
        return False
    return bool(entry.get("target_id")) and any(
        run_id in imported_runs for run_id in candidates
    )


def _record_sweep_error(
    exc: BaseException,
    *,
    source_id: str,
    existing: dict[str, Any],
    target: ProjectRef,
    mapping: dict[str, Any],
    mapping_path: Path,
    ledger: JsonlLedger,
    errors: list[dict[str, Any]],
    announce: bool,
) -> None:
    """Record one sweep's import failure in the ledger, mapping, and pass errors.

    The entry keeps the sweep's target id and applied flag, so the next pass
    re-checks the same target sweep instead of creating another.
    """
    detail = describe_exception(exc)
    ledger.append(
        LedgerEvent(
            stage="import",
            area=ProductArea.SWEEPS,
            status=LedgerStatus.ERROR,
            source_id=source_id,
            error_type=type(exc).__name__,
            message=str(exc),
        )
    )
    mapping["sweeps"][source_id] = {
        "target_id": existing.get("target_id"),
        "target_project": target.path,
        "applied": bool(existing.get("applied")),
        "status": f"error: {detail}",
        "attached_run_ids": list(existing.get("attached_run_ids") or []),
    }
    _write_json(mapping_path, mapping)
    errors.append({"id": source_id, "error": detail})
    if announce:
        emit(f"  sweep import error: {source_id} -> {detail}")


def _record_recreate_deletions(
    bundle_root: Path, target: ProjectRef, deleted_target_ids: set[str]
) -> None:
    """Mark member runs deleted by ``--recreate`` in the shared run mapping.

    The server reserves deleted run ids, so these runs can never be recreated
    under the ids just deleted — ``wandb.init`` would hang on silent 409
    retries until its init timeout. Each deleted run's mapping entry becomes
    a ``deleted-by-recreate`` marker carrying the tombstoned id as
    ``prior_target_id``; a plain ``import-runs`` reads the markers and lands
    each run under a fresh ``-rN`` repair id instead (see
    ``runs._recreate_deleted_ids``). The write merges under the mapping's
    advisory lock because the run mapping is shared with run-import passes.
    """
    if not deleted_target_ids:
        return

    def _mark(current: dict[str, Any]) -> dict[str, Any]:
        current.setdefault("runs", {})
        runs = current["runs"]
        # Deleted ids are *target* ids; the mapping is keyed by source id, so
        # renamed runs (earlier repairs) resolve back through their entry and
        # everything else falls back to identity (target id == source id).
        by_target_id = {
            entry["target_id"]: source_id
            for source_id, entry in runs.items()
            if entry.get("target_id") and entry.get("target_project") == target.path
        }
        for target_run_id in sorted(deleted_target_ids):
            source_id = by_target_id.get(target_run_id, target_run_id)
            entry = dict(runs.get(source_id) or {})
            entry.update(
                {
                    "target_id": None,
                    "target_project": target.path,
                    "status": "deleted-by-recreate",
                    "prior_target_id": target_run_id,
                }
            )
            runs[source_id] = entry
        return current

    locked_update_json(bundle_root / RUN_MAPPING, _mark, default={"runs": {}})


# --------------------------------------------------------------------------- #
# Verify
# --------------------------------------------------------------------------- #

# Freshly imported sweeps can read back stale: the runs listing behind
# membership and the state set by the finalization pass both propagate on a
# backend delay. The window is the shared verify settle window (default one
# minute in 5s steps), the same one the verify-runs polls use.


class SweepParityVerifier:
    def __init__(self, connector: SweepConnector | None = None) -> None:
        self._connector = connector or SweepConnector()

    def verify(
        self,
        *,
        bundle_root: Path,
        target: ProjectRef | None = None,
        out: Path | None = None,
    ) -> dict[str, Any]:
        spec = CloneSpec.model_validate_json((bundle_root / "clone_spec.json").read_text())
        source, target = spec.source, target or spec.target
        expected = _read_jsonl(bundle_root / SWEEPS_INDEX)

        mapping_path = bundle_root / SWEEP_MAPPING
        mapping = (_read_json(mapping_path) if mapping_path.exists() else {}).get("sweeps") or {}
        translation = _run_id_translation(bundle_root, target)
        stopwatch = Stopwatch()

        emit(
            f"verifying {len(expected)} sweep(s) against {target.path} "
            "(one membership pass over all target runs) ..."
        )
        target_memberships = (
            self._connector.run_memberships(target.path) if expected else {}
        )

        report: dict[str, Any] = {
            "generated_at": utc_now_iso(),
            "source": source.model_dump(mode="json"),
            "target": target.model_dump(mode="json"),
            "surface": "sweeps",
            "sweeps": [],
            "summary": {},
            "caveats": [
                "sweep short id, URL, creator, and timestamps are server-generated and excluded from comparison",
                "membership counts native members (runs created with the sweep id) and prior runs (fallback for runs that predate the target sweep) together; prior runs are hidden by default in the sweep workspace",
                "membership follows the run mapping: a member re-imported under a -rN repair id counts as its mapped target run",
                "sweeps read back with a pending/running state or with missing-but-no-extra members are re-checked for up to the verify settle window (default one minute, --verify-settle-seconds) (backend listing and state propagation lag); mismatches that persist still fail",
                "missing_run_details diagnoses each missing member: exists_in_target true means the run is in the target but attached to nothing (fix with the import-sweeps --recreate --yes cycle), false means the run is not imported yet (run import-runs)",
                "prior_member_run_ids lists members attached as prior runs, which the sweep workspace hides by default; it is informational and does not fail verification",
                "runs are not created by a sweep agent; agent records and per-run sweep provenance beyond membership are not replayed",
                "display name is compared only when the source sweep has one (the fallback title is the sweep id, which cannot be preserved)",
                "expected_run_count derives from the replayed config and is not compared directly",
                "unmapped_target_sweep_ids lists target sweeps no applied mapping entry accounts for (pre-existing sweeps, or duplicates from an interrupted import); they are informational and do not fail verification",
            ],
        }

        results: dict[str, dict[str, Any]] = {}
        for position, record in enumerate(expected, start=1):
            emit(
                f"verifying sweep {format_progress(position, len(expected))}: "
                f"{record['id']} ..."
            )
            results[record["id"]] = self._check_sweep(
                record,
                mapping.get(record["id"]) or {},
                target,
                target_memberships,
                translation,
            )

        # Right after an import, a sweep can read back mid-settle: state not
        # yet propagated (PENDING/RUNNING) or member runs missing from the
        # lagging runs listing. Re-check only those sweeps for up to the
        # shared settle window — the same allowance verify-runs gives its
        # target reads — so a verify chained directly after import-sweeps
        # does not fail on backend lag. Real drift (config, display name,
        # extra members) is never retried.
        unsettled = [
            record
            for record in expected
            if _transient_mismatches_only(results[record["id"]])
        ]
        settle_attempts = verify_settle_attempts()
        if unsettled:
            emit(
                f"{len(unsettled)} sweep(s) may still be settling "
                "(pending state or lagging membership); re-checking for up to "
                f"{int(settle_attempts * SETTLE_DELAY_SECONDS)}s ..."
            )
        for _attempt in range(settle_attempts):
            if not unsettled:
                break
            time.sleep(SETTLE_DELAY_SECONDS)
            target_memberships = self._connector.run_memberships(target.path)
            still_unsettled = []
            for record in unsettled:
                result = self._check_sweep(
                    record,
                    mapping.get(record["id"]) or {},
                    target,
                    target_memberships,
                    translation,
                )
                results[record["id"]] = result
                if _transient_mismatches_only(result):
                    still_unsettled.append(record)
            unsettled = still_unsettled

        ok_count = 0
        failed: list[str] = []
        for record in expected:
            result = results[record["id"]]
            report["sweeps"].append(result)
            if result["ok"]:
                ok_count += 1
            else:
                failed.append(record["id"])

        # Target sweeps no applied mapping entry points at. These are either
        # sweeps that predate the clone or duplicates left by a import that
        # crashed between creating a sweep and recording it; the importer's
        # adoption scan prevents new duplicates, and this listing surfaces any
        # that already exist. Informational: pre-existing target sweeps are
        # legitimate, so this never fails verification.
        mapped_target_ids = {
            entry.get("target_id")
            for entry in mapping.values()
            if entry.get("applied") and entry.get("target_id")
        }
        actual_target_ids = (
            {record["id"] for record in self._connector.iter_sweeps(target.path)}
            if expected
            else set()
        )
        unmapped_target_ids = sorted(actual_target_ids - mapped_target_ids)

        report["summary"] = {
            "ok": not failed,
            "sweeps_checked": len(expected),
            "sweeps_ok": ok_count,
            "sweeps_failed": len(failed),
            "failed_sweep_ids": failed[:100],
            "unmapped_target_sweep_ids": unmapped_target_ids[:100],
        }
        emit(
            f"sweep verification complete ({ok_count}/{len(expected)} ok"
            f"{f', {len(failed)} failed' if failed else ''})"
        )
        if unmapped_target_ids:
            preview = ", ".join(unmapped_target_ids[:10])
            suffix = " ..." if len(unmapped_target_ids) > 10 else ""
            emit(
                f"{len(unmapped_target_ids)} target sweep(s) not "
                "accounted for by the import mapping (pre-existing or duplicates "
                f"from an interrupted import): {preview}{suffix}"
            )
        report["timing"] = stopwatch.timing()
        emit(f"sweep verification finished in {stopwatch.elapsed_text()}")
        out = out or bundle_root / "target" / "sweep_verification.json"
        _write_json(out, report)
        return report

    def _check_sweep(
        self,
        record: dict[str, Any],
        mapping_entry: dict[str, Any],
        target: ProjectRef,
        target_memberships: dict[str, list[str]],
        translation: dict[str, str],
    ) -> dict[str, Any]:
        """One full verification read of a single sweep, plus diagnostics."""
        target_id = (
            mapping_entry.get("target_id") if mapping_entry.get("applied") else None
        )
        actual = None
        read_error: str | None = None
        if target_id:
            try:
                actual = self._connector.find_sweep(target.path, target_id)
            except Exception as exc:
                # find_sweep returns None only for a sweep that does not
                # exist; any other failure fails this sweep's check under its
                # real cause instead of aborting the whole verify.
                if server_pressure_from_exception(exc) is not None:
                    raise
                read_error = describe_exception(exc)
        if read_error is not None:
            result = _verify_sweep(record, None, [], translation)
            result["mismatches"] = [f"target sweep could not be read: {read_error}"]
            return result
        prior_ids: set[str] = set()
        actual_run_ids: list[str] = []
        if target_id and actual is not None:
            # Prior runs never carry sweepName, so membership is the union
            # of the native listing and the sweep's priorRuns edge.
            prior_ids = set(self._connector.prior_run_ids(target.path, target_id))
            actual_run_ids = sorted(
                set(target_memberships.get(target_id, [])) | prior_ids
            )
        result = _verify_sweep(record, actual, actual_run_ids, translation)
        if prior_ids:
            # Informational: prior runs count as members here, but the sweep
            # workspace hides them by default — the operator looking at the
            # UI sees fewer runs than verification counts. Native membership
            # requires the --recreate cycle.
            result["prior_member_run_ids"] = sorted(prior_ids)
        missing = result.get("missing_run_ids") or []
        if missing:
            translated = {
                run_id: translation.get(run_id, run_id) for run_id in missing
            }
            exists = self._connector.existing_run_ids(
                target.path, sorted(set(translated.values()))
            )
            # Split the missing members into the two very different repairs:
            # a run that exists in the target but is attached to nothing can
            # only become a member through the --recreate cycle, while a run
            # that is not in the target at all just needs import-runs.
            result["missing_run_details"] = [
                {
                    "id": run_id,
                    "target_id": translated[run_id],
                    "exists_in_target": translated[run_id] in exists,
                }
                for run_id in missing
            ]
        return result


def _transient_mismatches_only(result: dict[str, Any]) -> bool:
    """True when every mismatch could still settle on backend lag.

    Two shapes settle on their own shortly after an import: a sweep read back
    in a not-yet-final state (PENDING/RUNNING while the finalization pass's
    state write propagates) and membership where runs are missing but none
    are extra (freshly created member runs lag the runs listing). Anything
    else — config or display-name drift, extra members, a missing target
    sweep — is real, and retrying cannot fix it.
    """
    mismatches = result.get("mismatches") or []
    if result.get("ok") or not mismatches:
        return False
    for mismatch in mismatches:
        if mismatch.startswith("state:") and result.get("actual_state") in (
            "PENDING",
            "RUNNING",
        ):
            continue
        if (
            mismatch.startswith("membership differs")
            and result.get("missing_run_ids")
            and not result.get("extra_run_ids")
        ):
            continue
        return False
    return True


def _verify_sweep(
    expected: dict[str, Any],
    actual: dict[str, Any] | None,
    actual_run_ids: list[str],
    translation: dict[str, str],
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "id": expected["id"],
        "display_name": expected.get("display_name"),
        "ok": False,
        "mismatches": [],
    }
    if actual is None:
        result["mismatches"].append("target sweep missing (no applied mapping or not found)")
        return result
    result["target_id"] = actual["id"]

    if (expected.get("config") or {}) != (actual.get("config") or {}):
        result["mismatches"].append("config differs")

    expected_state = _normalized_state(expected.get("state"))
    actual_state = _normalized_state(actual.get("state"))
    result["actual_state"] = actual_state
    if expected_state != actual_state:
        result["mismatches"].append(
            f"state: expected {expected_state!r}, got {actual_state!r}"
        )

    # The title fallback chain is displayName -> config name -> sweep id; the
    # id leg cannot match (server-generated), so only an explicit source
    # display name is comparable. Config-name titles are covered by the
    # config comparison above.
    if expected.get("display_name") and expected.get("display_name") != actual.get(
        "display_name"
    ):
        result["mismatches"].append(
            f"display_name: expected {expected.get('display_name')!r}, "
            f"got {actual.get('display_name')!r}"
        )

    # Expected members are source ids; the target knows repaired members only
    # under their mapped -rN ids, so compare under translation and report
    # missing runs by source id (annotated with the mapped id when renamed).
    expected_run_ids = sorted(expected.get("run_ids") or [])
    translated = {
        run_id: translation.get(run_id, run_id) for run_id in expected_run_ids
    }
    expected_target_ids = sorted(translated.values())
    if expected_target_ids != actual_run_ids:
        actual_set = set(actual_run_ids)
        missing = sorted(
            run_id
            for run_id in expected_run_ids
            if translated[run_id] not in actual_set
        )
        extra = sorted(actual_set - set(expected_target_ids))
        result["missing_run_ids"] = missing
        result["extra_run_ids"] = extra
        labeled_missing = [
            run_id
            if translated[run_id] == run_id
            else f"{run_id} (-> {translated[run_id]})"
            for run_id in missing
        ]
        result["mismatches"].append(
            f"membership differs: {len(missing)} missing run(s) {labeled_missing[:20]!r}, "
            f"{len(extra)} extra run(s) {extra[:20]!r}"
        )

    result["ok"] = not result["mismatches"]
    return result


def _normalized_state(state: Any) -> str | None:
    if state is None:
        return None
    return str(state).upper()


# --------------------------------------------------------------------------- #
# Small IO helpers (mirrors reports.py conventions)
# --------------------------------------------------------------------------- #


def _base_manifest(spec: CloneSpec) -> dict[str, Any]:
    return {
        "schema_version": spec.schema_version,
        "wandb_migrate_version": __version__,
        "created_at": utc_now_iso(),
        "source": spec.source.model_dump(mode="json"),
        "target": spec.target.model_dump(mode="json"),
        "surface": "sweeps",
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


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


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
