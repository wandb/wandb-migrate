"""Live end-to-end checks of every migrated component (opt-in).

The unit suite runs against fakes, and a fake can only encode what we already
believe about the server. Every customer-found bug so far lived in a gap
between that belief and real server behavior: reserved numbers of deleted
artifact versions, run state derived from the filestream exitcode, rate
limits. This suite creates one source project holding every component the
tool migrates — runs, run files, media, system events, console logs,
artifacts, lineage, reports, sweeps, and (opt-in) registries — including the
edge-case shapes customers hit, runs the full ``migrate --verify`` pipeline,
and asserts each component's own verification report plus direct reads of
the target. A regression in any component fails here before a customer
sees it.

When a customer finds a new server-behavior bug, add its shape to
``_build_source`` and an assertion below; the docstring of each test names
the bug or component it guards.

Run (creates a fresh source and target project on the instance):

    export WANDB_SRC_BASE_URL=... WANDB_SRC_API_KEY=...   # lab instance
    export WANDB_DST_BASE_URL=... WANDB_DST_API_KEY=...   # may be the same instance
    export WANDB_MIGRATE_LIVE_SRC_ENTITY=<team> WANDB_MIGRATE_LIVE_DST_ENTITY=<team>
    uv run pytest -m live tests/live -v
    # Registries are org-level: also set WANDB_MIGRATE_LIVE_REGISTRY=1, only
    # when SRC and DST are DIFFERENT instances/orgs.

Never point it at a customer instance.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import pytest

pytestmark = pytest.mark.live

REQUIRED_ENV = (
    "WANDB_SRC_BASE_URL",
    "WANDB_SRC_API_KEY",
    "WANDB_DST_BASE_URL",
    "WANDB_DST_API_KEY",
    "WANDB_MIGRATE_LIVE_SRC_ENTITY",
    "WANDB_MIGRATE_LIVE_DST_ENTITY",
)
ROOT = Path(__file__).resolve().parents[2]
TAGGED = dict(group="live-group", job_type="train", tags=["alpha", "beta"])
SAVED_FILE = "notes/run-notes.txt"
REGISTRY_COLLECTION = "wm-live-model"


def _api(role: str):
    sys.path.insert(0, str(Path(__file__).parent))
    from parity import api

    return api(role)  # one client definition for the suite and the oracle


def _use_credentials(role: str) -> None:
    os.environ["WANDB_BASE_URL"] = os.environ[f"WANDB_{role}_BASE_URL"]
    os.environ["WANDB_API_KEY"] = os.environ[f"WANDB_{role}_API_KEY"]


def _wait_for_state(api, path: str, expected: str, timeout: float = 120) -> None:
    deadline = time.monotonic() + timeout
    state = None
    while time.monotonic() < deadline:
        # Api.run() memoizes Run objects per path; a fresh client each poll
        # is the only way to see the server derive the state.
        state = _api("SRC").run(path).state
        if state == expected:
            return
        time.sleep(5)
    raise AssertionError(f"source run {path} never settled to {expected!r} (last {state!r})")


def _wait_for_metrics(
    path: str,
    *,
    min_last_step: int,
    summary_keys: tuple[str, ...],
    timeout: float = 180,
) -> None:
    """Wait until a freshly created source run's history and summary are queryable."""
    deadline = time.monotonic() + timeout
    last_step = -1
    summary: dict = {}
    while time.monotonic() < deadline:
        run = _api("SRC").run(path)
        last_step = run.lastHistoryStep
        summary = dict(getattr(run, "summary_metrics", {}) or {})
        if last_step >= min_last_step and all(
            summary.get(key) is not None for key in summary_keys
        ):
            return
        time.sleep(5)
    raise AssertionError(
        f"source run {path} never materialized history/summary "
        f"(lastHistoryStep={last_step}, summary keys={sorted(summary)})"
    )


def _cli(*args: str, timeout: float = 3600) -> subprocess.CompletedProcess:
    result = subprocess.run(
        [sys.executable, "-m", "wandb_migrate.cli", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    print(f"$ wandb-migrate {' '.join(args)} -> exit {result.returncode}")
    print(result.stdout[-4000:], result.stderr[-8000:], sep="\n")
    return result


def _build_source(entity: str, project: str, with_registry: bool) -> None:
    """Create every component on the source, one block per component."""
    import wandb

    _use_credentials("SRC")
    # System stats ON (sampled every second) so the "system events" component
    # is compared on real rows, not empty-vs-empty.
    settings = wandb.Settings(silent=True, x_stats_sampling_interval=1.0)

    def finished_run(run_id: str, exit_code: int = 0, **kwargs):
        run = wandb.init(entity=entity, project=project, id=run_id, settings=settings, **kwargs)
        for step in range(5):
            run.log({"loss": 1.0 / (step + 1), "acc": step / 5}, step=step)
        print(f"console line from {run_id}")  # console logs component
        return run, exit_code

    # Runs: config, summary, history; group/job_type/tags (field report:
    # metadata lost on a subset of runs); media (an image); run files (wandb.save).
    run, _ = finished_run("tagged", config={"lr": 0.01, "layers": 3}, **TAGGED)
    run.log({"sample": wandb.Image(_png())}, step=5)
    # Summary histogram: the server trims it to a stub (#45/#52); the
    # migration must still audit clean (informational, not a failure).
    run.log({"weights_hist": wandb.Histogram([0.1, 0.2, 0.2, 0.5, 0.9])}, step=6)
    time.sleep(6)  # let the stats sampler record a few system-event rows
    saved = Path(run.dir) / SAVED_FILE
    saved.parent.mkdir(parents=True, exist_ok=True)
    saved.write_text("files tab content\n")
    run.save(str(saved), base_path=run.dir, policy="now")
    run.finish()

    # Table row-cap + dedup (PR #68): fresh Table objects on automatic steps
    # give one run-file path per step, while the server dedups identical
    # content to a single run_table version — positional version->path
    # matching would bind B onto A's second step. B is 12,000 rows: past the
    # SDK's 10,000-row run-file cap.
    run, _ = finished_run("table-dedup")
    cols = ["i", "v"]
    rows_a = [[i, "a"] for i in range(10_000)]
    rows_b = [[i, "b"] for i in range(12_000)]
    run.log({"results": wandb.Table(columns=cols, data=rows_a)})
    run.log({"results": wandb.Table(columns=cols, data=rows_a)})
    run.log({"results": wandb.Table(columns=cols, data=rows_b)})
    run.finish()

    # SDK artifact row cap (run-table-artifact-row-limit): a run_table
    # artifact keeps only the first MAX_ARTIFACT_ROWS rows while the summary
    # placeholder records the in-memory count. 250k rows covers both sides.
    big_rows = [[i, f"r{i}"] for i in range(250_000)]
    run, _ = finished_run("table-over-cap")
    # Raise the cap on the SOURCE so its artifact stores all 250k rows; the
    # CLI runs in subprocesses, so import still starts at the SDK default
    # 200k — that is what makes this a real test of the fix.
    previous_cap = wandb.Table.MAX_ARTIFACT_ROWS
    wandb.Table.MAX_ARTIFACT_ROWS = 300_000
    try:
        run.log({"t": wandb.Table(columns=cols, data=big_rows)})
        run.finish()
    finally:
        wandb.Table.MAX_ARTIFACT_ROWS = previous_cap

    # Source logs nrows 250k but stores only the default-capped 200k.
    run, _ = finished_run("table-capped-source")
    run.log({"t": wandb.Table(columns=cols, data=big_rows)})
    run.finish()

    # The JSON stores null cells; values live in NPZ sidecars. More than
    # 10,000 rows also exercises artifact-based deep verification.
    import numpy as np

    run, _ = finished_run("table-arrays")
    run.log({"t": wandb.Table(columns=["i", "array"], data=[
        [i, np.array([[np.nan if i == 0 else i, i + 1], [i + 2, i + 3]], dtype=np.float32)]
        for i in range(10_001)
    ])})
    run.finish()

    # Terminal states: failed/killed must replay (PR #59).
    for run_id, code in (("failed", 1), ("killed", 255)):
        run, _ = finished_run(run_id)
        run.finish(exit_code=code)

    # A source that was already migrated must retain its original date.
    run, _ = finished_run("remigrated", config={
        "wandb_migrate_source_created_at": "2020-01-01T00:00:00Z",
    })
    run.finish()

    # Artifacts with a deleted version (PR #61): source v0, v2 -> target v0, v1.
    producer = wandb.init(entity=entity, project=project, id="producer", settings=settings)
    logged = None
    for i in range(3):
        path = Path(tempfile.mkdtemp()) / "weights.txt"
        path.write_text(f"weights {i}\n")
        artifact = wandb.Artifact("ckpt", type="model")
        artifact.add_file(str(path))
        logged = producer.log_artifact(artifact).wait()
    if with_registry:
        producer.link_artifact(logged, f"wandb-registry-model/{REGISTRY_COLLECTION}")
    producer.finish()

    # Leading gap (2026-10-15): the collection's OLDEST version is
    # deleted, so the bundle starts at v1 and must land at target v0.
    # Identical digests: v0 and v2 share content (log_artifact dedupes only
    # against `latest`), so they must align to distinct target versions.
    for name, contents in (("early", ["e0", "e1", "e2"]), ("dup", ["A", "B", "A"])):
        for content in contents:
            path = Path(tempfile.mkdtemp()) / "weights.txt"
            path.write_text(f"{content}\n")
            artifact = wandb.Artifact(name, type="model")
            artifact.add_file(str(path))
            producer_run = wandb.init(entity=entity, project=project, id="producer", resume="allow", settings=settings)
            producer_run.log_artifact(artifact).wait()
            producer_run.finish()

    # Lineage: a consumer run uses the producer's latest version.
    consumer = wandb.init(entity=entity, project=project, id="consumer", settings=settings)
    consumer.use_artifact(f"{entity}/{project}/ckpt:latest")
    consumer.finish()

    # Sweeps: one sweep with one native member run.
    sweep_id = wandb.sweep(
        {"method": "grid", "parameters": {"lr": {"values": [0.1]}}, "metric": {"name": "loss", "goal": "minimize"}},
        entity=entity,
        project=project,
    )

    sweep_member_ids: list[str] = []

    def member() -> None:
        with wandb.init(settings=settings) as run:
            sweep_member_ids.append(run.id)
            run.log({"loss": 0.5})

    wandb.agent(sweep_id, function=member, entity=entity, project=project, count=1)

    # Reports: one report with a runset panel over this project.
    import wandb_workspaces.reports.v2 as wr

    wr.Report(
        entity=entity,
        project=project,
        title="wm-live report",
        blocks=[
            wr.PanelGrid(
                runsets=[wr.Runset(entity=entity, project=project)],
                panels=[wr.LinePlot(x="Step", y=["loss"])],
            )
        ],
    ).save()

    api = _api("SRC")
    api.artifact(f"{entity}/{project}/ckpt:v1").delete(delete_aliases=True)
    api.artifact(f"{entity}/{project}/early:v0").delete(delete_aliases=True)
    _wait_for_state(api, f"{entity}/{project}/failed", "failed")
    _wait_for_state(api, f"{entity}/{project}/killed", "killed")
    # Multi-tenant backends index freshly finished runs' history and summary
    # asynchronously (~60-75s); wait so export-runs reads the settled source.
    _wait_for_metrics(
        f"{entity}/{project}/tagged",
        min_last_step=6,
        summary_keys=("loss", "acc", "sample"),
    )
    _wait_for_metrics(
        f"{entity}/{project}/table-dedup",
        min_last_step=6,
        summary_keys=("loss", "acc", "results"),
    )
    _wait_for_metrics(
        f"{entity}/{project}/table-over-cap",
        min_last_step=4,
        summary_keys=("loss", "acc", "t"),
    )
    _wait_for_metrics(
        f"{entity}/{project}/table-capped-source",
        min_last_step=4,
        summary_keys=("loss", "acc", "t"),
    )
    _wait_for_metrics(
        f"{entity}/{project}/table-arrays",
        min_last_step=4,
        summary_keys=("loss", "acc", "t"),
    )
    _wait_for_metrics(
        f"{entity}/{project}/failed",
        min_last_step=4,
        summary_keys=("loss", "acc"),
    )
    _wait_for_metrics(
        f"{entity}/{project}/killed",
        min_last_step=4,
        summary_keys=("loss", "acc"),
    )
    for member_id in sweep_member_ids:
        _wait_for_metrics(
            f"{entity}/{project}/{member_id}",
            min_last_step=0,
            summary_keys=("loss",),
        )


def _png() -> "object":
    import numpy as np

    return (np.arange(16 * 16 * 3) % 255).reshape(16, 16, 3).astype("uint8")


def test_sparse_event_replay_survives_compaction(tmp_path) -> None:
    """Null-padded source rows must retain numeric columns in stored Parquet."""
    from collections import Counter

    import pyarrow.parquet as pq

    from wandb_migrate.models import ProjectRef
    from wandb_migrate.system_events import create_destination_run, upload_event_lines

    needed = ("WANDB_DST_BASE_URL", "WANDB_DST_API_KEY", "WANDB_MIGRATE_LIVE_DST_ENTITY")
    if any(not os.environ.get(name) for name in needed):
        pytest.skip("requires an authorized lab destination")
    _use_credentials("DST")
    entity = os.environ["WANDB_MIGRATE_LIVE_DST_ENTITY"]
    project = "wm-sparse-events-" + uuid.uuid4().hex[:8]
    api = _api("DST")
    api.create_project(project, entity)
    rid = create_destination_run(ProjectRef(entity=entity, project=project), run_id="sparse")
    rows = [
        {"_timestamp": 1700000001, "system.cpu": 0, "system.gpu": None},
        {"_timestamp": 1700000002, "system.cpu": 3, "system.gpu": None},
        {"_timestamp": 1700000003, "system.cpu": None, "system.gpu": 5},
    ]
    upload_event_lines(
        os.environ["WANDB_DST_BASE_URL"], os.environ["WANDB_DST_API_KEY"],
        entity, project, rid, [json.dumps(row) for row in rows],
    )
    # Read the committed event artifact, not the live stream: the regression
    # was invisible until compaction removed the cpu column.
    deadline = time.monotonic() + 600
    artifacts = []
    while time.monotonic() < deadline:
        run = _api("DST").run(f"{entity}/{project}/{rid}")
        artifacts = [a for a in run.logged_artifacts() if a.type == "wandb-events"]
        if artifacts:
            break
        time.sleep(5)
    assert artifacts, f"no compacted event artifact for {entity}/{project}/{rid}"
    artifact = max(artifacts, key=lambda a: int(a.name.rsplit(":v", 1)[1]))
    directory = Path(artifact.download(root=str(tmp_path / "events")))
    actual = Counter()
    for path in directory.rglob("*.parquet"):
        for row in pq.read_table(path).to_pylist():
            actual.update((row["_timestamp"], key, value) for key, value in row.items()
                          if not key.startswith("_") and value is not None)
    assert actual == Counter({(1700000001, "system.cpu", 0): 1,
                              (1700000002, "system.cpu", 3): 1,
                              (1700000003, "system.gpu", 5): 1})


@pytest.fixture(scope="module")
def migrated(tmp_path_factory):
    missing = [name for name in REQUIRED_ENV if not os.environ.get(name)]
    if missing:
        pytest.skip(f"live suite needs {', '.join(missing)} (see module docstring)")
    with_registry = os.environ.get("WANDB_MIGRATE_LIVE_REGISTRY") == "1"
    suffix = uuid.uuid4().hex[:8]
    src = f"{os.environ['WANDB_MIGRATE_LIVE_SRC_ENTITY']}/wm-live-{suffix}"
    dst = f"{os.environ['WANDB_MIGRATE_LIVE_DST_ENTITY']}/wm-live-{suffix}-dst"
    _build_source(*src.split("/"), with_registry=with_registry)
    bundle = tmp_path_factory.mktemp("bundle")
    result = _cli("migrate", src, dst, "--verify", "--run-files", "all", "--out", str(bundle))
    registry = None
    if with_registry:
        registry = _migrate_registry(tmp_path_factory, src, bundle)
    return {
        "src": src, "dst": dst, "bundle": bundle, "returncode": result.returncode,
        "registry": registry,
    }


@pytest.fixture(scope="module")
def repaired(migrated, parity) -> dict:
    """Repairs run only AFTER the parity snapshot: parity measures what
    migrate produced, and --replace-existing-runs rewrites a run whose
    history the target then rebuilds (scanning it mid-rebuild timed out)."""
    return _run_repairs(migrated["dst"], migrated["bundle"])


def _run_repairs(dst: str, bundle: Path) -> dict:
    """Exercise the documented repair commands against the migrated target,
    each one a past customer-found bug (see docs/bug-catalog.md)."""
    _use_credentials("DST")
    entity, project = dst.split("/")
    repairs = {}
    # standalone-replay-flips-state (#60): re-replaying console logs onto an
    # existing FAILED run must keep it failed.
    repairs["replay"] = _cli(
        "replay-console-logs", "--dest", dst, "--skip-create-dest", "--dest-run-id", "failed",
        "--logs-file", str(bundle / "runs" / "failed" / "console_logs.jsonl"),
    ).returncode
    # lineage-lost-for-replaced-creator (#49): replace the producer, re-run
    # lineage; edges must follow the repair id.
    repairs["replace"] = _cli(
        "import-runs", str(bundle), "--replace-existing-runs", "--yes", "--run-id", "producer"
    ).returncode
    repairs["lineage"] = _cli("import-lineage", str(bundle)).returncode
    repairs["verify_lineage"] = _cli(
        "verify-lineage", str(bundle), "--out", str(bundle / "target" / "lineage_after_repair.json")
    ).returncode
    return repairs


def _migrate_registry(tmp_path_factory, src: str, bundle: Path) -> dict:
    reg = tmp_path_factory.mktemp("registry")
    _use_credentials("SRC")
    exported = _cli("export-registry", "--out", str(reg), "--source-project", src)
    _use_credentials("DST")
    imported = _cli("import-registry", str(reg), "--extra-bundle", str(bundle))
    report = reg / "registry_verification.json"
    verified = _cli("verify-registry", str(reg), "--extra-bundle", str(bundle), "--out", str(report))
    return {
        "codes": (exported.returncode, imported.returncode, verified.returncode),
        "report": report,
    }


@pytest.fixture(scope="module")
def parity(migrated) -> dict[str, list[str]]:
    """Independent source-vs-target diff (never reads bundle data; see parity.py).

    A failed read is captured, not raised, so an unreachable target fails
    the parity assertions with the reason instead of erroring every test.
    """
    sys.path.insert(0, str(Path(__file__).parent))
    from parity import compare_project

    try:
        return compare_project(migrated["src"], migrated["dst"], migrated["bundle"])
    except Exception as exc:  # reported by _assert_identical
        return {"_error": [f"{type(exc).__name__}: {str(exc)[:400]}"]}


def _assert_identical(parity, *components: str) -> None:
    assert "_error" not in parity, f"parity oracle could not read: {parity['_error']}"
    diffs = {c: parity[c] for c in components if parity[c]}
    assert not diffs, "source and target differ:\n" + json.dumps(diffs, indent=2)[:6000]


def _report(migrated, name: str) -> dict:
    path = migrated["bundle"] / "target" / name
    assert path.exists(), f"{name} was not written: that component was never verified"
    return json.loads(path.read_text())


def _assert_component_ok(migrated, name: str) -> None:
    report = _report(migrated, name)
    assert report["summary"]["ok"], f"{name}: {json.dumps(report['summary'], indent=2)[:2000]}"


# --- whole pipeline ---------------------------------------------------------


def test_migrate_proves_exact_parity(migrated) -> None:
    """The audit over every component's report is exact (exit 0)."""
    assert migrated["returncode"] == 0, "migrate --verify did not prove exact parity; see output"


# --- one test per component ---------------------------------------------------


def test_component_runs(migrated, parity) -> None:
    """Runs: config, summary, history, system events, console logs, media, run files."""
    _assert_component_ok(migrated, "verification.json")
    _assert_identical(parity, "runs", "history", "system events", "console logs", "run files")
    run = _api("DST").run(f"{migrated['dst']}/tagged")
    assert run.config.get("lr") == 0.01 and run.config.get("layers") == 3
    assert SAVED_FILE in {f.name for f in run.files()}, "run file (wandb.save) missing on target"


def test_component_run_metadata_group_job_type_tags(migrated) -> None:
    """Group, job_type and tags survive (field report: lost on a subset of runs)."""
    run = _api("DST").run(f"{migrated['dst']}/tagged")
    assert (run.group, run.job_type, sorted(run.tags)) == (
        TAGGED["group"],
        TAGGED["job_type"],
        sorted(TAGGED["tags"]),
    )


def test_component_run_source_created_at(migrated) -> None:
    """Original creation time is readable in config, including repeat migration."""
    field = "wandb_migrate_source_created_at"
    source = _api("SRC").run(f"{migrated['src']}/tagged")
    target = _api("DST").run(f"{migrated['dst']}/tagged")
    assert source.created_at
    assert target.config[field] == source.created_at
    repeated = _api("DST").run(f"{migrated['dst']}/remigrated")
    assert repeated.config[field] == "2020-01-01T00:00:00Z"


def test_component_run_terminal_states(migrated) -> None:
    """failed/killed replay instead of flipping to finished (PR #59)."""
    api = _api("DST")
    assert api.run(f"{migrated['dst']}/failed").state == "failed"
    assert api.run(f"{migrated['dst']}/killed").state == "killed"


def test_component_artifacts(migrated, parity) -> None:
    """Artifacts verify, and a deleted source version lands renumbered and mapped (PR #61)."""
    _assert_component_ok(migrated, "artifact_verification.json")
    _assert_identical(parity, "artifacts")
    mapping = json.loads((migrated["bundle"] / "target" / "artifact_mapping.json").read_text())
    entry = mapping["artifacts"][f"{migrated['src']}/ckpt:v2"]
    assert entry["applied"] and entry["target_ref"] == f"{migrated['dst']}/ckpt:v1"
    assert "latest" in _api("DST").artifact(f"{migrated['dst']}/ckpt:v1").aliases


def test_component_lineage(migrated, parity) -> None:
    """Producer (logged-by) and consumer (used-by) edges exist on the target."""
    _assert_component_ok(migrated, "artifact_lineage_verification.json")
    _assert_identical(parity, "lineage")
    consumer = _api("DST").run(f"{migrated['dst']}/consumer")
    assert any(a.name.startswith("ckpt:") for a in consumer.used_artifacts())


def test_component_sweeps(migrated, parity) -> None:
    """The sweep and its member run land as a native sweep membership."""
    _assert_component_ok(migrated, "sweep_verification.json")
    _assert_identical(parity, "sweeps")


def test_component_reports(migrated, parity) -> None:
    """The report lands with its runset rewritten to the target project."""
    _assert_component_ok(migrated, "report_verification.json")
    _assert_identical(parity, "reports")


def test_component_registry(migrated) -> None:
    """Registry links resolve through the artifact mapping (opt-in; cross-instance)."""
    if migrated["registry"] is None:
        pytest.skip("set WANDB_MIGRATE_LIVE_REGISTRY=1 with SRC and DST on different instances")
    assert migrated["registry"]["codes"] == (0, 0, 0), migrated["registry"]["codes"]
    report = json.loads(migrated["registry"]["report"].read_text())
    assert report["summary"]["ok"], json.dumps(report["summary"], indent=2)[:2000]


# --- every past customer-found bug, replayed against a real server ---------


def test_bug_standalone_replay_keeps_failed_state(migrated, repaired) -> None:
    """standalone-replay-flips-state (#60)."""
    assert repaired["replay"] == 0
    assert _api("DST").run(f"{migrated['dst']}/failed").state == "failed"


def test_bug_replaced_creator_keeps_lineage(repaired) -> None:
    """lineage-lost-for-replaced-creator (#49)."""
    repairs = repaired
    assert (repairs["replace"], repairs["lineage"], repairs["verify_lineage"]) == (0, 0, 0), repairs


def test_bug_leading_gap_and_identical_digests_align(migrated) -> None:
    """artifact-version-gaps / artifact-slot-prediction (2026-10-15)."""
    mapping = json.loads((migrated["bundle"] / "target" / "artifact_mapping.json").read_text())["artifacts"]
    src, dst = migrated["src"], migrated["dst"]
    assert mapping[f"{src}/early:v1"]["target_ref"] == f"{dst}/early:v0"
    assert mapping[f"{src}/early:v2"]["target_ref"] == f"{dst}/early:v1"
    # Logging content A, B, A again: this server dedupes against ANY version
    # in the collection (not only `latest`), so the source may hold just
    # v0, v1. Whatever versions the source has must land in order, distinct.
    dup = sorted(
        (int(ref.rsplit(":v", 1)[1]), entry["target_ref"])
        for ref, entry in mapping.items()
        if ref.startswith(f"{src}/dup:")
    )
    assert [target for _, target in dup] == [f"{dst}/dup:v{i}" for i in range(len(dup))], dup


def _run_table(api, run_path: str):
    """The run_table artifact's stored rows for the ``t`` summary placeholder."""
    sys.path.insert(0, str(Path(__file__).parent))
    from parity import _table_data

    run = api.run(run_path)
    ref = dict(run.summary._json_dict).get("t", {}).get("artifact_path")
    assert ref, f"{run_path}: summary 't' has no artifact_path"
    return _table_data(api, ref, {})


def _run_verify_result(migrated, run_id: str) -> dict:
    report = _report(migrated, "verification.json")
    return next(r for r in report["runs"] if r["id"] == run_id)


def test_bug_table_over_artifact_cap_keeps_every_row(migrated) -> None:
    """run-table-artifact-row-limit: a 250k-row source table (cap raised on the
    source) must land with every row, not truncated at the 200k SDK default."""
    src, dst = migrated["src"], migrated["dst"]
    src_data = _run_table(_api("SRC"), f"{src}/table-over-cap")
    dst_data = _run_table(_api("DST"), f"{dst}/table-over-cap")
    assert len(dst_data) == 250_000
    assert dst_data[0] == [0, "r0"]
    assert dst_data[-1] == [249_999, "r249999"]
    assert dst_data == src_data
    result = _run_verify_result(migrated, "table-over-cap")
    assert result["ok"] and not result["mismatches"]
    assert not result.get("tables_capped_on_source")


def test_bug_table_capped_on_source_verifies_clean(migrated) -> None:
    """run-table-artifact-row-limit: a source that itself stored only 200k of a
    250k-row table verifies clean and is listed under tables_capped_on_source."""
    src, dst = migrated["src"], migrated["dst"]
    src_data = _run_table(_api("SRC"), f"{src}/table-capped-source")
    assert len(src_data) == 200_000
    dst_data = _run_table(_api("DST"), f"{dst}/table-capped-source")
    assert len(dst_data) == 200_000
    assert dst_data[-1] == [199_999, "r199999"]
    assert dst_data == src_data
    result = _run_verify_result(migrated, "table-capped-source")
    assert result["ok"] and not result["mismatches"]
    capped = result.get("tables_capped_on_source")
    assert capped and len(capped) == 1
    assert capped[0]["nrows"] == 250_000 and capped[0]["stored"] == 200_000


def test_bug_table_arrays_and_deep_artifact_verification(migrated) -> None:
    source = _run_table(_api("SRC"), f"{migrated['src']}/table-arrays")
    target = _run_table(_api("DST"), f"{migrated['dst']}/table-arrays")
    assert len(target) == 10_001
    assert target[-1] == [10_000, [[10_000, 10_001], [10_002, 10_003]]]
    import numpy as np

    assert np.isnan(np.asarray(source[0][1])).any()
    assert [r[0] for r in target] == [r[0] for r in source]
    np.testing.assert_equal(np.array([r[1] for r in target]), np.array([r[1] for r in source]))
    _use_credentials("DST")
    report = migrated["bundle"] / "target/deep-table-verification.json"
    result = _cli("verify-runs", str(migrated["bundle"]), "--deep-media",
                  "--run-id", "table-arrays", "--run-id", "table-over-cap",
                  "--out", str(report))
    assert result.returncode == 0, result.stdout
    payload = json.loads(report.read_text())
    for run_id in ("table-arrays", "table-over-cap"):
        entry = next(r for r in payload["runs"] if r["id"] == run_id)
        assert entry["ok"] and not entry["mismatches"], entry
