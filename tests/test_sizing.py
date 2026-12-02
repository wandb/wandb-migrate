from threading import Event
from types import SimpleNamespace as NS


from wandb_migrate.inventory import InventoryOptions, WandbInventoryCollector
from wandb_migrate.models import ProjectRef
from wandb_migrate.sizing import collect_sizes, format_sizes


SOURCE = ProjectRef.parse("source/project")


def file(name, size):
    return NS(name=name, size=size)


def run(files):
    return NS(files=lambda **kwargs: iter(files))


def artifact_type(name, versions):
    return NS(name=name, collections=lambda: [NS(artifacts=lambda: iter(versions))])


def collect(runs=(), types=(), **kwargs):
    api = NS(runs=lambda *args, **kwargs: list(runs))
    project = NS(artifacts_types=lambda **kwargs: iter(types))
    return collect_sizes(api, project, SOURCE, **kwargs)


def test_breakdown_includes_all_versions_and_separates_internal_types():
    artifact = NS(id="a", size=100)
    result = collect(
        runs=[run([
            file("media/images/a.png", 10), file("wandb-history.jsonl", 20),
            file("wandb-events.jsonl", 30), file("output.log", 40),
            file("config.yaml", 50), file("checkpoint.bin", 60),
        ])],
        types=[
            artifact_type("model", [artifact, NS(id="b", size=200)]),
            artifact_type("model", [artifact]),  # linked version, counted once
            artifact_type("wandb-history", [NS(id="h", size=70)]),
        ],
    )
    assert result.runs_complete and result.artifacts_complete
    assert result.known_logical_bytes == 580
    assert result.run_files["media"].known_bytes == 10
    assert result.run_files["other_files"].known_bytes == 60
    assert result.artifacts_by_type["model"].items == 2
    assert result.artifacts_by_type["model"].known_bytes == 300
    assert result.internal_artifacts_by_type["wandb-history"].known_bytes == 70
    assert "database_bytes" in result.unavailable
    assert "bundle_bytes" in result.unavailable


def test_unknown_sizes_are_not_empty_files_including_sdk_null_coercion():
    result = collect(runs=[run([
        NS(name="missing", size=0, _attrs={"sizeBytes": None}),
        file("empty", 0), file("invalid", -1), file("bool", True),
        file("fraction", 1.2), file("string", "12"),
    ])], types=[artifact_type("dataset", [NS(id="a", size=None)])])
    assert result.run_files["other_files"].items == 6
    assert result.run_files["other_files"].unknown_size_items == 4
    assert result.known_logical_bytes == 12
    assert result.artifacts_by_type["dataset"].unknown_size_items == 1


def test_run_limit_is_partial_with_rough_estimate_and_artifacts_are_project_wide():
    result = collect(
        runs=[run([file("a", 10)]), run([file("b", 1000)])],
        types=[artifact_type("model", [NS(id="a", size=20)])],
        run_limit=1,
    )
    assert result.runs_total == 2
    assert result.runs_scanned == 1
    assert not result.runs_complete
    assert result.artifacts_complete
    assert result.known_logical_bytes == 30
    # Mean of the 1 scanned run (10 bytes) x total count (2); not in the subtotal.
    assert result.estimated_run_files_bytes == 20
    output = format_sizes(result)
    assert "PARTIAL" in output
    assert "Estimated run-file total" in output


def test_complete_run_scan_produces_no_estimate():
    result = collect(runs=[run([file("a", 10)]), run([file("b", 30)])])
    assert result.runs_complete
    assert result.estimated_run_files_bytes is None
    assert "Estimated" not in format_sizes(result)


def test_limit_equal_to_run_count_and_empty_project_are_complete():
    assert collect(runs=[run([])], run_limit=1).runs_complete
    result = collect()
    assert result.runs_complete and result.artifacts_complete
    assert result.known_logical_bytes == 0
    assert "database_bytes: unknown" in format_sizes(result)


def test_listing_failure_keeps_subtotals_and_continues_other_runs_and_collections():
    def failing_files(**kwargs):
        yield file("a", 5)
        raise RuntimeError("listing failed")

    def failing_versions():
        yield NS(id="a", size=7)
        raise RuntimeError("version listing failed")

    result = collect(
        runs=[NS(files=failing_files), run([file("b", 10)])],
        types=[NS(name="model", collections=lambda: [
            NS(artifacts=failing_versions),
            NS(artifacts=lambda: [NS(id="b", size=11)]),
        ])],
    )
    assert result.known_logical_bytes == 33
    assert not result.runs_complete and not result.artifacts_complete
    assert len(result.errors) == 2


def test_unknown_run_count_does_not_prevent_complete_scan_and_filters_are_passed():
    def runs(path, filters, order, per_page):
        assert path == SOURCE.path
        assert filters == {"state": "finished"}
        assert order == "+created_at"
        return iter([run([file("a", 10)])])

    result = collect_sizes(
        NS(runs=runs), NS(artifacts_types=lambda **kwargs: []), SOURCE,
        run_filters={"state": "finished"}, run_order="+created_at",
    )
    assert result.runs_total is None and result.runs_complete
    assert result.known_logical_bytes == 10


def test_inventory_without_sizes_only_has_no_size_scan():
    api = NS(
        project=lambda *args, **kwargs: NS(
            artifacts_types=lambda **kwargs: [],
            sweeps=lambda **kwargs: [],
        ),
        runs=lambda *args, **kwargs: [run([file("a", 10)])],
    )
    result = WandbInventoryCollector(api=api).collect(SOURCE, InventoryOptions())
    assert result.sizes is None
    assert result.runs.sampled == 1


def test_sizes_only_skips_inventory_samples_and_implies_size_scan():
    def must_not_be_called(*args, **kwargs):
        raise AssertionError("display-sample listing must not run under --sizes-only")

    api = NS(
        project=lambda *args, **kwargs: NS(
            artifacts_types=lambda **kwargs: [artifact_type("model", [NS(id="a", size=20)])],
            sweeps=must_not_be_called,
        ),
        runs=lambda *args, **kwargs: [run([file("a", 10)])],
    )
    result = WandbInventoryCollector(api=api).collect(SOURCE, InventoryOptions(sizes_only=True))
    assert result.runs is None
    assert result.artifact_types is None
    assert result.sweeps is None
    assert result.sizes is not None
    assert result.sizes.known_logical_bytes == 30


def test_top_level_api_failures_are_not_reported_as_complete_empty_project():
    def fail(*args, **kwargs):
        raise RuntimeError("unavailable")

    result = collect_sizes(NS(runs=fail), NS(artifacts_types=fail), SOURCE)
    assert not result.runs_complete and not result.artifacts_complete
    assert result.runs_total is None
    assert len(result.errors) == 2


def test_run_pagination_failure_drains_pending_scans():
    pagination_failed = Event()

    def files_after_failure(**kwargs):
        assert pagination_failed.wait(timeout=5)
        yield file("media/image.png", 10)
        yield file("unknown", None)

    class FailingRuns:
        def __len__(self):
            return 10

        def __iter__(self):
            for _ in range(3):
                yield NS(files=files_after_failure)
            pagination_failed.set()
            raise RuntimeError("next page failed")

    result = collect_sizes(
        NS(runs=lambda *args, **kwargs: FailingRuns()),
        NS(artifacts_types=lambda **kwargs: [
            artifact_type("model", [NS(id="a", size=20)]),
        ]),
        SOURCE, workers=2,
    )
    assert result.runs_scanned == 3
    assert not result.runs_complete
    assert result.run_files["media"].known_bytes == 30
    assert result.run_files["other_files"].unknown_size_items == 3
    assert result.estimated_run_files_bytes == 100
    assert result.artifacts_complete
    assert result.known_logical_bytes == 50
    assert result.errors == ["Run listing: RuntimeError: next page failed"]


def test_parallel_workers_preserve_results_limit_and_dedup():
    runs = [run([file(f"media/{i}.png", 10), file("wandb-history.jsonl", 20)])
            for i in range(50)]
    shared = NS(id="shared", size=5)
    sequential = collect(
        runs=runs,
        types=[artifact_type("model", [shared]), artifact_type("model", [shared])],
        run_limit=40, workers=1,
    )
    parallel = collect(
        runs=runs,
        types=[artifact_type("model", [shared]), artifact_type("model", [shared])],
        run_limit=40, workers=8,
    )
    assert parallel.runs_scanned == 40
    assert parallel.run_files == sequential.run_files
    assert parallel.artifacts_by_type["model"].items == 1
    assert parallel.known_logical_bytes == sequential.known_logical_bytes


def test_size_read_error_preserves_item_as_unknown_and_continues():
    class BrokenArtifact:
        id = "bad"

        @property
        def size(self):
            raise RuntimeError("size unavailable")

    result = collect(types=[artifact_type("model", [BrokenArtifact(), NS(id="ok", size=5)])])
    assert result.artifacts_complete  # listing complete; byte coverage is not
    assert result.artifacts_by_type["model"].unknown_size_items == 1
    assert result.artifacts_by_type["model"].items == 2
    assert result.known_logical_bytes == 5
    assert len(result.errors) == 1
