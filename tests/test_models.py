from wandb_migrate.models import CloneSpec, ProductArea, ProjectRef, Resolution


def test_project_ref_parse() -> None:
    ref = ProjectRef.parse("source-entity/source-project")

    assert ref.entity == "source-entity"
    assert ref.project == "source-project"
    assert ref.path == "source-entity/source-project"


def test_clone_spec_defaults_balanced_selectors() -> None:
    spec = CloneSpec.default(
        source=ProjectRef.parse("source/source-project"),
        target=ProjectRef.parse("target/target-project"),
        resolution=Resolution.BALANCED,
    )

    assert spec.mode == "standard"
    assert spec.schema_version == "2026-08-06.2"
    assert spec.areas == [
        ProductArea.RUNS,
        ProductArea.ARTIFACTS,
        ProductArea.SWEEPS,
        ProductArea.REPORTS,
    ]
    assert set(spec.selectors) == {"runs", "history", "artifacts"}
    assert spec.selectors["runs"]["filters"] == {"state": "finished"}
    assert spec.safety.dry_run is True
