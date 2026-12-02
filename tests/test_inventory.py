from __future__ import annotations

from dataclasses import dataclass

from wandb_migrate.inventory import InventoryOptions, WandbInventoryCollector
from wandb_migrate.models import ProjectRef


@dataclass
class FakeRun:
    id: str
    name: str
    state: str = "finished"
    tags: list[str] | None = None
    config: dict | None = None
    summary_metrics: dict | None = None


@dataclass
class FakeNamed:
    name: str


class FakeProject:
    name = "source-project"
    entity = "source"

    def artifacts_types(self, per_page: int = 50):
        return [FakeNamed("dataset"), FakeNamed("model")]

    def sweeps(self, per_page: int = 50):
        return [FakeNamed("sweep-1")]


class FakeApi:
    def project(self, name: str, entity: str):
        assert name == "source-project"
        assert entity == "source"
        return FakeProject()

    def runs(self, path: str, filters=None, order="-created_at", per_page=50):
        assert path == "source/source-project"
        assert filters == {"state": "finished"}
        return [
            FakeRun(
                id="abc123",
                name="train",
                tags=["wandb-migrate-test"],
                config={"learning_rate": 0.1, "_private": "ignored"},
                summary_metrics={"loss": 0.2},
            )
        ]


def test_inventory_collector_with_fake_api() -> None:
    inventory = WandbInventoryCollector(api=FakeApi()).collect(
        ProjectRef.parse("source/source-project"),
        InventoryOptions(run_filters={"state": "finished"}),
    )

    assert inventory.source.path == "source/source-project"
    assert inventory.runs.count == 1
    assert inventory.runs.items[0]["id"] == "abc123"
    assert inventory.runs.items[0]["config_keys"] == ["learning_rate"]
    assert inventory.artifact_types.sampled == 2
    assert inventory.sweeps.sampled == 1
