from __future__ import annotations

import importlib.metadata as metadata
from dataclasses import dataclass, field
from typing import Any, Iterable

from wandb_migrate.models import InventoryBlock, ProjectInventory, ProjectRef
from wandb_migrate.redaction import describe_exception


@dataclass(frozen=True)
class InventoryOptions:
    runs_limit: int = 20
    artifact_types_limit: int = 50
    sweeps_limit: int = 20
    run_filters: dict[str, Any] | None = None
    run_order: str = "-created_at"
    sizes_only: bool = False
    package_names: tuple[str, ...] = (
        "wandb",
        "wandb-workspaces",
        "pydantic",
        "requests",
    )
    warnings: list[str] = field(default_factory=list)


class WandbInventoryCollector:
    def __init__(self, api: Any | None = None) -> None:
        self._api = api

    def collect(
        self,
        source: ProjectRef,
        options: InventoryOptions | None = None,
    ) -> ProjectInventory:
        options = options or InventoryOptions()
        api = self._api or _default_wandb_api()
        project = api.project(source.project, entity=source.entity)

        inventory = ProjectInventory(
            source=source,
            package_versions=_package_versions(options.package_names),
            project=_project_payload(project, source),
            warnings=list(options.warnings),
        )

        if not options.sizes_only:
            inventory.runs = self._runs_block(api, source, options)
            inventory.artifact_types = self._artifact_types_block(project, options)
            inventory.sweeps = self._sweeps_block(project, options)
        if options.sizes_only:
            from wandb_migrate.sizing import collect_sizes

            inventory.sizes = collect_sizes(
                api, project, source,
                run_filters=options.run_filters,
                run_order=options.run_order,
                workers=128,
            )
        return inventory

    def _runs_block(
        self,
        api: Any,
        source: ProjectRef,
        options: InventoryOptions,
    ) -> InventoryBlock:
        block = InventoryBlock()
        try:
            runs = api.runs(
                source.path,
                filters=options.run_filters or None,
                order=options.run_order,
                per_page=max(1, min(options.runs_limit or 1, 100)),
            )
            block.count = _safe_len(runs)
            for run in _first(runs, options.runs_limit):
                block.items.append(_run_payload(run))
            block.sampled = len(block.items)
        except Exception as exc:  # pragma: no cover - depends on remote API behavior
            block.errors.append(_error_message(exc))
        return block

    def _artifact_types_block(
        self,
        project: Any,
        options: InventoryOptions,
    ) -> InventoryBlock:
        block = InventoryBlock()
        try:
            artifact_types = project.artifacts_types(
                per_page=max(1, min(options.artifact_types_limit or 1, 100))
            )
            block.count = _safe_len(artifact_types)
            for artifact_type in _first(artifact_types, options.artifact_types_limit):
                block.items.append(_public_object_payload(artifact_type, ("name", "type")))
            block.sampled = len(block.items)
        except Exception as exc:  # pragma: no cover - depends on remote API behavior
            block.errors.append(_error_message(exc))
        return block

    def _sweeps_block(self, project: Any, options: InventoryOptions) -> InventoryBlock:
        block = InventoryBlock()
        try:
            sweeps = project.sweeps(per_page=max(1, min(options.sweeps_limit or 1, 100)))
            block.count = _safe_len(sweeps)
            for sweep in _first(sweeps, options.sweeps_limit):
                payload = _public_object_payload(sweep, ("id", "name", "state"))
                config = getattr(sweep, "config", None)
                if isinstance(config, dict):
                    payload["config_keys"] = sorted(config.keys())[:100]
                block.items.append(payload)
            block.sampled = len(block.items)
        except Exception as exc:  # pragma: no cover - depends on remote API behavior
            block.errors.append(_error_message(exc))
        return block


def _default_wandb_api() -> Any:
    from wandb_migrate.source_reads import default_wandb_api

    return default_wandb_api()


def _project_payload(project: Any, source: ProjectRef) -> dict[str, Any]:
    payload = {"entity": source.entity, "project": source.project, "path": source.path}
    for attr in ("name", "entity", "created_at", "updated_at"):
        value = getattr(project, attr, None)
        if value is not None:
            payload[attr] = _json_safe(value)
    return payload


def _run_payload(run: Any) -> dict[str, Any]:
    config = getattr(run, "config", None) or {}
    summary = getattr(run, "summary_metrics", None) or {}
    return {
        "id": getattr(run, "id", None),
        "name": getattr(run, "name", None),
        "state": getattr(run, "state", None),
        "created_at": _json_safe(getattr(run, "created_at", None)),
        "tags": list(getattr(run, "tags", None) or []),
        "group": getattr(run, "group", None),
        "job_type": getattr(run, "job_type", None),
        "url": getattr(run, "url", None),
        "config_keys": sorted(str(key) for key in config.keys() if not str(key).startswith("_"))[:200],
        "summary_keys": sorted(str(key) for key in summary.keys())[:200],
    }


def _public_object_payload(obj: Any, attrs: tuple[str, ...]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for attr in attrs:
        value = getattr(obj, attr, None)
        if value is not None:
            payload[attr] = _json_safe(value)
    return payload


def _package_versions(package_names: Iterable[str]) -> dict[str, str]:
    versions = {}
    for package_name in package_names:
        try:
            versions[package_name] = metadata.version(package_name)
        except metadata.PackageNotFoundError:
            versions[package_name] = "not-installed"
    return versions


def _first(values: Iterable[Any], limit: int) -> list[Any]:
    if limit <= 0:
        return []
    try:
        sliced = values[:limit]  # type: ignore[index]
    except (TypeError, KeyError, AttributeError):
        sliced = values
    items = []
    for item in sliced:
        items.append(item)
        if len(items) >= limit:
            break
    return items


def _safe_len(value: Any) -> int | None:
    try:
        return len(value)
    except Exception:
        return None


def _json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str | int | float | bool):
        return value
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _error_message(exc: Exception) -> str:
    return describe_exception(exc)
