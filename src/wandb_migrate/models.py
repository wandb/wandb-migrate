from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator


SCHEMA_VERSION = "2026-08-06.2"


class ProductArea(StrEnum):
    RUNS = "runs"
    ARTIFACTS = "artifacts"
    SWEEPS = "sweeps"
    REPORTS = "reports"
    REGISTRY = "registry"


class Resolution(StrEnum):
    MINIMAL = "minimal"
    BALANCED = "balanced"
    HIGH = "high"
    FORENSIC = "forensic"


class Fidelity(StrEnum):
    EXACT = "exact"
    STRUCTURAL = "structural"
    DESCRIPTOR_ONLY = "descriptor-only"


class LedgerStatus(StrEnum):
    SUCCESS = "success"
    ERROR = "error"
    SKIP = "skip"
    RETRY = "retry"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class ProjectRef(BaseModel):
    entity: str = Field(min_length=1)
    project: str = Field(min_length=1)

    @field_validator("entity", "project")
    @classmethod
    def reject_path_separators(cls, value: str) -> str:
        """Keep an entity/project from carrying extra URL or path structure.

        ``parse`` splits on '/', but a ProjectRef is also built by validating
        a bundle's ``clone_spec.json``, which bypasses ``parse`` entirely.
        These values are interpolated into filestream URL paths, so a
        separator or control character in one would repoint an authenticated
        request. The check is deliberately narrow — separators, NUL, and
        control characters only — so nothing that works today stops working.
        """
        if any(char in value for char in ("/", "\\", "\x00")):
            raise ValueError("entity and project must not contain path separators")
        if any(char < " " or char == "\x7f" for char in value):
            raise ValueError("entity and project must not contain control characters")
        return value

    @classmethod
    def parse(cls, value: str) -> "ProjectRef":
        parts = value.strip().split("/")
        if len(parts) != 2 or not all(parts):
            raise ValueError("project refs must use entity/project")
        return cls(entity=parts[0], project=parts[1])

    @computed_field
    @property
    def path(self) -> str:
        return f"{self.entity}/{self.project}"

    def __str__(self) -> str:
        return self.path


class SafetyPolicy(BaseModel):
    dry_run: bool = True
    allow_existing_target: bool = False
    redact: list[str] = Field(
        default_factory=lambda: ["api_key", "token", "password", "secret"]
    )
    copy_external_references: str = "reference-only"


class CloneSpec(BaseModel):
    schema_version: str = SCHEMA_VERSION
    source: ProjectRef
    target: ProjectRef
    mode: str = "standard"
    resolution: Resolution = Resolution.BALANCED
    areas: list[ProductArea] = Field(
        default_factory=lambda: [
            ProductArea.RUNS,
            ProductArea.ARTIFACTS,
            ProductArea.SWEEPS,
            ProductArea.REPORTS,
        ]
    )
    selectors: dict[str, Any] = Field(default_factory=dict)
    safety: SafetyPolicy = Field(default_factory=SafetyPolicy)

    @field_validator("mode")
    @classmethod
    def require_standard_mode(cls, value: str) -> str:
        if value != "standard":
            raise ValueError("only standard mode is implemented")
        return value

    @classmethod
    def default(
        cls,
        *,
        source: ProjectRef,
        target: ProjectRef,
        resolution: Resolution = Resolution.BALANCED,
        areas: list[ProductArea] | None = None,
    ) -> "CloneSpec":
        selectors = selectors_for_resolution(resolution)
        return cls(
            source=source,
            target=target,
            resolution=resolution,
            areas=areas or cls.model_fields["areas"].default_factory(),  # type: ignore[misc]
            selectors=selectors,
        )


class InventoryBlock(BaseModel):
    count: int | None = None
    sampled: int = 0
    items: list[dict[str, Any]] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class SizeBucket(BaseModel):
    known_bytes: int = 0
    items: int = 0
    unknown_size_items: int = 0


class ProjectSizeInventory(BaseModel):
    basis: str = "source logical bytes; not physical storage or migration transfer bytes"
    runs_total: int | None = None
    runs_scanned: int = 0
    runs_complete: bool = False
    artifacts_complete: bool = False
    artifact_versions_scanned: int = 0
    artifact_collections_scanned: int = 0
    run_files: dict[str, SizeBucket] = Field(default_factory=dict)
    artifacts_by_type: dict[str, SizeBucket] = Field(default_factory=dict)
    internal_artifacts_by_type: dict[str, SizeBucket] = Field(default_factory=dict)
    known_logical_bytes: int = 0
    estimated_run_files_bytes: int | None = None
    unavailable: dict[str, str] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class ProjectInventory(BaseModel):
    schema_version: str = SCHEMA_VERSION
    generated_at: str = Field(default_factory=utc_now_iso)
    source: ProjectRef
    package_versions: dict[str, str] = Field(default_factory=dict)
    project: dict[str, Any] = Field(default_factory=dict)
    runs: InventoryBlock | None = None
    artifact_types: InventoryBlock | None = None
    sweeps: InventoryBlock | None = None
    warnings: list[str] = Field(default_factory=list)
    sizes: ProjectSizeInventory | None = None


class BundleManifest(BaseModel):
    schema_version: str = SCHEMA_VERSION
    bundle_id: str
    created_at: str = Field(default_factory=utc_now_iso)
    source: ProjectRef
    clone_spec: CloneSpec
    product_areas: dict[ProductArea, Fidelity] = Field(default_factory=dict)
    object_counts: dict[str, int] = Field(default_factory=dict)
    checksums: dict[str, str] = Field(default_factory=dict)
    model_config = ConfigDict(use_enum_values=True)


class LedgerEvent(BaseModel):
    schema_version: str = SCHEMA_VERSION
    timestamp: str = Field(default_factory=utc_now_iso)
    stage: str
    area: ProductArea
    status: LedgerStatus
    source_id: str
    target_id: str | None = None
    message: str = ""
    attempt: int = 1
    error_type: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


def selectors_for_resolution(resolution: Resolution) -> dict[str, Any]:
    if resolution == Resolution.MINIMAL:
        return {
            "runs": {"limit": 50, "filters": {}, "order": "-created_at"},
            "history": {"strategy": "sampled", "samples": 500},
            "artifacts": {"aliases": ["latest"]},
        }
    if resolution == Resolution.HIGH:
        return {
            "runs": {"limit": 1000, "filters": {}, "order": "-created_at"},
            "history": {"strategy": "scan", "keys": "all", "max_rows_per_run": 1000000},
            "artifacts": {"aliases": "all"},
        }
    if resolution == Resolution.FORENSIC:
        return {
            "runs": {"limit": None, "filters": {}, "order": "-created_at"},
            "history": {"strategy": "scan", "keys": "all", "max_rows_per_run": None},
            "artifacts": {"aliases": "all", "download": "all"},
        }
    return {
        "runs": {"limit": 200, "filters": {"state": "finished"}, "order": "-created_at"},
        "history": {"strategy": "scan", "keys": "selected", "max_rows_per_run": 100000},
        "artifacts": {"aliases": ["latest", "best"]},
    }
