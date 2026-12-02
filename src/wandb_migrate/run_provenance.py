"""Source metadata retained on a newly created destination run."""

from typing import Any


SOURCE_CREATED_AT = "wandb_migrate_source_created_at"
SOURCE_CREATED_AT_MISSING = f"config.{SOURCE_CREATED_AT} missing"


def imported_run_config(metadata: dict[str, Any]) -> dict[str, Any]:
    """Keep the first source date across repeat migrations without mutating the bundle."""
    config = dict(metadata.get("config") or {})
    if metadata.get("created_at") is not None:
        config.setdefault(SOURCE_CREATED_AT, metadata["created_at"])
    return config
