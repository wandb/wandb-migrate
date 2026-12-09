from __future__ import annotations

import os
from typing import Any

WANDB_APPLICATION = "wandb-migrate"
WANDB_APPLICATION_HEADER = "X-Wandb-Application"
WANDB_APPLICATION_ENV_VAR = "WANDB__APPLICATION"


def application_headers() -> dict[str, str]:
    return {WANDB_APPLICATION_HEADER: WANDB_APPLICATION}


def apply_default_wandb_application() -> None:
    if not (os.environ.get(WANDB_APPLICATION_ENV_VAR) or "").strip():
        os.environ[WANDB_APPLICATION_ENV_VAR] = WANDB_APPLICATION


def sdk_settings(wandb_module: Any, **overrides: Any) -> Any:
    kwargs: dict[str, Any] = {
        **overrides,
        "x_disable_stats": True,
        "x_application": WANDB_APPLICATION,
    }
    return wandb_module.Settings(**kwargs)
