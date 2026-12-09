import importlib.util
import inspect
import os
import re
from pathlib import Path

import wandb
import wandb_workspaces.reports.v2 as wr
import wandb_workspaces.workspaces as ws


SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "wandb_migrate"


def test_wandb_public_api_surface() -> None:
    for name in ("runs", "project", "artifact", "sweep"):
        assert hasattr(wandb.Api, name)

    init_signature = inspect.signature(wandb.init)
    for name in ("entity", "project", "id", "name", "tags", "config", "group", "job_type"):
        assert name in init_signature.parameters


def test_workspaces_surface() -> None:
    assert hasattr(ws.Workspace, "from_url")
    assert hasattr(ws.Workspace, "save")
    assert hasattr(ws.Workspace, "save_as_new_view")
    assert hasattr(wr.Report, "save")


def test_wandb_media_extra_installed() -> None:
    # The wandb[media] extra backs run-history media rebuild; make sure the
    # extra actually resolved instead of silently degrading to bare wandb.
    for module in ("plotly", "bokeh", "PIL", "soundfile", "moviepy"):
        assert importlib.util.find_spec(module) is not None, (
            f"wandb[media] extra did not install {module!r}"
        )


def test_no_weave_imports_in_src() -> None:
    # Weave traces are not supported in v1: nothing under src/ may import the
    # weave package. Prose mentions of the W&B Weave product are fine, so only
    # import statements are forbidden.
    import_pattern = re.compile(r"^\s*(?:import|from)\s+weave\b", re.MULTILINE)

    offenders = [
        str(path.relative_to(SRC_ROOT))
        for path in sorted(SRC_ROOT.rglob("*.py"))
        if import_pattern.search(path.read_text())
    ]

    assert not offenders, f"weave import statements found in: {offenders}"


def test_no_apply_flag_in_src() -> None:
    # `--apply` was removed from the CLI contract: the writing commands write
    # by default and `-n`/`--dry-run` previews, so an unknown `--apply` must
    # keep failing with exit 2. No module may name the flag -- not as an
    # argparse declaration, not in help text, not in an error message.
    offenders: list[str] = []

    for path in sorted(SRC_ROOT.rglob("*.py")):
        for number, line in enumerate(path.read_text().splitlines(), start=1):
            if "--apply" in line:
                offenders.append(f"{path.relative_to(SRC_ROOT)}:{number}: {line.strip()}")

    assert not offenders, "removed `--apply` flag found in src:\n" + "\n".join(offenders)


def test_wandb_still_parses_the_http_timeout_env_var_as_an_int(monkeypatch) -> None:
    # The SDK reads WANDB_HTTP_TIMEOUT with int(), and it does so in a class
    # body evaluated at `import wandb` time. A fractional value therefore does
    # not degrade one read -- it raises ValueError during import, which in a
    # `migrate --concurrency N` run kills every freshly spawned partition
    # worker. Guard both halves of that contract: the SDK's parser, and the
    # fact that our writer never hands it something int() rejects.
    from wandb_migrate.source_reads import (
        WANDB_HTTP_TIMEOUT_ENV_VAR,
        set_source_http_timeout,
    )

    assert WANDB_HTTP_TIMEOUT_ENV_VAR == wandb.env.HTTP_TIMEOUT

    for value in (50, 50.7, 0.4, 1):
        set_source_http_timeout(value)
        published = os.environ[WANDB_HTTP_TIMEOUT_ENV_VAR]
        # Must survive the SDK's own accessor, not just int() in the abstract.
        assert int(published) >= 1
        assert wandb.env.get_http_timeout() == int(published)


def test_wandb_settings_supports_x_application() -> None:
    from wandb_migrate.sdk_settings import (
        WANDB_APPLICATION,
        WANDB_APPLICATION_ENV_VAR,
        sdk_settings,
    )

    settings = sdk_settings(wandb, silent=True)
    assert settings.x_application == WANDB_APPLICATION
    assert settings.to_proto().x_application.value == WANDB_APPLICATION
    assert settings.x_disable_stats is True

    env_settings = wandb.Settings()
    env_settings.update_from_env_vars({WANDB_APPLICATION_ENV_VAR: WANDB_APPLICATION})
    assert env_settings.x_application == WANDB_APPLICATION
