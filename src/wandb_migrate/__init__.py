"""wandb-migrate: clone W&B projects across instances."""

from importlib.metadata import PackageNotFoundError, version

# pyproject.toml is the single source of truth; every bundle manifest and
# report stamps this value, so a bundle always names the release that made it.
try:
    __version__ = version("wandb-migrate")
except PackageNotFoundError:  # pragma: no cover - only in a never-installed source tree
    __version__ = "0+unknown"
