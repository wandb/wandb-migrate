"""Shared target-side precheck for every applying import command.

A missing *entity* is a hard early failure: entities (teams/users) can only
be created on the target server itself — team creation in the UI or an
instance admin — never by the SDK, so importing must stop before any partial
work and tell the operator exactly what to do. A missing *project* is
recoverable: the public API can create it, so an applying import creates it up
front, before any importing, and proceeds. Without this check the first import
command to touch a fresh target fails with whichever surface-specific error
its API happens to raise (``upsertSweep``: "Could not find project ...").

Dry runs never call this precheck: a dry run must not mutate the target, and
most dry-run import paths are otherwise fully offline.
"""

from __future__ import annotations

from typing import Any

from wandb_migrate.models import ProjectRef
from wandb_migrate.pressure import http_status_from_exception
from wandb_migrate.progress import emit
from wandb_migrate.source_reads import execute_graphql

# ``entity(name:)`` resolves to null for a missing or inaccessible entity —
# the SDK's own EntityIsTeam query relies on this — which is what lets one
# round trip distinguish the unrecoverable case (no entity) from the
# recoverable one (entity exists, project does not).
_PRECHECK_QUERY = """\
query WandbMigrateTargetPrecheck($entity: String!, $project: String!) {
    entity(name: $entity) {
        id
    }
    project(name: $project, entityName: $entity) {
        id
    }
}
"""


class MissingTargetEntityError(RuntimeError):
    """The target entity is missing (or inaccessible) on the target instance."""


class TargetProjectCreationError(RuntimeError):
    """The target project is missing and could not be created via the API."""


def _entity_error_message(entity: str, detail: str = "") -> str:
    return (
        f"entity {entity!r} is missing or not accessible on the target "
        "instance with these credentials; entities cannot be created by "
        "importing — on a multi-tenant instance the name may already be owned "
        "by another user or team, so use an entity you are a member of, "
        "create the team on the target server, or check WANDB_BASE_URL / "
        f"WANDB_API_KEY, then rerun{detail}"
    )


def _project_creation_error_message(target: ProjectRef, detail: str) -> str:
    return (
        f"target project {target.path!r} does not exist and could not be "
        f"created ({detail}). Ensure that the project is created or your "
        f"credentials have permission to create projects under entity "
        f"{target.entity!r}, then rerun this command."
    )


def ensure_target_project(target: ProjectRef, *, api: Any | None = None) -> str:
    """Fail fast on a missing entity; create a missing project; else no-op.

    Returns ``"exists"`` or ``"created"``. Raises
    :class:`MissingTargetEntityError` when the target entity is missing or
    not accessible with the configured credentials (the server reports both
    the same way), and :class:`TargetProjectCreationError` when the project
    is missing and the server refuses to create it through the API.
    """
    api = api or _default_wandb_api()
    entity_found, project_found = _query_target(api, target)
    if not entity_found:
        raise MissingTargetEntityError(_entity_error_message(target.entity))
    if project_found:
        return "exists"
    # upsertModel semantics: creating a project that appeared in the meantime
    # is a no-op rather than an error, so this is safe to re-run.
    try:
        api.create_project(target.project, target.entity)
    except Exception as exc:
        detail = _permission_denied_detail(exc)
        if detail is None:
            raise
        raise TargetProjectCreationError(
            _project_creation_error_message(target, detail)
        ) from exc
    emit(
        f"created missing target project {target.path}"
    )
    return "created"


def _permission_denied_detail(exc: Exception) -> str | None:
    """Describe a permission-shaped project-creation failure, or ``None``.

    Some W&B servers restrict project creation to the UI or to admins:
    ``upsertModel`` then fails with an auth-shaped HTTP status or a GraphQL
    permission error, even though the same credentials could create the
    project implicitly by logging a run into it. Anything not
    permission-shaped (network failures, 5xx) returns ``None`` and re-raises
    unchanged as a genuine failure.
    """
    status = http_status_from_exception(exc)
    if status in (401, 403, 404):
        return f"server returned HTTP {status} for upsertModel"
    if status is not None and status >= 400:
        return None
    text = " ".join(str(exc).split())
    lowered = text.lower()
    markers = (
        "permission denied",
        "not authorized",
        "unauthorized",
        "forbidden",
        "access denied",
    )
    if any(marker in lowered for marker in markers):
        return text[:200]
    return None


def _query_target(api: Any, target: ProjectRef) -> tuple[bool, bool]:
    try:
        response = execute_graphql(
            api,
            _PRECHECK_QUERY,
            {"entity": target.entity, "project": target.project},
        )
    except Exception as exc:
        # Multi-tenant servers report an entity owned by someone else as an
        # HTTP-level 404 on the whole query rather than a 200 with a null
        # entity, so an auth-shaped status here means the same thing as a
        # missing entity: this target cannot be written with these credentials.
        status = http_status_from_exception(exc)
        if status in (401, 403, 404):
            raise MissingTargetEntityError(
                _entity_error_message(
                    target.entity,
                    detail=f" (server returned HTTP {status} for the target precheck)",
                )
            ) from exc
        raise
    return bool(response.get("entity")), bool(response.get("project"))


def _default_wandb_api() -> Any:
    import wandb

    return wandb.Api()
