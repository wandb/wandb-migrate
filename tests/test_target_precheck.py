from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import requests

from wandb_migrate.artifacts import ArtifactBundleImporter, ArtifactLineageImporter
from wandb_migrate.models import CloneSpec, ProjectRef
from wandb_migrate.runs import RunBundleImporter
from wandb_migrate.sweeps import SweepBundleImporter

# Imported directly (not through the module) so the autouse conftest stub,
# which patches the module attribute, does not intercept the unit tests below.
from wandb_migrate.target_precheck import (
    MissingTargetEntityError,
    TargetProjectCreationError,
    ensure_target_project,
)


TARGET = ProjectRef.parse("tgt-entity/tgt-project")


class FakeServiceApi:
    def __init__(self, response: dict[str, Any], *, raises: Exception | None = None) -> None:
        self._response = response
        self._raises = raises
        self.variable_values: list[dict[str, Any]] = []

    def execute_graphql(
        self, query: Any, variables: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        self.variable_values.append(dict(variables or {}))
        if self._raises is not None:
            raise self._raises
        return self._response


class FakeApi:
    def __init__(
        self,
        *,
        entity_exists: bool,
        project_exists: bool,
        raises: Exception | None = None,
        create_raises: Exception | None = None,
    ) -> None:
        self._service_api = FakeServiceApi(
            {
                "entity": {"id": "entity-id"} if entity_exists else None,
                "project": {"id": "project-id"} if project_exists else None,
            },
            raises=raises,
        )
        self.created: list[tuple[str, str]] = []
        self._create_raises = create_raises

    def create_project(self, name: str, entity: str) -> None:
        if self._create_raises is not None:
            raise self._create_raises
        self.created.append((entity, name))


def _http_error(status_code: int) -> requests.exceptions.HTTPError:
    response = requests.Response()
    response.status_code = status_code
    response.url = "https://target.example.com/graphql"
    return requests.exceptions.HTTPError(
        f"{status_code} Client Error: for url: {response.url}", response=response
    )


def _service_api_error(status_code: int, message: str = "request failed") -> Exception:
    from wandb.proto import wandb_api_pb2
    from wandb.sdk.lib.service.service_connection import WandbApiFailedError

    return WandbApiFailedError(
        message,
        response=wandb_api_pb2.ApiErrorResponse(
            message=message, http_status=status_code
        ),
    )


# --------------------------------------------------------------------------- #
# ensure_target_project unit behavior
# --------------------------------------------------------------------------- #


def test_missing_entity_is_a_hard_failure_and_never_creates() -> None:
    api = FakeApi(entity_exists=False, project_exists=False)

    with pytest.raises(MissingTargetEntityError, match="tgt-entity"):
        ensure_target_project(TARGET, api=api)

    assert api.created == []


def test_missing_project_is_created(capsys) -> None:
    api = FakeApi(entity_exists=True, project_exists=False)

    assert ensure_target_project(TARGET, api=api) == "created"

    assert api.created == [("tgt-entity", "tgt-project")]
    assert "created missing target project tgt-entity/tgt-project" in capsys.readouterr().err


def test_existing_project_is_left_alone() -> None:
    api = FakeApi(entity_exists=True, project_exists=True)

    assert ensure_target_project(TARGET, api=api) == "exists"

    assert api.created == []
    assert api._service_api.variable_values == [
        {"entity": "tgt-entity", "project": "tgt-project"}
    ]


@pytest.mark.parametrize("status", [401, 403, 404])
def test_auth_shaped_http_error_is_translated_to_missing_entity(status: int) -> None:
    # Multi-tenant servers report an entity owned by someone else as an
    # HTTP-level 404 on the precheck query rather than a null entity; 401/403
    # likewise mean the target cannot be written with these credentials.
    api = FakeApi(entity_exists=True, project_exists=True, raises=_http_error(status))

    with pytest.raises(MissingTargetEntityError, match="tgt-entity") as excinfo:
        ensure_target_project(TARGET, api=api)

    assert f"HTTP {status}" in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, requests.exceptions.HTTPError)
    assert api.created == []


def test_server_error_propagates_untranslated() -> None:
    api = FakeApi(entity_exists=True, project_exists=True, raises=_http_error(500))

    with pytest.raises(requests.exceptions.HTTPError):
        ensure_target_project(TARGET, api=api)

    assert api.created == []


@pytest.mark.parametrize("status", [401, 403, 404])
def test_restricted_project_creation_maps_to_actionable_error(status: int) -> None:
    # Project creation (via upsertModel) can fail with an auth-shaped status
    # if the server restricts project creation or credentials lack permissions.
    # The raw HTTP error is translated into a clear and direct error.
    api = FakeApi(
        entity_exists=True, project_exists=False, create_raises=_http_error(status)
    )

    with pytest.raises(TargetProjectCreationError) as excinfo:
        ensure_target_project(TARGET, api=api)

    message = str(excinfo.value)
    assert "tgt-entity/tgt-project" in message
    assert "could not be created" in message
    assert f"HTTP {status}" in message
    assert "credentials have permission" in message
    assert isinstance(excinfo.value.__cause__, requests.exceptions.HTTPError)


def test_graphql_permission_error_on_creation_maps_to_actionable_error() -> None:
    # Permission failures can also surface as GraphQL errors in a 200
    # response; the client then raises a plain exception with the error text.
    api = FakeApi(
        entity_exists=True,
        project_exists=False,
        create_raises=Exception("permission denied creating project"),
    )

    with pytest.raises(TargetProjectCreationError, match="permission denied"):
        ensure_target_project(TARGET, api=api)


def test_non_permission_creation_errors_propagate_untranslated() -> None:
    # A 5xx or a network failure is not "this server restricts creation";
    # translating it would send the operator chasing the wrong fix.
    api = FakeApi(
        entity_exists=True, project_exists=False, create_raises=_http_error(500)
    )
    with pytest.raises(requests.exceptions.HTTPError):
        ensure_target_project(TARGET, api=api)

    api = FakeApi(
        entity_exists=True,
        project_exists=False,
        create_raises=Exception("connection reset by peer"),
    )
    with pytest.raises(Exception, match="connection reset"):
        ensure_target_project(TARGET, api=api)


@pytest.mark.parametrize("status", [401, 403, 404])
def test_service_api_auth_error_maps_to_missing_entity_and_creation_error(
    status: int,
) -> None:
    from wandb.errors import CommError

    query_err = _service_api_error(status, "not found")
    api = FakeApi(entity_exists=True, project_exists=True, raises=query_err)
    with pytest.raises(MissingTargetEntityError, match=f"HTTP {status}") as excinfo:
        ensure_target_project(TARGET, api=api)
    assert excinfo.value.__cause__ is query_err

    create_err = CommError("forbidden", _service_api_error(status, "forbidden"))
    api = FakeApi(entity_exists=True, project_exists=False, create_raises=create_err)
    with pytest.raises(TargetProjectCreationError, match=f"HTTP {status}") as excinfo2:
        ensure_target_project(TARGET, api=api)
    assert excinfo2.value.__cause__ is create_err


def test_service_api_200_graphql_permission_error_maps_to_creation_error() -> None:
    err = _service_api_error(200, "permission denied creating project")
    api = FakeApi(entity_exists=True, project_exists=False, create_raises=err)
    with pytest.raises(TargetProjectCreationError, match="permission denied"):
        ensure_target_project(TARGET, api=api)


def test_service_api_500_propagates_untranslated() -> None:
    err = _service_api_error(500, "internal server error")
    api = FakeApi(entity_exists=True, project_exists=False, create_raises=err)
    with pytest.raises(type(err)):
        ensure_target_project(TARGET, api=api)


# --------------------------------------------------------------------------- #
# Importer wiring: every applying import runs the precheck first; dry runs never do.
# --------------------------------------------------------------------------- #

# Report importing wiring is asserted in test_reports.py alongside its other
# apply/dry-run behavior.
_IMPORTERS = {
    "runs": lambda bundle, apply: RunBundleImporter().import_bundle(bundle_root=bundle, apply=apply),
    "sweeps": lambda bundle, apply: SweepBundleImporter().import_bundle(bundle_root=bundle, apply=apply),
    "artifacts": lambda bundle, apply: ArtifactBundleImporter().import_bundle(bundle_root=bundle, apply=apply),
    "lineage": lambda bundle, apply: ArtifactLineageImporter().import_bundle(bundle_root=bundle, apply=apply),
}


def _empty_bundle(tmp_path: Path) -> Path:
    spec = CloneSpec.default(
        source=ProjectRef.parse("source/project"),
        target=ProjectRef.parse("target/project"),
    )
    (tmp_path / "clone_spec.json").write_text(spec.model_dump_json())
    return tmp_path


@pytest.mark.parametrize("surface", sorted(_IMPORTERS))
def test_import_apply_prechecks_target_project(
    surface: str, tmp_path: Path, prechecked_targets: list[str]
) -> None:
    _IMPORTERS[surface](_empty_bundle(tmp_path), True)

    assert prechecked_targets == ["target/project"]


@pytest.mark.parametrize("surface", sorted(_IMPORTERS))
def test_import_dry_run_skips_target_precheck(
    surface: str, tmp_path: Path, prechecked_targets: list[str]
) -> None:
    _IMPORTERS[surface](_empty_bundle(tmp_path), False)

    assert prechecked_targets == []
