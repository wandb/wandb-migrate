"""Unit tests for the registry surface's pure helpers and bundle handling."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from wandb_migrate.registry import (
    DEFAULT_REGISTRIES,
    REGISTRY_COLLECTIONS,
    REGISTRY_INDEX,
    REGISTRY_REGISTRIES,
    _load_registry_docs,
    _membership_key,
    _merged_artifact_target_refs,
    _user_aliases,
)


def test_user_aliases_strip_server_managed() -> None:
    got = _user_aliases(["latest", "v0", "v12", "production", "v1x", "vfinal"])
    assert got == {"production", "v1x", "vfinal"}


def test_membership_key_is_stable() -> None:
    rec = {
        "registry": "wandb-registry-custom",
        "collection": "vision-unet",
        "source_ref": "acme-team/registry-src/reg-model-unet:v2",
        "source_commit_hash": "abc123",
    }
    assert _membership_key(rec) == (
        "wandb-registry-custom/vision-unet/acme-team/registry-src/reg-model-unet:v2@abc123"
    )


def _write_mapping_bundle(root: Path, artifacts: dict) -> None:
    (root / "target").mkdir(parents=True)
    (root / "target" / "artifact_mapping.json").write_text(
        json.dumps({"artifacts": artifacts})
    )


def test_merged_mappings_union_and_primary_wins(tmp_path: Path) -> None:
    primary = tmp_path / "registry-bundle"
    extra = tmp_path / "project-bundle"
    _write_mapping_bundle(
        primary, {"e/p/a:v0": {"target_ref": "t/p/a:v0", "applied": True}}
    )
    _write_mapping_bundle(
        extra,
        {
            "e/p/a:v0": {"target_ref": "t/OTHER/a:v0", "applied": True},
            "e/p/b:v1": {"target_ref": "t/p/b:v1", "applied": True},
        },
    )
    merged = _merged_artifact_target_refs(primary, (extra,))
    assert merged == {"e/p/a:v0": "t/p/a:v0", "e/p/b:v1": "t/p/b:v1"}


def test_merged_mappings_tolerate_mappingless_registry_bundle(tmp_path: Path) -> None:
    registry_only = tmp_path / "registry-bundle"
    registry_only.mkdir()
    extra = tmp_path / "project-bundle"
    _write_mapping_bundle(
        extra, {"e/p/a:v0": {"target_ref": "t/p/a:v0", "applied": True}}
    )
    merged = _merged_artifact_target_refs(registry_only, (extra,))
    assert merged == {"e/p/a:v0": "t/p/a:v0"}


def test_merged_mappings_require_at_least_one_contribution(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        _merged_artifact_target_refs(empty, ())


def test_merged_mappings_skip_dry_run_entries(tmp_path: Path) -> None:
    b = tmp_path / "b"
    _write_mapping_bundle(
        b,
        {
            "e/p/a:v0": {"target_ref": "t/p/a:v0", "applied": False, "status": "dry-run"},
            "e/p/b:v0": {"target_ref": "t/p/b:v0", "applied": True},
        },
    )
    assert _merged_artifact_target_refs(b, ()) == {"e/p/b:v0": "t/p/b:v0"}


def test_registry_docs_derived_from_v1_membership_records(tmp_path: Path) -> None:
    # A bundle exported before registries.jsonl existed still imports: the
    # registry doc is derived from the membership records' embedded settings.
    records = [
        {
            "registry": "wandb-registry-old",
            "registry_description": "d",
            "registry_access": "PRIVATE",
            "registry_allow_all_types": False,
            "registry_artifact_types": ["model"],
        }
    ]
    docs = _load_registry_docs(tmp_path, records)
    doc = docs["wandb-registry-old"]
    assert doc["access"] == "PRIVATE"
    assert doc["allow_all_types"] is False
    assert doc["artifact_types"] == ["model"]
    assert doc["protected_aliases"] == []
    assert doc["user_members"] == []
    assert doc["legacy"] is False


def test_registry_docs_prefer_registries_jsonl(tmp_path: Path) -> None:
    (tmp_path / "registry").mkdir(parents=True)
    (tmp_path / REGISTRY_REGISTRIES).write_text(
        json.dumps(
            {
                "registry": "wandb-registry-x",
                "access": "RESTRICTED",
                "allow_all_types": True,
                "artifact_types": [],
                "description": "",
                "icon": {"name": "book", "color": "blue"},
                "protected_aliases": ["production"],
                "user_members": [{"username": "u", "role": "viewer"}],
                "team_members": [],
                "legacy": False,
            }
        )
        + "\n"
    )
    docs = _load_registry_docs(tmp_path, [])
    assert docs["wandb-registry-x"]["protected_aliases"] == ["production"]
    assert docs["wandb-registry-x"]["icon"] == {"name": "book", "color": "blue"}


def test_default_registry_names() -> None:
    assert DEFAULT_REGISTRIES == {"wandb-registry-model", "wandb-registry-dataset"}
    for name in (REGISTRY_INDEX, REGISTRY_REGISTRIES, REGISTRY_COLLECTIONS):
        assert name.startswith("registry/")


# --- registry GraphQL pressure (same bug class as filestream #58/#60) ---------


class _Resp:
    def __init__(self, status, headers=None, body=None):
        self.status_code, self.headers = status, headers or {}
        self._body = body or {"data": {"ok": True}}
        self.text = ""

    def json(self):
        return self._body


def _gql_env(monkeypatch, responses):
    from wandb_migrate import registry

    monkeypatch.setenv("WANDB_BASE_URL", "https://x")
    monkeypatch.setenv("WANDB_API_KEY", "k")
    calls = []
    replies = iter(responses)
    monkeypatch.setattr(registry.requests, "post", lambda *a, **k: calls.append(1) or next(replies))
    monkeypatch.setattr(registry.time, "sleep", lambda s: None)
    return registry, calls


def test_registry_query_retries_rate_limits_and_succeeds(monkeypatch) -> None:
    registry, calls = _gql_env(monkeypatch, [_Resp(429, {"Retry-After": "1"}), _Resp(503), _Resp(200)])
    assert registry._gql("query { viewer { id } }") == {"ok": True}
    assert len(calls) == 3


def test_registry_mutation_retries_429_but_never_an_ambiguous_5xx(monkeypatch) -> None:
    registry, calls = _gql_env(monkeypatch, [_Resp(429), _Resp(200)])
    assert registry._gql("mutation { linkArtifact }") == {"ok": True}
    assert len(calls) == 2
    registry, calls = _gql_env(monkeypatch, [_Resp(502), _Resp(200)])
    with pytest.raises(RuntimeError, match="HTTP 502"):
        registry._gql("mutation { linkArtifact }")
    assert len(calls) == 1  # may have landed; never re-sent


def test_registry_retry_is_bounded_even_when_every_reply_says_retry_after(monkeypatch) -> None:
    monkeypatch.setenv("WANDB_MIGRATE_EXPORT_RETRY_SECONDS", "30")
    registry, calls = _gql_env(monkeypatch, [_Resp(429, {"Retry-After": "1"})] * 1000)
    with pytest.raises(RuntimeError, match="HTTP 429"):
        registry._gql("query { viewer { id } }")
    assert len(calls) < 20


def test_registry_retry_never_waits_past_the_budget(monkeypatch) -> None:
    # A rate limiter answering Retry-After: 300 used to stall ~65 min per
    # call against a 600s budget; waits must fit the wall-clock deadline.
    monkeypatch.setenv("WANDB_MIGRATE_EXPORT_RETRY_SECONDS", "600")
    registry, calls = _gql_env(monkeypatch, [_Resp(503, {"Retry-After": "300"})] * 1000)
    clock = {"now": 0.0}
    monkeypatch.setattr(registry.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(registry.time, "sleep", lambda s: clock.__setitem__("now", clock["now"] + s))
    with pytest.raises(RuntimeError, match="HTTP 503"):
        registry._gql("query { viewer { id } }")
    assert clock["now"] <= 600


def test_registry_retry_after_zero_still_backs_off(monkeypatch) -> None:
    registry, calls = _gql_env(monkeypatch, [_Resp(429, {"Retry-After": "0"}), _Resp(200)])
    slept = []
    monkeypatch.setattr(registry.time, "sleep", slept.append)
    registry._gql("query { viewer { id } }")
    assert slept and slept[0] >= 1.0  # never a tight resend loop


def test_registry_read_retries_dropped_connections_but_write_does_not(monkeypatch) -> None:
    import requests

    registry, calls = _gql_env(monkeypatch, [])
    replies = iter([requests.ConnectionError("reset"), _Resp(200)])

    def post(*a, **k):
        calls.append(1)
        reply = next(replies)
        if isinstance(reply, BaseException):
            raise reply
        return reply

    monkeypatch.setattr(registry.requests, "post", post)
    assert registry._gql("query { viewer { id } }") == {"ok": True}
    replies = iter([requests.ConnectionError("reset"), _Resp(200)])
    with pytest.raises(requests.ConnectionError):
        registry._gql("mutation { linkArtifact }")  # may have landed: never re-sent


def test_mutation_detection_skips_comments_and_fragments() -> None:
    from wandb_migrate.registry import _is_mutation

    assert _is_mutation("mutation($in: X) { a }")
    assert _is_mutation("# recreate automation\nmutation { createFilterTrigger }")
    assert _is_mutation("fragment F on X { id }\nmutation M { a { ...F } }")
    assert not _is_mutation("query { viewer { mutationCount } }")
    assert not _is_mutation("{ viewer { id } }")


def test_registry_gql_sends_application_header(monkeypatch) -> None:
    from wandb_migrate import registry

    monkeypatch.setenv("WANDB_BASE_URL", "https://x")
    monkeypatch.setenv("WANDB_API_KEY", "k")
    seen: list[dict] = []

    def post(url, **kwargs):
        seen.append(kwargs)
        return _Resp(200)

    monkeypatch.setattr(registry.requests, "post", post)
    assert registry._gql("query { viewer { id } }") == {"ok": True}
    assert seen[0]["headers"] == {"X-Wandb-Application": "wandb-migrate"}
