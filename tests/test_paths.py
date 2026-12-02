"""Containment coverage for paths that cross a trust boundary.

Two directions are exercised here. *Export* takes file names from the source
server and joins them onto the bundle; *import/verify/prune* take relative
paths back out of a bundle and join them onto the bundle root. Both are
reachable by someone who can log runs or artifacts into the source project,
or who hands over a bundle, so every sink gets a case proving the escape is
refused and that nothing outside the intended root is touched.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from wandb_migrate.artifacts import (
    _artifact_from_bundle,
    _download_entry,
    _path_part,
    _staged_entry_exists,
)
from wandb_migrate.ledger import JsonlLedger
from wandb_migrate.media import _local_media_file, download_run_media_files
from wandb_migrate.models import LedgerEvent, LedgerStatus, ProductArea, ProjectRef
from wandb_migrate.paths import (
    UnsafePathError,
    assert_within,
    safe_component,
    safe_join,
    safe_relpath,
)
from wandb_migrate.redaction import describe_exception, scrub_secrets
from wandb_migrate.runs import _discard_partial_run_dir, prune_run_payloads
from wandb_migrate.system_events import filestream_url

ESCAPING_PATHS = [
    "/etc/passwd",
    "../outside",
    "media/../../outside",
    "a/b/../../../outside",
    "..",
    "media/..",
    "..\\..\\outside",
    "\\\\server\\share",
]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def test_safe_component_accepts_ordinary_identifiers() -> None:
    for value in ("abc123", "run-1", "run_1", "a.b", "v0", "wandb-events"):
        assert safe_component(value) == value


@pytest.mark.parametrize("value", ["", ".", "..", "a/b", "a\\b", "a\x00b"])
def test_safe_component_rejects_navigating_or_split_values(value: str) -> None:
    with pytest.raises(UnsafePathError):
        safe_component(value)


def test_safe_relpath_accepts_nested_relative_paths() -> None:
    for value in ("media/images/x.png", "files/a/b.bin", "metadata.json"):
        assert str(safe_relpath(value)) == value


@pytest.mark.parametrize("value", ESCAPING_PATHS)
def test_safe_relpath_rejects_escaping_paths(value: str) -> None:
    with pytest.raises(UnsafePathError):
        safe_relpath(value)


def test_safe_join_returns_path_under_root(tmp_path) -> None:
    assert safe_join(tmp_path, "runs/r1") == tmp_path / "runs" / "r1"


def test_safe_relpath_returns_the_value_unchanged() -> None:
    # The value is validated, never rewritten: safe_join joins what it returns,
    # so any normalization here would point lookups at a different file.
    for value in ("media/images/x.png", "loss\\rate_0_abc.png", "a b/c.bin"):
        assert safe_relpath(value) == value


def test_safe_join_preserves_backslashes_in_posix_filenames(tmp_path) -> None:
    # A backslash is an ordinary filename character on POSIX and the W&B SDK
    # preserves it: run.log({"loss\\rate": Image(...)}) produces the run file
    # media/images/loss\rate_0_<hash>.png. Export stages that name verbatim, so
    # normalizing it here would send every later lookup to a path that does
    # not exist and silently drop the media.
    name = "media/images/loss\\rate_0_abcdef.png"
    staged = tmp_path / "media" / "images"
    staged.mkdir(parents=True)
    (staged / "loss\\rate_0_abcdef.png").write_text("bytes")

    resolved = safe_join(tmp_path, name)

    assert resolved.exists()
    assert resolved.name == "loss\\rate_0_abcdef.png"


def test_local_media_file_finds_a_backslash_name_written_by_export(tmp_path) -> None:
    # End-to-end version of the same invariant: whatever the export staged,
    # the bundle read has to find.
    entries = download_run_media_files(
        _FakeRun(), ["media/images/loss\\rate_0_abcdef.png"], tmp_path
    )
    assert entries[0]["status"] == "downloaded"

    found = _local_media_file(tmp_path, "media/images/loss\\rate_0_abcdef.png")
    assert found is not None and found.exists()


def test_safe_relpath_still_rejects_windows_shaped_traversal() -> None:
    # Preserving backslashes must not mean trusting them: a value that escapes
    # when backslash is read as a separator is refused either way.
    for value in ("..\\..\\outside", "a\\..\\..\\outside"):
        with pytest.raises(UnsafePathError):
            safe_relpath(value)


@pytest.mark.parametrize("value", ESCAPING_PATHS)
def test_safe_join_rejects_escaping_paths(tmp_path, value: str) -> None:
    with pytest.raises(UnsafePathError):
        safe_join(tmp_path, value)


def test_assert_within_allows_root_and_descendants(tmp_path) -> None:
    assert_within(tmp_path, tmp_path)
    assert_within(tmp_path, tmp_path / "a" / "b.txt")


def test_assert_within_rejects_sibling_directory(tmp_path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    with pytest.raises(UnsafePathError):
        assert_within(root, tmp_path / "sibling.txt")


def test_assert_within_rejects_symlink_pointing_outside(tmp_path) -> None:
    # A symlink *inside* the root that resolves outward must still be caught,
    # which is why both sides are resolved rather than string-compared.
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    link = root / "link.txt"
    link.symlink_to(outside)
    with pytest.raises(UnsafePathError):
        assert_within(root, link)


def test_assert_within_tolerates_symlinked_root(tmp_path) -> None:
    # tmp_path itself is behind a symlink on macOS (/tmp -> /private/tmp);
    # resolving both sides is what keeps that from reading as an escape.
    root = tmp_path / "real"
    root.mkdir()
    linked_root = tmp_path / "linked"
    linked_root.symlink_to(root)
    assert_within(linked_root, linked_root / "child.txt")


# --------------------------------------------------------------------------- #
# Export sinks: names supplied by the source server
# --------------------------------------------------------------------------- #


class _FakeRunFile:
    """Stands in for wandb's File, which joins root with the *server's* name."""

    def __init__(self, name: str) -> None:
        self.name = name

    def download(self, root: str, replace: bool = False) -> None:
        target = Path(root) / self.name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("payload")


class _FakeRun:
    def __init__(self, name_override: str | None = None) -> None:
        self.name_override = name_override
        self.requested: list[str] = []

    def file(self, path: str) -> _FakeRunFile:
        self.requested.append(path)
        return _FakeRunFile(self.name_override or path)


def test_media_download_writes_bundled_file_for_ordinary_path(tmp_path) -> None:
    files_root = tmp_path / "files"
    entries = download_run_media_files(_FakeRun(), ["media/images/x.png"], files_root)

    assert entries[0]["status"] == "downloaded"
    assert (files_root / "media" / "images" / "x.png").exists()


def test_media_download_refuses_traversing_path_without_writing(tmp_path) -> None:
    files_root = tmp_path / "bundle" / "files"
    escaped = tmp_path / "escaped.txt"

    entries = download_run_media_files(
        _FakeRun(), ["media/../../../escaped.txt"], files_root
    )

    assert entries[0]["status"] == "error"
    assert entries[0]["error_type"] == "UnsafePathError"
    assert not escaped.exists()


def test_media_download_refuses_when_server_returns_escaping_name(tmp_path) -> None:
    # The SDK joins its root with File.name from the server response, not with
    # the path that was requested, so a benign request is not enough.
    files_root = tmp_path / "bundle" / "files"
    escaped = tmp_path / "escaped.txt"

    entries = download_run_media_files(
        _FakeRun(name_override="../../escaped.txt"), ["media/ok.png"], files_root
    )

    assert entries[0]["status"] == "error"
    assert not escaped.exists()


class _FakeArtifactEntry:
    def __init__(self, path: str, written_to: str | None = None) -> None:
        self.path = path
        self._written_to = written_to or path

    def download(self, root: str) -> str:
        target = Path(root) / self._written_to
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("bytes")
        return str(target)


def test_artifact_entry_download_stages_ordinary_path(tmp_path) -> None:
    local, digest = _download_entry(tmp_path, _FakeArtifactEntry("data/train.bin"))

    assert local == "files/data/train.bin"
    assert digest
    assert (tmp_path / "files" / "data" / "train.bin").exists()


def test_artifact_entry_download_refuses_traversing_manifest_path(tmp_path) -> None:
    artifact_dir = tmp_path / "artifacts" / "model" / "weights" / "v0"
    artifact_dir.mkdir(parents=True)

    with pytest.raises(UnsafePathError):
        _download_entry(artifact_dir, _FakeArtifactEntry("../../../../escaped.bin"))

    # Assert on the whole tree, not one guessed landing spot: the traversal
    # from artifact_dir/files resolves several levels up, so checking a single
    # expected path would pass even if the pre-download guard were removed.
    written = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert written == []


def test_artifact_entry_download_rechecks_where_the_sdk_actually_wrote(
    tmp_path,
) -> None:
    # Declared path is clean, but the SDK reports having written elsewhere.
    artifact_dir = tmp_path / "artifacts" / "model" / "weights" / "v0"

    with pytest.raises(UnsafePathError):
        _download_entry(
            artifact_dir,
            _FakeArtifactEntry("ok.bin", written_to="../../../../escaped.bin"),
        )


def test_path_part_neutralizes_navigating_names() -> None:
    assert _path_part("..") == "%2E%2E"
    assert _path_part(".") == "%2E"
    # Every other name keeps the encoding it has always had, so existing
    # bundle layouts are unchanged.
    assert _path_part("model") == "model"
    assert _path_part("my model") == "my%20model"
    assert _path_part("a/b") == "a%2Fb"
    assert _path_part(None) == "_"


# --------------------------------------------------------------------------- #
# Bundle-read sinks: relative paths read back out of a bundle
# --------------------------------------------------------------------------- #


def test_local_media_file_resolves_ordinary_bundled_path(tmp_path) -> None:
    target = tmp_path / "media" / "images" / "x.png"
    target.parent.mkdir(parents=True)
    target.write_text("bytes")

    assert _local_media_file(tmp_path, "media/images/x.png") == target


@pytest.mark.parametrize("value", ESCAPING_PATHS)
def test_local_media_file_treats_escaping_path_as_absent(tmp_path, value: str) -> None:
    # Reported absent rather than raising: every caller already falls back to
    # the raw placeholder when bytes are missing, which is the right outcome
    # for a tampered bundle too.
    assert _local_media_file(tmp_path, value) is None


def test_local_media_file_does_not_read_absolute_path_outside_bundle(
    tmp_path,
) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("do not upload me")

    assert _local_media_file(tmp_path / "bundle", str(secret)) is None


def test_staged_entry_exists_rejects_escaping_local_path(tmp_path) -> None:
    outside = tmp_path / "outside.bin"
    outside.write_text("bytes")
    artifact_dir = tmp_path / "artifacts" / "v0"
    artifact_dir.mkdir(parents=True)

    assert _staged_entry_exists(artifact_dir, "../../outside.bin") is False


def test_artifact_from_bundle_refuses_escaping_local_path(tmp_path) -> None:
    # local_path selects which local file gets uploaded to the target, so an
    # escape here is an exfiltration primitive, not just a bad read.
    secret = tmp_path / "id_rsa"
    secret.write_text("PRIVATE KEY")
    artifact_dir = tmp_path / "artifacts" / "model" / "weights" / "v0"
    artifact_dir.mkdir(parents=True)

    added: list[str] = []

    class _FakeArtifact:
        def add_file(self, path: str, name: str | None = None) -> None:
            added.append(path)

        def add_reference(self, ref: str, name: str | None = None) -> None:
            added.append(ref)

    class _FakeWandb:
        Artifact = staticmethod(lambda **kwargs: _FakeArtifact())

    metadata = {"type": "model", "collection": "weights"}
    entries = [{"path": "id_rsa", "local_path": "../../../id_rsa"}]

    with pytest.raises(UnsafePathError):
        _artifact_from_bundle(
            _FakeWandb(), artifact_dir, metadata, entries, "src/proj/weights:v0"
        )

    assert added == []


def test_prune_runs_refuses_escaping_bundle_path_and_deletes_nothing(
    tmp_path,
) -> None:
    bundle = tmp_path / "bundle"
    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / "history.jsonl"
    victim.write_text("do not delete me")

    _append_jsonl(
        bundle / "runs" / "index.jsonl",
        {"id": "r1", "bundle_path": "../outside"},
    )

    with pytest.raises(UnsafePathError):
        prune_run_payloads(bundle, run_ids=("r1",), force=True)

    assert victim.exists()
    assert victim.read_text() == "do not delete me"


def test_prune_runs_still_prunes_an_ordinary_record(tmp_path) -> None:
    bundle = tmp_path / "bundle"
    _append_jsonl(
        bundle / "runs" / "index.jsonl",
        {"id": "r1", "bundle_path": "runs/r1"},
    )
    history = bundle / "runs" / "r1" / "history.jsonl"
    history.parent.mkdir(parents=True)
    history.write_text('{"_step": 0}\n')

    summary = prune_run_payloads(bundle, run_ids=("r1",), force=True)

    assert not history.exists()
    assert summary["pruned_runs"] == 1


# --------------------------------------------------------------------------- #
# Identifiers interpolated into URLs
# --------------------------------------------------------------------------- #


def test_filestream_url_encodes_every_segment() -> None:
    url = filestream_url("https://api.example.com", "acme", "vision", "abc123")
    assert url == "https://api.example.com/files/acme/vision/abc123/file_stream"


def test_filestream_url_cannot_be_repointed_by_bundle_values() -> None:
    url = filestream_url(
        "https://api.example.com", "acme/../../admin", "vision", "r1?x=1"
    )
    assert url.startswith("https://api.example.com/files/")
    assert url.endswith("/file_stream")
    assert "/admin" not in url
    assert "?" not in url


def test_project_ref_rejects_separators_and_control_characters() -> None:
    for entity in ("acme/../admin", "acme\\admin", "acme\x00", "acme\n"):
        with pytest.raises(ValueError):
            ProjectRef(entity=entity, project="vision")


def test_project_ref_still_accepts_ordinary_names() -> None:
    ref = ProjectRef(entity="acme-ml", project="vision_lab.2")
    assert ref.path == "acme-ml/vision_lab.2"


def test_clone_spec_style_payload_cannot_smuggle_a_separator() -> None:
    # clone_spec.json is validated straight into the model, bypassing parse().
    with pytest.raises(ValueError):
        ProjectRef.model_validate({"entity": "acme/evil", "project": "vision"})


# --------------------------------------------------------------------------- #
# Persisted exception text
# --------------------------------------------------------------------------- #


def test_scrub_secrets_drops_presigned_query_strings() -> None:
    text = (
        "403 Client Error for url: https://storage.example.com/bucket/file.bin"
        "?X-Amz-Credential=AKIAEXAMPLE&X-Amz-Signature=deadbeef"
    )
    scrubbed = scrub_secrets(text)

    assert "X-Amz-Signature" not in scrubbed
    assert "AKIAEXAMPLE" not in scrubbed
    assert "https://storage.example.com/bucket/file.bin?<redacted>" in scrubbed
    assert "403 Client Error" in scrubbed


def test_scrub_secrets_drops_query_from_scheme_less_urllib3_errors() -> None:
    # The dominant transient object-store failure is a urllib3 connection or
    # retry error, which renders host and path separately with no scheme to
    # anchor on -- the shape a scheme-only pattern would miss entirely.
    text = (
        "HTTPSConnectionPool(host='storage.example.com', port=443): Max retries "
        "exceeded with url: /example-bucket/artifact.bin"
        "?X-Goog-Signature=DEADBEEF&X-Goog-Credential=AKIAEXAMPLE "
        "(Caused by NameResolutionError(...))"
    )
    scrubbed = scrub_secrets(text)

    assert "DEADBEEF" not in scrubbed
    assert "AKIAEXAMPLE" not in scrubbed
    assert "/example-bucket/artifact.bin?<redacted>" in scrubbed
    assert "Max retries exceeded" in scrubbed


@pytest.mark.parametrize(
    "text",
    [
        "run r1 not found on https://api.wandb.ai/acme/vision",
        "did you mean to pass --run-id?",
        "Is this the right project?",
        "artifact ref wandb-client-artifact://abc123/table.json",
        "no such file: media/images/x.png",
    ],
)
def test_scrub_secrets_leaves_ordinary_text_alone(text: str) -> None:
    assert scrub_secrets(text) == text


def test_describe_exception_scrubs_while_keeping_the_type() -> None:
    exc = RuntimeError(
        "403 for url: https://storage.example.com/f.bin?X-Amz-Signature=deadbeef"
    )
    described = describe_exception(exc)

    assert described.startswith("RuntimeError: ")
    assert "X-Amz-Signature" not in described
    assert "<redacted>" in described


def test_artifact_export_failures_are_scrubbed_in_the_manifest(tmp_path) -> None:
    # manifest.json travels with the bundle, so it must not preserve a
    # signature that the ledger redacts. Exercises the shared helper at the
    # shape used by the failed-export records.
    exc = RuntimeError(
        "403 Client Error: Forbidden for url: "
        "https://storage.googleapis.com/example-bucket/a.bin?X-Goog-Signature=deadbeefcafe"
    )
    record = {"source_ref": "src/proj/model:v0", "error": describe_exception(exc)}
    _write_json(tmp_path / "manifest.json", {"failed_artifact_exports": [record]})

    written = (tmp_path / "manifest.json").read_text()

    assert "X-Goog-Signature" not in written
    assert "<redacted>" in written


def test_no_unscrubbed_exception_renders_remain_in_src() -> None:
    # The failure mode this PR is most exposed to is a missed call site, so
    # assert the absence of the raw shape rather than trusting a one-time sweep.
    src = Path(__file__).resolve().parents[1] / "src" / "wandb_migrate"
    offenders = [
        str(path.relative_to(src))
        for path in sorted(src.rglob("*.py"))
        if path.name != "redaction.py"
        and "{type(exc).__name__}: {exc}" in path.read_text()
    ]

    assert offenders == [], (
        f"render exceptions with describe_exception() so they are scrubbed: {offenders}"
    )


def test_ledger_scrubs_error_messages_it_writes(tmp_path) -> None:
    ledger = JsonlLedger(tmp_path)
    ledger.append(
        LedgerEvent(
            stage="export",
            area=ProductArea.RUNS,
            status=LedgerStatus.ERROR,
            source_id="r1",
            message="failed: https://storage.example.com/f.bin?X-Amz-Signature=deadbeef",
        )
    )

    written = (tmp_path / "ledgers" / "runs" / "error.jsonl").read_text()

    assert "X-Amz-Signature" not in written
    assert "<redacted>" in written


def test_media_manifest_scrubs_download_errors(tmp_path) -> None:
    class _FailingRun:
        def file(self, path: str) -> Any:
            raise RuntimeError(
                "404 for url: https://storage.example.com/m.png?X-Amz-Signature=deadbeef"
            )

    entries = download_run_media_files(_FailingRun(), ["media/m.png"], tmp_path)

    assert entries[0]["status"] == "error"
    assert "X-Amz-Signature" not in entries[0]["message"]
    assert "<redacted>" in entries[0]["message"]


def test_discarding_a_partial_run_dir_tolerates_an_unsafe_id(tmp_path) -> None:
    # Called from the export loop's own except handler. If it raised for the
    # ids the check exists to reject, one bad run would abort the whole export
    # instead of being recorded in failed_runs while the rest continues.
    _discard_partial_run_dir(tmp_path, "../evil")
    _discard_partial_run_dir(tmp_path, "..")

    assert list(tmp_path.iterdir()) == []


def test_discarding_a_partial_run_dir_still_removes_a_real_one(tmp_path) -> None:
    run_dir = tmp_path / "runs" / "r1"
    run_dir.mkdir(parents=True)
    (run_dir / "history.jsonl").write_text("{}\n")

    _discard_partial_run_dir(tmp_path, "r1")

    assert not run_dir.exists()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True))
        handle.write("\n")
