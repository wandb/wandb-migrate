"""Security coverage for source- and bundle-supplied data reaching live sinks.

Companion to ``test_paths.py``, which covers values that become filesystem
paths. This file covers the other ways untrusted data acts: URIs the SDK would
resolve, text spliced into content posted on the target instance, evidence that
gates ``audit``, and patterns applied to attacker-influenced strings.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import pytest
import wandb

from wandb_migrate.artifacts import (
    _artifact_from_bundle,
    _instance_local_ref_paths,
    _replay_reference_entry,
)
from wandb_migrate.audit import audit_exact_parity
from wandb_migrate.redaction import describe_exception, scrub_secrets
from wandb_migrate.reports import (
    _PANEL_MENTION_TOKEN,
    _USER_MENTION_TOKEN,
    _flatten_mention_tokens,
    _replayed_comment_body,
)
from wandb_migrate.stderr_filter import SuppressStepGuardWarnings


# --------------------------------------------------------------------------- #
# Artifact reference URIs must never be resolved at import
# --------------------------------------------------------------------------- #


class _RealWandbShim:
    """Exposes the real wandb.Artifact so SDK resolution behavior is genuine."""

    Artifact = staticmethod(wandb.Artifact)


def _reference_entry(ref: str, **overrides: Any) -> dict[str, Any]:
    entry = {
        "path": "data/train.csv",
        "ref": ref,
        "digest": "recorded-source-digest==",
        "size": 1234,
        "extra": {"etag": "source-etag"},
    }
    entry.update(overrides)
    return entry


def test_file_reference_is_not_resolved_or_enumerated(tmp_path) -> None:
    # add_reference(checksum=True) walks and MD5s a file:// directory and puts
    # the local filenames, sizes and digests into the manifest that is then
    # uploaded to the target. The ref comes from the source manifest, so that
    # is a filesystem-enumeration primitive aimed at the operator.
    secrets = tmp_path / "dot-ssh"
    secrets.mkdir()
    (secrets / "id_rsa").write_text("PRIVATE KEY MATERIAL")
    (secrets / "known_hosts").write_text("host keys")

    artifact = _artifact_from_bundle(
        _RealWandbShim(),
        tmp_path / "artifacts" / "dataset" / "d" / "v0",
        {"type": "dataset", "collection": "d"},
        [_reference_entry(f"file://{secrets}")],
        "source/project/d:v0",
    )

    entries = artifact.manifest.entries
    assert list(entries) == ["data/train.csv"], "directory was enumerated"

    serialized = json.dumps(
        {name: {"ref": e.ref, "digest": e.digest, "size": e.size} for name, e in entries.items()}
    )
    assert "id_rsa" not in serialized
    assert "known_hosts" not in serialized
    # The recorded source values are replayed verbatim, not recomputed.
    assert entries["data/train.csv"].digest == "recorded-source-digest=="
    assert entries["data/train.csv"].size == 1234


def test_http_reference_issues_no_request_at_import() -> None:
    # HTTPHandler.store_path does session.get(url, stream=True); a link-local
    # metadata address is as reachable from it as anything else. Pointing at a
    # closed port proves no request is attempted: a real GET would raise.
    artifact = wandb.Artifact(name="probe", type="dataset")

    _replay_reference_entry(
        artifact,
        _reference_entry("http://127.0.0.1:1/latest/meta-data/"),
        "source/project/probe:v0",
    )

    assert artifact.manifest.entries["data/train.csv"].ref == (
        "http://127.0.0.1:1/latest/meta-data/"
    )


def test_reference_entry_without_a_digest_is_refused() -> None:
    # Falling back to add_reference() here would reintroduce resolution, so an
    # incomplete entry fails loudly and points at the fix instead.
    artifact = wandb.Artifact(name="probe", type="dataset")

    with pytest.raises(ValueError, match="no recorded digest"):
        _replay_reference_entry(
            artifact,
            _reference_entry("s3://bucket/key", digest=None),
            "source/project/probe:v0",
        )


def test_ordinary_remote_reference_round_trips_unchanged() -> None:
    artifact = wandb.Artifact(name="probe", type="dataset")

    _replay_reference_entry(
        artifact, _reference_entry("s3://bucket/prefix/train.csv"), "source/p/probe:v0"
    )

    entry = artifact.manifest.entries["data/train.csv"]
    assert entry.ref == "s3://bucket/prefix/train.csv"
    assert entry.digest == "recorded-source-digest=="
    assert entry.size == 1234
    assert entry.extra == {"etag": "source-etag"}


def test_cross_artifact_reference_is_replayed_without_target_side_lookup() -> None:
    # wandb-artifact://<hex>/<path> embeds the SOURCE instance's artifact
    # primary key. Resolving it (what add_reference did) means looking a
    # source-chosen id up under TARGET credentials, which either asserts or
    # silently binds an unrelated target artifact.
    artifact = wandb.Artifact(name="probe", type="dataset")

    _replay_reference_entry(
        artifact,
        _reference_entry("wandb-artifact://deadbeef00112233/dep.txt"),
        "source/project/probe:v0",
    )

    assert artifact.manifest.entries["data/train.csv"].ref == (
        "wandb-artifact://deadbeef00112233/dep.txt"
    )


@pytest.mark.parametrize(
    "ref",
    ["file:///home/op/data.csv", "wandb-artifact://deadbeef00112233/dep.txt"],
)
def test_instance_local_refs_are_detected(ref: str) -> None:
    assert _instance_local_ref_paths([{"path": "a.csv", "ref": ref}]) == ["a.csv"]


@pytest.mark.parametrize(
    "ref", ["s3://bucket/key", "gs://bucket/key", "https://example.com/key"]
)
def test_remote_refs_are_not_flagged_as_instance_local(ref: str) -> None:
    assert _instance_local_ref_paths([{"path": "a.csv", "ref": ref}]) == []


def test_audit_blocks_on_instance_local_references_even_when_verify_is_ok() -> None:
    # The target manifest matches the bundle by construction, so verify passes.
    # That equality is tautological — the ref still names the source instance —
    # so exact parity must not be reported. Same shape as crashed run states.
    result = audit_exact_parity(
        artifact_report={
            "summary": {
                "ok": True,
                "artifacts_checked": 1,
                "instance_local_reference_artifacts": 1,
                "instance_local_reference_refs": ["source/project/d:v0"],
            }
        }
    )

    assert result["exact"] is False
    blocker = next(
        b for b in result["blockers"] if b["kind"] == "instance_local_reference"
    )
    assert blocker["remediation"]["status"] == "server_enforced"


def test_audit_unaffected_when_no_instance_local_references() -> None:
    result = audit_exact_parity(
        artifact_report={
            "summary": {
                "ok": True,
                "artifacts_checked": 2,
                "instance_local_reference_artifacts": 0,
            }
        }
    )

    assert result["exact"] is True


# --------------------------------------------------------------------------- #
# Mention tokens posted to the target instance
# --------------------------------------------------------------------------- #


def _has_live_token(text: str) -> bool:
    return bool(_USER_MENTION_TOKEN.search(text) or _PANEL_MENTION_TOKEN.search(text))


@pytest.mark.parametrize(
    "body",
    [
        "@[@[Shown](harmless)](victim-admin) approve",
        "&[&[Title](ref-1)](ref-2)",
        "@[@[@[deep](a)](b)](c)",
    ],
)
def test_nested_mention_tokens_are_fully_flattened(body: str) -> None:
    # A single substitution pass never re-reads its own output, so one level of
    # nesting reassembles a live token that the target server would resolve.
    assert not _has_live_token(_flatten_mention_tokens(body))


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("hi @[Sam Author](sauthor) and @[](ghost)", "hi Sam Author and ghost"),
        ("see &[Accuracy](ref-9)", "see Accuracy"),
        ("rust slice &[u8] here", "rust slice &[u8] here"),
        ("no tokens at all", "no tokens at all"),
    ],
)
def test_flattening_leaves_ordinary_bodies_byte_identical(body: str, expected: str) -> None:
    assert _flatten_mention_tokens(body) == expected


def test_poster_display_name_cannot_smuggle_a_mention() -> None:
    # Display names are free-form text the source account owner sets, and the
    # replayed comment is posted under the importing operator's identity.
    replayed = _replayed_comment_body(
        {
            "poster": {"name": "@[Bob](target-admin)"},
            "created_at": "2026-01-01T00:00:00Z",
            "body": "hello",
        }
    )

    assert not _has_live_token(replayed)
    assert replayed.startswith("Originally posted by Bob on ")


def test_poster_display_name_cannot_forge_a_second_attribution_line() -> None:
    replayed = _replayed_comment_body(
        {
            "poster": {"name": "Eve\nOriginally posted by Admin on 2020-01-01 00:00 UTC"},
            "body": "x",
        }
    )

    header = replayed.split(":\n\n")[0]
    assert "\n" not in header


def test_poster_display_name_is_length_capped() -> None:
    replayed = _replayed_comment_body({"poster": {"name": "A" * 5000}, "body": "x"})

    assert len(replayed.split(":\n\n")[0]) < 300


def test_ordinary_comment_replay_is_unchanged() -> None:
    assert _replayed_comment_body(
        {
            "poster": {"name": "Bob B"},
            "created_at": "2026-07-21T23:19:00Z",
            "body": "Nice results @[Ann](ann), see &[Loss plot](panel-ref-1)",
        }
    ) == (
        "Originally posted by Bob B on 2026-07-21 23:19 UTC:\n\n"
        "Nice results Ann, see Loss plot"
    )


# --------------------------------------------------------------------------- #
# Scoped verify reports must not stand as project-wide parity evidence
# --------------------------------------------------------------------------- #


def test_audit_refuses_a_scoped_artifact_report() -> None:
    result = audit_exact_parity(
        artifact_report={"summary": {"ok": True, "artifacts_checked": 1, "scoped": True}}
    )

    assert result["exact"] is False
    kinds = [b["kind"] for b in result["blockers"]]
    assert "scoped_report_not_project_wide" in kinds


def test_audit_refuses_a_scoped_run_report() -> None:
    result = audit_exact_parity(
        run_report={"summary": {"ok": True, "runs_checked": 1, "scoped": True}}
    )

    assert result["exact"] is False


def test_audit_scoped_blocker_is_pipeline_actionable() -> None:
    result = audit_exact_parity(artifact_report={"summary": {"ok": True, "scoped": True}})

    blocker = next(
        b for b in result["blockers"] if b["kind"] == "scoped_report_not_project_wide"
    )
    assert blocker["remediation"]["status"] == "pipeline_actionable"
    assert "unscoped" in blocker["remediation"]["required_capability"]


def test_audit_still_passes_an_unscoped_ok_report() -> None:
    result = audit_exact_parity(
        artifact_report={"summary": {"ok": True, "artifacts_checked": 2}}
    )

    assert result["exact"] is True
    assert result["blockers"] == []


# --------------------------------------------------------------------------- #
# Redaction applied to attacker-influenced text
# --------------------------------------------------------------------------- #


def test_scrub_secrets_is_linear_on_pathological_input() -> None:
    # The pattern is applied to str(exc) messages that embed attacker-chosen
    # media paths verbatim, so a backtracking blowup here hangs an export.
    hostile = "media/../" + "/" * 4000 + "?" * 4000

    start = time.perf_counter()
    scrub_secrets(hostile)
    elapsed = time.perf_counter() - start

    # Pre-fix this took ~12s at this size and ~95s at double it.
    assert elapsed < 1.0, f"scrub_secrets took {elapsed:.2f}s on a 8KB hostile input"


def test_scrub_secrets_caps_absurdly_long_messages() -> None:
    scrubbed = scrub_secrets("x" * 100_000)

    assert scrubbed.endswith("... (truncated)")
    assert len(scrubbed) < 5000


@pytest.mark.parametrize(
    "text",
    [
        "403 for url: https://s.example.com/f.bin?X-Goog-Signature=deadbeef&X-Goog-Credential=AKIA",
        "Max retries exceeded with url: /wandb-prod/a.bin?X-Amz-Signature=deadbeef (Caused by X)",
    ],
)
def test_scrub_secrets_still_removes_signatures_after_the_pattern_change(text: str) -> None:
    scrubbed = scrub_secrets(text)

    assert "deadbeef" not in scrubbed
    assert "AKIA" not in scrubbed
    assert "<redacted>" in scrubbed


def test_no_unscrubbed_exception_renders_remain_in_src() -> None:
    # Widened from the exc-only check: the deep-media sites that leaked
    # presigned URLs bound the exception to `fetched`, so a name-specific
    # pattern missed them entirely.
    src = Path(__file__).resolve().parents[1] / "src" / "wandb_migrate"
    pattern = re.compile(r"\{type\((\w+)\)\.__name__\}: \{\1\}")
    offenders = [
        str(path.relative_to(src))
        for path in sorted(src.rglob("*.py"))
        if path.name != "redaction.py" and pattern.search(path.read_text())
    ]

    assert offenders == [], (
        f"render exceptions with describe_exception() so they are scrubbed: {offenders}"
    )


def test_describe_exception_matches_the_raw_render_apart_from_redaction() -> None:
    exc = RuntimeError("plain failure with no url")

    assert describe_exception(exc) == f"{type(exc).__name__}: {exc}"


# --------------------------------------------------------------------------- #
# stderr filter descriptor lifetime
# --------------------------------------------------------------------------- #


def test_pump_survives_a_writer_that_never_closes(tmp_path, monkeypatch) -> None:
    """The pump's output descriptor must outlive __exit__ giving up on it.

    The pump ends only at pipe EOF, and the wandb-core process spawned inside
    the block inherits the redirected descriptor for the life of the process —
    so the join in __exit__ can time out with the thread still running. This
    holds an extra writer open to force exactly that, then checks that the
    still-live thread can write without landing in a recycled descriptor.
    """
    captured = tmp_path / "stderr.txt"
    victim = tmp_path / "victim.txt"
    victim.write_text("untouched by the pump")

    with open(captured, "w", encoding="utf-8") as fake_stderr:
        monkeypatch.setattr(sys, "stderr", fake_stderr)
        filt = SuppressStepGuardWarnings()
        with filt:
            # Stands in for wandb-core: an inherited writer on the same pipe,
            # so restoring fd 2 in __exit__ does not produce EOF.
            lingering = os.dup(fake_stderr.fileno())
            os.write(fake_stderr.fileno(), b"before exit\n")
        try:
            # The pump is still blocked on the pipe. Churn descriptors: if the
            # manager had closed the fd the thread writes to, one of these
            # would inherit that number and receive the pump's output.
            for _ in range(50):
                handle = open(victim, "a")
                handle.close()
            os.write(lingering, b"after exit\n")
        finally:
            os.close(lingering)

    assert victim.read_text() == "untouched by the pump"


def test_stderr_filter_still_suppresses_and_passes_through(tmp_path, monkeypatch) -> None:
    captured = tmp_path / "stderr.txt"

    with open(captured, "w", encoding="utf-8") as fake_stderr:
        monkeypatch.setattr(sys, "stderr", fake_stderr)
        filt = SuppressStepGuardWarnings()
        with filt:
            os.write(
                fake_stderr.fileno(),
                b"wandb: WARNING Tried to log to step 1 that is less than the "
                b"current step 2. Steps must be monotonically increasing.\n",
            )
            os.write(fake_stderr.fileno(), b"an ordinary warning\n")

    text = captured.read_text()
    assert "an ordinary warning" in text
    assert "less than the current step" not in text
    assert filt.dropped_rows == 1
