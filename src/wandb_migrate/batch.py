"""Batch project migration: the ``migrate-batch`` command.

``migrate-batch`` wraps the one-step ``migrate`` pipeline over a local file
of source/target project pairs, running the pairs strictly sequentially in
this process — each pair is one full ``MigrateOrchestrator`` run, so
per-project behavior (stage order, partitioned mode, worker-process
concurrency, failure repair, resume) is exactly ``migrate``'s. Project-level
concurrency is deliberately absent: every pair talks to the same two
instances, whose rate limits are the real throughput ceiling, and each stage
repoints the process-global ``WANDB_BASE_URL``/``WANDB_API_KEY`` pair, which
two interleaved pipelines in one process would corrupt.

The pairs file is rows of ``src-entity/src-project tgt-entity/tgt-project``;
blank lines and ``#`` comments are ignored (the partition-file convention).
Every row is validated — shape, refs, duplicate sources, duplicate targets,
bundle-name collisions — before anything migrates, so a bad row on line 40
fails the whole invocation up front instead of surfacing after three
projects already moved.

Each pair gets its own bundle directory under the entity-qualified
convention ``.wandb-migrate/bundles/<src-entity>_<src-project>_to_
<tgt-entity>_<tgt-project>``. Entity-qualified, unlike the per-project
``migrate`` default (project names only), because a batch can legitimately
carry same-named projects owned by different entities, which would otherwise
collide in one bundle — and a bundle whose partition plan names a different
source is a hard error downstream.

A batch report (JSON; default ``<pairs-file-name>.report.json`` next to the
pairs file) records each pair's outcome, rewritten atomically after every
attempt so an interrupted batch keeps its completed projects. Pairs recorded
``ok`` (audited under ``--verify``) or ``imported`` (the default, verify
skipped) are skipped on re-runs — so re-running the same command retries only
the failures. A failing project never stops the batch (projects are
independent, and ``migrate`` prints its own per-stage repair); the batch
exits ``1`` when any project failed and ``0`` when every pair is imported (or
audited ok when ``--verify`` is passed). ``--dry-run`` forwards to every pair
(exports real, imports previewed) and leaves the report untouched: a preview
proves nothing about parity, so it must never mark a pair as migrated.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from wandb_migrate.audit import EXIT_SERVER_ENFORCED_ONLY
from wandb_migrate.progress import Stopwatch, emit
from wandb_migrate.bundle_io import atomic_write_json
from wandb_migrate.migrate import (
    MigrateOptions,
    MigrateOrchestrator,
    missing_migrate_env_vars,
)
from wandb_migrate.models import ProjectRef, Resolution, utc_now_iso
from wandb_migrate.paths import safe_component
from wandb_migrate.redaction import scrub_secrets
from wandb_migrate.verify import ProjectVerifier, VerifyProjectOptions

BUNDLES_ROOT = Path(".wandb-migrate") / "bundles"



STATUS_OK = "ok"
STATUS_COMPLETE_WITH_LIMITATIONS = "complete_with_limitations"


def _pair_status(exit_code: int, success_status: str) -> str:
    """Map a project's pipeline exit code to its batch-report status."""
    if exit_code == 0:
        return success_status
    if exit_code == EXIT_SERVER_ENFORCED_ONLY:
        return STATUS_COMPLETE_WITH_LIMITATIONS
    return "failed"

@dataclass(frozen=True)
class ProjectPair:
    """One validated pairs-file row: a source project and its target."""

    source: ProjectRef
    target: ProjectRef

    @property
    def key(self) -> str:
        """Stable report key; unique because duplicate pairs are rejected."""
        return f"{self.source.path} -> {self.target.path}"


def batch_bundle_dir(source: ProjectRef, target: ProjectRef) -> Path:
    """Entity-qualified bundle directory for one pair of a batch.

    ``migrate``'s own default uses project names only, which two rows owned
    by different entities could collide on; qualifying with the entities
    keeps every pair's bundle distinct within the shared bundles root.
    """
    name = f"{source.entity}_{source.project}_to_{target.entity}_{target.project}"
    return BUNDLES_ROOT / safe_component(name, kind="bundle directory name")


def default_report_path(pairs_file: Path) -> Path:
    """Sibling report path derived from the pairs file's full name.

    The name is appended rather than the suffix replaced so two pairs files
    differing only in extension keep distinct reports.
    """
    return pairs_file.with_name(f"{pairs_file.name}.report.json")


def read_project_pairs_file(path: Path) -> tuple[ProjectPair, ...]:
    """Parse and fully validate a pairs file; any bad row fails the batch.

    One pair per line, ``src-entity/src-project tgt-entity/tgt-project``,
    whitespace-separated; blank lines and ``#`` comments are ignored.
    Duplicate sources, duplicate targets, and bundle-directory collisions
    are rejected: two rows importing into one target project would
    interleave their surfaces, and two rows sharing a bundle would fight
    over one partition plan and mapping.
    """
    if not path.is_file():
        raise ValueError(f"pairs file {path} does not exist")
    pairs: list[ProjectPair] = []
    seen_sources: dict[str, int] = {}
    seen_targets: dict[str, int] = {}
    seen_bundles: dict[str, int] = {}
    for lineno, raw in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        tokens = line.split()
        if len(tokens) != 2:
            raise ValueError(
                f"{path}:{lineno}: expected "
                f"'src-entity/src-project tgt-entity/tgt-project', got {line!r}"
            )
        refs: list[ProjectRef] = []
        for label, token in zip(("source", "target"), tokens):
            try:
                refs.append(ProjectRef.parse(token))
            except (ValueError, ValidationError):
                raise ValueError(
                    f"{path}:{lineno}: {label} must be an entity/project ref, "
                    f"got {token!r}"
                ) from None
        pair = ProjectPair(source=refs[0], target=refs[1])
        for label, ref, seen in (
            ("source", pair.source, seen_sources),
            ("target", pair.target, seen_targets),
        ):
            earlier = seen.get(ref.path)
            if earlier is not None:
                raise ValueError(
                    f"{path}:{lineno}: duplicate {label} project {ref.path} "
                    f"(already listed on line {earlier})"
                )
            seen[ref.path] = lineno
        bundle_name = batch_bundle_dir(pair.source, pair.target).name
        earlier = seen_bundles.get(bundle_name)
        if earlier is not None:
            raise ValueError(
                f"{path}:{lineno}: bundle directory name {bundle_name!r} "
                f"collides with the pair on line {earlier}; rename an entity "
                "or project so the pairs stay distinguishable"
            )
        seen_bundles[bundle_name] = lineno
        pairs.append(pair)
    if not pairs:
        raise ValueError(f"pairs file {path} contains no project pairs")
    return tuple(pairs)


def load_batch_report(path: Path) -> dict[str, Any]:
    """Read an existing batch report, or a fresh empty one.

    A malformed report is a hard error rather than a silent restart: quietly
    ignoring it would retry projects whose completion the operator already
    paid for.
    """
    if not path.exists():
        return {"projects": {}}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"batch report {path} is not valid JSON ({exc}); fix or remove it"
        ) from None
    if not isinstance(payload, dict) or not isinstance(payload.get("projects"), dict):
        raise ValueError(
            f"batch report {path} does not look like a migrate-batch report "
            "(expected an object with a 'projects' object); fix or remove it"
        )
    return payload


@dataclass(frozen=True)
class BatchMigrateOptions:
    """Parsed ``migrate-batch`` arguments; one shared flag set for every pair."""

    pairs_file: Path
    report: Path
    resolution: str = Resolution.FORENSIC.value
    partition_size: int | None = None
    concurrency: int = 1
    prune_verified: bool = False
    include_comments: bool = False
    clear_time_filters: bool = False
    skip_errors: bool = False
    allow_ephemeral_import_run: bool = False
    run_filters: dict[str, Any] | None = None
    verify: bool = False
    history_page_size: int | None = None
    run_files: str = "code"
    history_import: str = "relog"
    dry_run: bool = False

    def migrate_options(self, pair: ProjectPair) -> MigrateOptions:
        return MigrateOptions(
            source=pair.source.path,
            target=pair.target.path,
            bundle=batch_bundle_dir(pair.source, pair.target),
            resolution=self.resolution,
            run_files=self.run_files,
            partition_size=self.partition_size,
            concurrency=self.concurrency,
            prune_verified=self.prune_verified,
            include_comments=self.include_comments,
            clear_time_filters=self.clear_time_filters,
            skip_errors=self.skip_errors,
            allow_ephemeral_import_run=self.allow_ephemeral_import_run,
            run_filters=self.run_filters,
            verify=self.verify,
            history_page_size=self.history_page_size,
            history_import=self.history_import,
            dry_run=self.dry_run,
        )


def _note(message: str) -> None:
    emit(message)


def history_import_paths(bundle: Path) -> dict[str, Any]:
    """The project's history import path counts from its bundle manifest.

    ``export`` is the per-run direct-copy eligibility decided before any
    import (with the RFC fallback scenario counts); ``import`` is the path each
    run actually took on the target, from the import ledger.
    """
    try:
        manifest = json.loads((bundle / "manifest.json").read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(manifest, dict):
        return {}
    result = {}
    for stage, field, old_labels in (
        ("export", "native_history_eligibility", {
            "native_candidates": "parquet_candidates",
            "sdk_required_or_unclassified": "relog_required_or_unclassified",
        }),
        ("import", "native_history_import", {
            "direct_copy": "parquet",
            "sdk_replay": "relog",
            "direct_copy_states": "parquet_states",
        }),
    ):
        if isinstance(counts := manifest.get(field), dict):
            counts = counts.copy()
            for old, new in old_labels.items():
                if old in counts:
                    counts.setdefault(new, counts.pop(old))
            result[stage] = counts
    return result


def _batch_history_import_paths(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-project direct-copy vs SDK replay counts, and the batch totals."""
    totals: dict[str, int] = {}
    scenarios: dict[str, int] = {}
    projects = {}
    for item in results:
        paths = (item.get("history_import_paths") or {}).get("import")
        if not paths:
            continue
        projects[f"{item['source']} -> {item['target']}"] = {
            "parquet": paths.get("parquet", 0),
            "relog": paths.get("relog", 0),
            "fallback_scenarios": paths.get("fallback_scenarios", {}),
            "unavailable_reasons": paths.get("unavailable_reasons", {}),
        }
        for key in ("parquet", "relog"):
            totals[key] = totals.get(key, 0) + int(paths.get(key, 0))
        for name, count in (paths.get("fallback_scenarios") or {}).items():
            scenarios[name] = scenarios.get(name, 0) + int(count)
    return {"totals": {**totals, "fallback_scenarios": scenarios}, "projects": projects}


class BatchMigrateOrchestrator:
    def __init__(self, options: BatchMigrateOptions) -> None:
        self._options = options
        self._report: dict[str, Any] = {"projects": {}}
        self._pair_stopwatches: dict[str, Stopwatch] = {}

    def run(self) -> int:
        options = self._options
        missing = missing_migrate_env_vars()
        if missing:
            # The CLI checks this before dispatching; kept for library callers.
            _note(f"missing environment variables: {', '.join(missing)}")
            return 2
        try:
            pairs = read_project_pairs_file(options.pairs_file)
            self._report = load_batch_report(options.report)
        except ValueError as exc:
            _note(str(exc))
            return 2

        self._report["pairs_file"] = str(options.pairs_file)
        _note(
            f"{len(pairs)} project pair(s) from {options.pairs_file}; "
            f"batch report: {options.report}"
        )
        if options.dry_run:
            _note(
                "dry run: every pair's imports are previewed and the batch "
                "report is not updated (a preview proves nothing about parity)"
            )

        results = [
            self._run_pair(pair, index, len(pairs))
            for index, pair in enumerate(pairs, start=1)
        ]
        return self._finish(results)

    # -- per pair -------------------------------------------------------------

    def _run_pair(self, pair: ProjectPair, index: int, total: int) -> dict[str, Any]:
        options = self._options
        self._pair_stopwatches[pair.key] = Stopwatch()
        result: dict[str, Any] = {
            "source": pair.source.path,
            "target": pair.target.path,
            "bundle": str(batch_bundle_dir(pair.source, pair.target)),
        }
        recorded = self._report["projects"].get(pair.key) or {}
        if recorded.get("status") in (STATUS_OK, STATUS_COMPLETE_WITH_LIMITATIONS):
            _note(
                f"=== project {index}/{total}: {pair.key} — skipped "
                f"(the batch report already records it {recorded['status']}; "
                "its bundle holds the audit)"
            )
            result.update(status="skipped", exit_code=None)
            return result
        if not options.verify and recorded.get("status") == "imported":
            _note(
                f"=== project {index}/{total}: {pair.key} — skipped "
                "(the batch report already records it imported; run "
                "verify-batch to verify)"
            )
            result.update(status="skipped", exit_code=None)
            return result

        _note(f"=== project {index}/{total}: {pair.key}")
        error: str | None = None
        try:
            status = MigrateOrchestrator(options.migrate_options(pair)).run()
        except Exception as exc:
            # Projects are independent: an unexpected error in one pair is
            # that pair's failure, not the batch's. StageFailure never gets
            # here — MigrateOrchestrator.run already converts it to exit 1.
            status = 1
            error = scrub_secrets(str(exc))
            _note(f"project {pair.key}: unexpected error: {error}")
        success_status = "ok" if options.verify else "imported"
        result.update(status=_pair_status(status, success_status), exit_code=status)
        if error is not None:
            result["error"] = error
        paths = history_import_paths(batch_bundle_dir(pair.source, pair.target))
        if paths:
            result["history_import_paths"] = paths
        self._record(pair, result)
        return result

    def _record(self, pair: ProjectPair, result: dict[str, Any]) -> None:
        """Rewrite the report after every attempt so an interrupt loses nothing."""
        if self._options.dry_run:
            return
        entry = dict(result)
        entry["finished_at"] = utc_now_iso()
        stopwatch = self._pair_stopwatches.pop(pair.key, None)
        if stopwatch is not None:
            entry["duration_seconds"] = round(stopwatch.elapsed, 3)
            _note(f"project {pair.key}: finished in {stopwatch.elapsed_text()}")
        self._report["projects"][pair.key] = entry
        atomic_write_json(self._options.report, self._report)

    # -- summary --------------------------------------------------------------

    def _finish(self, results: list[dict[str, Any]]) -> int:
        options = self._options
        by_status = {
            status: [item for item in results if item["status"] == status]
            for status in ("ok", "imported", STATUS_COMPLETE_WITH_LIMITATIONS, "failed", "skipped")
        }
        summary = {
            "pairs_file": str(options.pairs_file),
            "report": str(options.report),
            "dry_run": options.dry_run,
            "projects_total": len(results),
            "projects_ok": len(by_status["ok"]),
            "projects_imported": len(by_status["imported"]),
            "projects_complete_with_limitations": len(by_status[STATUS_COMPLETE_WITH_LIMITATIONS]),
            "projects_failed": len(by_status["failed"]),
            "projects_skipped": len(by_status["skipped"]),
            "projects": results,
        }
        if options.history_import == "parquet":
            summary["history_import_paths"] = _batch_history_import_paths(results)
            self._report["history_import_paths"] = summary["history_import_paths"]
            if not options.dry_run:
                atomic_write_json(options.report, self._report)
        print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
        if by_status["failed"]:
            _note(
                f"{len(by_status['failed'])} project(s) failed; each printed "
                "its own per-stage repair above. Re-running the same "
                "migrate-batch command retries only the failed projects."
            )
            return 1
        if by_status[STATUS_COMPLETE_WITH_LIMITATIONS]:
            _note(
                f"{len(by_status[STATUS_COMPLETE_WITH_LIMITATIONS])} project(s) are "
                "complete with server-enforced platform limitations only (e.g. "
                "crashed-state runs): every migratable surface verified and "
                "nothing is repairable. Re-runs skip them."
            )
            return EXIT_SERVER_ENFORCED_ONLY
        if options.dry_run:
            _note(
                "batch dry run complete: every pair was previewed, nothing "
                "was written to the target, and the batch report is "
                "unchanged. Re-run without --dry-run to migrate."
            )
            return 0
        if not options.verify:
            flags: list[str] = []
            if options.concurrency > 1:
                flags.append(f"--concurrency {options.concurrency}")
            if options.include_comments:
                flags.append("--include-comments")
            extra = f" {' '.join(flags)}" if flags else ""
            _note(
                "batch complete: every project pair was imported (verification skipped). "
                f"To verify this batch, run: uv run wandb-migrate verify-batch {options.pairs_file}{extra}"
            )
            return 0
        _note(
            "batch complete: every project pair is recorded ok "
            "(each bundle's audit proved exact parity)"
        )
        return 0


@dataclass(frozen=True)
class BatchVerifyOptions:
    """Parsed ``verify-batch`` arguments."""

    pairs_file: Path
    report: Path
    concurrency: int = 1
    include_comments: bool = False
    deep_media: bool = False
    include_internal_keys: bool = False
    include_internal_artifact_types: bool = False
    history_page_size: int | None = None
    out: Path | None = None


class BatchVerifyOrchestrator:
    """Verifies each project pair in a pairs file and updates the batch report."""

    def __init__(self, options: BatchVerifyOptions) -> None:
        self._options = options
        self._report: dict[str, Any] = {"projects": {}}
        self._pair_stopwatches: dict[str, Stopwatch] = {}

    def run(self) -> int:
        options = self._options
        try:
            pairs = read_project_pairs_file(options.pairs_file)
            self._report = load_batch_report(options.report)
        except ValueError as exc:
            _note(str(exc))
            return 2

        self._report["pairs_file"] = str(options.pairs_file)
        _note(
            f"{len(pairs)} project pair(s) from {options.pairs_file}; "
            f"batch report: {options.report}"
        )

        results = [
            self._run_pair(pair, index, len(pairs))
            for index, pair in enumerate(pairs, start=1)
        ]
        return self._finish(results)

    def _run_pair(self, pair: ProjectPair, index: int, total: int) -> dict[str, Any]:
        options = self._options
        self._pair_stopwatches[pair.key] = Stopwatch()
        bundle = batch_bundle_dir(pair.source, pair.target)
        result: dict[str, Any] = {
            "source": pair.source.path,
            "target": pair.target.path,
            "bundle": str(bundle),
        }
        recorded = self._report["projects"].get(pair.key) or {}
        if recorded.get("status") in (STATUS_OK, STATUS_COMPLETE_WITH_LIMITATIONS):
            _note(
                f"=== project {index}/{total}: {pair.key} — skipped "
                f"(the batch report already records it {recorded['status']}; "
                "its bundle holds the audit)"
            )
            result.update(status="skipped", exit_code=None)
            return result

        _note(f"=== project {index}/{total}: {pair.key}")
        if not bundle.exists():
            error = f"bundle directory {bundle} does not exist; run migrate-batch first"
            _note(f"project {pair.key}: {error}")
            result.update(status="failed", exit_code=1, error=error)
            self._record(pair, result)
            return result

        error: str | None = None
        try:
            verifier_options = VerifyProjectOptions(
                bundle=bundle,
                target=pair.target.path,
                concurrency=options.concurrency,
                include_comments=options.include_comments,
                deep_media=options.deep_media,
                include_internal_keys=options.include_internal_keys,
                include_internal_artifact_types=options.include_internal_artifact_types,
                history_page_size=options.history_page_size,
            )
            status = ProjectVerifier(verifier_options).verify()
        except Exception as exc:
            status = 1
            error = scrub_secrets(str(exc))
            _note(f"project {pair.key}: unexpected verification error: {error}")

        result.update(status=_pair_status(status, STATUS_OK), exit_code=status)
        if error is not None:
            result["error"] = error
        self._record(pair, result)
        return result

    def _record(self, pair: ProjectPair, result: dict[str, Any]) -> None:
        entry = dict(result)
        entry["finished_at"] = utc_now_iso()
        stopwatch = self._pair_stopwatches.pop(pair.key, None)
        if stopwatch is not None:
            entry["duration_seconds"] = round(stopwatch.elapsed, 3)
            _note(f"project {pair.key}: finished in {stopwatch.elapsed_text()}")
        self._report["projects"][pair.key] = entry
        atomic_write_json(self._options.report, self._report)

    def _finish(self, results: list[dict[str, Any]]) -> int:
        options = self._options
        by_status = {
            status: [item for item in results if item["status"] == status]
            for status in ("ok", STATUS_COMPLETE_WITH_LIMITATIONS, "failed", "skipped")
        }
        summary = {
            "pairs_file": str(options.pairs_file),
            "report": str(options.report),
            "projects_total": len(results),
            "projects_ok": len(by_status["ok"]),
            "projects_complete_with_limitations": len(by_status[STATUS_COMPLETE_WITH_LIMITATIONS]),
            "projects_failed": len(by_status["failed"]),
            "projects_skipped": len(by_status["skipped"]),
            "projects": results,
        }
        print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
        if by_status["failed"]:
            _note(
                f"{len(by_status['failed'])} project(s) failed verification; "
                "re-running the same verify-batch command retries only the failed projects."
            )
            return 1
        if by_status[STATUS_COMPLETE_WITH_LIMITATIONS]:
            _note(
                f"{len(by_status[STATUS_COMPLETE_WITH_LIMITATIONS])} project(s) are "
                "complete with server-enforced platform limitations only (e.g. "
                "crashed-state runs): every migratable surface verified and "
                "nothing is repairable. Re-runs skip them."
            )
            return EXIT_SERVER_ENFORCED_ONLY
        _note(
            "batch verification complete: every project pair is recorded ok "
            "(each bundle's audit proved exact parity)"
        )
        return 0
