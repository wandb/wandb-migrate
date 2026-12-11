from __future__ import annotations

import time

import pytest

from wandb_migrate import target_precheck
from wandb_migrate.source_reads import (
    EXPORT_RETRY_ENV_VAR,
    WANDB_HTTP_TIMEOUT_ENV_VAR,
)


@pytest.fixture(autouse=True)
def fresh_target_api_cache() -> None:
    """Drop cached ``wandb.Api`` clients so a fake Api never leaks across tests.

    ``run_bookkeeping`` keeps one Api per process and credential pair; the
    suite runs in one process, so a monkeypatched ``wandb.Api`` from an earlier
    test would otherwise answer every later upload.
    """
    from wandb_migrate import run_bookkeeping

    run_bookkeeping._target_apis.clear()


@pytest.fixture(autouse=True)
def isolated_native_history_checks() -> None:
    """Forget the once-per-process source and target direct-copy checks."""
    from wandb_migrate.native_history_adapter import reset_target_capabilities
    from wandb_migrate.native_history_bundle import reset_native_source_probes

    reset_native_source_probes()
    reset_target_capabilities()
    yield
    reset_native_source_probes()
    reset_target_capabilities()


@pytest.fixture(autouse=True)
def instant_sleep(monkeypatch) -> None:
    """No-op time.sleep so verify settle loops don't stall the suite.

    The verifiers re-check lagging target reads for up to a minute of real
    time (the settle window); tests exercise attempt counts and outcomes,
    never wall-clock waiting. Tests that assert on sleeps re-patch the same
    attribute locally, which overrides this fixture for their duration.
    """
    monkeypatch.setattr(time, "sleep", lambda *_args, **_kwargs: None)


@pytest.fixture(autouse=True)
def isolated_source_read_env(monkeypatch) -> None:
    """Keep the source-read env knobs from leaking between tests.

    The CLI publishes the per-request deadline and the retry budget by writing
    ``os.environ`` directly (they have to reach spawned partition workers), so
    without this a single CLI test would reconfigure every later test — and
    ``WANDB_HTTP_TIMEOUT`` is read by the wandb SDK itself, which makes that
    leak visible well outside this package. Tests that exercise the knobs set
    them locally, which overrides these deletions for their duration.
    """
    monkeypatch.delenv(WANDB_HTTP_TIMEOUT_ENV_VAR, raising=False)
    monkeypatch.delenv(EXPORT_RETRY_ENV_VAR, raising=False)



@pytest.fixture(autouse=True)
def prechecked_targets(monkeypatch) -> list[str]:
    """Replace the network-backed target precheck with an offline recorder.

    Every applying importer calls ``target_precheck.ensure_target_project``
    before touching the target, and the real implementation queries the W&B
    server. Tests receive the list of prechecked target paths to assert on.
    ``test_target_precheck.py`` exercises the real function by importing it
    directly at module import time, which bypasses this module-attribute patch.
    """
    calls: list[str] = []

    def _record(target, *, api=None) -> str:
        calls.append(target.path)
        return "exists"

    monkeypatch.setattr(target_precheck, "ensure_target_project", _record)
    return calls


# --- CLI option coverage -----------------------------------------------------
# Records every (command, --flag) the suite actually parses through the real
# CLI parser, so scripts/coverage_gate.py can prove each shipped option is
# exercised by at least one test. Written only when the gate asks for it.

OPTION_REPORT_ENV_VAR = "WANDB_MIGRATE_OPTION_REPORT"
_parsed_options: set[tuple[str, str]] = set()
# Flags of the parse in progress; committed to _parsed_options only when the
# command's handler is invoked. A test that merely parses argv (no handler
# runs) proves nothing about the option's effect.
_pending_options: set[tuple[str, str]] = set()


def _record_parsed_options(parser, argv) -> None:
    import argparse

    tokens = list(argv or [])
    subparsers = next(
        (a for a in parser._actions if isinstance(a, argparse._SubParsersAction)), None
    )
    if subparsers is None:
        return
    command = next((t for t in tokens if t in subparsers.choices), None)
    if command is None:
        return
    canonical = {}
    for action in subparsers.choices[command]._actions:
        longs = [o for o in action.option_strings if o.startswith("--")]
        for option in action.option_strings:
            canonical[option] = longs[0] if longs else option
    for token in tokens[tokens.index(command) + 1 :]:
        if token == "--":  # everything after is positional, not a flag
            break
        flag = token.split("=", 1)[0]
        if flag in canonical:
            _pending_options.add((command, canonical[flag]))


def pytest_sessionstart(session) -> None:
    from wandb_migrate import cli

    build = cli._build_parser

    def recording_build_parser():
        parser = build()
        parse_args = parser.parse_args

        def recording_parse_args(args=None, namespace=None):
            namespace = parse_args(args, namespace)
            _pending_options.clear()
            _record_parsed_options(parser, args)
            pending = set(_pending_options)
            handler = getattr(namespace, "handler", None)
            if handler is not None:

                def dispatched(parsed, _handler=handler, _pending=pending):
                    # Recorded only when the command's handler actually runs.
                    _parsed_options.update(_pending)
                    return _handler(parsed)

                namespace.handler = dispatched
            return namespace

        parser.parse_args = recording_parse_args
        return parser

    cli._build_parser = recording_build_parser



def pytest_sessionfinish(session, exitstatus) -> None:
    import json
    import os

    path = os.environ.get(OPTION_REPORT_ENV_VAR)
    if path:
        with open(path, "w") as handle:
            json.dump(sorted(map(list, _parsed_options)), handle)
