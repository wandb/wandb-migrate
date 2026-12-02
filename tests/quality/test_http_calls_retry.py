"""Static guard: every raw HTTP call in src/ goes through a retrying wrapper.

Bug class learned from #58/#60 (filestream) and the registry GraphQL client:
an HTTP call that bypasses the retry path turns one 429 from a loaded server
into a failed migration stage. W&B SDK/public-API calls retry internally;
direct ``requests`` calls do not, so each one must live inside a function
that implements the pressure policy (reads retry 429/5xx, writes only 429).
Adding a new direct call fails this test until it is routed through one.
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "wandb_migrate"
HTTP_METHODS = {"get", "post", "put", "patch", "delete", "request", "head"}
# function -> why it is safe. Each has dedicated retry tests.
RETRYING_WRAPPERS = {
    ("system_events.py", "post_filestream"): "429 retry at the same offset (tests/test_system_events.py)",
    ("registry.py", "_gql"): "reads retry 429/5xx, mutations 429 only (tests/test_registry.py)",
}


def _raw_http_calls():
    for path in sorted(SRC.glob("*.py")):
        tree = ast.parse(path.read_text())
        for func in ast.walk(tree):
            if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(func):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr in HTTP_METHODS
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id in {"requests", "httpx", "session"}
                ):
                    yield path.name, func.name, node.lineno


def test_every_raw_http_call_is_inside_a_retrying_wrapper() -> None:
    offenders = [
        f"{file}:{line} in {func}()"
        for file, func, line in _raw_http_calls()
        if (file, func) not in RETRYING_WRAPPERS
    ]
    assert not offenders, (
        "direct HTTP call(s) bypass the retry policy; route them through a "
        f"retrying wrapper (see RETRYING_WRAPPERS): {offenders}"
    )


def test_wrapper_list_has_no_stale_entries() -> None:
    present = {(file, func) for file, func, _ in _raw_http_calls()}
    assert set(RETRYING_WRAPPERS) <= present, set(RETRYING_WRAPPERS) - present
