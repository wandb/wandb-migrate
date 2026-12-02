"""Structured detection of retryable W&B server pressure."""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from datetime import timezone
from email.utils import parsedate_to_datetime
from typing import Any


RETRYABLE_HTTP_STATUSES = frozenset({429, 502, 503, 504})


@dataclass(frozen=True)
class ServerPressure:
    status_code: int
    retry_after: float | None = None


_STATUS_MESSAGE = re.compile(
    r"(?:"
    r"\b(?:HTTP(?:Error)?|status(?:\s+code)?|response(?:\s+code)?)\s*[:=]?\s*"
    r"(?P<labelled>429|502|503|504)\b"
    r"|\b(?P<canonical>429\s+(?:Client\s+Error:\s*)?Too\s+Many\s+Requests|"
    r"502\s+(?:Server\s+Error:\s*)?Bad\s+Gateway|"
    r"503\s+(?:Server\s+Error:\s*)?Service\s+Unavailable|"
    r"504\s+(?:Server\s+Error:\s*)?Gateway\s+Timeout)\b"
    r")",
    re.IGNORECASE,
)

# wandb-core retries 429 and most 5xx itself (up to 20 attempts, 2-60s
# backoff), while the SDK waits only the ``wandb.Api`` timeout for an answer.
# When that wait runs out the SDK cancels the request and raises a status-less
# WandbApiFailedError with this message, so the server's real status never
# reaches the caller. From the tool's side wandb-core is the gateway that did
# not answer in time, so it counts as 504 pressure: reads back off and retry,
# writes stop for review because the request may have landed.
_SERVICE_TIMEOUT_MESSAGE = re.compile(
    r"service process is busy and did not respond in time", re.IGNORECASE
)
SERVICE_TIMEOUT_STATUS = 504

_MASKED_IMPORT_PRESSURE_MESSAGE = re.compile(
    r"\brun\b[^\r\n]{0,512}\bnot found while updating run\b",
    re.IGNORECASE,
)

_WRAPPED_EXCEPTION_ATTRIBUTES = (
    "__cause__",
    "__context__",
    "exc",
    "exception",
    "last_exception",
)


def server_pressure_from_exception(exc: BaseException) -> ServerPressure | None:
    """Read structured pressure first, then a narrow status-message fallback."""
    chain = _exception_chain(exc)
    for current in chain:
        response = getattr(current, "response", None)
        carrier = response if response is not None else current
        status = _response_status(carrier)
        if status in RETRYABLE_HTTP_STATUSES:
            headers = getattr(carrier, "headers", {}) or {}
            return ServerPressure(
                status_code=status,
                retry_after=parse_retry_after(_header_value(headers, "Retry-After")),
            )

    if any(_SERVICE_TIMEOUT_MESSAGE.search(str(item)) for item in chain):
        return ServerPressure(status_code=SERVICE_TIMEOUT_STATUS)

    for item in chain:
        match = _STATUS_MESSAGE.search(str(item))
        if match is not None:
            token = match.group("labelled") or match.group("canonical").split()[0]
            return ServerPressure(status_code=int(token))
    return None


_HTTP_STATUS_TEXT = re.compile(r"\bHTTP (?P<status>[1-5]\d\d)\b")


def http_status_from_exception(exc: BaseException) -> int | None:
    """The HTTP status behind an exception: a structured response first, then
    the ``HTTP NNN`` text SDK errors carry (e.g. ``CommError: HTTP 404: ...``)."""
    chain = _exception_chain(exc)
    for current in chain:
        response = getattr(current, "response", None)
        status = _response_status(response if response is not None else current)
        if status is not None:
            return status
    for item in chain:
        match = _HTTP_STATUS_TEXT.search(str(item))
        if match is not None:
            return int(match.group("status"))
    return None


def is_ambiguous_import_pressure_exception(exc: BaseException) -> bool:
    """Detect an SDK-masked import failure whose write may have landed."""
    return any(
        _MASKED_IMPORT_PRESSURE_MESSAGE.search(str(item)) is not None
        for item in _exception_chain(exc)
    )


def _exception_chain(exc: BaseException) -> list[BaseException]:
    seen: set[int] = set()
    chain: list[BaseException] = []
    pending: list[BaseException] = [exc]
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        chain.append(current)
        for name in reversed(_WRAPPED_EXCEPTION_ATTRIBUTES):
            try:
                nested = getattr(current, name, None)
            except Exception:
                continue
            if isinstance(nested, BaseException) and id(nested) not in seen:
                pending.append(nested)
    return chain


def parse_retry_after(value: str | None, *, now: float | None = None) -> float | None:
    """Parse Retry-After seconds or an HTTP date into a non-negative delay."""
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        pass
    else:
        # "1e400" parses to inf and time.sleep(inf) raises; nan compares
        # False everywhere. Neither is a usable delay.
        return max(0.0, seconds) if math.isfinite(seconds) else None
    try:
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    reference = time.time() if now is None else now
    return max(0.0, parsed.timestamp() - reference)


def _response_status(response: Any) -> int | None:
    status = getattr(response, "status_code", getattr(response, "status", None))
    if status is None:
        # wandb-core's ApiErrorResponse protobuf carries http_status (0 when unset).
        http_status = getattr(response, "http_status", None)
        if http_status:
            status = http_status
    try:
        return int(status) if status is not None else None
    except (TypeError, ValueError):
        return None


def _header_value(headers: Any, name: str) -> str | None:
    getter = getattr(headers, "get", None)
    if not callable(getter):
        return None
    value = getter(name)
    if value is None:
        value = getter(name.lower())
    return str(value) if value is not None else None
