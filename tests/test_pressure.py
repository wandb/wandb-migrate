from __future__ import annotations

from datetime import datetime, timezone
from email.utils import format_datetime
from types import SimpleNamespace

import pytest

from wandb_migrate.pressure import (
    ServerPressure,
    is_ambiguous_import_pressure_exception,
    parse_retry_after,
    server_pressure_from_exception,
)


def _http_error(status: int, retry_after: str | None = None) -> RuntimeError:
    error = RuntimeError("request failed")
    headers = {"Retry-After": retry_after} if retry_after else {}
    error.response = SimpleNamespace(status_code=status, headers=headers)  # type: ignore[attr-defined]
    return error


def _structured_pressure_cases():
    from wandb.errors import CommError

    outer = RuntimeError("SDK request failed")
    outer.__cause__ = _http_error(429, "7")
    first = RuntimeError("first wrapper")
    second = RuntimeError("second wrapper")
    first.exception = second  # type: ignore[attr-defined]
    second.last_exception = _http_error(502)  # type: ignore[attr-defined]
    second.exc = first  # type: ignore[attr-defined]
    direct = RuntimeError("request failed")
    direct.status_code = 502  # type: ignore[attr-defined]
    direct.headers = {"retry-after": "3"}  # type: ignore[attr-defined]
    text_outer = RuntimeError("SDK request failed")
    text_outer.__cause__ = RuntimeError("HTTP 503 Service Unavailable")
    return [
        (outer, ServerPressure(429, 7.0)),
        (CommError("opaque SDK error", _http_error(503, "11")), ServerPressure(503, 11.0)),
        (first, ServerPressure(502)),
        (direct, ServerPressure(502, 3.0)),
        (text_outer, ServerPressure(503)),
    ]


@pytest.mark.parametrize(("error", "expected"), _structured_pressure_cases())
def test_structured_pressure_survives_supported_exception_wrappers(
    error, expected
) -> None:
    assert server_pressure_from_exception(error) == expected


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (RuntimeError("HTTP 503 Service Unavailable"), ServerPressure(503)),
        (RuntimeError("upstream status code: 504"), ServerPressure(504)),
        (RuntimeError("request returned response code 429"), ServerPressure(429)),
        (RuntimeError("502 Server Error: Bad Gateway for url: https://example.test"), ServerPressure(502)),
        (RuntimeError("503 Server Error: Service Unavailable for url: https://example.test"), ServerPressure(503)),
        (RuntimeError("504 Server Error: Gateway Timeout for url: https://example.test"), ServerPressure(504)),
        (RuntimeError("run 429 was not found"), None),
        (RuntimeError("validation error code 503"), None),
        (_http_error(400, "7"), None),
    ],
)
def test_message_fallback_is_narrow(error, expected) -> None:
    assert server_pressure_from_exception(error) == expected


def test_sdk_masked_import_pressure_is_detected_without_inventing_http_status() -> None:
    cause = RuntimeError("run abc123 not found while updating run")
    outer = RuntimeError("SDK request failed")
    outer.__cause__ = cause

    assert is_ambiguous_import_pressure_exception(outer) is True
    assert server_pressure_from_exception(outer) is None
    assert is_ambiguous_import_pressure_exception(
        RuntimeError("run abc123 was not found")
    ) is False


_RETRY_DATE = format_datetime(
    datetime(2026, 8, 13, 12, 0, 7, tzinfo=timezone.utc), usegmt=True
)
_RETRY_NOW = datetime(2026, 8, 13, 12, 0, 0, tzinfo=timezone.utc).timestamp()


@pytest.mark.parametrize(
    ("value", "now", "expected"),
    [(_RETRY_DATE, _RETRY_NOW, 7.0), ("later", None, None)],
)
def test_retry_after_parses_http_dates_and_ignores_malformed_values(
    value, now, expected
) -> None:
    assert parse_retry_after(value, now=now) == expected


def test_retry_after_non_finite_values_are_ignored() -> None:
    from wandb_migrate.pressure import parse_retry_after

    assert parse_retry_after("1e400") is None  # inf: time.sleep(inf) raises
    assert parse_retry_after("nan") is None
    assert parse_retry_after("0") == 0.0


def test_retry_wait_never_shortens_our_backoff() -> None:
    from wandb_migrate.source_reads import retry_wait

    assert retry_wait(0.0, 4.0) >= 2.0  # Retry-After: 0 -> jittered half of 4s at least
    assert retry_wait(30.0, 4.0) == 30.0  # a longer server ask is honored
    assert retry_wait(None, 4.0) >= 2.0
    assert retry_wait(None, None) is None
    assert retry_wait(5.0, None) is None  # schedule spent: stop, whatever the server says


def test_service_api_error_http_status_extraction() -> None:
    from wandb.errors import CommError
    from wandb.proto import wandb_api_pb2
    from wandb.sdk.lib.service.service_connection import WandbApiFailedError

    from wandb_migrate.pressure import http_status_from_exception

    err_429 = WandbApiFailedError(
        "rate limited",
        response=wandb_api_pb2.ApiErrorResponse(message="rate limited", http_status=429),
    )
    assert server_pressure_from_exception(err_429) == ServerPressure(429)
    assert http_status_from_exception(err_429) == 429

    wrapped_404 = CommError(
        "not found",
        WandbApiFailedError(
            "not found",
            response=wandb_api_pb2.ApiErrorResponse(message="not found", http_status=404),
        ),
    )
    assert http_status_from_exception(wrapped_404) == 404
    assert server_pressure_from_exception(wrapped_404) is None

    # Protobuf defaults unset http_status to 0; must be treated as unknown, not status 0.
    unset = WandbApiFailedError(
        "connection reset",
        response=wandb_api_pb2.ApiErrorResponse(message="connection reset", http_status=0),
    )
    assert http_status_from_exception(unset) is None
    assert server_pressure_from_exception(unset) is None


def _sdk_service_timeout() -> Exception:
    """The error the pinned SDK raises when its wait on wandb-core runs out.

    Produced by the real ``ServiceConnection.api_request`` (only the asyncio
    handle is faked), so an SDK bump that rewords the error fails here instead
    of silently turning rate limits back into ordinary errors.
    """
    from wandb.proto import wandb_api_pb2
    from wandb.sdk.lib.service.service_connection import (
        ServiceConnection,
        WandbApiFailedError,
    )

    class _TimedOutHandle:
        def wait_or(self, *, timeout: float | None) -> None:
            raise TimeoutError

    class _Asyncer:
        def run(self, _fn: object) -> _TimedOutHandle:
            return _TimedOutHandle()

    connection = ServiceConnection.__new__(ServiceConnection)
    connection._asyncer = _Asyncer()  # type: ignore[attr-defined]
    with pytest.raises(WandbApiFailedError) as excinfo:
        connection.api_request(wandb_api_pb2.ApiRequest(), timeout=0.01)
    return excinfo.value


def test_wandb_core_service_timeout_is_gateway_pressure() -> None:
    # wandb-core keeps retrying a 429/5xx past the SDK's wait, so the caller
    # gets this status-less timeout instead of the server's status. Treating
    # it as an ordinary error let importers move on to the next item and
    # find_sweep report a live sweep as missing.
    from wandb.errors import CommError

    from wandb_migrate.pressure import SERVICE_TIMEOUT_STATUS, http_status_from_exception

    timeout = _sdk_service_timeout()
    assert timeout.response is None  # the server's status never reached us
    assert server_pressure_from_exception(timeout) == ServerPressure(SERVICE_TIMEOUT_STATUS)
    # Api methods re-raise it through normalize_exceptions as a CommError.
    wrapped = CommError(str(timeout), timeout)
    assert server_pressure_from_exception(wrapped) == ServerPressure(SERVICE_TIMEOUT_STATUS)
    # It is pressure, not an HTTP answer: status-keyed classifiers see none.
    assert http_status_from_exception(wrapped) is None


def test_stopped_wandb_core_service_is_not_pressure() -> None:
    from wandb.sdk.lib.service.service_connection import WandbApiFailedError

    stopped = WandbApiFailedError(
        "Failed to execute API request: the service process is not running."
    )
    assert server_pressure_from_exception(stopped) is None
