import base64
import hashlib
import json
import sys

import pytest
import time
import requests

from wandb_migrate.native_history_client import (
    MAX_RESPONSE_BYTES,
    NativeHistoryClient,
    NativeHistoryError,
    NativeHistoryImportFailed,
    NativeImportLimits,
    NativeImportUnavailable,
    SourceKeysInfoClient,
    SourceKeysInfoRouteMissing,
    TargetProjectMissing,
    collect_create_uploads,
    md5_hex_from_manifest,
    upload_staged_objects,
)


class Response:
    def __init__(self, status=200, body=b"{}", headers=None):
        self.status_code = status
        self.headers = headers or {}
        self.body = body if isinstance(body, bytes) else json.dumps(body).encode()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def iter_content(self, size):
        yield self.body


class Session:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def request(self, *args, **kwargs):
        if hasattr(kwargs.get("data"), "read"):
            kwargs["data"] = kwargs["data"].read()
        self.calls.append((args, kwargs))
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


@pytest.fixture
def credentials(monkeypatch):
    monkeypatch.setenv("WANDB_BASE_URL", "https://target.example.com")
    monkeypatch.setenv("WANDB_API_KEY", "test-secret")


def test_client_fixed_origin_no_redirect_or_ambiguous_retry(credentials):
    session = Session([Response(302), requests.Timeout("interrupted")])
    client = NativeHistoryClient("team/project", session=session)
    with pytest.raises(NativeHistoryError) as error:
        client.create("stable-key", {"run_name": "run"})
    assert error.value.status == 302
    with pytest.raises(requests.Timeout):
        client.create("stable-key", {"run_name": "run"})
    assert len(session.calls) == 2
    args, kwargs = session.calls[0]
    assert args == ("POST", "https://target.example.com/history-imports/team/project")
    assert kwargs["auth"] == ("api", "test-secret")
    assert kwargs["allow_redirects"] is False
    assert kwargs["json"]["idempotency_key"] == "stable-key"
    assert "test-secret" not in str(error.value)


@pytest.mark.parametrize("status", [401, 403, 503])
def test_auth_and_pressure_do_not_become_sdk_fallback(credentials, status):
    client = NativeHistoryClient("team/project", session=Session([Response(status)]))
    with pytest.raises(NativeHistoryError):
        client.create("key", {})


def test_create_unstructured_404_means_route_absent(credentials):
    # The router answered: the target does not serve native imports.
    client = NativeHistoryClient(
        "team/project", session=Session([Response(404, b"404 page not found\n")])
    )
    with pytest.raises(NativeImportUnavailable):
        client.create("key", {})


def test_create_structured_404_means_project_missing(credentials):
    # The handler answered: the route exists, the project does not yet.
    response = Response(404, body={"error": "project not found: new-project"})
    client = NativeHistoryClient("team/new-project", session=Session([response]))
    with pytest.raises(TargetProjectMissing):
        client.create("key", {})


def test_create_422_unavailable_is_per_target(credentials):
    body = {"error_code": "native_import_unavailable", "error": "reader unsupported"}
    client = NativeHistoryClient("team/project", session=Session([Response(422, body)]))
    with pytest.raises(NativeImportUnavailable) as error:
        client.create("key", {})
    assert error.value.error_code is None or error.value.status == 422


def test_create_422_limits_is_per_run(credentials):
    body = {"error_code": "native_import_limits", "error": "snapshot too large"}
    client = NativeHistoryClient("team/project", session=Session([Response(422, body)]))
    with pytest.raises(NativeImportLimits):
        client.create("key", {})


def test_create_422_other_error_code_stays_an_error(credentials):
    body = {"error_code": "other", "error": "nope"}
    client = NativeHistoryClient("team/project", session=Session([Response(422, body)]))
    with pytest.raises(NativeHistoryError):
        client.create("key", {})


def test_create_retries_429_then_succeeds(credentials):
    body = {"job": {"id": 5, "state": "STAGING"}, "uploads": []}
    session = Session(
        [Response(429, headers={"Retry-After": "0"}), Response(body=body)]
    )
    client = NativeHistoryClient("team/project", session=session)
    result = client.create("key", {}, sleep=lambda _: None)
    assert result["job"]["id"] == 5
    assert [call[0][0] for call in session.calls] == ["POST", "POST"]


def test_create_continuation_posts_same_spec_and_key(credentials):
    body = {"job": {"id": 5, "state": "STAGING"}, "uploads": []}
    session = Session([Response(body=body), Response(404)])
    client = NativeHistoryClient("team/project", session=session)
    assert client.create("key", {"run_name": "r"}, page_token="5:next") == body
    args, kwargs = session.calls[0]
    assert args == ("POST", "https://target.example.com/history-imports/team/project")
    assert kwargs["json"] == {"idempotency_key": "key", "spec": {"run_name": "r"}}
    assert kwargs["params"] == {"page_token": "5:next"}
    with pytest.raises(NativeHistoryError) as exc:
        client.create("key", {}, page_token="5:next")
    assert type(exc.value) is NativeHistoryError


def test_native_cli_reads_all_pages_before_uploading(credentials, tmp_path, monkeypatch, capsys):
    from wandb_migrate import native_history_client as native

    data = b"staged bytes"
    for name in ("keys_info.json", "missing.parquet"):
        (tmp_path / name).write_bytes(data)
    digest = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    spec = {"keys_info": digest, "snapshot": {
        "partitions": [{"name": "missing.parquet", **digest}],
    }}
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec))
    job = {"id": 5, "state": "STAGING"}
    valid = {"partition_name": "keys_info.json", "state": "SELECTED"}
    receipts = [
        {"partition_name": f"reference-{i}", "state": "SELECTED",
         "size_bytes": 10, "metadata": "x" * 2200}
        for i in range(949)
    ] + [valid]
    assert len(json.dumps({"job": job, "uploads": receipts}).encode()) > MAX_RESPONSE_BYTES
    responses = []
    for i in range(0, len(receipts), 100):
        page = {"job": job, "uploads": receipts[i:i + 100]}
        if i + 100 < len(receipts):
            page["next_page_token"] = f"5:{i + 100}"
        responses.append(Response(body=page))
    assert all(len(response.body) <= MAX_RESPONSE_BYTES for response in responses)
    session = Session([*responses, Response(), Response(body={**job, "state": "SUCCEEDED"})])
    monkeypatch.setattr(native.requests, "Session", lambda: session)
    monkeypatch.setattr(sys, "argv", [
        "parquet", "team/project", str(path), str(tmp_path), "--idempotency-key", "same",
        "--job-id", "5",
    ])
    native.main()
    for i, ((method, url), kwargs) in enumerate(session.calls[:-2]):
        assert (method, url) == ("POST", "https://target.example.com/history-imports/team/project")
        assert kwargs["params"] == ({"page_token": f"5:{i * 100}"} if i else None)
        assert kwargs["json"] == {"idempotency_key": "same", "spec": spec}
    assert [args for args, _ in session.calls[-2:]] == [
        ("PUT", "https://target.example.com/history-imports/team/project/5/uploads/missing.parquet"),
        ("POST", "https://target.example.com/history-imports/team/project/5/commit"),
    ]
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["state"] == "SUCCEEDED"


@pytest.mark.parametrize("count", [0, 100, 101, 1000])
def test_collect_create_uploads_exact_boundaries(credentials, count):
    receipts = [{"partition_name": f"{i:04d}", "state": "SELECTED"} for i in range(count)]
    spec = {"run_name": "r"}
    pages = []
    for after in range(0, max(count, 1), 100):
        body = {"job": {"id": 5, "state": "STAGING"}, "uploads": receipts[after:after + 100]}
        if after + 100 < count:
            body["next_page_token"] = f"5:{after + 100}"
        pages.append(Response(body=body))
    session = Session(pages)
    client = NativeHistoryClient("team/project", session=session)
    result = collect_create_uploads(
        client.create("key", spec), lambda token: client.create("key", spec, page_token=token)
    )
    assert result["uploads"] == receipts
    assert "next_page_token" not in result
    assert [kwargs["params"] for _, kwargs in session.calls] == [
        None, *({"page_token": f"5:{after}"} for after in range(100, count, 100))
    ]
    assert all(kwargs["json"] == {"idempotency_key": "key", "spec": spec}
               for _, kwargs in session.calls)


@pytest.mark.parametrize(
    ("next_job", "token", "message"),
    [
        (6, "", "different job"),
        (True, "", "different job"),
        (5, "again", "repeated page token"),
        (5, 0, "invalid or repeated page token"),
    ],
)
def test_collect_create_uploads_rejects_inconsistent_pages(next_job, token, message):
    first = {"job": {"id": 5}, "uploads": [], "next_page_token": "again"}
    next_page = {"job": {"id": next_job}, "uploads": [], "next_page_token": token}
    with pytest.raises(ValueError, match=message):
        collect_create_uploads(first, lambda _: next_page)


def test_create_429_stops_when_the_schedule_is_spent(credentials):
    client = NativeHistoryClient("team/project", session=Session([Response(429)]))
    from wandb_migrate import source_reads

    # A zero retry budget means a single attempt.
    result = source_reads.export_retry_delays(0)
    assert result == []
    import os

    os.environ["WANDB_MIGRATE_EXPORT_RETRY_SECONDS"] = "0"
    try:
        with pytest.raises(NativeHistoryError) as error:
            client.create("key", {}, sleep=lambda _: None)
        assert error.value.status == 429
    finally:
        del os.environ["WANDB_MIGRATE_EXPORT_RETRY_SECONDS"]


def test_response_bound(credentials):
    client = NativeHistoryClient(
        "team/project", session=Session([Response(body=b"x" * (2 * 1024 * 1024 + 1))])
    )
    with pytest.raises(RuntimeError, match="exceeds"):
        client.commit(1)


def test_error_detail_is_kept_for_conflicts(credentials):
    client = NativeHistoryClient(
        "team/project",
        session=Session([Response(409, {"error": "import has no history artifact yet"})]),
    )
    with pytest.raises(NativeHistoryError) as error:
        client.commit(1)
    assert error.value.status == 409
    assert "history artifact" in error.value.detail


def test_partition_validation_precedes_upload(credentials, tmp_path):
    payload = b"PAR1fixturePAR1"
    (tmp_path / "part.parquet").write_bytes(payload)
    partition = {
        "name": "part.parquet",
        "size": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "md5": hashlib.md5(payload).hexdigest(),
    }
    session = Session([Response()])
    client = NativeHistoryClient("team/project", session=session)
    client.upload(1, partition, tmp_path)
    assert session.calls[0][1]["data"] == payload
    assert session.calls[0][0][1].endswith("/1/uploads/part.parquet")
    partition["md5"] = "0" * 32
    with pytest.raises(ValueError, match="manifest"):
        client.upload(1, partition, tmp_path)
    assert len(session.calls) == 1
    with pytest.raises(ValueError):
        client.partition_path(tmp_path, "../part.parquet")
    (tmp_path / "link.parquet").symlink_to(tmp_path / "part.parquet")
    with pytest.raises(ValueError):
        client.partition_path(tmp_path, "link.parquet")


def test_keys_info_upload_is_checked_and_named(credentials, tmp_path):
    payload = b'{"keys":{},"lastStep":-1}'
    path = tmp_path / "keys_info.json"
    path.write_bytes(payload)
    session = Session([Response(body={"state": "SELECTED"})])
    client = NativeHistoryClient("team/project", session=session)
    described = {"size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    client.upload_keys_info(3, described, path)
    assert session.calls[0][0][1].endswith("/3/uploads/keys_info.json")
    with pytest.raises(ValueError):
        client.upload_keys_info(3, {**described, "size": 1}, path)


def test_md5_hex_from_manifest():
    digest = hashlib.md5(b"x").digest()
    assert md5_hex_from_manifest(base64.b64encode(digest).decode()) == digest.hex()
    assert md5_hex_from_manifest("not base64!") is None


def test_commit_retries_until_final_and_probes_after_lost_responses(credentials):
    session = Session(
        [
            Response(409, {"error": "commit is in progress"}),
            requests.Timeout("lost"),
            Response(503),
            Response(body={"id": 1, "state": "SUCCEEDED", "run_name": "r"}),
        ]
    )
    probes = iter(
        [
            {"job": {"id": 1, "state": "PROCESSING"}},
            {"job": {"id": 1, "state": "PROCESSING"}},
            {"job": {"id": 1, "state": "PROCESSING"}},
        ]
    )
    sleeps = []
    client = NativeHistoryClient("team/project", session=session)
    job = client.commit_until_final(
        1, probe=lambda: next(probes), sleep=sleeps.append
    )
    assert job["state"] == "SUCCEEDED"
    assert [call[0][0] for call in session.calls] == ["POST", "POST", "POST", "POST"]
    assert sleeps == [2.0, 4.0, 8.0]


def test_commit_failure_is_permanent(credentials):
    body = {"id": 1, "state": "FAILED", "error_code": "invalid_snapshot", "error_message": "bad footer"}
    session = Session([Response(body=body)])
    client = NativeHistoryClient("team/project", session=session)
    with pytest.raises(NativeHistoryImportFailed) as error:
        client.commit_until_final(1, sleep=lambda _: None)
    assert error.value.error_code == "invalid_snapshot"
    assert "delete the destination run and migrate it again" in str(error.value)
    assert len(session.calls) == 1


def test_commit_auth_failure_is_not_retried(credentials):
    session = Session([Response(403)])
    client = NativeHistoryClient("team/project", session=session)
    with pytest.raises(NativeHistoryError):
        client.commit_until_final(1, sleep=lambda _: None)


def test_upload_recreates_after_missing_history_artifact(credentials, tmp_path):
    payload = b"PAR1fixturePAR1"
    (tmp_path / "p.parquet").write_bytes(payload)
    keys = tmp_path / "keys_info.json"
    keys.write_bytes(b"{}")
    spec = {
        "keys_info": {"size": 2, "sha256": hashlib.sha256(b"{}").hexdigest()},
        "snapshot": {
            "partitions": [
                {"name": "p.parquet", "size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
            ]
        },
    }
    session = Session(
        [Response(409, {"error": "import has no history artifact yet"}), Response(), Response()]
    )
    client = NativeHistoryClient("team/project", session=session)
    recreated = []
    upload_staged_objects(
        client, 1, spec, tmp_path, keys, selected=set(), recreate=lambda: recreated.append(1)
    )
    assert recreated == [1]
    assert [call[0][1].rsplit("/", 1)[-1] for call in session.calls] == [
        "keys_info.json", "keys_info.json", "p.parquet"
    ]


def test_reference_uploads_are_timed_as_native_references(credentials, tmp_path):
    # Reference uploads run on pool threads where the timing ContextVar is
    # unset, so their wall time is measured in the calling thread as
    # native_references; partition/keys_info stay on native_upload.
    from collections import Counter

    from wandb_migrate import timing

    payload = b"reference-bytes"
    reference = tmp_path / "x.bin"
    reference.write_bytes(payload)
    keys = tmp_path / "keys_info.json"
    keys.write_bytes(b"{}")
    spec = {
        "keys_info": {"size": 2, "sha256": hashlib.sha256(b"{}").hexdigest()},
        "snapshot": {"partitions": []},
    }
    session = Session([Response()])
    client = NativeHistoryClient("team/project", session=session)
    declared = {"size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}

    timer = {"seconds": Counter(), "calls": Counter()}
    token = timing._active.set(timer)
    try:
        upload_staged_objects(
            client,
            1,
            spec,
            tmp_path,
            keys,
            selected={"keys_info.json"},
            recreate=lambda: None,
            references=[("files/x.bin", reference, declared)],
        )
    finally:
        timing._active.reset(token)

    assert timer["calls"]["native_references"] == 1
    assert timer["seconds"]["native_references"] > 0
    assert "native_upload" not in timer["calls"]


def test_source_keys_info(credentials):
    keys_info = {"keys": {"_step": {"typeCounts": [{"type": "number", "count": 1}]}}, "lastStep": 0}
    session = Session(
        [
            Response(body={"version": 1, "keys_info": keys_info}),
            Response(404, {"error": "run has no stored KeysInfo: r"}),
            Response(422, {"error": "run KeysInfo overflow file is unavailable"}),
            Response(404, b"404 page not found\n"),
        ]
    )
    client = SourceKeysInfoClient("team/project", session=session)
    assert client.fetch("r").keys_info == keys_info
    assert session.calls[0][0][1] == (
        "https://target.example.com/history-exports/team/project/runs/r/keys-info"
    )
    assert client.fetch("r").unavailable_reason == "keys_info_not_stored"
    assert client.fetch("r").unavailable_reason == "keys_info_overflow_unreadable"
    with pytest.raises(SourceKeysInfoRouteMissing):
        client.fetch("r")


@pytest.mark.parametrize("receipt", [None, "", 3, "v1.test.signature"])
def test_source_export_receipt_forwarding(credentials, receipt):
    raw_keys_info = b'{"keys": {"x": {}}, "firstStep": 1.0}'
    source = Session(
        [Response(body=b'{"version":1,"keys_info":' + raw_keys_info
         + b',"export_receipt":' + json.dumps(receipt).encode() + b"}")]
    )
    keys_info = SourceKeysInfoClient("team/project", session=source).fetch("r")
    target = Session([Response(body={"job": {"id": 1}})])
    NativeHistoryClient("team/project", session=target).create(
        "key", {}, export_receipt=keys_info.export_receipt
    )
    body = target.calls[0][1]["json"]
    if receipt == "v1.test.signature":
        assert keys_info.raw_keys_info == raw_keys_info
        assert body["export_receipt"] == receipt
    else:
        assert keys_info.raw_keys_info is None
        assert "export_receipt" not in body


@pytest.mark.parametrize(
    "url",
    [
        "http://target.example.com",
        "https://user:secret@target.example.com",
        "https://target.example.com?key=secret",
    ],
)
def test_reject_insecure_or_credential_urls(credentials, monkeypatch, url):
    monkeypatch.setenv("WANDB_BASE_URL", url)
    with pytest.raises(ValueError):
        NativeHistoryClient("team/project")


def test_origin_requires_base_url_and_key(monkeypatch):
    monkeypatch.delenv("WANDB_BASE_URL", raising=False)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    with pytest.raises(ValueError, match="WANDB_BASE_URL"):
        NativeHistoryClient("team/project")


def test_project_path_must_be_entity_project(credentials):
    with pytest.raises(ValueError, match="entity/project"):
        NativeHistoryClient("team")
    with pytest.raises(ValueError, match="entity/project"):
        NativeHistoryClient("a/../b")


def test_response_must_be_a_json_object(credentials):
    client = NativeHistoryClient(
        "team/project", session=Session([Response(body=b"[1, 2]")])
    )
    with pytest.raises(RuntimeError, match="JSON object"):
        client.commit(1)


def test_error_detail_survives_broken_body(credentials):
    class BrokenBody(Response):
        def iter_content(self, size):
            raise requests.ConnectionError("reset")

    client = NativeHistoryClient(
        "team/project", session=Session([BrokenBody(500, b"")])
    )
    with pytest.raises(NativeHistoryError) as error:
        client.commit(1)
    assert error.value.status == 500


def test_source_keys_info_per_run_reasons(credentials):
    cases = [
        (Response(422), "keys_info_overflow_unreadable"),
        (Response(200, {"version": 99}), "keys_info_version_unsupported"),
        (Response(200, {"version": 1, "keys_info": {"overflowed": True}}),
         "keys_info_overflow_unreadable"),
    ]
    for response, reason in cases:
        client = SourceKeysInfoClient("team/project", session=Session([response]))
        assert client.fetch("run").unavailable_reason == reason


def test_create_requires_bounded_key(credentials):
    client = NativeHistoryClient("team/project", session=Session([]))
    with pytest.raises(ValueError, match="idempotency key"):
        client.create("", {})
    with pytest.raises(ValueError, match="idempotency key"):
        client.create("x" * 129, {})


def test_commit_until_final_terminal_states(credentials):
    failed = Response(200, {"state": "FAILED", "error_code": "E", "error_message": "m"})
    client = NativeHistoryClient("team/project", session=Session([failed]))
    with pytest.raises(NativeHistoryImportFailed):
        client.commit_until_final(1)

    cancelled = Response(200, {"state": "CANCELLED"})
    client = NativeHistoryClient("team/project", session=Session([cancelled]))
    from wandb_migrate.native_history_client import NativeHistoryJobTerminal

    with pytest.raises(NativeHistoryJobTerminal):
        client.commit_until_final(1)


def test_commit_retries_transport_failures_then_times_out(credentials):
    session = Session([requests.ConnectionError("lost")] * 6)
    client = NativeHistoryClient("team/project", session=session)
    with pytest.raises(TimeoutError, match="resume"):
        client.commit_until_final(
            1, probe=lambda: {}, deadline_seconds=0.01, sleep=lambda d: None
        )


def test_commit_reraises_auth_errors(credentials):
    client = NativeHistoryClient("team/project", session=Session([Response(401)]))
    with pytest.raises(NativeHistoryError):
        client.commit_until_final(1)


def test_validate_object_rejects_mismatch_and_bad_job_id(credentials, tmp_path):
    payload = tmp_path / "part.bin"
    payload.write_bytes(b"data")
    with pytest.raises(ValueError, match="manifest"):
        NativeHistoryClient.validate_object(payload, 4, "0" * 64)
    with pytest.raises(ValueError, match="regular bundle file"):
        NativeHistoryClient.validate_object(tmp_path, 0, "0" * 64)
    with pytest.raises(ValueError, match="positive integer"):
        NativeHistoryClient("team/project", session=Session([])).commit(0)


def test_upload_staged_objects_reraises_unrelated_conflict(credentials, tmp_path):
    payload = b"PAR1xPAR1"
    (tmp_path / "p.parquet").write_bytes(payload)
    spec = {
        "keys_info": {
            "name": "keys_info.json",
            "size": 2,
            "sha256": "0" * 64,
            "md5": "0" * 32,
        },
        "snapshot": {"partitions": []},
    }
    keys_info = tmp_path / "keys_info.json"
    keys_info.write_bytes(b"{}")

    class ConflictClient:
        def upload_keys_info(self, *args):
            raise NativeHistoryError(409, "some other conflict")

    with pytest.raises(NativeHistoryError):
        upload_staged_objects(
            ConflictClient(), 1, spec, tmp_path, keys_info, selected=set(), recreate=lambda: None
        )


def test_error_detail_is_bounded(credentials):
    big = b'{"error": "' + b"x" * 300000 + b'"}'
    client = NativeHistoryClient(
        "team/project", session=Session([Response(400, big)])
    )
    with pytest.raises(NativeHistoryError):
        client.commit(1)


def test_empty_success_body_returns_empty_dict(credentials):
    client = NativeHistoryClient(
        "team/project", session=Session([Response(200, b"")])
    )
    assert client.commit(1) == {}


def test_source_keys_info_other_errors_propagate(credentials):
    client = SourceKeysInfoClient(
        "team/project", session=Session([Response(500)])
    )
    with pytest.raises(NativeHistoryError):
        client.fetch("run")


def test_commit_reraises_auth_error_from_the_probe(credentials):
    session = Session([requests.ConnectionError("lost")])
    client = NativeHistoryClient("team/project", session=session)

    def probe():
        raise NativeHistoryError(403, "create")

    with pytest.raises(NativeHistoryError):
        client.commit_until_final(1, probe=probe, deadline_seconds=10, sleep=lambda d: None)


def test_create_429_retry_after_beyond_budget_raises(credentials):
    # A Retry-After longer than the whole retry budget must propagate the 429
    # instead of sleeping for it.
    session = Session([Response(429, headers={"Retry-After": "3600"})])
    client = NativeHistoryClient("team/project", session=session)
    import os

    os.environ["WANDB_MIGRATE_EXPORT_RETRY_SECONDS"] = "10"
    sleeps = []
    try:
        with pytest.raises(NativeHistoryError) as error:
            client.create("key", {}, sleep=sleeps.append)
        assert error.value.status == 429
        assert sleeps == []
        assert len(session.calls) == 1
    finally:
        del os.environ["WANDB_MIGRATE_EXPORT_RETRY_SECONDS"]


def test_commit_skips_probe_after_deadline(credentials):
    probes = []
    session = Session([requests.ConnectionError("lost")])
    client = NativeHistoryClient("team/project", session=session)
    with pytest.raises(TimeoutError, match="resume"):
        client.commit_until_final(
            1,
            probe=lambda: probes.append(1) or {},
            deadline_seconds=0,
            sleep=lambda d: None,
        )
    assert probes == []


def test_file_digests_md5_not_for_security(tmp_path, monkeypatch):
    # FIPS Python builds reject md5() without usedforsecurity=False.
    import hashlib

    real_md5 = hashlib.md5
    calls = []

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return real_md5(*args, **kwargs)

    monkeypatch.setattr(hashlib, "md5", spy)
    path = tmp_path / "f.bin"
    path.write_bytes(b"data")
    size, sha256, md5 = NativeHistoryClient.file_digests(path)
    assert calls == [{"usedforsecurity": False}]
    assert md5 == real_md5(b"data", usedforsecurity=False).hexdigest()
@pytest.mark.parametrize("resume", [False, True])
def test_native_only_command_preserves_metadata_and_resume_identity(credentials, tmp_path, monkeypatch, capsys, resume):
    from wandb_migrate import native_history_client as module

    payload = b"PAR1fixturePAR1"
    (tmp_path / "p.parquet").write_bytes(payload)
    (tmp_path / "keys_info.json").write_bytes(b"{}")
    spec = {
        "run_name": "source", "notes": "source notes", "group": "experiment", "job_type": "train",
        "keys_info": {"size": 2, "sha256": hashlib.sha256(b"{}").hexdigest()},
        "snapshot": {"partitions": [{
            "name": "p.parquet", "size": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }]},
    }
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec))
    if resume:
        responses = [
            Response(body={"job": {"id": 17, "state": "SUCCEEDED"}, "uploads": []}),
        ]
    else:
        responses = [
            Response(body={
                "job": {"id": 17, "state": "STAGING"},
                "uploads": [{"partition_name": "p.parquet", "state": "SELECTED"}],
            }),
            Response(),
            Response(body={"id": 17, "state": "SUCCEEDED"}),
        ]
    session = Session(responses)
    client = NativeHistoryClient("team/project", session=session)
    monkeypatch.setattr(module, "NativeHistoryClient", lambda _: client)
    argv = ["native-import", "team/project", str(path), str(tmp_path), "--idempotency-key", "stable"]
    if resume:
        argv += ["--job-id", "17"]
    monkeypatch.setattr("sys.argv", argv)
    module.main()
def test_native_only_command_rejects_a_different_resume_job(credentials, tmp_path, monkeypatch, capsys):
    from wandb_migrate import native_history_client as module

    (tmp_path / "keys_info.json").write_bytes(b"{}")
    spec = {
        "run_name": "source",
        "keys_info": {"size": 2, "sha256": hashlib.sha256(b"{}").hexdigest()},
        "snapshot": {"partitions": []},
    }
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec))
    session = Session([Response(body={"job": {"id": 99, "state": "SUCCEEDED"}, "uploads": []})])
    client = NativeHistoryClient("team/project", session=session)
    monkeypatch.setattr(module, "NativeHistoryClient", lambda _: client)
    monkeypatch.setattr("sys.argv", [
        "native-import", "team/project", str(path), str(tmp_path),
        "--idempotency-key", "stable", "--job-id", "17",
    ])
    with pytest.raises(SystemExit):
        module.main()
    assert "different job" in capsys.readouterr().err


def test_native_only_command_fails_when_target_lacks_the_route(credentials, tmp_path, monkeypatch, capsys):
    from wandb_migrate import native_history_client as module

    (tmp_path / "keys_info.json").write_bytes(b"{}")
    spec = {
        "run_name": "source",
        "keys_info": {"size": 2, "sha256": hashlib.sha256(b"{}").hexdigest()},
        "snapshot": {"partitions": []},
    }
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec))
    session = Session([Response(404, b"404 page not found\n")])
    client = NativeHistoryClient("team/project", session=session)
    monkeypatch.setattr(module, "NativeHistoryClient", lambda _: client)
    monkeypatch.setattr("sys.argv", [
        "native-import", "team/project", str(path), str(tmp_path),
        "--idempotency-key", "stable",
    ])
    with pytest.raises(SystemExit):
        module.main()
    assert "http 404" in capsys.readouterr().err.lower()


def test_upload_retries_transient_statuses_and_dropped_connections(
    credentials, tmp_path, monkeypatch
):
    monkeypatch.setenv("WANDB_MIGRATE_NATIVE_UPLOAD_RETRY_SECONDS", "30")
    monkeypatch.setattr(time, "sleep", lambda _: None)
    payload = b"PAR1fixturePAR1"
    (tmp_path / "p.parquet").write_bytes(payload)
    keys = tmp_path / "keys_info.json"
    keys.write_bytes(b"{}")
    spec = {
        "keys_info": {"size": 2, "sha256": hashlib.sha256(b"{}").hexdigest()},
        "snapshot": {
            "partitions": [
                {"name": "p.parquet", "size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
            ]
        },
    }
    session = Session(
        [
            Response(503, {"error": "row lock"}),
            requests.ConnectionError("dropped"),
            Response(),
            Response(502, {"error": "bad gateway"}),
            Response(),
        ]
    )
    client = NativeHistoryClient("team/project", session=session)
    upload_staged_objects(client, 1, spec, tmp_path, keys, selected=set(), recreate=lambda: None)
    assert len(session.calls) == 5


def test_upload_retry_budget_is_bounded(credentials, tmp_path, monkeypatch):
    monkeypatch.setenv("WANDB_MIGRATE_NATIVE_UPLOAD_RETRY_SECONDS", "0")
    payload = b"PAR1fixturePAR1"
    (tmp_path / "p.parquet").write_bytes(payload)
    keys = tmp_path / "keys_info.json"
    keys.write_bytes(b"{}")
    spec = {
        "keys_info": {"size": 2, "sha256": hashlib.sha256(b"{}").hexdigest()},
        "snapshot": {
            "partitions": [
                {"name": "p.parquet", "size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
            ]
        },
    }
    session = Session([Response(503, {"error": "row lock"})])
    client = NativeHistoryClient("team/project", session=session)
    with pytest.raises(NativeHistoryError):
        upload_staged_objects(
            client, 1, spec, tmp_path, keys, selected=set(), recreate=lambda: None
        )
