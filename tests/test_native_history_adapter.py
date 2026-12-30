import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

from wandb_migrate.native_history_adapter import (
    LEDGER_FILE,
    NativeResumeRequired,
    native_source_is_pinned,
    native_submission_info,
    reset_target_capabilities,
    try_native_import,
)
from wandb_migrate.native_history_client import (
    NativeHistoryClient,
    NativeHistoryError,
    NativeHistoryImportFailed,
    NativeImportUnavailable,
)


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    monkeypatch.setenv("WANDB_BASE_URL", "https://target.example.com")
    monkeypatch.setenv("WANDB_API_KEY", "test-secret")
    run_dir = tmp_path / "runs" / "source"
    native = run_dir / "native_history"
    native.mkdir(parents=True)
    data = b"PAR1fixturePAR1"
    (native / "part.parquet").write_bytes(data)
    keys_info = json.dumps({"keys": {"_step": {}}, "lastStep": 7}).encode()
    (native / "keys_info.json").write_bytes(keys_info)
    spec = {
        "run_name": "source",
        "state": "finished",
        "config": {},
        "summary": {"loss": 2},
        "tags": [],
        "keys_info": {
            "size": len(keys_info),
            "sha256": hashlib.sha256(keys_info).hexdigest(),
        },
        "snapshot": {
            "version": 1,
            "source_snapshot_id": "stable-source",
            "complete": True,
            "materialized": True,
            "rows": 1,
            "partitions": [
                {
                    "name": "part.parquet",
                    "size": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "md5": hashlib.md5(data).hexdigest(),
                    "rows": 1,
                    "min_step": 7,
                    "max_step": 7,
                }
            ],
        },
    }
    raw = json.dumps(spec).encode()
    (run_dir / "native_history_spec.json").write_bytes(raw)
    (run_dir / "bookkeeping_files_manifest.json").write_text(
        json.dumps({"downloaded": 0, "errors": 0, "files": []})
    )
    record = {
        "id": "source",
        "native_history_spec_digest": hashlib.sha256(raw).hexdigest(),
    }
    return tmp_path, run_dir, record


class Client:
    validate_partition = NativeHistoryClient.validate_partition
    validate_object = NativeHistoryClient.validate_object

    def __init__(
        self,
        bundle,
        *,
        unavailable=False,
        lose_create=False,
        state="STAGING",
        selected=(),
        final="SUCCEEDED",
        missing_artifact_once=False,
    ):
        self.bundle = bundle
        self.unavailable = unavailable
        self.lose_create = lose_create
        self.state = state
        self.selected = set(selected)
        self.final = final
        self.missing_artifact_once = missing_artifact_once
        self.calls = []

    def create(self, key, spec):
        self.calls.append("create")
        # Submission identity must already be present when network work begins.
        contents = (self.bundle / "target" / LEDGER_FILE).read_text()
        assert key in contents
        assert "test-secret" not in contents
        assert spec["keys_info"]["size"] > 0
        if self.unavailable:
            raise NativeImportUnavailable(404, "create", "no route")
        if self.lose_create:
            raise TimeoutError("response was lost")
        job = {"id": 17, "state": self.state}
        if self.state == "FAILED":
            job.update(error_code="invalid_snapshot", error_message="footer mismatch")
        return {
            "job": job,
            "uploads": [
                {"partition_name": name, "state": "SELECTED"} for name in self.selected
            ],
        }

    def _check_identity(self, job_id):
        assert (
            native_submission_info(self.bundle, "team/project", "source")[
                "native_history_job_id"
            ]
            == job_id
        )

    def upload(self, job_id, part, directory):
        self._check_identity(job_id)
        if self.missing_artifact_once:
            self.missing_artifact_once = False
            raise NativeHistoryError(409, "upload", "import has no history artifact yet")
        self.calls.append("upload")

    def upload_keys_info(self, job_id, keys_info, path):
        self._check_identity(job_id)
        assert path.name == "keys_info.json"
        self.calls.append("upload_keys_info")

    def commit_until_final(self, job_id, *, probe=None, deadline_seconds):
        self.calls.append("commit")
        if self.final == "FAILED":
            raise NativeHistoryImportFailed(job_id, "invalid_snapshot", "footer mismatch")
        if self.final == "TIMEOUT":
            raise TimeoutError("commit did not finish")
        return {"id": job_id, "state": "SUCCEEDED", "run_name": "source"}


def invoke(bundle, client):
    root, run_dir, record = bundle
    return try_native_import(
        root,
        run_dir,
        record,
        "team/project",
        "source",
        native_enabled=True,
        client_factory=lambda _: client,
        dest_run_exists=lambda *_: True,
    )


def _entry(root):
    (entry,) = json.loads((root / "target" / LEDGER_FILE).read_text())["imports"].values()
    return entry


def test_native_submit_persists_identity_before_create_and_upload(bundle):
    client = Client(bundle[0])
    assert invoke(bundle, client) == "source"
    assert client.calls == [
        "create",
        "upload_keys_info",
        "upload",
        "commit",
    ]
    assert native_submission_info(bundle[0], "team/project", "source") == {
        "history_import_path": "parquet",
        "history_import_reason": "keys_info_matches_footers",
        "native_history_job_id": 17,
        "native_history_state": "SUCCEEDED",
    }
    assert _entry(bundle[0])["idempotency_key"].startswith("dc-")


def test_native_create_sends_receipt_on_every_page(bundle):
    root, run_dir, record = bundle
    path = run_dir / "native_history_spec.json"
    raw = json.dumps({**json.loads(path.read_bytes()), "export_receipt": "v1.test.signature"}).encode()
    path.write_bytes(raw)
    record["native_history_spec_digest"] = hashlib.sha256(raw).hexdigest()

    class ReceiptClient(Client):
        def create(self, key, spec, *, export_receipt, page_token=None):
            assert export_receipt == "v1.test.signature"
            assert "export_receipt" not in spec
            response = super().create(key, spec)
            if page_token is None:
                response["next_page_token"] = "page2"
                response["uploads"] = []
            else:
                assert page_token == "page2"
            return response

    client = ReceiptClient(root)
    assert invoke(bundle, client) == "source"
    assert client.calls.count("create") == 2
    assert "v1.test.signature" not in (root / "target" / LEDGER_FILE).read_text()


def test_native_bookkeeping_upload_failure_resumes_without_recommitting(
    bundle, monkeypatch
):
    root, run_dir, _ = bundle
    bookkeeping_dir = run_dir / "bookkeeping_files"
    bookkeeping_dir.mkdir()
    path = bookkeeping_dir / "requirements.txt"
    path.write_bytes(b"numpy==1.0\n")
    (run_dir / "bookkeeping_files_manifest.json").write_text(
        json.dumps(
            {
                "downloaded": 1,
                "errors": 0,
                "files": [
                    {
                        "name": path.name,
                        "size": path.stat().st_size,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    }
                ],
            }
        )
    )
    uploads = []

    class DestinationRun:
        entity = "team"
        project = "project"
        id = "source"

        def upload_file(self, upload_path, root):
            uploads.append((upload_path, root))
            assert _entry(root_bundle)["state"] != "SUCCEEDED"
            if len(uploads) == 1:
                raise RuntimeError("HTTP 503: target is temporarily unavailable")

    root_bundle = root
    destination_run = DestinationRun()
    api = SimpleNamespace(
        run=lambda name: destination_run
        if name == "team/project/source"
        else pytest.fail(f"unexpected target run {name}"),
        client=SimpleNamespace(
            execute=lambda *args, **kwargs: {"markRunFilesUploaded": {"success": True}}
        ),
    )
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(Api=lambda: api))

    first = Client(root, state="STAGING")
    with pytest.raises(NativeResumeRequired):
        invoke(bundle, first)

    assert len(uploads) == 1
    assert first.calls[-1] == "commit"
    assert _entry(root)["state"] != "SUCCEEDED"

    resumed = Client(root, state="SUCCEEDED")
    assert invoke(bundle, resumed) == "source"

    assert resumed.calls == ["create"]
    assert len(uploads) == 2
    assert uploads[0] == (str(path), str(bookkeeping_dir))
    assert _entry(root)["state"] == "SUCCEEDED"


def test_native_bookkeeping_upload_retries_429(bundle, monkeypatch):
    from wandb_migrate import run_bookkeeping

    root, run_dir, _ = bundle
    bookkeeping_dir = run_dir / "bookkeeping_files"
    bookkeeping_dir.mkdir()
    path = bookkeeping_dir / "config.yaml"
    path.write_bytes(b"model: test\n")
    (run_dir / "bookkeeping_files_manifest.json").write_text(
        json.dumps(
            {
                "downloaded": 1,
                "errors": 0,
                "files": [
                    {
                        "name": path.name,
                        "size": path.stat().st_size,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    }
                ],
            }
        )
    )
    monkeypatch.setattr(run_bookkeeping.time, "sleep", lambda *_args: None)
    attempts = []

    class RateLimited(Exception):
        response = SimpleNamespace(status_code=429, headers={"Retry-After": "0"})

    class DestinationRun:
        entity = "team"
        project = "project"
        id = "source"

        def upload_file(self, upload_path, root):
            attempts.append(upload_path)
            if len(attempts) == 1:
                raise RateLimited("rate limited")

    api = SimpleNamespace(
        run=lambda _name: DestinationRun(),
        client=SimpleNamespace(
            execute=lambda *args, **kwargs: {"markRunFilesUploaded": {"success": True}}
        ),
    )
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(Api=lambda: api))

    assert invoke(bundle, Client(root, state="SUCCEEDED")) == "source"

    assert attempts == [str(path), str(path)]
    assert _entry(root)["state"] == "SUCCEEDED"


def test_lost_create_response_resumes_by_creating_again(bundle):
    lost = Client(bundle[0], lose_create=True)
    with pytest.raises(NativeResumeRequired) as exc:
        invoke(bundle, lost)
    assert exc.value.native_history_job_id is None
    reset_target_capabilities()
    resumed = Client(
        bundle[0], selected={"part.parquet", "keys_info.json"}
    )
    assert invoke(bundle, resumed) == "source"
    assert resumed.calls == ["create", "commit"]


def test_crashed_commit_resumes_by_committing_again(bundle):
    with pytest.raises(NativeResumeRequired):
        invoke(bundle, Client(bundle[0], final="TIMEOUT"))
    reset_target_capabilities()
    resumed = Client(bundle[0], state="PROCESSING")
    assert invoke(bundle, resumed) == "source"
    assert resumed.calls == ["create", "commit"]


def test_missing_history_artifact_on_upload_recreates_with_same_key(bundle):
    client = Client(bundle[0], missing_artifact_once=True)
    assert invoke(bundle, client) == "source"
    assert client.calls == [
        "create", "upload_keys_info", "create", "upload", "commit",
    ]


def test_permanent_commit_failure_is_reported_not_replayed(bundle):
    with pytest.raises(NativeResumeRequired) as exc:
        invoke(bundle, Client(bundle[0], final="FAILED"))
    assert exc.value.native_history_permanent_failure is True
    assert "delete the destination run and migrate it again" in str(exc.value)
    assert "invalid_snapshot" in str(exc.value)
    entry = _entry(bundle[0])
    assert entry["state"] == "FAILED"
    assert entry["error_code"] == "invalid_snapshot"
    # A rerun reads the job's state and reports the same error: no retry,
    # no SDK replay.
    again = Client(bundle[0], state="FAILED")
    with pytest.raises(NativeResumeRequired, match="failed permanently"):
        invoke(bundle, again)
    assert again.calls == ["create"]
    # A failed job pins nothing, so the run can be re-exported.
    assert not native_source_is_pinned(bundle[0], "source")


def test_unavailable_target_selects_sticky_whole_run_sdk_fallback(bundle):
    client = Client(bundle[0], unavailable=True)
    assert invoke(bundle, client) is None
    assert client.calls == ["create"]
    entry = _entry(bundle[0])
    assert entry["mode"] == "SDK"
    assert entry["reason"] == "target_unavailable"
    assert entry["category"] == "native_unavailable"
    # The rejected run leaves no pending native entry.
    assert "job_id" not in entry
    assert "idempotency_key" not in entry
    enabled = Client(bundle[0])
    assert invoke(bundle, enabled) is None
    assert enabled.calls == []


def test_limits_rejection_picks_sdk_for_that_run_only(bundle):
    class Limited(Client):
        def create(self, key, spec):
            self.calls.append("create")
            from wandb_migrate.native_history_client import NativeImportLimits

            raise NativeImportLimits(422, "create", "snapshot too large")

    client = Limited(bundle[0])
    assert invoke(bundle, client) is None
    assert client.calls == ["create"]
    entry = _entry(bundle[0])
    assert entry["mode"] == "SDK"
    assert entry["reason"] == "target_limits"
    assert "job_id" not in entry
    # The target is not marked unavailable: other runs still attempt native.
    from wandb_migrate import native_history_adapter as adapter

    assert not adapter._target_unavailable("team/project")


def test_rejected_create_never_downgrades_a_pending_native(bundle):
    with pytest.raises(NativeResumeRequired):
        invoke(bundle, Client(bundle[0], lose_create=True))
    reset_target_capabilities()
    with pytest.raises(NativeResumeRequired):
        invoke(bundle, Client(bundle[0], unavailable=True))
    assert _entry(bundle[0])["mode"] == "NATIVE"


def test_no_sdk_fallback_when_pending_native_files_change_or_disappear(bundle):
    with pytest.raises(NativeResumeRequired):
        invoke(bundle, Client(bundle[0], lose_create=True))
    (bundle[1] / "native_history_spec.json").unlink()
    with pytest.raises(NativeResumeRequired):
        invoke(bundle, Client(bundle[0], unavailable=True))


def test_bundle_digest_mismatch_fails_before_target_submission(bundle):
    (bundle[1] / "native_history_spec.json").write_text("{}")
    client = Client(bundle[0])
    with pytest.raises(ValueError, match="exported bundle"):
        invoke(bundle, client)
    assert client.calls == []
    assert not (bundle[0] / "target" / LEDGER_FILE).exists()


def test_changed_metadata_cannot_replace_existing_native_intent(bundle):
    with pytest.raises(NativeResumeRequired):
        invoke(bundle, Client(bundle[0], lose_create=True))
    path = bundle[1] / "native_history_spec.json"
    spec = json.loads(path.read_text())
    spec["summary"]["loss"] = 9
    raw = json.dumps(spec).encode()
    path.write_bytes(raw)
    bundle[2]["native_history_spec_digest"] = hashlib.sha256(raw).hexdigest()
    with pytest.raises(NativeResumeRequired):
        invoke(bundle, Client(bundle[0]))


@pytest.mark.parametrize("permanent", [False, True])
def test_importer_keeps_native_resume_identity_without_sdk_repair(bundle, monkeypatch, permanent):
    from wandb_migrate import runs
    from wandb_migrate.models import CloneSpec, ProjectRef

    root, run_dir, record = bundle
    spec = CloneSpec.default(
        source=ProjectRef.parse("source/project"),
        target=ProjectRef.parse("team/project"),
    )
    (root / "clone_spec.json").write_text(spec.model_dump_json())
    record.update(
        {
            "bundle_path": "runs/source",
            "history_rows": 1,
            "history_digest": "test",
            "metadata_digest": "test",
            "state": "finished",
        }
    )
    (root / "runs" / "index.jsonl").write_text(json.dumps(record) + "\n")
    (run_dir / "metadata.json").write_text(
        json.dumps(
            {
                "id": "source",
                "state": "finished",
                "config": {},
                "summary": {},
                "tags": [],
            }
        )
    )
    (run_dir / "history.jsonl").write_text('{"_step":7,"loss":2}\n')

    def pending(*args, **kwargs):
        if permanent:
            raise NativeResumeRequired("source", 17, "FAILED", detail="invalid_snapshot: x")
        raise NativeResumeRequired("source", 17)

    monkeypatch.setattr(runs, "_import_run", pending)
    importer = runs.RunBundleImporter()
    importer.import_bundle(bundle_root=root, apply=True)
    # A permanent failure's fix is to delete the run and migrate it again.
    assert importer.errors[0]["destructive_repair_required"] is permanent
    assert importer.errors[0]["native_history_resume_required"] is True
    mapping = json.loads((root / "target" / "mapping.json").read_text())["runs"][
        "source"
    ]
    assert mapping["target_id"] == "source"
    assert mapping["native_history_job_id"] == 17
    assert mapping["native_history_resume_required"] is True


def test_export_rerun_reuses_and_preserves_pinned_native_snapshot(bundle):
    from types import SimpleNamespace
    from wandb_migrate import runs

    root, run_dir, record = bundle
    record.update(
        {
            "bundle_path": "runs/source",
            "history_rows": 1,
            "history_digest": "test",
            "metadata_digest": "test",
            "state": "finished",
        }
    )
    (root / "runs" / "index.jsonl").write_text(json.dumps(record) + "\n")
    with pytest.raises(NativeResumeRequired):
        invoke(bundle, Client(root, lose_create=True))
    source = SimpleNamespace(id="source")
    assert runs._export_run(source, root, runs.RunExportOptions()) == record
    runs._discard_partial_run_dir(root, "source")
    assert (run_dir / "native_history_spec.json").exists()
    assert (run_dir / "native_history" / "part.parquet").exists()


def test_cancelled_native_job_reports_reserved_identity(bundle):
    with pytest.raises(NativeResumeRequired):
        invoke(bundle, Client(bundle[0], lose_create=True))
    with pytest.raises(NativeResumeRequired, match="fresh destination"):
        invoke(bundle, Client(bundle[0], state="CANCELLED"))
    assert (
        native_submission_info(bundle[0], "team/project", "source")[
            "native_history_state"
        ]
        == "CANCELLED"
    )


def test_sdk_selection_without_sidecar_records_reason_and_makes_no_request(bundle):
    root, run_dir, record = bundle
    (run_dir / "native_history_spec.json").unlink()
    record["native_history_eligibility"] = {"reason": "branch_point_reported"}
    client = Client(root)
    assert invoke(bundle, client) is None
    assert client.calls == []
    entry = next(
        iter(
            json.loads((root / "target/native_history_imports.json").read_text())[
                "imports"
            ].values()
        )
    )
    assert entry["mode"] == "SDK"
    assert entry["reason"] == "branch_point_reported"
    assert entry["category"] == "fork_or_rewind"
    assert invoke(bundle, client) is None
    assert client.calls == []


def _unreachable_client(_project):
    raise AssertionError("SDK mode must not contact the native import API")


def test_sdk_mode_records_sdk_without_contacting_the_target(bundle):
    root, run_dir, record = bundle
    assert (
        try_native_import(
            root, run_dir, record, "team/project", "source",
            client_factory=_unreachable_client,
        )
        is None
    )
    entry = json.loads((root / "target" / LEDGER_FILE).read_text())["imports"]
    (stored,) = entry.values()
    assert stored["mode"] == "SDK"
    assert stored["reason"] == "sdk_selected"


def test_sdk_mode_refuses_a_pending_native_submission(bundle):
    lost = Client(bundle[0], lose_create=True)
    with pytest.raises(NativeResumeRequired):
        invoke(bundle, lost)
    root, run_dir, record = bundle
    before = (root / "target" / LEDGER_FILE).read_text()
    with pytest.raises(NativeResumeRequired) as exc:
        try_native_import(
            root, run_dir, record, "team/project", "source",
            client_factory=_unreachable_client,
        )
    assert "--history-import parquet" in str(exc.value)
    assert (root / "target" / LEDGER_FILE).read_text() == before


def test_unavailable_target_replays_a_staged_run_from_its_parquet(bundle, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from wandb_migrate import runs

    root, run_dir, record = bundle
    part = run_dir / "native_history" / "part.parquet"
    pq.write_table(pa.Table.from_pylist([{"_step": 7.0, "loss": 2.0}]), part)
    record.update(
        bundle_path="runs/source",
        history_materialization={"source": "native_history", "include_internal_keys": False},
    )
    assert not (run_dir / "history.jsonl").exists()
    path = runs.ensure_history_jsonl(root, record)
    assert json.loads(path.read_text()) == {"_step": 7, "loss": 2}


# -- error-path coverage -----------------------------------------------------------


def test_submission_info_reports_sdk_choice(bundle):
    client = Client(bundle[0], unavailable=True)
    assert invoke(bundle, client) is None
    assert native_submission_info(bundle[0], "team/project", "source") == {
        "history_import_path": "relog",
        "history_import_reason": "target_unavailable",
    }
    assert native_submission_info(bundle[0], "team/project", "other-run") == {}


def test_unavailable_mark_is_sticky_per_target(bundle):
    from wandb_migrate import native_history_adapter as adapter

    adapter._mark_target_unavailable("team/project")
    assert adapter._target_unavailable("team/project")
    assert not adapter._target_unavailable("team/other")
    adapter.reset_target_capabilities()
    assert not adapter._target_unavailable("team/project")


def test_sdk_choice_never_overrides_a_native_intent(bundle):
    from wandb_migrate import native_history_adapter as adapter

    root, run_dir, record = bundle
    ledger = root / "target" / LEDGER_FILE
    identity = adapter._identity("team/project", "source")

    def inject(current):
        current.setdefault("imports", {})[identity] = {
            "mode": "NATIVE",
            "state": "INTENT",
            "job_id": 5,
        }
        return current

    adapter._update_ledger(ledger, inject)
    with pytest.raises(NativeResumeRequired) as exc:
        adapter._choose_sdk(
            ledger, identity, record, "team/project", "source", "sdk_selected"
        )
    assert exc.value.native_history_job_id == 5


def test_symlinked_sidecar_is_rejected(bundle):
    root, run_dir, record = bundle
    sidecar = run_dir / "native_history_spec.json"
    outside = root / "outside.json"
    sidecar.rename(outside)
    sidecar.symlink_to(outside)
    client = Client(root)
    with pytest.raises(ValueError, match="regular bundle file"):
        invoke(bundle, client)
    assert client.calls == []


def test_oversized_sidecar_is_rejected(bundle):
    root, run_dir, record = bundle
    sidecar = run_dir / "native_history_spec.json"
    sidecar.write_bytes(b" " * (2 * 1024 * 1024 + 1))
    record["native_history_spec_digest"] = hashlib.sha256(sidecar.read_bytes()).hexdigest()
    client = Client(root)
    with pytest.raises(ValueError, match="exported bundle"):
        invoke(bundle, client)
    assert client.calls == []


def test_resumed_submission_must_present_the_same_spec(bundle):
    with pytest.raises(NativeResumeRequired):
        invoke(bundle, Client(bundle[0], lose_create=True))
    # A re-export that changes the staged spec must not steal the intent.
    spec_path = bundle[1] / "native_history_spec.json"
    spec = json.loads(spec_path.read_text())
    spec["summary"]["loss"] = 42
    raw = json.dumps(spec).encode()
    spec_path.write_bytes(raw)
    bundle[2]["native_history_spec_digest"] = hashlib.sha256(raw).hexdigest()
    with pytest.raises(NativeResumeRequired):
        invoke(bundle, Client(bundle[0]))


def test_create_must_return_a_positive_integer_job_id(bundle):
    class BadCreate(Client):
        def create(self, key, spec):
            self.calls.append("create")
            return {"id": "not-an-int", "state": "STAGING"}

    # Intent is already persisted, so the error resumes as a native submission.
    with pytest.raises(NativeResumeRequired):
        invoke(bundle, BadCreate(bundle[0]))


def test_recreate_must_keep_the_same_job_identity(bundle):
    class FlakyUpload(Client):
        def upload(self, job_id, part, directory):
            if "recreate" not in self.calls:
                self.calls.append("recreate")
                raise NativeHistoryError(409, "upload", "import has no history artifact yet")
            self.calls.append("upload")

        def create(self, key, spec):
            self.calls.append("create")
            return {"id": 17 + len([c for c in self.calls if c == "create"]), "state": "STAGING"}

    with pytest.raises(NativeResumeRequired):
        invoke(bundle, FlakyUpload(bundle[0]))


def test_commit_must_confirm_the_same_destination(bundle):
    class ForeignCommit(Client):
        def commit_until_final(self, job_id, *, probe=None, deadline_seconds):
            self.calls.append("commit")
            return {"id": job_id, "state": "SUCCEEDED", "run_name": "someone-else"}

    with pytest.raises(NativeResumeRequired):
        invoke(bundle, ForeignCommit(bundle[0]))


def test_create_405_selects_sticky_whole_run_sdk_fallback(bundle):
    class MethodGone(Client):
        def create(self, key, spec):
            raise NativeHistoryError(405, "create", "method not allowed")

    client = MethodGone(bundle[0])
    assert invoke(bundle, client) is None
    entry = _entry(bundle[0])
    assert entry["mode"] == "SDK"
    assert entry["reason"] == "target_unavailable"
    # Sticky for the migration: a later run makes no request.
    enabled = Client(bundle[0])
    assert invoke(bundle, enabled) is None
    assert enabled.calls == []


@pytest.mark.parametrize(
    ("status", "code"),
    [(409, "artifact_ids_taken"), (409, "destination_run_exists"),
     (400, "invalid_request"), (413, "invalid_request")],
)
def test_create_coded_rejection_falls_back_to_sdk_for_that_run_only(bundle, status, code):
    class Rejected(Client):
        def create(self, key, spec):
            raise NativeHistoryError(
                status, "create", "rejected", structured=True, error_code=code
            )

    client = Rejected(bundle[0])
    assert invoke(bundle, client) is None
    entry = _entry(bundle[0])
    assert entry["mode"] == "SDK"
    assert entry["reason"] == "target_rejected"
    assert str(status) in entry["reason_detail"]
    assert "job_id" not in entry
    from wandb_migrate import native_history_adapter as adapter

    assert not adapter._target_unavailable("team/project")


@pytest.mark.parametrize("status", [400, 409, 413])
def test_create_uncoded_rejection_keeps_native_intent(bundle, status):
    class Uncoded(Client):
        def create(self, key, spec):
            raise NativeHistoryError(status, "create", "staging failed", structured=True)

    with pytest.raises(NativeResumeRequired, match="--replace-existing-runs --yes") as exc:
        invoke(bundle, Uncoded(bundle[0]))
    assert exc.value.http_status == status
    assert _entry(bundle[0])["mode"] == "NATIVE"
    assert invoke(bundle, Client(bundle[0])) == "source"


@pytest.mark.parametrize("later_page_failure", [TimeoutError("lost"), NativeHistoryError(
    409, "create", "rejected", structured=True, error_code="artifact_ids_taken"
)])
def test_create_lost_or_rejected_continuation_resumes_natively(bundle, later_page_failure):
    class Paged(Client):
        def __init__(self, root):
            super().__init__(root)
            self.keys = []

        def create(self, key, spec, *, page_token=None):
            self.keys.append((key, page_token))
            page = super().create(key, spec)
            if page_token is None:
                page["uploads"] = [{"partition_name": "keys_info.json", "state": "SELECTED"}]
                page["next_page_token"] = "17:next"
            else:
                assert page_token == "17:next"
                self._check_identity(17)
                if len(self.keys) == 2:
                    raise later_page_failure
                page["uploads"] = [{"partition_name": "part.parquet", "state": "SELECTED"}]
            return page

    client = Paged(bundle[0])
    with pytest.raises(NativeResumeRequired) as exc:
        invoke(bundle, client)
    assert exc.value.native_history_job_id == 17
    assert _entry(bundle[0])["mode"] == "NATIVE"
    assert client.calls == ["create", "create"]
    assert invoke(bundle, client) == "source"
    key = _entry(bundle[0])["idempotency_key"]
    assert client.keys == [(key, None), (key, "17:next")] * 2
    assert client.calls == ["create"] * 4 + ["commit"]


def test_create_resume_uploads_only_the_fifty_missing_files(bundle):
    root, run, record = bundle
    path = run / "native_history_spec.json"
    spec = json.loads(path.read_text())
    partition = spec["snapshot"]["partitions"][0]
    source = (run / "native_history" / partition["name"]).read_bytes()
    names = [f"p-{i:04d}.parquet" for i in range(999)]
    for name in names:
        (run / "native_history" / name).write_bytes(source)
    spec["snapshot"]["partitions"] = [{**partition, "name": name} for name in names]
    raw = json.dumps(spec).encode()
    path.write_bytes(raw)
    record["native_history_spec_digest"] = hashlib.sha256(raw).hexdigest()
    completed = ["keys_info.json", *names[:949]]

    class Paged(Client):
        def __init__(self):
            super().__init__(root)
            self.offsets = []
            self.uploaded = []

        def create(self, key, spec, *, page_token=None):
            page = super().create(key, spec)
            offset = int(page_token) if page_token is not None else 0
            self.offsets.append(offset)
            page["uploads"] = [
                {"partition_name": name, "state": "SELECTED"}
                for name in completed[offset:offset + 100]
            ]
            if offset + 100 < len(completed):
                page["next_page_token"] = str(offset + 100)
            return page

        def upload(self, job_id, part, directory):
            assert self.offsets == list(range(0, 950, 100))
            super().upload(job_id, part, directory)
            self.uploaded.append(part["name"])

    client = Paged()
    assert invoke(bundle, client) == "source"
    assert client.uploaded == names[949:]
    assert client.calls == ["create"] * 10 + ["upload"] * 50 + ["commit"]


def test_create_non_json_success_keeps_native_intent(bundle):
    # A malformed success is ambiguous: the job may already exist. The intent
    # must stay pending — writing SDK replay would race a reserved run.
    class Garbled(Client):
        def create(self, key, spec):
            raise NativeHistoryError(200, "create", "response body is not JSON")

    with pytest.raises(NativeResumeRequired):
        invoke(bundle, Garbled(bundle[0]))
    assert _entry(bundle[0])["mode"] == "NATIVE"


def test_create_unstructured_gateway_error_keeps_native_intent(bundle):
    class Gateway(Client):
        def create(self, key, spec):
            raise NativeHistoryError(504, "create", "<html>gateway timeout</html>")

    with pytest.raises(NativeResumeRequired):
        invoke(bundle, Gateway(bundle[0]))
    assert _entry(bundle[0])["mode"] == "NATIVE"


def test_replayed_succeeded_job_rechecks_missing_destination(bundle):
    from wandb_migrate.native_history_adapter import NativeDestinationMissing

    class Replayed(Client):
        def create(self, key, spec):
            self.calls.append("create")
            return {"job": {"id": 17, "state": "SUCCEEDED"}, "uploads": []}

    root, run_dir, record = bundle
    client = Replayed(root)

    def invoke_missing():
        return try_native_import(
            root, run_dir, record, "team/project", "source",
            native_enabled=True,
            client_factory=lambda _: client,
            dest_run_exists=lambda *_: False,
        )

    with pytest.raises(NativeDestinationMissing):
        invoke_missing()
    # The replayed SUCCEEDED must not persist: the next attempt checks again.
    with pytest.raises(NativeDestinationMissing):
        invoke_missing()
    assert client.calls == ["create", "create"]


def test_rejected_create_never_falls_back_once_pending(bundle):
    class Rejected(Client):
        def create(self, key, spec):
            if self.calls:
                raise NativeHistoryError(409, "create", "conflict", structured=True)
            self.calls.append("create")
            raise NativeHistoryError(503, "create", "unavailable", structured=True)

    client = Rejected(bundle[0])
    # First create fails mid-flight but the intent is persisted as pending.
    import pytest as _pytest

    with _pytest.raises(NativeResumeRequired):
        invoke(bundle, client)
    # A 409 on the resumed create must not downgrade the pending submission.
    client2 = Rejected(bundle[0])
    client2.calls.append("create")
    with _pytest.raises(NativeResumeRequired):
        invoke(bundle, client2)
    # The pending entry stays pending native.
    assert _entry(bundle[0])["mode"] == "NATIVE"
    # The pending entry stays pending native.
    assert _entry(bundle[0])["mode"] == "NATIVE"


def test_replayed_succeeded_checks_the_destination_run(bundle, monkeypatch):
    import wandb_migrate.native_history_adapter as adapter

    client = Client(bundle[0], state="SUCCEEDED")
    root, run_dir, record = bundle
    with pytest.raises(
        adapter.NativeDestinationMissing, match="replace-existing-runs"
    ):
        try_native_import(
            root,
            run_dir,
            record,
            "team/project",
            "source",
            native_enabled=True,
            client_factory=lambda _: client,
            dest_run_exists=lambda *_: False,
        )
    assert "deleted after the import" in _entry(root)["error_message"]


def test_resume_error_carries_status_and_records_ledger(bundle):
    class Flaky(Client):
        def create(self, key, spec):
            if not self.calls:
                self.calls.append("create")
                raise TimeoutError("lost")
            raise NativeHistoryError(
                503, "create", "service unavailable", error_code="unavailable"
            )

    with pytest.raises(NativeResumeRequired):
        invoke(bundle, Flaky(bundle[0]))
    flaky = Flaky(bundle[0])
    flaky.calls.append("create")
    with pytest.raises(NativeResumeRequired) as error:
        invoke(bundle, flaky)
    assert error.value.http_status == 503
    assert error.value.error_code == "unavailable"
    assert "503" in str(error.value)
    assert "503" in _entry(bundle[0])["error_message"]


def test_metadata_fields_submit_through_create(bundle):
    root, run_dir, record = bundle
    path = run_dir / "native_history_spec.json"
    spec = json.loads(path.read_text())
    spec["notes"] = "source notes"
    spec["group"] = "experiment-group"
    raw = json.dumps(spec).encode()
    path.write_bytes(raw)
    record["native_history_spec_digest"] = hashlib.sha256(raw).hexdigest()

    class MetadataClient(Client):
        def create(self, key, payload):
            assert payload["notes"] == "source notes"
            return super().create(key, payload)

    assert invoke(bundle, MetadataClient(root)) == "source"


def test_pending_metadata_import_resumes_by_creating_again(bundle):
    root, run_dir, record = bundle
    path = run_dir / "native_history_spec.json"
    spec = json.loads(path.read_text())
    spec["notes"] = "source notes"
    raw = json.dumps(spec).encode()
    path.write_bytes(raw)
    record["native_history_spec_digest"] = hashlib.sha256(raw).hexdigest()

    with pytest.raises(NativeResumeRequired):
        invoke(bundle, Client(root, lose_create=True))
    reset_target_capabilities()
    client = Client(root)
    assert invoke(bundle, client) == "source"


def test_succeeded_import_reuploads_reexported_bookkeeping(bundle, monkeypatch):
    # A re-export staged to repair a failed bookkeeping upload must still reach
    # the target even though the ledger entry is already SUCCEEDED.
    root, run_dir, record = bundle
    ledger = root / "target" / LEDGER_FILE
    ledger.parent.mkdir(parents=True, exist_ok=True)
    identity = hashlib.sha256(
        json.dumps(
            ["https://target.example.com", "team/project", "source"],
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    ledger.write_text(
        json.dumps(
            {
                "imports": {
                    identity: {
                        "mode": "NATIVE",
                        "state": "SUCCEEDED",
                        "job_id": 1,
                        "spec_sha256": "x",
                        "idempotency_key": "dc-" + identity,
                        "target_project": "team/project",
                        "target_run_id": "source",
                        "source_id": "source",
                    }
                }
            }
        )
    )
    bookkeeping_dir = run_dir / "bookkeeping_files"
    bookkeeping_dir.mkdir()
    path = bookkeeping_dir / "config.yaml"
    path.write_bytes(b"model: test\n")
    (run_dir / "bookkeeping_files_manifest.json").write_text(
        json.dumps(
            {
                "downloaded": 1,
                "errors": 0,
                "files": [
                    {
                        "name": "config.yaml",
                        "size": path.stat().st_size,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    }
                ],
            }
        )
    )
    uploads = []

    class DestinationRun:
        entity = "team"
        project = "project"
        id = "source"

        def upload_file(self, upload_path, root):
            uploads.append(upload_path)

    api = SimpleNamespace(
        run=lambda _name: DestinationRun(),
        client=SimpleNamespace(
            execute=lambda *args, **kwargs: {"markRunFilesUploaded": {"success": True}}
        ),
    )
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(Api=lambda: api))

    class NoCreate:
        def create(self, *a, **k):
            raise AssertionError("a succeeded entry must not create or commit")

    assert invoke(bundle, NoCreate()) == "source"
    assert uploads == [str(path)]
