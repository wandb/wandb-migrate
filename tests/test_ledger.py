from wandb_migrate.ledger import JsonlLedger
from wandb_migrate.models import LedgerEvent, LedgerStatus, ProductArea


def test_jsonl_ledger_round_trip(tmp_path) -> None:
    ledger = JsonlLedger(tmp_path)
    event = LedgerEvent(
        stage="export",
        area=ProductArea.RUNS,
        status=LedgerStatus.SUCCESS,
        source_id="source-run",
        target_id="bundle-run",
        message="exported run",
        payload={"rows": 12},
    )

    path = ledger.append(event)
    events = ledger.read(ProductArea.RUNS, LedgerStatus.SUCCESS)

    assert path == tmp_path / "ledgers" / "runs" / "success.jsonl"
    assert len(events) == 1
    assert events[0].source_id == "source-run"
    assert events[0].payload == {"rows": 12}


def test_jsonl_ledger_iter_all(tmp_path) -> None:
    ledger = JsonlLedger(tmp_path)
    ledger.append(
        LedgerEvent(
            stage="import",
            area=ProductArea.ARTIFACTS,
            status=LedgerStatus.ERROR,
            source_id="artifact:v0",
            error_type="UploadError",
        )
    )
    ledger.append(
        LedgerEvent(
            stage="import",
            area=ProductArea.RUNS,
            status=LedgerStatus.SKIP,
            source_id="run-1",
            message="already imported",
        )
    )

    events = list(ledger.iter_all())

    assert {event.status for event in events} == {LedgerStatus.ERROR, LedgerStatus.SKIP}
