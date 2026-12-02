from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from wandb_migrate.models import LedgerEvent, LedgerStatus, ProductArea
from wandb_migrate.redaction import scrub_secrets


class JsonlLedger:
    def __init__(self, root: Path) -> None:
        self.root = root

    def append(self, event: LedgerEvent) -> Path:
        path = self.path_for(event.area, event.status)
        path.parent.mkdir(parents=True, exist_ok=True)
        # One write() call per event: concurrent partition passes append to the
        # same ledger files, and a single append-mode write keeps each line
        # contiguous where two separate writes could interleave.
        #
        # Error events carry str(exc) as their message, which can embed a
        # presigned object-store URL. Scrubbing here rather than at each of the
        # ten call sites means no future one can forget.
        payload = event.model_dump(mode="json")
        payload["message"] = scrub_secrets(payload.get("message") or "")
        line = json.dumps(payload, sort_keys=True) + "\n"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line)
        return path

    def read(self, area: ProductArea, status: LedgerStatus) -> list[LedgerEvent]:
        path = self.path_for(area, status)
        if not path.exists():
            return []
        events = []
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    events.append(LedgerEvent.model_validate_json(line))
        return events

    def iter_all(self) -> Iterable[LedgerEvent]:
        for path in sorted((self.root / "ledgers").glob("*/*.jsonl")):
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if line:
                        yield LedgerEvent.model_validate_json(line)

    def path_for(self, area: ProductArea, status: LedgerStatus) -> Path:
        return self.root / "ledgers" / area.value / f"{status.value}.jsonl"
