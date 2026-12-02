from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def instant_sleep() -> None:
    """Real sleeps here: the live suite waits on a real server.

    Overrides the suite-wide no-op ``time.sleep`` fixture of the same name.
    """
