from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from backend.schemas import OHLCVBar

IST = timezone(timedelta(hours=5, minutes=30))


@pytest.fixture
def cutoff() -> datetime:
    return datetime(2026, 1, 31, 15, 30, tzinfo=IST)


@pytest.fixture
def bars_21(cutoff: datetime) -> tuple[OHLCVBar, ...]:
    start = cutoff - timedelta(days=20)
    bars = []
    for index in range(21):
        close = 100.0 + index
        bars.append(
            OHLCVBar(
                symbol="RELIANCE",
                timestamp=start + timedelta(days=index),
                open=close - 0.5,
                high=close + 1.0,
                low=close - 1.0,
                close=close,
                volume=1_000.0 + 10.0 * index,
            )
        )
    return tuple(bars)
