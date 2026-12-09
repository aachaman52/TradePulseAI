from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math

import pytest
from pydantic import ValidationError

from backend.schemas import (
    CitedArticle,
    ForecastSnapshot,
    LockedPayload,
    NewsBundle,
    OHLCVBar,
    PipelineResponse,
    PipelineStatus,
)
from backend.market_engine import build_market_snapshot

IST = timezone(timedelta(hours=5, minutes=30))


def valid_bar(**changes: object) -> OHLCVBar:
    data = {
        "symbol": "TCS",
        "timestamp": datetime(2026, 1, 1, 15, 30, tzinfo=IST),
        "open": 100.0,
        "high": 105.0,
        "low": 95.0,
        "close": 102.0,
        "volume": 1000.0,
    }
    data.update(changes)
    return OHLCVBar(**data)


def test_accepts_ist_and_utc_timestamps() -> None:
    assert valid_bar().timestamp.utcoffset() == timedelta(hours=5, minutes=30)
    utc_bar = valid_bar(timestamp=datetime(2026, 1, 1, 10, tzinfo=timezone.utc))
    assert utc_bar.timestamp.utcoffset() == timedelta(0)


def test_rejects_naive_timestamp() -> None:
    with pytest.raises(ValidationError, match="timezone-aware"):
        valid_bar(timestamp=datetime(2026, 1, 1, 15, 30))


@pytest.mark.parametrize(
    "changes",
    [
        {"high": 99.0},
        {"high": 101.0, "close": 102.0},
        {"low": 101.0},
        {"low": 103.0, "close": 102.0},
        {"high": 90.0, "low": 95.0},
    ],
)
def test_rejects_invalid_ohlc_ranges(changes: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        valid_bar(**changes)


@pytest.mark.parametrize("field", ["open", "high", "low", "close", "volume"])
def test_rejects_negative_values(field: str) -> None:
    with pytest.raises(ValidationError):
        valid_bar(**{field: -1.0})


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_rejects_non_finite_values(value: float) -> None:
    with pytest.raises(ValidationError, match="finite"):
        valid_bar(close=value)


def test_contract_is_immutable() -> None:
    bar = valid_bar()
    with pytest.raises(ValidationError):
        bar.close = 200.0  # type: ignore[misc]


def test_locked_payload_round_trip(bars_21, cutoff) -> None:
    market = build_market_snapshot(bars_21, cutoff)
    article = CitedArticle(
        title="Verified report",
        source_name="Example News",
        canonical_url="https://example.com/report",
        published_at=cutoff - timedelta(hours=2),
        as_of=cutoff,
        entity_match_score=0.9,
        cited_span="A verified cited span.",
        sentiment_label="neutral",
    )
    news = NewsBundle(
        symbol="RELIANCE", as_of=cutoff, articles=(article,), verified_article_count=1, dispersion=0.2
    )
    forecast = ForecastSnapshot(
        symbol="RELIANCE",
        as_of=cutoff,
        predicted_return_pct=1.0,
        interval_80_low_pct=-1.0,
        interval_80_high_pct=3.0,
        interval_95_low_pct=-2.0,
        interval_95_high_pct=4.0,
        interval_95_width_pct=6.0,
        directional_probability=0.6,
        is_probability_calibrated=True,
        validation_brier_score=0.2,
        expected_calibration_error=0.04,
        calibration_artifact_id="iso-v1",
    )
    payload = LockedPayload(as_of=cutoff, market=market, news=news, forecast=forecast)
    restored = LockedPayload.model_validate_json(payload.model_dump_json())
    assert restored == payload


def test_pipeline_abstention_round_trip(cutoff) -> None:
    response = PipelineResponse(
        status=PipelineStatus.INSUFFICIENT_DATA,
        as_of=cutoff,
        reason_code="INSUFFICIENT_EVIDENCE",
    )
    restored = PipelineResponse.model_validate_json(response.model_dump_json())
    assert restored.status is PipelineStatus.INSUFFICIENT_DATA
    assert restored.reason_code == "INSUFFICIENT_EVIDENCE"


def test_abstention_suppresses_explanation(cutoff) -> None:
    with pytest.raises(ValidationError, match="suppress explanations"):
        PipelineResponse(
            status=PipelineStatus.INSUFFICIENT_DATA,
            as_of=cutoff,
            reason_code="STALE_MARKET_DATA",
            explanation="Unverified text",
        )


def test_rejects_uncalibrated_directional_probability(cutoff) -> None:
    with pytest.raises(ValidationError, match="active calibration"):
        ForecastSnapshot(
            symbol="TCS",
            as_of=cutoff,
            predicted_return_pct=0.0,
            interval_80_low_pct=-1.0,
            interval_80_high_pct=1.0,
            interval_95_low_pct=-2.0,
            interval_95_high_pct=2.0,
            interval_95_width_pct=4.0,
            directional_probability=0.5,
            is_probability_calibrated=False,
        )
