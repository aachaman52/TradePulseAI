"""Immutable typed contracts shared across the TradePulse AI backend."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
import math
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator, model_validator


class FrozenModel(BaseModel):
    """Base contract that rejects mutation and unknown fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class PipelineStatus(str, Enum):
    OK = "OK"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


def _aware(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware")
    return value


def _finite(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("numeric value must be finite")
    return value


class OHLCVBar(FrozenModel):
    symbol: str = Field(min_length=1)
    timestamp: datetime
    open: float = Field(ge=0)
    high: float = Field(ge=0)
    low: float = Field(ge=0)
    close: float = Field(ge=0)
    volume: float = Field(ge=0)
    corporate_action_adjusted: bool = False

    _validate_timestamp = field_validator("timestamp")(_aware)
    _validate_numbers = field_validator("open", "high", "low", "close", "volume")(_finite)

    @model_validator(mode="after")
    def validate_ohlc_range(self) -> "OHLCVBar":
        if self.high < max(self.open, self.close, self.low):
            raise ValueError("high must be greater than or equal to open, close, and low")
        if self.low > min(self.open, self.close, self.high):
            raise ValueError("low must be less than or equal to open, close, and high")
        return self


class MarketSnapshot(FrozenModel):
    symbol: str = Field(min_length=1)
    query_cutoff: datetime
    first_bar_timestamp: datetime
    latest_bar_timestamp: datetime
    bars_count: int = Field(ge=21)
    feed_age_hours: float = Field(ge=0)
    latest_close: float = Field(gt=0)
    return_1d_pct: float
    return_5d_pct: float
    return_20d_pct: float
    sma_5: float
    sma_20: float
    rsi_14: float = Field(ge=0, le=100)
    annualized_volatility_20d_pct: float = Field(ge=0)
    volume_ratio_20d: float = Field(ge=0)

    _validate_timestamps = field_validator(
        "query_cutoff", "first_bar_timestamp", "latest_bar_timestamp"
    )(_aware)
    _validate_numbers = field_validator(
        "feed_age_hours",
        "latest_close",
        "return_1d_pct",
        "return_5d_pct",
        "return_20d_pct",
        "sma_5",
        "sma_20",
        "rsi_14",
        "annualized_volatility_20d_pct",
        "volume_ratio_20d",
    )(_finite)


class CitedArticle(FrozenModel):
    title: str = Field(min_length=1)
    source_name: str = Field(min_length=1)
    canonical_url: HttpUrl
    published_at: datetime
    as_of: datetime
    entity_match_score: float = Field(ge=0, le=1)
    cited_span: str = Field(min_length=1)
    sentiment_label: str = Field(min_length=1)

    _validate_timestamps = field_validator("published_at", "as_of")(_aware)
    _validate_score = field_validator("entity_match_score")(_finite)


class NewsBundle(FrozenModel):
    symbol: str = Field(min_length=1)
    as_of: datetime
    articles: tuple[CitedArticle, ...] = ()
    verified_article_count: int = Field(ge=0)
    dispersion: float = Field(ge=0)

    _validate_timestamp = field_validator("as_of")(_aware)
    _validate_dispersion = field_validator("dispersion")(_finite)

    @model_validator(mode="after")
    def validate_count(self) -> "NewsBundle":
        if self.verified_article_count != len(self.articles):
            raise ValueError("verified_article_count must equal the number of articles")
        return self


class ForecastSnapshot(FrozenModel):
    symbol: str = Field(min_length=1)
    as_of: datetime
    horizon_trading_days: int = Field(default=5, ge=1)
    predicted_return_pct: float
    interval_80_low_pct: float
    interval_80_high_pct: float
    interval_95_low_pct: float
    interval_95_high_pct: float
    interval_95_width_pct: float = Field(ge=0)
    directional_probability: float | None = Field(default=None, ge=0, le=1)
    is_probability_calibrated: bool
    validation_brier_score: float | None = Field(default=None, ge=0, le=1)
    expected_calibration_error: float | None = Field(default=None, ge=0, le=1)
    calibration_artifact_id: str | None = None

    _validate_timestamp = field_validator("as_of")(_aware)
    _validate_numbers = field_validator(
        "predicted_return_pct",
        "interval_80_low_pct",
        "interval_80_high_pct",
        "interval_95_low_pct",
        "interval_95_high_pct",
        "interval_95_width_pct",
        "directional_probability",
        "validation_brier_score",
        "expected_calibration_error",
    )(_finite)

    @model_validator(mode="after")
    def validate_intervals_and_calibration(self) -> "ForecastSnapshot":
        if self.interval_80_low_pct > self.interval_80_high_pct:
            raise ValueError("80% interval bounds are reversed")
        if self.interval_95_low_pct > self.interval_95_high_pct:
            raise ValueError("95% interval bounds are reversed")
        measured_width = self.interval_95_high_pct - self.interval_95_low_pct
        if not math.isclose(self.interval_95_width_pct, measured_width, abs_tol=1e-12):
            raise ValueError("interval_95_width_pct does not match its bounds")
        if self.directional_probability is not None and not self.is_probability_calibrated:
            raise ValueError("directional probability requires active calibration")
        if self.is_probability_calibrated and (
            self.validation_brier_score is None
            or self.expected_calibration_error is None
            or not self.calibration_artifact_id
        ):
            raise ValueError("calibrated probability requires calibration metadata")
        return self


class LockedPayload(FrozenModel):
    as_of: datetime
    market: MarketSnapshot
    news: NewsBundle
    forecast: ForecastSnapshot

    _validate_timestamp = field_validator("as_of")(_aware)


class ValidationReport(FrozenModel):
    as_of: datetime
    passed: bool
    checks: dict[str, bool]
    reason_code: str | None = None
    warnings: tuple[str, ...] = ()
    offending_tokens: tuple[str, ...] = ()

    _validate_timestamp = field_validator("as_of")(_aware)


class PipelineResponse(FrozenModel):
    status: PipelineStatus
    as_of: datetime
    payload: LockedPayload | None = None
    validation: ValidationReport | None = None
    explanation: str | None = None
    reason_code: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    _validate_timestamp = field_validator("as_of")(_aware)

    @model_validator(mode="after")
    def validate_status_shape(self) -> "PipelineResponse":
        if self.status is PipelineStatus.INSUFFICIENT_DATA and not self.reason_code:
            raise ValueError("INSUFFICIENT_DATA requires a reason_code")
        if self.status is PipelineStatus.INSUFFICIENT_DATA and self.explanation is not None:
            raise ValueError("abstention responses must suppress explanations")
        return self
