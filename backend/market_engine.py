"""Deterministic market calculations with no I/O or model dependencies."""

from __future__ import annotations

from datetime import datetime
import math
from statistics import fmean, stdev
from typing import Sequence

from backend.schemas import MarketSnapshot, OHLCVBar


MINIMUM_COMPLETE_BARS = 21


class InsufficientHistoryError(ValueError):
    """Raised when a complete snapshot cannot be calculated."""


class MarketDataError(ValueError):
    """Raised when supplied market data violates a deterministic domain rule."""


def _require_aware(value: datetime, name: str) -> None:
    if value.tzinfo is None or value.utcoffset() is None:
        raise MarketDataError(f"{name} must be timezone-aware")


def _require_count(values: Sequence[float], required: int, calculation: str) -> None:
    if len(values) < required:
        raise InsufficientHistoryError(
            f"{calculation} requires at least {required} observations; received {len(values)}"
        )


def percentage_return(closes: Sequence[float], horizon: int) -> float:
    if horizon < 1:
        raise MarketDataError("return horizon must be positive")
    _require_count(closes, horizon + 1, f"{horizon}-day return")
    denominator = closes[-(horizon + 1)]
    if denominator <= 0 or closes[-1] <= 0:
        raise MarketDataError("percentage returns require positive closing prices")
    return (closes[-1] / denominator - 1.0) * 100.0


def simple_moving_average(closes: Sequence[float], window: int) -> float:
    if window < 1:
        raise MarketDataError("moving-average window must be positive")
    _require_count(closes, window, f"SMA-{window}")
    return fmean(closes[-window:])


def wilder_rsi(closes: Sequence[float], period: int = 14) -> float:
    if period < 1:
        raise MarketDataError("RSI period must be positive")
    _require_count(closes, period + 1, f"RSI-{period}")
    changes = [current - previous for previous, current in zip(closes, closes[1:])]
    gains = [max(change, 0.0) for change in changes]
    losses = [max(-change, 0.0) for change in changes]
    average_gain = fmean(gains[:period])
    average_loss = fmean(losses[:period])
    for gain, loss in zip(gains[period:], losses[period:]):
        average_gain = ((period - 1) * average_gain + gain) / period
        average_loss = ((period - 1) * average_loss + loss) / period
    if average_gain == 0 and average_loss == 0:
        return 50.0
    if average_loss == 0:
        return 100.0
    if average_gain == 0:
        return 0.0
    relative_strength = average_gain / average_loss
    return 100.0 - (100.0 / (1.0 + relative_strength))


def annualized_log_volatility(closes: Sequence[float], window: int = 20) -> float:
    _require_count(closes, window + 1, f"{window}-day annualized volatility")
    selected = closes[-(window + 1) :]
    if any(close <= 0 for close in selected):
        raise MarketDataError("log returns require positive closing prices")
    log_returns = [math.log(current / previous) for previous, current in zip(selected, selected[1:])]
    return stdev(log_returns) * math.sqrt(252.0) * 100.0


def volume_ratio(volumes: Sequence[float], baseline_window: int = 20) -> float:
    _require_count(volumes, baseline_window + 1, f"{baseline_window}-day volume ratio")
    baseline = fmean(volumes[-(baseline_window + 1) : -1])
    if baseline <= 0:
        raise MarketDataError("volume-ratio baseline must be positive")
    return volumes[-1] / baseline


def build_market_snapshot(
    bars: Sequence[OHLCVBar], query_cutoff: datetime
) -> MarketSnapshot:
    """Build a byte-replayable snapshot solely from supplied bars and cutoff."""

    _require_aware(query_cutoff, "query_cutoff")
    if len(bars) < MINIMUM_COMPLETE_BARS:
        raise InsufficientHistoryError(
            f"complete MarketSnapshot requires at least {MINIMUM_COMPLETE_BARS} bars; "
            f"received {len(bars)}"
        )
    ordered = sorted(bars, key=lambda bar: bar.timestamp)
    timestamps = [bar.timestamp for bar in ordered]
    if len(set(timestamps)) != len(timestamps):
        raise MarketDataError("duplicate bar timestamps are not allowed")
    if any(timestamp > query_cutoff for timestamp in timestamps):
        raise MarketDataError("bar timestamp exceeds query cutoff")
    symbols = {bar.symbol for bar in ordered}
    if len(symbols) != 1:
        raise MarketDataError("all bars must have the same symbol")
    closes = [bar.close for bar in ordered]
    volumes = [bar.volume for bar in ordered]
    latest_timestamp = ordered[-1].timestamp
    feed_age_hours = (query_cutoff - latest_timestamp).total_seconds() / 3600.0
    return MarketSnapshot(
        symbol=ordered[-1].symbol,
        query_cutoff=query_cutoff,
        first_bar_timestamp=ordered[0].timestamp,
        latest_bar_timestamp=latest_timestamp,
        bars_count=len(ordered),
        feed_age_hours=feed_age_hours,
        latest_close=closes[-1],
        return_1d_pct=percentage_return(closes, 1),
        return_5d_pct=percentage_return(closes, 5),
        return_20d_pct=percentage_return(closes, 20),
        sma_5=simple_moving_average(closes, 5),
        sma_20=simple_moving_average(closes, 20),
        rsi_14=wilder_rsi(closes, 14),
        annualized_volatility_20d_pct=annualized_log_volatility(closes, 20),
        volume_ratio_20d=volume_ratio(volumes, 20),
    )
