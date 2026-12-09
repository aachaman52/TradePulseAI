from __future__ import annotations

import ast
from datetime import datetime, timedelta
import math
from pathlib import Path
from statistics import stdev

import pytest

from backend.market_engine import (
    InsufficientHistoryError,
    MarketDataError,
    annualized_log_volatility,
    build_market_snapshot,
    percentage_return,
    simple_moving_average,
    volume_ratio,
    wilder_rsi,
)
from backend.schemas import OHLCVBar


def test_exact_sma_5_and_sma_20() -> None:
    closes = [float(value) for value in range(1, 21)]
    assert simple_moving_average(closes, 5) == pytest.approx(18.0, abs=1e-12)
    assert simple_moving_average(closes, 20) == pytest.approx(10.5, abs=1e-12)


def test_exact_returns() -> None:
    closes = [float(value) for value in range(100, 121)]
    assert percentage_return(closes, 1) == pytest.approx((120 / 119 - 1) * 100, abs=1e-12)
    assert percentage_return(closes, 5) == pytest.approx((120 / 115 - 1) * 100, abs=1e-12)
    assert percentage_return(closes, 20) == pytest.approx(20.0, abs=1e-12)


def test_wilder_rsi_seed_and_recursive_smoothing() -> None:
    seed_prices = [44.34, 44.09, 44.15, 43.61, 44.33, 44.83, 45.10, 45.42, 45.84, 46.08, 45.89, 46.03, 45.61, 46.28, 46.28]
    assert wilder_rsi(seed_prices) == pytest.approx(70.46413502109705, abs=1e-12)
    extended = seed_prices + [46.00, 46.03]
    changes = [b - a for a, b in zip(extended, extended[1:])]
    gains = [max(change, 0.0) for change in changes]
    losses = [max(-change, 0.0) for change in changes]
    average_gain = sum(gains[:14]) / 14
    average_loss = sum(losses[:14]) / 14
    for gain, loss in zip(gains[14:], losses[14:]):
        average_gain = (13 * average_gain + gain) / 14
        average_loss = (13 * average_loss + loss) / 14
    expected = 100 - 100 / (1 + average_gain / average_loss)
    assert wilder_rsi(extended) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(
    ("closes", "expected"),
    [
        ([float(value) for value in range(1, 16)], 100.0),
        ([float(value) for value in range(15, 0, -1)], 0.0),
        ([10.0] * 15, 50.0),
    ],
)
def test_rsi_edge_cases(closes: list[float], expected: float) -> None:
    assert wilder_rsi(closes) == expected


def test_exact_log_return_annualized_volatility() -> None:
    closes = [100.0 + value * value / 10 for value in range(21)]
    returns = [math.log(current / previous) for previous, current in zip(closes, closes[1:])]
    expected = stdev(returns) * math.sqrt(252) * 100
    assert annualized_log_volatility(closes) == pytest.approx(expected, abs=1e-12)


def test_exact_volume_ratio_and_zero_baseline() -> None:
    volumes = [100.0] * 20 + [250.0]
    assert volume_ratio(volumes) == pytest.approx(2.5, abs=1e-12)
    with pytest.raises(MarketDataError, match="baseline"):
        volume_ratio([0.0] * 20 + [100.0])


@pytest.mark.parametrize("count", [0, 1, 14, 19, 20])
def test_snapshot_rejects_fewer_than_21_bars(bars_21, cutoff, count: int) -> None:
    with pytest.raises(InsufficientHistoryError, match="at least 21 bars"):
        build_market_snapshot(bars_21[:count], cutoff)


def test_accepts_minimum_complete_21_bar_window(bars_21, cutoff) -> None:
    snapshot = build_market_snapshot(bars_21, cutoff)
    assert snapshot.bars_count == 21
    assert snapshot.return_20d_pct is not None
    assert snapshot.annualized_volatility_20d_pct is not None
    assert snapshot.volume_ratio_20d is not None


def test_sorts_without_mutating_input(bars_21, cutoff) -> None:
    supplied = list(reversed(bars_21))
    original = supplied.copy()
    snapshot = build_market_snapshot(supplied, cutoff)
    assert supplied == original
    assert snapshot.first_bar_timestamp == bars_21[0].timestamp
    assert snapshot.latest_bar_timestamp == bars_21[-1].timestamp


def test_rejects_duplicate_timestamps(bars_21, cutoff) -> None:
    duplicate = list(bars_21) + [bars_21[-1]]
    with pytest.raises(MarketDataError, match="duplicate"):
        build_market_snapshot(duplicate, cutoff)


def test_rejects_bar_after_cutoff(bars_21, cutoff) -> None:
    future = bars_21[-1].model_copy(update={"timestamp": cutoff + timedelta(seconds=1)})
    altered = list(bars_21[:-1]) + [future]
    with pytest.raises(MarketDataError, match="exceeds query cutoff"):
        build_market_snapshot(altered, cutoff)


def test_rejects_naive_cutoff(bars_21) -> None:
    with pytest.raises(MarketDataError, match="timezone-aware"):
        build_market_snapshot(bars_21, datetime(2026, 1, 31, 15, 30))


def test_rejects_zero_return_denominator_and_nonpositive_log_close() -> None:
    with pytest.raises(MarketDataError, match="positive closing"):
        percentage_return([0.0, 1.0], 1)
    with pytest.raises(MarketDataError, match="positive closing"):
        annualized_log_volatility([0.0] + [float(value) for value in range(1, 21)])


def test_snapshot_metadata_and_deterministic_feed_age(bars_21, cutoff) -> None:
    snapshot = build_market_snapshot(bars_21, cutoff)
    assert snapshot.first_bar_timestamp == bars_21[0].timestamp
    assert snapshot.latest_bar_timestamp == bars_21[-1].timestamp
    assert snapshot.query_cutoff == cutoff
    assert snapshot.feed_age_hours == pytest.approx(
        (cutoff - bars_21[-1].timestamp).total_seconds() / 3600, abs=1e-12
    )


def test_deterministic_replay_is_byte_identical(bars_21, cutoff) -> None:
    first = build_market_snapshot(bars_21, cutoff).model_dump_json()
    second = build_market_snapshot(bars_21, cutoff).model_dump_json()
    assert first.encode("utf-8") == second.encode("utf-8")


def test_market_engine_never_calls_datetime_now() -> None:
    source = Path("backend/market_engine.py").read_text(encoding="utf-8")
    assert "datetime.now" not in source
    assert ".now(" not in source


def test_no_prohibited_market_engine_imports() -> None:
    source = Path("backend/market_engine.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    prohibited = {"requests", "httpx", "openai", "google.generativeai", "backend.api", "backend.validator", "backend.explainer", "backend.forecasting", "backend.news_finbert", "backend.adapters.nse_feed"}
    assert imported.isdisjoint(prohibited)
