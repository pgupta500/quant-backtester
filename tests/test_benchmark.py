import math

import pandas as pd
import pytest

from backtester.benchmark import (
    BenchmarkError,
    compare_to_benchmark,
    price_returns,
    relative_metrics,
)
from backtester.engine import run_backtest
from backtester.strategy import BuyAndHold, Strategy


def series(values, start="2024-01-01") -> pd.Series:
    index = pd.bdate_range(start, periods=len(values), name="date")
    return pd.Series(values, index=index, dtype=float)


def make_prices(closes) -> pd.DataFrame:
    close = series(closes)
    return pd.DataFrame(
        {"open": close, "high": close, "low": close, "close": close, "volume": 1000.0}
    )


STRATEGY = series([0.02, -0.01, 0.03, 0.0])
MARKET = series([0.01, -0.01, 0.02, 0.0])


def test_price_returns_are_close_to_close():
    returns = price_returns(make_prices([100, 110, 99]))
    assert returns.tolist() == pytest.approx([0, 0.10, -0.10])


def test_beta_of_the_worked_example():
    metrics = relative_metrics(STRATEGY, MARKET)
    assert metrics["beta"] == pytest.approx(1.4)
    assert metrics["correlation"] == pytest.approx(0.9899, abs=1e-4)


def test_a_copy_of_the_benchmark_has_beta_one_and_no_alpha():
    metrics = relative_metrics(MARKET, MARKET)
    assert metrics["beta"] == pytest.approx(1.0)
    assert metrics["alpha"] == pytest.approx(0.0)
    assert metrics["excess_return"] == pytest.approx(0.0)
    assert metrics["tracking_error"] == 0.0
    assert math.isnan(metrics["information_ratio"])


def test_twice_the_benchmark_has_beta_two():
    metrics = relative_metrics(MARKET * 2, MARKET)
    assert metrics["beta"] == pytest.approx(2.0)
    assert metrics["alpha"] == pytest.approx(0.0)


def test_tracking_error_and_information_ratio_match_hand_calculation():
    metrics = relative_metrics(STRATEGY, MARKET)
    difference = STRATEGY - MARKET  # +1%, 0, +1%, 0
    tracking_error = difference.std(ddof=1) * math.sqrt(252)
    assert metrics["tracking_error"] == pytest.approx(tracking_error)
    assert metrics["information_ratio"] == pytest.approx(
        difference.mean() * 252 / tracking_error
    )


def test_only_shared_dates_are_compared():
    longer_market = series([0.05, 0.01, -0.01, 0.02, 0.0], start="2023-12-29")
    assert relative_metrics(STRATEGY, longer_market)["beta"] == pytest.approx(1.4)


def test_needs_two_shared_dates():
    with pytest.raises(BenchmarkError, match="two shared dates"):
        relative_metrics(STRATEGY, series([0.01], start="2030-01-01"))


class AlwaysCash(Strategy):
    def compute_positions(self, prices):
        return pd.Series(0.0, index=prices.index)


def test_cash_has_zero_beta_and_trails_a_rising_benchmark():
    prices = make_prices([100, 102, 101, 105, 108])
    result = run_backtest(prices, AlwaysCash())

    comparison = compare_to_benchmark(result, prices)

    assert comparison["beta"] == 0.0
    assert comparison["excess_return"] < 0
    assert comparison.name == "AlwaysCash vs benchmark"


def test_buy_and_hold_on_the_same_asset_tracks_it_after_day_one():
    prices = make_prices([100, 102, 101, 105, 108])
    result = run_backtest(prices, BuyAndHold())

    comparison = compare_to_benchmark(result, prices)

    # Bought at day 2's open (= day 2's close here), so it misses only the
    # day 1 -> day 2 move and matches the benchmark every day after.
    assert comparison["correlation"] > 0.8
    assert comparison["excess_return"] < 0
