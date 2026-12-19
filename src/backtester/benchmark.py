"""Compare a strategy with a benchmark such as buying and holding SPY.

A strategy that made 8% a year sounds good until the market made 12%. These
metrics measure a strategy relative to a benchmark's daily returns.

Worked example with four days of returns:

    strategy:   +2%, -1%, +3%, 0%
    benchmark:  +1%, -1%, +2%, 0%

The strategy moves 1.4 times as much as the benchmark, so its beta is 1.4.
Its daily return minus the benchmark's is +1%, 0%, +1%, 0%: the tracking
error measures how much that difference varies, and the information ratio
divides its average by that variation.
"""

from __future__ import annotations

import math

import pandas as pd

from backtester.engine import BacktestResult
from backtester.metrics import TRADING_DAYS_PER_YEAR


class BenchmarkError(ValueError):
    """Raised when a strategy can't be compared with a benchmark."""


def price_returns(prices: pd.DataFrame) -> pd.Series:
    """Daily close-to-close returns of buying and holding, with no costs."""
    return prices["close"].pct_change().fillna(0.0).rename("benchmark")


def relative_metrics(
    returns: pd.Series,
    benchmark_returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> pd.Series:
    """Measure daily ``returns`` against ``benchmark_returns``.

    Only dates present in both series are used.

    Returns a Series with:
        excess_return: Annualized return minus the benchmark's.
        beta: How much the strategy moves per 1% move in the benchmark.
            1.0 moves with the market; 0.5 moves half as much.
        alpha: Yearly return not explained by beta (CAPM alpha).
        correlation: From -1 to 1, how closely the two move together.
        tracking_error: Yearly volatility of the daily difference.
        information_ratio: Excess return per unit of tracking error.
    """
    both = pd.concat([returns, benchmark_returns], axis=1, join="inner").dropna()
    if len(both) < 2:
        raise BenchmarkError("Need at least two shared dates to compare")
    strategy, market = both.iloc[:, 0], both.iloc[:, 1]

    def annualize(daily: pd.Series) -> float:
        growth = float((1 + daily).prod())
        if growth <= 0:
            return -1.0
        return growth ** (periods_per_year / len(daily)) - 1

    market_variance = float(market.var(ddof=1))
    beta = (
        float(strategy.cov(market, ddof=1)) / market_variance
        if market_variance > 0
        else float("nan")
    )
    daily_rf = risk_free_rate / periods_per_year
    alpha = (
        float(strategy.mean() - daily_rf - beta * (market.mean() - daily_rf))
        * periods_per_year
    )

    difference = strategy - market
    tracking_error = float(difference.std(ddof=1)) * math.sqrt(periods_per_year)
    information_ratio = (
        float(difference.mean()) * periods_per_year / tracking_error
        if tracking_error > 0
        else float("nan")
    )
    correlation = (
        float(strategy.corr(market))
        if strategy.std() > 0 and market.std() > 0
        else float("nan")
    )

    return pd.Series(
        {
            "excess_return": annualize(strategy) - annualize(market),
            "beta": beta,
            "alpha": alpha,
            "correlation": correlation,
            "tracking_error": tracking_error,
            "information_ratio": information_ratio,
        }
    )


def compare_to_benchmark(
    result: BacktestResult,
    benchmark_prices: pd.DataFrame,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> pd.Series:
    """Compare a finished backtest with buying and holding another asset.

    Example: backtest a strategy on AAPL and pass SPY's prices as the
    benchmark to see whether it beat the market, not just made money.
    """
    return relative_metrics(
        result.returns,
        price_returns(benchmark_prices),
        risk_free_rate,
        periods_per_year,
    ).rename(f"{result.strategy_name} vs benchmark")
