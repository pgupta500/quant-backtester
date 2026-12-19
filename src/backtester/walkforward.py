"""Walk-forward testing: choose settings on past data, score them on new data.

A parameter sweep over the whole history picks the settings that happened to
work best on that history, so its top score is too optimistic. Walk-forward
testing fixes this by never scoring settings on the data used to pick them.

Example with 500 days, ``train_days=250`` and ``test_days=125``:

    window 1: pick settings on days   0-249, then trade them on days 250-374
    window 2: pick settings on days 125-374, then trade them on days 375-499

Each test period is traded with settings chosen only from the days before it.
Joining the test periods gives an out-of-sample equity curve, a fairer
estimate of how the strategy would have done live.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd

from backtester.data import validate_ohlcv
from backtester.engine import BacktestResult, run_backtest
from backtester.strategy import Strategy
from backtester.sweep import parameter_sweep


class WalkForwardError(ValueError):
    """Raised when walk-forward windows can't be built."""


@dataclass(frozen=True)
class WalkForwardResult:
    """The outcome of a walk-forward test.

    Attributes:
        windows: One row per window: its dates, the chosen settings, the
            in-sample score and the out-of-sample return.
        out_of_sample: The test periods joined into one backtest result, so
            ``summarize`` and the other metrics work on it as usual.
    """

    windows: pd.DataFrame
    out_of_sample: BacktestResult


def _plain(value: Any) -> Any:
    """Turn numpy numbers from a DataFrame back into Python ints and floats."""
    return value.item() if hasattr(value, "item") else value


def walk_forward(
    prices: pd.DataFrame,
    strategy_factory: Callable[..., Strategy],
    param_grid: Mapping[str, Sequence[Any]],
    train_days: int,
    test_days: int,
    metric: str = "sharpe_ratio",
    initial_cash: float = 100_000.0,
    **backtest_options: Any,
) -> WalkForwardResult:
    """Run a rolling walk-forward test.

    Args:
        prices: Daily OHLCV data.
        strategy_factory: Builds a strategy from settings, e.g. ``Momentum``.
        param_grid: Settings to search in each training period.
        train_days: Days used to choose settings.
        test_days: Days traded with those settings. Windows move forward by
            this many days, so test periods never overlap.
        metric: Metric that picks the best settings, larger is better.
        initial_cash: Starting cash of the joined out-of-sample curve.
        **backtest_options: Costs passed to every backtest.
    """
    prices = validate_ohlcv(prices)
    if train_days < 2 or test_days < 1:
        raise WalkForwardError("train_days must be at least 2 and test_days at least 1")
    if train_days + test_days > len(prices):
        raise WalkForwardError(
            f"Need at least {train_days + test_days} days of prices, got {len(prices)}"
        )

    rows = []
    test_returns = []
    test_signals = []
    test_trades = []
    names = list(param_grid)
    start = 0
    while start + train_days + test_days <= len(prices):
        train = prices.iloc[start : start + train_days]
        test_end = start + train_days + test_days
        test_dates = prices.index[start + train_days : test_end]

        ranking = parameter_sweep(
            train, strategy_factory, param_grid, sort_by=metric, **backtest_options
        )
        # Read the best row column by column: a whole row would be upcast to
        # floats, turning a window of 5 into 5.0.
        params = {name: _plain(ranking.at[0, name]) for name in names}

        # Run over train + test so indicators have their history, but keep
        # only the test days. Signals still use past data only.
        strategy = strategy_factory(**params)
        run = run_backtest(
            prices.iloc[start:test_end],
            strategy,
            initial_cash=initial_cash,
            **backtest_options,
        )
        returns = run.returns.loc[test_dates]
        test_returns.append(returns)
        test_signals.append(run.signals.loc[test_dates])
        test_trades.append(run.trades[run.trades["date"].isin(test_dates)])

        rows.append(
            {
                "train_start": train.index[0],
                "train_end": train.index[-1],
                "test_start": test_dates[0],
                "test_end": test_dates[-1],
                **params,
                f"train_{metric}": _plain(ranking.at[0, metric]),
                "test_return": float((1 + returns).prod() - 1),
            }
        )
        start += test_days

    returns = pd.concat(test_returns)
    equity = (initial_cash * (1 + returns).cumprod()).rename("equity")
    trades = pd.concat(test_trades, ignore_index=True)
    out_of_sample = BacktestResult(
        strategy_name=f"Walk-forward {strategy.name.split(' (')[0]}",
        equity=equity,
        signals=pd.concat(test_signals),
        trades=trades,
        initial_cash=initial_cash,
    )
    return WalkForwardResult(windows=pd.DataFrame(rows), out_of_sample=out_of_sample)
