"""Parameter sweeps: run one strategy over a grid of settings.

Example: sweeping ``MovingAverageCrossover`` with

    {"short_window": [10, 20], "long_window": [50, 100]}

runs four backtests, (10, 50), (10, 100), (20, 50) and (20, 100), and returns
one row of metrics for each. Settings the strategy rejects, such as a short
window that isn't smaller than the long one, are skipped.

A sweep shows how sensitive a strategy is to its settings. Picking the best
row and calling it the strategy's performance is overfitting: the winner was
chosen using the same data it is scored on. Walk-forward testing (milestone
10) addresses that.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from itertools import product
from typing import Any

import pandas as pd

from backtester.engine import run_backtest
from backtester.metrics import summarize
from backtester.strategy import Strategy, StrategyError


class SweepError(ValueError):
    """Raised when a parameter grid can't be swept."""


def parameter_sweep(
    prices: pd.DataFrame,
    strategy_factory: Callable[..., Strategy],
    param_grid: Mapping[str, Sequence[Any]],
    sort_by: str | None = "sharpe_ratio",
    **backtest_options: Any,
) -> pd.DataFrame:
    """Backtest every combination of parameters in ``param_grid``.

    Args:
        prices: Daily OHLCV data.
        strategy_factory: Builds a strategy from keyword arguments, usually the
            strategy class itself, e.g. ``Momentum``.
        param_grid: Parameter name to the list of values to try.
        sort_by: Metric to sort by, best first. ``max_drawdown`` is negative,
            so larger is better for every metric. ``None`` keeps grid order.
        **backtest_options: Passed to ``run_backtest``, e.g. commission_rate.

    Returns:
        One row per valid combination: the parameters, then the metrics from
        ``summarize``.
    """
    if not param_grid:
        raise SweepError("param_grid must name at least one parameter")
    for name, values in param_grid.items():
        if isinstance(values, (str, bytes)) or len(values) == 0:
            raise SweepError(f"{name} needs a non-empty list of values")

    names = list(param_grid)
    rows = []
    for values in product(*param_grid.values()):
        params = dict(zip(names, values, strict=True))
        try:
            strategy = strategy_factory(**params)
        except StrategyError:
            continue  # An invalid combination, e.g. short_window >= long_window.
        result = run_backtest(prices, strategy, **backtest_options)
        rows.append({**params, **summarize(result).to_dict()})

    if not rows:
        raise SweepError("Every parameter combination was rejected")
    table = pd.DataFrame(rows)
    if sort_by is not None:
        if sort_by not in table.columns:
            raise SweepError(f"Unknown metric to sort by: {sort_by}")
        table = table.sort_values(sort_by, ascending=False, kind="stable")
        table = table.reset_index(drop=True)
    return table
