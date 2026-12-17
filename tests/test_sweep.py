import pandas as pd
import pytest

from backtester.strategy import Momentum, MovingAverageCrossover
from backtester.sweep import SweepError, parameter_sweep


def make_prices(closes) -> pd.DataFrame:
    index = pd.bdate_range("2024-01-01", periods=len(closes), name="date")
    close = pd.Series(closes, index=index, dtype=float)
    return pd.DataFrame(
        {"open": close, "high": close, "low": close, "close": close, "volume": 1000.0}
    )


PRICES = make_prices([10, 10, 10, 11, 12, 13, 14, 13, 12, 11, 10, 9, 10, 11, 12])


def test_sweep_runs_every_combination():
    table = parameter_sweep(
        PRICES,
        MovingAverageCrossover,
        {"short_window": [1, 2], "long_window": [3, 4]},
        sort_by=None,
    )

    assert table[["short_window", "long_window"]].values.tolist() == [
        [1, 3],
        [1, 4],
        [2, 3],
        [2, 4],
    ]
    assert {"total_return", "sharpe_ratio", "max_drawdown"} <= set(table.columns)


def test_sweep_skips_combinations_the_strategy_rejects():
    table = parameter_sweep(
        PRICES,
        MovingAverageCrossover,
        {"short_window": [2, 5], "long_window": [3, 4]},
        sort_by=None,
    )

    # (5, 3) and (5, 4) have a short window that isn't smaller: skipped.
    assert table[["short_window", "long_window"]].values.tolist() == [[2, 3], [2, 4]]


def test_sweep_sorts_best_first():
    table = parameter_sweep(
        PRICES, Momentum, {"lookback": [1, 2, 3, 4]}, sort_by="total_return"
    )

    returns = table["total_return"].tolist()
    assert returns == sorted(returns, reverse=True)
    assert list(table.index) == [0, 1, 2, 3]


def test_sweep_passes_costs_to_the_backtest():
    grid = {"lookback": [2]}
    free = parameter_sweep(PRICES, Momentum, grid)
    costly = parameter_sweep(PRICES, Momentum, grid, commission_rate=0.01)
    assert costly.loc[0, "total_return"] < free.loc[0, "total_return"]


@pytest.mark.parametrize(
    "grid, message",
    [
        ({}, "at least one parameter"),
        ({"lookback": []}, "non-empty list"),
        ({"lookback": "5"}, "non-empty list"),
    ],
)
def test_sweep_rejects_bad_grids(grid, message):
    with pytest.raises(SweepError, match=message):
        parameter_sweep(PRICES, Momentum, grid)


def test_sweep_fails_when_every_combination_is_rejected():
    with pytest.raises(SweepError, match="Every parameter combination"):
        parameter_sweep(
            PRICES, MovingAverageCrossover, {"short_window": [5], "long_window": [3]}
        )


def test_sweep_rejects_unknown_sort_metric():
    with pytest.raises(SweepError, match="Unknown metric"):
        parameter_sweep(PRICES, Momentum, {"lookback": [2]}, sort_by="profit")
