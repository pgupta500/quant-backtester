import math

import pandas as pd
import pytest

from backtester.dashboard import (
    STRATEGIES,
    build_strategy,
    format_metric,
    run_dashboard,
)
from backtester.data import load_csv
from backtester.strategy import MeanReversion, MovingAverageCrossover, StrategyError

SAMPLE = "tests/fixtures/sample_prices.csv"


def test_every_strategy_builds_from_its_defaults():
    for name in STRATEGIES:
        build_strategy(name, {})


def test_window_settings_become_ints():
    strategy = build_strategy(
        "Moving average crossover", {"short_window": 2.0, "long_window": 4.0}
    )
    assert isinstance(strategy, MovingAverageCrossover)
    assert strategy.short_window == 2
    assert isinstance(strategy.short_window, int)


def test_fractional_settings_stay_floats():
    strategy = build_strategy("Mean reversion", {"window": 5, "entry_z": -1.5})
    assert isinstance(strategy, MeanReversion)
    assert strategy.entry_z == -1.5


def test_invalid_settings_raise_strategy_errors():
    with pytest.raises(StrategyError):
        build_strategy(
            "Moving average crossover", {"short_window": 10, "long_window": 5}
        )


@pytest.mark.parametrize(
    "name, value, expected",
    [
        ("total_return", 0.1234, "12.34%"),
        ("max_drawdown", -0.05, "-5.00%"),
        ("sharpe_ratio", 1.5, "1.50"),
        ("turnover", 2.345, "2.35"),
        ("trades", 3.0, "3"),
        ("win_rate", math.nan, "n/a"),
    ],
)
def test_format_metric(name, value, expected):
    assert format_metric(name, value) == expected


def test_run_compares_strategy_with_buy_and_hold():
    prices = load_csv(SAMPLE)
    strategy = build_strategy(
        "Moving average crossover", {"short_window": 2, "long_window": 4}
    )

    run = run_dashboard(prices, strategy, initial_cash=10_000, commission_rate=0.001)

    equity = run.equity_chart()
    assert list(equity.columns) == ["MA crossover (2/4)", "Buy and hold"]
    assert equity.index.equals(prices.index)
    assert equity.iloc[0].tolist() == [10_000, 10_000]

    drawdown = run.drawdown_chart()
    assert list(drawdown.columns) == ["Drawdown (%)"]
    assert drawdown.max().item() == 0
    assert drawdown.min().item() < 0

    table = run.metrics_table()
    assert list(table.columns) == ["MA crossover (2/4)", "Buy and hold"]
    assert table.loc["trades", "Buy and hold"] == "1"
    assert table.loc["total_return", "Buy and hold"].endswith("%")
    assert isinstance(table, pd.DataFrame)


def test_every_sizer_builds_from_its_defaults():
    from backtester.dashboard import SIZERS

    for sizer_name in SIZERS:
        build_strategy("Buy and hold", {}, sizer_name)


def test_sizer_wraps_the_strategy():
    from backtester.sizing import SizedStrategy, VolatilityTarget

    strategy = build_strategy(
        "Momentum",
        {"lookback": 20},
        "Volatility target",
        {"target": 0.1, "window": 10.0},
    )

    assert isinstance(strategy, SizedStrategy)
    assert isinstance(strategy.sizer, VolatilityTarget)
    assert strategy.sizer.window == 10
    assert strategy.name == "Momentum (20d), 10% vol target"


def test_no_sizer_returns_the_plain_strategy():
    strategy = build_strategy("Momentum", {}, "None (all in)")
    assert strategy.name == "Momentum (126d)"
