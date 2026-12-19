import warnings

import numpy as np
import pandas as pd
import pytest

from backtester.metrics import summarize
from backtester.strategy import Momentum, MovingAverageCrossover, Strategy
from backtester.walkforward import WalkForwardError, walk_forward


def make_prices(closes) -> pd.DataFrame:
    index = pd.bdate_range("2024-01-01", periods=len(closes), name="date")
    close = pd.Series(closes, index=index, dtype=float)
    return pd.DataFrame(
        {"open": close, "high": close, "low": close, "close": close, "volume": 1000.0}
    )


# A wavy path that rises over time, 60 days long.
WAVE = 100 + np.arange(60) * 0.3 + 5 * np.sin(np.arange(60) / 4)
PRICES = make_prices(WAVE)


def test_windows_roll_forward_by_the_test_length():
    result = walk_forward(
        PRICES, Momentum, {"lookback": [2, 5, 10]}, train_days=30, test_days=10
    )

    windows = result.windows
    assert len(windows) == 3  # tests on days 30-39, 40-49, 50-59
    assert windows["test_start"].tolist() == list(PRICES.index[[30, 40, 50]])
    assert windows["train_start"].tolist() == list(PRICES.index[[0, 10, 20]])
    # Each training period ends the day before its test period starts.
    for train_end, test_start in zip(
        windows["train_end"], windows["test_start"], strict=True
    ):
        assert PRICES.index.get_loc(test_start) == PRICES.index.get_loc(train_end) + 1


def test_out_of_sample_curve_covers_only_test_days():
    result = walk_forward(
        PRICES, Momentum, {"lookback": [2, 5]}, train_days=30, test_days=10
    )

    oos = result.out_of_sample
    assert oos.equity.index.equals(PRICES.index[30:])
    assert oos.signals.index.equals(PRICES.index[30:])
    assert oos.strategy_name == "Walk-forward Momentum"
    # The joined curve compounds the per-window test returns.
    compounded = (1 + result.windows["test_return"]).prod() - 1
    assert oos.total_return == pytest.approx(compounded)
    summarize(oos)  # the usual metrics work on it


def test_chosen_settings_are_plain_python_types():
    result = walk_forward(
        PRICES,
        MovingAverageCrossover,
        {"short_window": [2, 3], "long_window": [5, 8]},
        train_days=30,
        test_days=15,
    )

    first = result.windows.iloc[0]
    assert {"short_window", "long_window", "train_sharpe_ratio"} <= set(first.index)
    assert first["short_window"] in (2, 3)


class LookbackSpy(Strategy):
    """Records the prices each instance is given, to check what it saw."""

    seen: list[pd.DatetimeIndex] = []

    def __init__(self, lookback: int):
        self.lookback = lookback

    def compute_positions(self, prices):
        LookbackSpy.seen.append(prices.index)
        return pd.Series(1.0, index=prices.index)


def test_settings_are_chosen_without_seeing_the_test_days():
    LookbackSpy.seen = []
    walk_forward(PRICES, LookbackSpy, {"lookback": [1, 2]}, train_days=30, test_days=30)

    # Two sweep runs on the training days only, then one run over train + test.
    assert [len(index) for index in LookbackSpy.seen] == [30, 30, 60]
    assert all(index[-1] == PRICES.index[29] for index in LookbackSpy.seen[:2])


def test_trades_are_limited_to_test_days():
    result = walk_forward(
        PRICES, Momentum, {"lookback": [2, 5]}, train_days=30, test_days=10
    )
    trades = result.out_of_sample.trades
    assert trades["date"].isin(PRICES.index[30:]).all()


def test_no_warnings_when_no_trades_happen():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        walk_forward(
            make_prices([100.0] * 40),
            Momentum,
            {"lookback": [5]},
            train_days=20,
            test_days=10,
        )


@pytest.mark.parametrize(
    "train_days, test_days, message",
    [
        (1, 10, "at least 2"),
        (30, 0, "at least 1"),
        (50, 20, "Need at least 70 days"),
    ],
)
def test_rejects_windows_that_do_not_fit(train_days, test_days, message):
    with pytest.raises(WalkForwardError, match=message):
        walk_forward(
            PRICES,
            Momentum,
            {"lookback": [2]},
            train_days=train_days,
            test_days=test_days,
        )
