import pandas as pd
import pytest

from backtester.data import DataError
from backtester.strategy import (
    BuyAndHold,
    MovingAverageCrossover,
    Strategy,
    StrategyError,
)


def make_prices(closes: list[float]) -> pd.DataFrame:
    """Minimal valid price data where open, high and low equal the close."""
    index = pd.bdate_range("2024-01-01", periods=len(closes), name="date")
    close = pd.Series(closes, index=index, dtype=float)
    return pd.DataFrame(
        {"open": close, "high": close, "low": close, "close": close, "volume": 1000.0}
    )


# A price path that rises, then falls: the crossover should go in, then out.
RISE_THEN_FALL = [10, 10, 10, 11, 12, 13, 14, 13, 12, 11, 10, 9]


def test_buy_and_hold_is_always_fully_invested():
    prices = make_prices([10, 11, 12])

    positions = BuyAndHold().target_positions(prices)

    assert positions.tolist() == [1.0, 1.0, 1.0]
    assert positions.index.equals(prices.index)
    assert positions.name == "position"


def test_crossover_stays_in_cash_during_warm_up():
    prices = make_prices(RISE_THEN_FALL)

    positions = MovingAverageCrossover(short_window=2, long_window=4).target_positions(
        prices
    )

    # The 4-day average needs 4 closes, so the first 3 days must be cash.
    assert positions.iloc[:3].tolist() == [0.0, 0.0, 0.0]


def test_crossover_follows_the_trend():
    prices = make_prices(RISE_THEN_FALL)

    positions = MovingAverageCrossover(short_window=2, long_window=4).target_positions(
        prices
    )

    expected = [0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0]
    assert positions.tolist() == [float(x) for x in expected]


def test_crossover_has_no_look_ahead():
    prices = make_prices(RISE_THEN_FALL)
    strategy = MovingAverageCrossover(short_window=2, long_window=4)

    full = strategy.target_positions(prices)
    # Recompute using only the first 8 days: those positions must not change,
    # because a decision on day t can't depend on anything after day t.
    partial = strategy.target_positions(prices.iloc[:8])

    pd.testing.assert_series_equal(full.iloc[:8], partial)


def test_crossover_name_shows_windows():
    assert MovingAverageCrossover(20, 50).name == "MA crossover (20/50)"
    assert BuyAndHold().name == "BuyAndHold"


@pytest.mark.parametrize(
    "short, long, message",
    [
        (0, 10, "short_window must be a positive integer"),
        (5, -1, "long_window must be a positive integer"),
        (2.5, 10, "short_window must be a positive integer"),
        (True, 10, "short_window must be a positive integer"),
        (10, 10, "must be smaller"),
        (20, 10, "must be smaller"),
    ],
)
def test_crossover_rejects_bad_windows(short, long, message):
    with pytest.raises(StrategyError, match=message):
        MovingAverageCrossover(short, long)


class ReturnsWhatItIsGiven(Strategy):
    """Test helper: a strategy whose output is set from outside."""

    def __init__(self, output):
        self.output = output

    def compute_positions(self, prices):
        return self.output


def test_rejects_positions_on_different_dates():
    prices = make_prices([10, 11, 12])
    wrong = pd.Series([1.0, 1.0], index=prices.index[:2])

    with pytest.raises(StrategyError, match="same dates"):
        ReturnsWhatItIsGiven(wrong).target_positions(prices)


def test_rejects_non_series_output():
    prices = make_prices([10, 11, 12])

    with pytest.raises(StrategyError, match="same dates"):
        ReturnsWhatItIsGiven([1.0, 1.0, 1.0]).target_positions(prices)


def test_rejects_missing_positions():
    prices = make_prices([10, 11, 12])
    output = pd.Series([1.0, None, 1.0], index=prices.index)

    with pytest.raises(StrategyError, match="missing positions"):
        ReturnsWhatItIsGiven(output).target_positions(prices)


@pytest.mark.parametrize("bad_value", [-0.5, 1.5])
def test_rejects_positions_outside_zero_to_one(bad_value):
    prices = make_prices([10, 11, 12])
    output = pd.Series([1.0, bad_value, 0.0], index=prices.index)

    with pytest.raises(StrategyError, match="outside 0 to 1"):
        ReturnsWhatItIsGiven(output).target_positions(prices)


def test_requires_close_column():
    prices = make_prices([10, 11, 12]).drop(columns="close")

    with pytest.raises(DataError, match="close"):
        BuyAndHold().target_positions(prices)


def test_base_class_cannot_be_instantiated():
    with pytest.raises(TypeError):
        Strategy()
