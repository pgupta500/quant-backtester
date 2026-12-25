import pandas as pd
import pytest

from backtester.data import DataError
from backtester.strategy import (
    BollingerReversion,
    BuyAndHold,
    MeanReversion,
    Momentum,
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


def test_momentum_is_invested_after_a_rise():
    prices = make_prices([100, 101, 103, 104, 102, 99, 98])

    positions = Momentum(lookback=3).target_positions(prices)

    # Day 4 vs day 1: 104 > 100, in. Day 5 vs 2: 102 > 101, in.
    # Day 6 vs 3: 99 < 103, out. Day 7 vs 4: 98 < 104, out.
    assert positions.tolist() == [0, 0, 0, 1, 1, 0, 0]


def test_momentum_threshold_requires_a_bigger_rise():
    prices = make_prices([100, 101, 103, 104, 102, 99, 98])

    positions = Momentum(lookback=3, threshold=0.02).target_positions(prices)

    # +4% on day 4 clears 2%, but +1% on day 5 does not.
    assert positions.tolist() == [0, 0, 0, 1, 0, 0, 0]


def test_momentum_has_no_look_ahead():
    prices = make_prices(RISE_THEN_FALL)
    full = Momentum(lookback=3).target_positions(prices)
    partial = Momentum(lookback=3).target_positions(prices.iloc[:6])
    assert full.iloc[:6].tolist() == partial.tolist()


def test_momentum_rejects_bad_lookback():
    with pytest.raises(StrategyError, match="lookback"):
        Momentum(lookback=0)


# Steady around 100, a dip to 90, then a recovery.
DIP_AND_RECOVER = [100, 101, 99, 100, 101, 100, 90, 92, 95, 99, 102, 103]


def test_mean_reversion_buys_the_dip_and_sells_the_recovery():
    prices = make_prices(DIP_AND_RECOVER)

    positions = MeanReversion(window=5).target_positions(prices)

    # Buys on the dip to 90 (day 7), holds through the rebound,
    # and sells on day 10 when 99 is back above its 5-day average.
    assert positions.tolist() == [0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0]


def test_mean_reversion_has_no_look_ahead():
    prices = make_prices(DIP_AND_RECOVER)
    full = MeanReversion(window=5).target_positions(prices)
    partial = MeanReversion(window=5).target_positions(prices.iloc[:8])
    assert full.iloc[:8].tolist() == partial.tolist()


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"window": 1}, "at least 2"),
        ({"window": 2.5}, "positive integer"),
        ({"entry_z": 0.0, "exit_z": 0.0}, "smaller than exit_z"),
    ],
)
def test_mean_reversion_rejects_bad_settings(kwargs, message):
    with pytest.raises(StrategyError, match=message):
        MeanReversion(**kwargs)


def test_new_strategy_names():
    assert Momentum(lookback=63).name == "Momentum (63d)"
    assert MeanReversion(window=10).name == "Mean reversion (10d)"


# Calm, a sharp dip to 90, then a steady climb above the old level.
DIP_THEN_CLIMB = [100, 101, 99, 100, 101, 100, 90, 92, 95, 99, 102, 103, 106, 108, 107]


def test_bollinger_buys_below_lower_band_and_sells_at_middle():
    prices = make_prices(DIP_THEN_CLIMB)

    positions = BollingerReversion(window=5, num_std=1.5).target_positions(prices)

    # Day 7: 90 is below the lower band (91.21), so buy.
    # Day 10: 99 is back above the middle band (95.2), so sell.
    assert positions.tolist() == [0] * 6 + [1, 1, 1] + [0] * 6


def test_bollinger_upper_exit_holds_for_the_bigger_move():
    prices = make_prices(DIP_THEN_CLIMB)

    strategy = BollingerReversion(window=5, num_std=1.5, exit_at="upper")
    positions = strategy.target_positions(prices)

    # The climb never reaches the upper band, so it is still holding.
    assert positions.tolist() == [0] * 6 + [1] * 9


def test_bollinger_bandwidth_filter_skips_quiet_markets():
    prices = make_prices(DIP_THEN_CLIMB)

    # The bands are about 14% of the price apart on the dip day; requiring
    # 20% means no trade.
    strategy = BollingerReversion(window=5, num_std=1.5, min_bandwidth=0.20)
    assert strategy.target_positions(prices).sum() == 0


def test_bollinger_has_no_look_ahead():
    prices = make_prices(DIP_THEN_CLIMB)
    full = BollingerReversion(window=5).target_positions(prices)
    partial = BollingerReversion(window=5).target_positions(prices.iloc[:9])
    assert full.iloc[:9].tolist() == partial.tolist()


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"window": 1}, "at least 2"),
        ({"num_std": 0}, "num_std must be positive"),
        ({"exit_at": "lower"}, "exit_at"),
        ({"min_bandwidth": -0.1}, "can't be negative"),
    ],
)
def test_bollinger_rejects_bad_settings(kwargs, message):
    with pytest.raises(StrategyError, match=message):
        BollingerReversion(**kwargs)


def test_bollinger_name():
    strategy = BollingerReversion(window=20, num_std=2.5)
    assert strategy.name == "Bollinger reversion (20d, 2.5 std)"
