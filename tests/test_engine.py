import pandas as pd
import pytest

from backtester.data import DataError
from backtester.engine import run_backtest
from backtester.strategy import BuyAndHold, MovingAverageCrossover, Strategy


def make_prices(closes, opens=None) -> pd.DataFrame:
    """Valid OHLCV data. Opens default to the closes."""
    opens = closes if opens is None else opens
    index = pd.bdate_range("2024-01-01", periods=len(closes), name="date")
    df = pd.DataFrame({"open": opens, "close": closes}, index=index, dtype=float)
    df["high"] = df[["open", "close"]].max(axis=1)
    df["low"] = df[["open", "close"]].min(axis=1)
    df["volume"] = 1000.0
    return df[["open", "high", "low", "close", "volume"]]


class FixedSignals(Strategy):
    """Test helper: returns a preset list of positions."""

    def __init__(self, values):
        self.values = values

    def compute_positions(self, prices):
        return pd.Series(self.values, index=prices.index, dtype=float)


def test_buy_and_hold_buys_at_the_second_open():
    prices = make_prices(closes=[100, 110, 121, 110], opens=[99, 105, 115, 118])

    result = run_backtest(prices, BuyAndHold(), initial_cash=10_000)

    # Day 1: the signal appears at the close, so nothing is invested yet.
    # Day 2 onward: 10,000 / 105 shares, bought at day 2's open.
    shares = 10_000 / 105
    expected = [10_000, shares * 110, shares * 121, shares * 110]
    assert result.equity.tolist() == pytest.approx(expected)
    assert len(result.trades) == 1
    assert result.trades.loc[0, "date"] == prices.index[1]
    assert result.trades.loc[0, "price"] == pytest.approx(105.0)


def test_result_summary_values():
    prices = make_prices(closes=[100, 110, 121, 110], opens=[99, 105, 115, 118])

    result = run_backtest(prices, BuyAndHold(), initial_cash=10_000)

    assert result.strategy_name == "BuyAndHold"
    assert result.final_equity == pytest.approx(10_000 * 110 / 105)
    assert result.total_return == pytest.approx(110 / 105 - 1)
    assert result.equity.index.equals(prices.index)
    assert result.returns.iloc[0] == 0
    assert result.returns.iloc[1] == pytest.approx(110 / 105 - 1)
    assert result.returns.iloc[2] == pytest.approx(121 / 110 - 1)


def test_crossover_trades_the_day_after_each_signal():
    closes = [10, 10, 10, 11, 12, 13, 14, 13, 12, 11, 10, 9]
    prices = make_prices(closes)
    strategy = MovingAverageCrossover(short_window=2, long_window=4)

    result = run_backtest(prices, strategy, initial_cash=10_000)

    # The signal turns on at day 4's close (index 3) and off at day 9's
    # close (index 8), so the trades happen one day later at the open.
    assert result.trades["side"].tolist() == ["buy", "sell"]
    assert result.trades["date"].tolist() == [prices.index[4], prices.index[9]]


def test_future_prices_do_not_change_past_results():
    prices = make_prices([10, 10, 10, 11, 12, 13, 14, 13, 12, 11, 10, 9])
    changed = prices.copy()
    changed.iloc[-1] = [50.0, 50.0, 50.0, 50.0, 1000.0]
    strategy = MovingAverageCrossover(short_window=2, long_window=4)

    original = run_backtest(prices, strategy)
    altered = run_backtest(changed, strategy)

    pd.testing.assert_series_equal(original.equity.iloc[:-1], altered.equity.iloc[:-1])


def test_last_signal_is_never_traded():
    prices = make_prices([100, 101, 102])

    result = run_backtest(prices, FixedSignals([0, 0, 1]), initial_cash=10_000)

    assert result.trades.empty
    assert result.equity.tolist() == [10_000, 10_000, 10_000]


def test_staying_in_cash_keeps_equity_flat():
    prices = make_prices([100, 80, 120, 90])

    result = run_backtest(prices, FixedSignals([0, 0, 0, 0]), initial_cash=5_000)

    assert result.total_return == 0
    assert (result.returns == 0).all()


def test_costs_lower_the_result():
    prices = make_prices([10, 10, 10, 11, 12, 13, 14, 13, 12, 11, 10, 9])
    strategy = MovingAverageCrossover(short_window=2, long_window=4)

    free = run_backtest(prices, strategy)
    costly = run_backtest(prices, strategy, commission_rate=0.001, slippage_rate=0.001)

    assert costly.final_equity < free.final_equity
    assert (costly.trades["commission"] > 0).all()


def test_invalid_prices_are_rejected():
    prices = make_prices([100, 101, 102]).iloc[0:0]

    with pytest.raises(DataError, match="no rows"):
        run_backtest(prices, BuyAndHold())
