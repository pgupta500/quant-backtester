import pandas as pd
import pytest

from backtester.engine import run_backtest
from backtester.portfolio import Trade
from backtester.risk import RiskError, RiskLimits, RiskManager
from backtester.strategy import BuyAndHold, Strategy


def make_prices(closes) -> pd.DataFrame:
    """Opens equal closes, so fills are easy to check by hand."""
    index = pd.bdate_range("2024-01-01", periods=len(closes), name="date")
    close = pd.Series(closes, index=index, dtype=float)
    return pd.DataFrame(
        {"open": close, "high": close, "low": close, "close": close, "volume": 1000.0}
    )


class FixedSignals(Strategy):
    def __init__(self, values):
        self.values = values

    def compute_positions(self, prices):
        return pd.Series(self.values, index=prices.index, dtype=float)


def test_no_limits_changes_nothing():
    prices = make_prices([100, 102, 98, 105, 110])
    plain = run_backtest(prices, BuyAndHold())
    limited = run_backtest(prices, BuyAndHold(), risk=RiskLimits())
    assert limited.equity.tolist() == plain.equity.tolist()
    assert limited.risk_events.empty


def test_stop_loss_sells_at_the_next_open():
    # Bought at 100 on day 2. Day 4 closes at 89, below the 90 stop.
    prices = make_prices([100, 100, 95, 89, 85, 80])

    result = run_backtest(prices, BuyAndHold(), risk=RiskLimits(stop_loss=0.10))

    assert result.risk_events["rule"].tolist() == ["stop_loss"]
    assert result.risk_events["date"].iloc[0] == prices.index[3]
    sells = result.trades[result.trades["side"] == "sell"]
    assert sells["date"].tolist() == [prices.index[4]]
    assert sells["price"].iloc[0] == 85  # day 5's open
    # Flat after the sale: equity stops falling with the price.
    assert result.equity.iloc[-1] == result.equity.iloc[-2]


def test_take_profit_locks_in_a_gain():
    prices = make_prices([100, 100, 110, 126, 120, 100])

    result = run_backtest(prices, BuyAndHold(), risk=RiskLimits(take_profit=0.25))

    assert result.risk_events["rule"].tolist() == ["take_profit"]
    assert result.total_return == pytest.approx(0.20)  # sold at 120


def test_waits_for_the_signal_to_reset_before_buying_again():
    prices = make_prices([100, 100, 88, 90, 92, 94, 96, 98])
    signals = [1, 1, 1, 1, 0, 1, 1, 1]

    result = run_backtest(
        prices, FixedSignals(signals), risk=RiskLimits(stop_loss=0.10)
    )

    sides = result.trades["side"].tolist()
    dates = result.trades["date"].tolist()
    # Buy day 2, stopped out at day 3's close, sold day 4. Still "in" on day 4,
    # but no rebuy until the signal turns off (day 5) and back on (day 6).
    assert sides == ["buy", "sell", "buy"]
    assert dates == [prices.index[1], prices.index[3], prices.index[6]]


def test_max_drawdown_kill_switch_stays_in_cash():
    prices = make_prices([100, 100, 120, 100, 90, 130, 150])

    result = run_backtest(prices, BuyAndHold(), risk=RiskLimits(max_drawdown=0.20))

    # Peak equity is at 120; 90 is 25% below it, so the switch fires there.
    assert result.risk_events["rule"].tolist() == ["max_drawdown"]
    assert result.risk_events["date"].iloc[0] == prices.index[4]
    # Sold at the next open (130) and never bought back, even at 150.
    assert result.trades["side"].tolist() == ["buy", "sell"]
    assert result.equity.iloc[-1] == result.equity.iloc[-2]


def test_max_position_caps_every_target():
    prices = make_prices([100, 100, 110])

    result = run_backtest(
        prices, BuyAndHold(), initial_cash=10_000, risk=RiskLimits(max_position=0.5)
    )

    assert result.trades["value"].iloc[0] == pytest.approx(5_000)


def test_average_cost_blends_buys():
    manager = RiskManager(RiskLimits())
    day = pd.Timestamp("2024-01-01")
    manager.record_fill(Trade(day, "buy", 10, 100.0, 1000.0, 0.0), 0.0)
    manager.record_fill(Trade(day, "buy", 10, 110.0, 1100.0, 0.0), 10.0)
    assert manager.average_cost == pytest.approx(105)
    manager.record_fill(Trade(day, "sell", 5, 120.0, 600.0, 0.0), 20.0)
    assert manager.average_cost == pytest.approx(105)
    manager.record_fill(Trade(day, "sell", 15, 120.0, 1800.0, 0.0), 15.0)
    assert manager.average_cost == 0


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"stop_loss": 0}, "stop_loss must be between 0 and 1"),
        ({"stop_loss": 1.5}, "stop_loss must be between 0 and 1"),
        ({"max_drawdown": 1}, "max_drawdown must be between 0 and 1"),
        ({"take_profit": -0.1}, "take_profit must be positive"),
        ({"max_position": 0}, r"max_position must be in \(0, 1\]"),
    ],
)
def test_rejects_bad_limits(kwargs, message):
    with pytest.raises(RiskError, match=message):
        RiskLimits(**kwargs)
