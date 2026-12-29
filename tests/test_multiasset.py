import pandas as pd
import pytest

from backtester.multiasset import PortfolioBacktestError, run_portfolio_backtest


def make_prices(closes, start="2024-01-01") -> pd.DataFrame:
    """Opens equal closes, so fills are easy to check by hand."""
    index = pd.bdate_range(start, periods=len(closes), name="date")
    close = pd.Series(closes, index=index, dtype=float)
    return pd.DataFrame(
        {"open": close, "high": close, "low": close, "close": close, "volume": 1000.0}
    )


def months_of_prices(monthly_prices, days_per_month=21):
    """Daily prices that hold each value for a month of business days."""
    closes = [price for price in monthly_prices for _ in range(days_per_month)]
    return make_prices(closes)


def test_buys_target_weights_on_the_first_day():
    prices = {"SPY": make_prices([100, 100]), "TLT": make_prices([50, 50])}

    result = run_portfolio_backtest(prices, {"SPY": 0.6, "TLT": 0.4})

    first = result.trades.set_index("ticker")
    assert first.loc["SPY", "value"] == pytest.approx(60_000)
    assert first.loc["TLT", "value"] == pytest.approx(40_000)
    assert result.weights.iloc[0].tolist() == pytest.approx([0.6, 0.4])


def test_monthly_rebalance_matches_the_worked_example():
    # SPY rises 20% in January; TLT stays flat. Rebalance on Feb 1.
    spy = make_prices([100] * 5 + [120] * 40)
    tlt = make_prices([50] * 45)

    result = run_portfolio_backtest({"SPY": spy, "TLT": tlt}, {"SPY": 0.6, "TLT": 0.4})

    rebalance = result.trades[result.trades["date"] == pd.Timestamp("2024-02-01")]
    trades = rebalance.set_index("ticker")
    assert trades.loc["SPY", "side"] == "sell"
    assert trades.loc["SPY", "value"] == pytest.approx(4_800)
    assert trades.loc["TLT", "side"] == "buy"
    assert trades.loc["TLT", "value"] == pytest.approx(4_800)
    assert result.weights.loc["2024-02-01"].tolist() == pytest.approx([0.6, 0.4])
    # Before the rebalance, SPY had drifted to 64%.
    assert result.weights.loc["2024-01-31", "SPY"] == pytest.approx(72 / 112)


def test_never_rebalance_lets_weights_drift():
    spy = make_prices([100] * 5 + [120] * 40)
    tlt = make_prices([50] * 45)

    result = run_portfolio_backtest(
        {"SPY": spy, "TLT": tlt}, {"SPY": 0.6, "TLT": 0.4}, rebalance="never"
    )

    assert len(result.trades) == 2
    assert result.weights.iloc[-1]["SPY"] == pytest.approx(72 / 112)


def test_equal_weights_by_default():
    prices = {name: make_prices([10, 10]) for name in ("A", "B", "C", "D")}
    result = run_portfolio_backtest(prices)
    assert result.target_weights == {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25}


def test_weights_below_one_keep_cash():
    prices = {"SPY": make_prices([100, 200])}
    result = run_portfolio_backtest(prices, {"SPY": 0.5}, rebalance="never")
    # Half in SPY doubles; half stays in cash: 50k * 2 + 50k = 150k.
    assert result.equity.iloc[-1] == pytest.approx(150_000)


def test_rebalancing_a_seesaw_beats_holding():
    # A and B take turns doubling and halving each month; rebalancing back to
    # 50/50 buys whichever just fell, so it gains while holding goes nowhere.
    a = months_of_prices([100, 200, 100, 200, 100])
    b = months_of_prices([100, 50, 100, 50, 100])
    held = run_portfolio_backtest({"A": a, "B": b}, rebalance="never")
    rebalanced = run_portfolio_backtest({"A": a, "B": b}, rebalance="monthly")

    assert held.equity.iloc[-1] == pytest.approx(100_000)
    assert rebalanced.equity.iloc[-1] > held.equity.iloc[-1]


def test_costs_lower_the_result():
    a = months_of_prices([100, 200, 100])
    b = months_of_prices([100, 50, 100])
    free = run_portfolio_backtest({"A": a, "B": b})
    costly = run_portfolio_backtest({"A": a, "B": b}, commission_rate=0.01)
    assert costly.equity.iloc[-1] < free.equity.iloc[-1]


def test_summary_reports_portfolio_metrics():
    a = months_of_prices([100, 200, 100])
    b = months_of_prices([100, 50, 100])
    summary = run_portfolio_backtest({"A": a, "B": b}).summary()
    assert summary["trades"] > 2
    assert 0 <= summary["win_rate"] <= 1
    assert summary.name == "Portfolio (A 50%, B 50%, monthly)"


def test_uses_only_shared_dates():
    prices = {
        "A": make_prices([10] * 10),
        "B": make_prices([20] * 10, start="2024-01-08"),
    }
    result = run_portfolio_backtest(prices)
    assert result.equity.index[0] == pd.Timestamp("2024-01-08")


@pytest.mark.parametrize(
    "weights, rebalance, message",
    [
        ({"SPY": 0.7, "TLT": 0.5}, "monthly", "more than 1"),
        ({"SPY": -0.1}, "monthly", "can't be negative"),
        ({"QQQ": 0.5}, "monthly", "No prices for: QQQ"),
        ({"SPY": 0.0}, "monthly", "At least one weight"),
        (None, "yearly", "rebalance must be one of"),
    ],
)
def test_rejects_bad_settings(weights, rebalance, message):
    prices = {"SPY": make_prices([100, 101]), "TLT": make_prices([50, 51])}
    with pytest.raises(PortfolioBacktestError, match=message):
        run_portfolio_backtest(prices, weights, rebalance=rebalance)
