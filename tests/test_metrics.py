import math

import pandas as pd
import pytest

from backtester.engine import run_backtest
from backtester.metrics import (
    annualized_return,
    annualized_volatility,
    drawdown,
    max_drawdown,
    sharpe_ratio,
    summarize,
    total_return,
    turnover,
    win_rate,
)
from backtester.portfolio import TRADE_COLUMNS
from backtester.strategy import BuyAndHold


def series(values) -> pd.Series:
    index = pd.bdate_range("2024-01-01", periods=len(values), name="date")
    return pd.Series(values, index=index, dtype=float)


def trades(rows) -> pd.DataFrame:
    """Build a trade log from (side, shares, price, commission) tuples."""
    records = [
        {
            "date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=i),
            "side": side,
            "shares": shares,
            "price": price,
            "value": shares * price,
            "commission": commission,
        }
        for i, (side, shares, price, commission) in enumerate(rows)
    ]
    return pd.DataFrame(records, columns=list(TRADE_COLUMNS))


def make_prices(closes) -> pd.DataFrame:
    df = pd.DataFrame({"open": closes, "close": closes}, index=series(closes).index)
    df["high"] = df["close"]
    df["low"] = df["close"]
    df["volume"] = 1000.0
    return df[["open", "high", "low", "close", "volume"]].astype(float)


def test_total_return():
    assert total_return(series([100, 110, 99]), 100) == pytest.approx(-0.01)


def test_annualized_return_compounds_over_two_years():
    # +21% over 504 days is two years of +10%.
    equity = series([100.0] * 503 + [121.0])
    assert annualized_return(equity, 100) == pytest.approx(0.10)


def test_annualized_return_of_total_loss_is_minus_one():
    assert annualized_return(series([100, 0]), 100) == -1.0


def test_annualized_volatility_scales_by_square_root_of_time():
    returns = series([0.01, -0.01, 0.01, -0.01])
    daily = returns.std(ddof=1)
    assert annualized_volatility(returns) == pytest.approx(daily * math.sqrt(252))


def test_volatility_of_a_single_return_is_zero():
    assert annualized_volatility(series([0.05])) == 0.0


def test_sharpe_ratio_matches_hand_calculation():
    returns = series([0.02, 0.0, 0.01, -0.01])
    # mean 0.005, sample std ~0.012910
    expected = 0.005 / returns.std(ddof=1) * math.sqrt(252)
    assert sharpe_ratio(returns) == pytest.approx(expected)


def test_sharpe_ratio_subtracts_risk_free_rate():
    returns = series([0.02, 0.0, 0.01, -0.01])
    with_rate = sharpe_ratio(returns, risk_free_rate=0.0252)
    # 0.0252 / 252 = 0.0001 a day comes off the mean.
    expected = (0.005 - 0.0001) / returns.std(ddof=1) * math.sqrt(252)
    assert with_rate == pytest.approx(expected)


def test_sharpe_ratio_is_zero_when_returns_never_change():
    assert sharpe_ratio(series([0.001, 0.001, 0.001])) == 0.0


def test_drawdown_measures_distance_from_running_peak():
    equity = series([100, 120, 90, 130, 117])
    assert drawdown(equity).tolist() == pytest.approx([0, 0, -0.25, 0, -0.10])
    assert max_drawdown(equity) == pytest.approx(-0.25)


def test_max_drawdown_is_zero_when_equity_only_rises():
    assert max_drawdown(series([100, 101, 102])) == 0.0


def test_win_rate_counts_profitable_sells():
    log = trades(
        [
            ("buy", 10, 100, 0),  # cost 1,000, average 100
            ("sell", 5, 110, 0),  # made 50: win
            ("sell", 5, 90, 0),  # lost 50: loss
            ("buy", 4, 50, 0),
            ("sell", 4, 60, 0),  # made 40: win
        ]
    )
    assert win_rate(log) == pytest.approx(2 / 3)


def test_win_rate_counts_commissions_as_cost():
    # Price rises 1, but 2 of commission on each side turns it into a loss.
    log = trades([("buy", 1, 100, 2), ("sell", 1, 101, 2)])
    assert win_rate(log) == 0.0


def test_win_rate_is_nan_without_sells():
    assert math.isnan(win_rate(trades([("buy", 1, 100, 0)])))


def test_turnover_of_one_full_buy_held_for_a_year():
    equity = series([100_000.0] * 252)
    log = trades([("buy", 1000, 100, 0)])
    assert turnover(log, equity) == pytest.approx(1.0)


def test_turnover_without_trades_is_zero():
    assert turnover(trades([]), series([100, 100])) == 0.0


def test_summarize_reports_every_metric_for_a_backtest():
    prices = make_prices([100, 100, 110, 99, 121])
    result = run_backtest(prices, BuyAndHold(), initial_cash=10_000)

    summary = summarize(result)

    assert summary.name == "BuyAndHold"
    assert list(summary.index) == [
        "total_return",
        "annualized_return",
        "annualized_volatility",
        "sharpe_ratio",
        "max_drawdown",
        "win_rate",
        "turnover",
        "trades",
    ]
    # Bought at 100 on day 2, so the final value is 10,000 * 1.21.
    assert summary["total_return"] == pytest.approx(0.21)
    assert summary["max_drawdown"] == pytest.approx(99 / 110 - 1)
    assert summary["trades"] == 1
    assert math.isnan(summary["win_rate"])
