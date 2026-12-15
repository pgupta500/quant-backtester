"""Performance metrics for a finished backtest.

All return figures are fractions, so 0.12 means +12%. Annual figures assume
252 trading days a year unless ``periods_per_year`` says otherwise.

Worked example with three days of equity, starting from 100:

    equity:        100, 110, 99
    daily returns:   0, +10%, -10%
    total return:  99 / 100 - 1 = -1%
    peak so far:   100, 110, 110
    drawdown:        0,   0, 99 / 110 - 1 = -10%  -> max drawdown -10%
"""

from __future__ import annotations

import math

import pandas as pd

from backtester.engine import BacktestResult

TRADING_DAYS_PER_YEAR = 252


def total_return(equity: pd.Series, initial_cash: float) -> float:
    """Growth from the starting cash to the last equity value."""
    return float(equity.iloc[-1]) / initial_cash - 1


def annualized_return(
    equity: pd.Series,
    initial_cash: float,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """The yearly growth rate that compounds to the total return.

    A total of +21% over 504 trading days (two years) is +10% a year,
    because 1.10 * 1.10 = 1.21.
    """
    years = len(equity) / periods_per_year
    growth = 1 + total_return(equity, initial_cash)
    if growth <= 0:
        return -1.0
    return growth ** (1 / years) - 1


def annualized_volatility(
    returns: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR
) -> float:
    """Standard deviation of daily returns, scaled up to a year.

    Daily swings scale with the square root of time, so a 1% daily standard
    deviation is about 1% * sqrt(252) = 15.9% a year.
    """
    if len(returns) < 2:
        return 0.0
    return float(returns.std(ddof=1)) * math.sqrt(periods_per_year)


def sharpe_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Average excess return per unit of risk, on a yearly scale.

    ``risk_free_rate`` is a yearly rate such as 0.04 for 4%. Returns 0.0 when
    the returns never vary, since the ratio is undefined there.
    """
    if len(returns) < 2:
        return 0.0
    excess = returns - risk_free_rate / periods_per_year
    spread = float(excess.std(ddof=1))
    if spread == 0:
        return 0.0
    return float(excess.mean()) / spread * math.sqrt(periods_per_year)


def drawdown(equity: pd.Series) -> pd.Series:
    """How far equity sits below its highest value so far, each day.

    0 means a new high; -0.25 means 25% below the previous peak.
    """
    running_peak = equity.cummax()
    return (equity / running_peak - 1).rename("drawdown")


def max_drawdown(equity: pd.Series) -> float:
    """The worst peak-to-trough fall, as a negative fraction."""
    return float(drawdown(equity).min())


def win_rate(trades: pd.DataFrame) -> float:
    """Share of sells that made money after commissions.

    Each sell is compared with the average cost of the shares held, where
    buy commissions count as part of the cost. Example: buy 10 shares at 100
    (cost 1,000), then sell 5 at 110 for 550. The 5 shares cost 500, so that
    sell made 50 and counts as a win.

    Returns NaN when there are no sells, since nothing was closed out.
    """
    shares_held = 0.0
    cost_held = 0.0
    wins = 0
    sells = 0
    for trade in trades.itertuples():
        if trade.side == "buy":
            shares_held += trade.shares
            cost_held += trade.value + trade.commission
        else:
            average_cost = cost_held / shares_held if shares_held else 0.0
            cost_of_sold = average_cost * trade.shares
            profit = trade.value - trade.commission - cost_of_sold
            sells += 1
            wins += profit > 0
            shares_held -= trade.shares
            cost_held -= cost_of_sold
    if sells == 0:
        return float("nan")
    return wins / sells


def turnover(
    trades: pd.DataFrame,
    equity: pd.Series,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """How many times a year the portfolio's value is traded.

    Total value traded divided by average equity, per year. Buying 100k of
    stock with 100k of equity and holding it for a year is a turnover of 1.0.
    """
    average_equity = float(equity.mean())
    if trades.empty or average_equity == 0:
        return 0.0
    years = len(equity) / periods_per_year
    return float(trades["value"].sum()) / average_equity / years


def summarize(
    result: BacktestResult,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> pd.Series:
    """All metrics for one backtest, as a labeled Series."""
    returns = result.returns
    return pd.Series(
        {
            "total_return": total_return(result.equity, result.initial_cash),
            "annualized_return": annualized_return(
                result.equity, result.initial_cash, periods_per_year
            ),
            "annualized_volatility": annualized_volatility(returns, periods_per_year),
            "sharpe_ratio": sharpe_ratio(returns, risk_free_rate, periods_per_year),
            "max_drawdown": max_drawdown(result.equity),
            "win_rate": win_rate(result.trades),
            "turnover": turnover(result.trades, result.equity, periods_per_year),
            "trades": float(len(result.trades)),
        },
        name=result.strategy_name,
    )
