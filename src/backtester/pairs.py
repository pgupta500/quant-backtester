"""Pairs trading: bet on the gap between two related stocks closing again.

Two stocks that usually move together, such as Coca-Cola and Pepsi, drift
apart now and then. Pairs trading buys the one that fell behind and sells
short the one that ran ahead, betting the gap (the spread) returns to normal.
Because one side is long and the other short, a market-wide move mostly
cancels out.

How the spread is measured: a rolling regression of log(A) on log(B) gives a
hedge ratio, such as 0.8, meaning A tends to move 0.8% for each 1% move in
B. The spread is how far today's log(A) sits from what that fit predicts,
and its z-score says how unusual today's gap is:

    z = -2.3: A is cheap relative to B -> long A, short B ("long the spread")
    z = +2.3: A is expensive          -> short A, long B ("short the spread")
    z back near 0: the gap has closed -> exit

Timing: a decision made at one day's close is traded at the next day's
close, so the strategy never trades at a price it used to decide. The hedge
ratio is fixed when a trade opens and kept until it closes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from backtester.data import validate_ohlcv
from backtester.metrics import (
    TRADING_DAYS_PER_YEAR,
    annualized_return,
    annualized_volatility,
    max_drawdown,
    sharpe_ratio,
    total_return,
)

ROUND_TRIP_COLUMNS = ("entry_date", "exit_date", "direction", "hedge_ratio", "return")


class PairsError(ValueError):
    """Raised when a pairs backtest is misconfigured or lacks data."""


def hedge_ratio(log_a: pd.Series, log_b: pd.Series, window: int) -> pd.Series:
    """Rolling regression slope of ``log_a`` on ``log_b``: cov(a, b) / var(b)."""
    covariance = log_a.rolling(window).cov(log_b)
    variance = log_b.rolling(window).var()
    return (covariance / variance.where(variance > 0)).rename("hedge_ratio")


def spread_zscore(
    close_a: pd.Series, close_b: pd.Series, window: int
) -> tuple[pd.Series, pd.Series]:
    """Return (hedge ratio, z-score of the spread), both using past data only.

    Each day fits ``log A = intercept + ratio * log B`` over the last
    ``window`` days. The spread is today's leftover (residual) from that fit,
    and the z-score divides it by the typical size of the leftovers, which for
    a regression is ``sqrt(var(A) - ratio * cov(A, B))``.

    Using the residual, not ``log A - ratio * log B``, matters: log prices are
    around 4 to 5, so a small daily change in the ratio would otherwise move
    the spread more than the gap being traded.
    """
    log_a, log_b = np.log(close_a), np.log(close_b)
    beta = hedge_ratio(log_a, log_b, window)
    residual = (log_a - log_a.rolling(window).mean()) - beta * (
        log_b - log_b.rolling(window).mean()
    )
    residual_var = log_a.rolling(window).var() - beta * log_a.rolling(window).cov(log_b)
    residual_std = np.sqrt(residual_var.where(residual_var > 1e-12))
    return beta, (residual / residual_std).rename("z_score")


def next_position(current: int, z: float, entry_z: float, exit_z: float) -> int:
    """The position to hold after seeing today's z-score.

    1 is long the spread, -1 short, 0 flat. Example with entry 2, exit 0.5:
    flat and z = -2.3 -> 1; long and z = -1.0 -> stay long; long and
    z = -0.4 -> 0, because the gap has mostly closed.
    """
    if math.isnan(z):
        return current
    if current == 1 and z > -exit_z:
        current = 0
    elif current == -1 and z < exit_z:
        current = 0
    if current == 0:
        if z < -entry_z:
            return 1
        if z > entry_z:
            return -1
    return current


@dataclass(frozen=True)
class PairsResult:
    """Everything a pairs backtest produced.

    Attributes:
        name: Label such as "Pairs KO/PEP".
        equity: Account value at each close.
        decisions: Position chosen at each close (traded a day later).
        positions: Position actually held at each close.
        hedge_ratio: Rolling hedge ratio at each close.
        z_score: Spread z-score at each close.
        trades: One row per round trip: entry, exit, direction, return.
        initial_cash: Starting cash.
        turnover_value: Total dollar value traded across both legs.
    """

    name: str
    equity: pd.Series
    decisions: pd.Series
    positions: pd.Series
    hedge_ratio: pd.Series
    z_score: pd.Series
    trades: pd.DataFrame
    initial_cash: float
    turnover_value: float

    @property
    def returns(self) -> pd.Series:
        previous = self.equity.shift(1).fillna(self.initial_cash)
        return (self.equity / previous - 1).rename("returns")

    def summary(self, risk_free_rate: float = 0.0) -> pd.Series:
        """The usual metrics, with win rate counted per round trip."""
        years = len(self.equity) / TRADING_DAYS_PER_YEAR
        closed = self.trades.dropna(subset=["exit_date"])
        return pd.Series(
            {
                "total_return": total_return(self.equity, self.initial_cash),
                "annualized_return": annualized_return(self.equity, self.initial_cash),
                "annualized_volatility": annualized_volatility(self.returns),
                "sharpe_ratio": sharpe_ratio(self.returns, risk_free_rate),
                "max_drawdown": max_drawdown(self.equity),
                "win_rate": (
                    float((closed["return"] > 0).mean()) if len(closed) else math.nan
                ),
                "turnover": self.turnover_value / float(self.equity.mean()) / years,
                "trades": float(len(self.trades)),
            },
            name=self.name,
        )


def run_pairs_backtest(
    prices_a: pd.DataFrame,
    prices_b: pd.DataFrame,
    window: int = 60,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    initial_cash: float = 100_000.0,
    commission_rate: float = 0.0,
    names: tuple[str, str] = ("A", "B"),
) -> PairsResult:
    """Backtest a market-neutral pairs trade between two price histories.

    Each trade puts the account's value to work across both legs, split by
    the hedge ratio: long the spread with a ratio of 0.8 means 1 / 1.8 = 56%
    long A and 0.8 / 1.8 = 44% short B. Commission is charged on the value
    traded in both legs.

    Args:
        prices_a, prices_b: Daily OHLCV data. Only shared dates are used.
        window: Days for the hedge ratio and the spread's z-score.
        entry_z: Open a trade when the z-score goes beyond plus or minus this.
        exit_z: Close it once the z-score is back within plus or minus this.
        initial_cash: Starting cash.
        commission_rate: Fee as a fraction of the value traded.
        names: Tickers for labels, e.g. ("KO", "PEP").
    """
    if not isinstance(window, int) or isinstance(window, bool) or window < 3:
        raise PairsError(f"window must be an integer of at least 3, got {window!r}")
    if not 0 <= exit_z < entry_z:
        raise PairsError(
            f"Need 0 <= exit_z < entry_z, got exit_z={exit_z}, entry_z={entry_z}"
        )
    close = pd.concat(
        [validate_ohlcv(prices_a)["close"], validate_ohlcv(prices_b)["close"]],
        axis=1,
        join="inner",
        keys=["a", "b"],
    )
    if len(close) <= window:
        raise PairsError(f"Need more than {window} shared dates, got {len(close)}")

    beta, z = spread_zscore(close["a"], close["b"], window)
    returns = close.pct_change().fillna(0.0)

    equity = initial_cash
    held = 0  # position held now
    decided = 0  # position chosen at the last close, traded at the next one
    locked_beta = math.nan
    turnover_value = 0.0
    equity_path, decisions, positions, trips = [], [], [], []
    open_trip = None

    for i, date in enumerate(close.index):
        # 1. Earn today's return on the position held since yesterday's close.
        if held:
            leg_a = returns["a"].iloc[i]
            leg_b = returns["b"].iloc[i]
            gross = 1 + abs(locked_beta)
            equity *= 1 + held * (leg_a - locked_beta * leg_b) / gross

        # 2. Trade at today's close to the position decided yesterday.
        if decided != held:
            traded = abs(decided - held) * equity  # both legs together
            turnover_value += traded
            equity -= traded * commission_rate
            if held and open_trip is not None:
                open_trip["exit_date"] = date
                open_trip["return"] = equity / open_trip.pop("equity") - 1
                trips.append(open_trip)
                open_trip = None
            if decided:
                locked_beta = float(beta.iloc[i - 1])
                open_trip = {
                    "entry_date": date,
                    "direction": "long spread" if decided == 1 else "short spread",
                    "hedge_ratio": locked_beta,
                    "equity": equity,
                }
            held = decided

        # 3. Decide at today's close; the trade happens at tomorrow's close.
        decided = next_position(decided, float(z.iloc[i]), entry_z, exit_z)
        equity_path.append(equity)
        decisions.append(decided)
        positions.append(held)

    if open_trip is not None:  # Still open at the end: report it, unfinished.
        open_trip["exit_date"] = pd.NaT
        open_trip["return"] = equity / open_trip.pop("equity") - 1
        trips.append(open_trip)

    index = close.index
    return PairsResult(
        name=f"Pairs {names[0]}/{names[1]}",
        equity=pd.Series(equity_path, index=index, name="equity"),
        decisions=pd.Series(decisions, index=index, name="decision"),
        positions=pd.Series(positions, index=index, name="position"),
        hedge_ratio=beta,
        z_score=z,
        trades=pd.DataFrame(trips, columns=list(ROUND_TRIP_COLUMNS)),
        initial_cash=float(initial_cash),
        turnover_value=turnover_value,
    )
