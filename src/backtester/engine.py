"""The backtest engine: replay history one day at a time.

The engine connects the other modules:

1. The strategy reads the whole price history once and returns a target
   position for each day, decided at that day's close.
2. The engine walks forward through the days. Each morning it trades at the
   open to reach the position decided the evening before, then marks the
   portfolio's value at the close.

Trading at the next day's open, not the same day's close, is what keeps the
backtest honest. A signal computed from today's close can't be acted on at
that same close, because the close isn't known until the market has shut.
Using it a day late avoids look-ahead bias.

Example with three days and a strategy that switches on at the first close:

    day 1: signal = 1 at the close; no trade yet; equity = cash
    day 2: buy at day 2's open; equity marked at day 2's close
    day 3: still fully invested; equity marked at day 3's close
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from backtester.data import validate_ohlcv
from backtester.portfolio import Portfolio
from backtester.risk import RISK_EVENT_COLUMNS, RiskLimits, RiskManager
from backtester.strategy import Strategy


@dataclass(frozen=True)
class BacktestResult:
    """Everything a backtest produced.

    Attributes:
        strategy_name: Label of the strategy that was tested.
        equity: Portfolio value at each day's close.
        signals: Target position the strategy chose at each day's close.
        trades: One row per executed trade (see ``Portfolio.trade_log``).
        initial_cash: Starting cash.
        risk_events: One row per risk limit that fired (see ``RiskLimits``).
    """

    strategy_name: str
    equity: pd.Series
    signals: pd.Series
    trades: pd.DataFrame
    initial_cash: float
    risk_events: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=list(RISK_EVENT_COLUMNS))
    )

    @property
    def returns(self) -> pd.Series:
        """Daily percentage change of equity. The first day is 0."""
        previous = self.equity.shift(1).fillna(self.initial_cash)
        return (self.equity / previous - 1).rename("returns")

    @property
    def final_equity(self) -> float:
        return float(self.equity.iloc[-1])

    @property
    def total_return(self) -> float:
        """Growth over the whole period, e.g. 0.25 for +25%."""
        return self.final_equity / self.initial_cash - 1


def run_backtest(
    prices: pd.DataFrame,
    strategy: Strategy,
    initial_cash: float = 100_000.0,
    commission_rate: float = 0.0,
    slippage_rate: float = 0.0,
    risk: RiskLimits | None = None,
) -> BacktestResult:
    """Simulate trading ``strategy`` on ``prices``.

    Args:
        prices: Daily OHLCV data, e.g. from ``load_csv`` or ``download_prices``.
        strategy: Decides the target position at each close.
        initial_cash: Starting cash.
        commission_rate: Fee per trade as a fraction of its value.
        slippage_rate: Fill price penalty as a fraction of the open.
        risk: Optional stop-loss, take-profit, drawdown and position limits.

    Returns:
        A ``BacktestResult`` with the equity curve, signals and trades.
    """
    prices = validate_ohlcv(prices)
    signals = strategy.target_positions(prices)
    portfolio = Portfolio(
        initial_cash=initial_cash,
        commission_rate=commission_rate,
        slippage_rate=slippage_rate,
    )

    risk_manager = RiskManager(risk or RiskLimits())

    equity = []
    pending_target = None  # Decided at yesterday's close, traded at today's open.
    for day in prices.itertuples():
        if pending_target is not None:
            shares_before = portfolio.shares
            trade = portfolio.rebalance(day.Index, day.open, pending_target)
            if trade is not None:
                risk_manager.record_fill(trade, shares_before)
        value = portfolio.equity(day.close)
        equity.append(value)
        risk_manager.check(day.Index, day.close, value, portfolio.shares)
        pending_target = risk_manager.target(float(signals.loc[day.Index]))
    # The final day's signal is never traded: there is no next open.

    return BacktestResult(
        strategy_name=strategy.name,
        equity=pd.Series(equity, index=prices.index, name="equity"),
        signals=signals,
        trades=portfolio.trade_log(),
        initial_cash=portfolio.initial_cash,
        risk_events=risk_manager.event_log(),
    )
