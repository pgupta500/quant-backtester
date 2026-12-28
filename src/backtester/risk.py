"""Risk limits that can override a strategy: stops, targets and a kill switch.

Pass a ``RiskLimits`` to ``run_backtest``. Each limit is checked at every
close; when one fires, the position is sold at the next day's open, the same
next-open timing the engine uses for every other trade.

    stop_loss=0.10      sell if the close is 10% below the average buy price
    take_profit=0.25    sell if the close is 25% above the average buy price
    max_drawdown=0.20   go to cash for good if equity falls 20% from its peak
    max_position=0.8    never hold more than 80% of the account

Worked example with ``stop_loss=0.10``: buy at 100, so the stop is at 90.
The close falls to 89, below 90, so the stop fires and the shares are sold
at the next open. After a stop or a target, the strategy must first turn its
signal off before it can buy again, so a trend strategy that still says
"in" doesn't buy straight back into the same falling stock.

The drawdown kill switch is stricter: once equity is 20% below its best
close, the backtest stays in cash until the end. It is the rule a trader
sets so that one bad run can't wipe out the account.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from backtester.portfolio import Trade

RISK_EVENT_COLUMNS = ("date", "rule", "price", "equity")


class RiskError(ValueError):
    """Raised when risk limits are misconfigured."""


@dataclass(frozen=True)
class RiskLimits:
    """Which limits to apply. ``None`` turns a limit off."""

    stop_loss: float | None = None
    take_profit: float | None = None
    max_drawdown: float | None = None
    max_position: float = 1.0

    def __post_init__(self):
        for label, value in (
            ("stop_loss", self.stop_loss),
            ("max_drawdown", self.max_drawdown),
        ):
            if value is not None and not 0 < value < 1:
                raise RiskError(f"{label} must be between 0 and 1, got {value}")
        if self.take_profit is not None and self.take_profit <= 0:
            raise RiskError(f"take_profit must be positive, got {self.take_profit}")
        if not 0 < self.max_position <= 1:
            raise RiskError(f"max_position must be in (0, 1], got {self.max_position}")


@dataclass
class RiskManager:
    """Applies ``RiskLimits`` day by day during a backtest."""

    limits: RiskLimits
    average_cost: float = 0.0
    peak_equity: float = 0.0
    waiting_for_reset: bool = False
    killed: bool = False
    events: list[dict] = field(default_factory=list)

    def record_fill(self, trade: Trade, shares_before: float) -> None:
        """Keep the average buy price of the shares held up to date.

        Example: hold 10 shares bought at 100, then buy 10 more at 110. The
        average cost becomes (10 * 100 + 10 * 110) / 20 = 105. Sells don't
        change the average; selling everything resets it.
        """
        shares_after = shares_before + (
            trade.shares if trade.side == "buy" else -trade.shares
        )
        if trade.side == "buy":
            cost = shares_before * self.average_cost + trade.shares * trade.price
            self.average_cost = cost / shares_after
        elif shares_after <= 1e-12:
            self.average_cost = 0.0

    def check(
        self, date: pd.Timestamp, close: float, equity: float, shares: float
    ) -> None:
        """Look at today's close and fire any limit that was crossed."""
        self.peak_equity = max(self.peak_equity, equity)
        limits = self.limits

        if (
            not self.killed
            and limits.max_drawdown is not None
            and equity < self.peak_equity * (1 - limits.max_drawdown)
        ):
            self.killed = True
            self._record(date, "max_drawdown", close, equity)
            return

        if shares <= 0 or self.waiting_for_reset or self.average_cost <= 0:
            return
        if limits.stop_loss is not None and close <= self.average_cost * (
            1 - limits.stop_loss
        ):
            self.waiting_for_reset = True
            self._record(date, "stop_loss", close, equity)
        elif limits.take_profit is not None and close >= self.average_cost * (
            1 + limits.take_profit
        ):
            self.waiting_for_reset = True
            self._record(date, "take_profit", close, equity)

    def target(self, signal: float) -> float:
        """The position to trade tomorrow, after applying the limits."""
        if self.killed:
            return 0.0
        if self.waiting_for_reset:
            if signal == 0:
                self.waiting_for_reset = False  # Signal reset: may buy again.
            return 0.0
        return min(signal, self.limits.max_position)

    def event_log(self) -> pd.DataFrame:
        return pd.DataFrame(self.events, columns=list(RISK_EVENT_COLUMNS))

    def _record(self, date, rule, price, equity) -> None:
        self.events.append(
            {"date": date, "rule": rule, "price": price, "equity": equity}
        )
