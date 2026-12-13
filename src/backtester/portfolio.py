"""Portfolio accounting: cash, shares, trading costs and a trade log.

A strategy only says what fraction of the portfolio it wants invested. The
portfolio turns that into real trades: it works out how many shares to buy or
sell, charges commission and slippage, and keeps cash and holdings consistent.

Two simplifications keep the model easy to reason about, and both are common
in research backtests: fractional shares are allowed, and the portfolio holds
a single asset, long only (no shorting, no borrowing).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

TRADE_COLUMNS = ("date", "side", "shares", "price", "value", "commission")


class PortfolioError(ValueError):
    """Raised for invalid portfolio settings or trade requests."""


@dataclass(frozen=True)
class Trade:
    """One executed trade.

    Attributes:
        date: Day the trade was filled.
        side: "buy" or "sell".
        shares: Number of shares traded, always positive.
        price: Fill price per share, after slippage.
        value: shares * price, before commission.
        commission: Fee paid for the trade.
    """

    date: pd.Timestamp
    side: str
    shares: float
    price: float
    value: float
    commission: float


class Portfolio:
    """Cash and a position in one asset, with trading costs.

    Args:
        initial_cash: Starting cash. Must be positive.
        commission_rate: Fee as a fraction of each trade's value, e.g. 0.001
            for 0.1%.
        slippage_rate: How much worse than the quoted price each fill is, as
            a fraction. Buys pay price * (1 + rate); sells get price * (1 - rate).
        min_trade_value: Trades smaller than this are skipped, so tiny
            rounding differences don't create a stream of dust trades.
    """

    def __init__(
        self,
        initial_cash: float = 100_000.0,
        commission_rate: float = 0.0,
        slippage_rate: float = 0.0,
        min_trade_value: float = 1.0,
    ):
        if initial_cash <= 0:
            raise PortfolioError(f"initial_cash must be positive, got {initial_cash}")
        for label, rate in (
            ("commission_rate", commission_rate),
            ("slippage_rate", slippage_rate),
        ):
            if not 0 <= rate < 1:
                raise PortfolioError(f"{label} must be in [0, 1), got {rate}")
        if min_trade_value < 0:
            raise PortfolioError(
                f"min_trade_value must not be negative, got {min_trade_value}"
            )

        self.initial_cash = float(initial_cash)
        self.commission_rate = float(commission_rate)
        self.slippage_rate = float(slippage_rate)
        self.min_trade_value = float(min_trade_value)

        self.cash = self.initial_cash
        self.shares = 0.0
        self.trades: list[Trade] = []

    def equity(self, price: float) -> float:
        """Total value at a given market price: cash plus holdings."""
        _check_price(price)
        return self.cash + self.shares * price

    def position(self, price: float) -> float:
        """Fraction of equity currently invested, from 0 to 1."""
        return self.shares * price / self.equity(price)

    def rebalance(
        self, date: pd.Timestamp, price: float, target_position: float
    ) -> Trade | None:
        """Trade so the invested fraction moves to ``target_position``.

        The target is measured against equity at the quoted ``price``. Buys
        are capped by available cash, including commission, so cash never
        goes negative.

        Returns:
            The executed trade, or None if no trade was needed.
        """
        _check_price(price)
        if not 0 <= target_position <= 1:
            raise PortfolioError(
                f"target_position must be between 0 and 1, got {target_position}"
            )

        target_shares = target_position * self.equity(price) / price
        difference = target_shares - self.shares

        if difference * price > self.min_trade_value:
            return self._buy(date, price, difference)
        if -difference * price > self.min_trade_value:
            return self._sell(date, price, -difference)
        return None

    def trade_log(self) -> pd.DataFrame:
        """All trades so far, one row each, oldest first."""
        return pd.DataFrame(
            [asdict(trade) for trade in self.trades], columns=list(TRADE_COLUMNS)
        )

    def _buy(self, date: pd.Timestamp, price: float, shares: float) -> Trade | None:
        fill_price = price * (1 + self.slippage_rate)
        # Most shares the cash can pay for once commission is added.
        affordable = self.cash / (fill_price * (1 + self.commission_rate))
        shares = min(shares, affordable)
        if shares * fill_price <= self.min_trade_value:
            return None

        value = shares * fill_price
        commission = value * self.commission_rate
        # Guard against floating-point dust pushing cash just below zero.
        self.cash = max(self.cash - value - commission, 0.0)
        self.shares += shares
        return self._record(date, "buy", shares, fill_price, value, commission)

    def _sell(self, date: pd.Timestamp, price: float, shares: float) -> Trade:
        shares = min(shares, self.shares)
        fill_price = price * (1 - self.slippage_rate)
        value = shares * fill_price
        commission = value * self.commission_rate
        self.cash += value - commission
        self.shares -= shares
        return self._record(date, "sell", shares, fill_price, value, commission)

    def _record(self, date, side, shares, price, value, commission) -> Trade:
        trade = Trade(pd.Timestamp(date), side, shares, price, value, commission)
        self.trades.append(trade)
        return trade


def _check_price(price: float) -> None:
    if not price > 0:
        raise PortfolioError(f"price must be positive, got {price}")
