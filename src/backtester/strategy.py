"""Trading strategies: turn price history into target positions.

A strategy answers one question for every trading day: "how much of the
portfolio should be invested in this asset, given everything known at the
close of that day?" The answer is a number between 0 (all cash) and 1 (fully
invested). Strategies only decide; buying, selling and costs belong to the
portfolio and engine in later modules.

The base class uses the template method pattern: subclasses implement
``compute_positions`` with the trading logic, and the public
``target_positions`` method wraps it with checks that every strategy must
pass, so a buggy strategy fails here instead of corrupting a backtest.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

from backtester.data import DataError


class StrategyError(ValueError):
    """Raised when a strategy is misconfigured or returns invalid positions."""


class Strategy(ABC):
    """Base class for long-only, single-asset strategies."""

    @property
    def name(self) -> str:
        """Short label used in reports and charts."""
        return type(self).__name__

    def target_positions(self, prices: pd.DataFrame) -> pd.Series:
        """Return the target position for every date in ``prices``.

        Args:
            prices: Validated OHLCV data, as returned by ``load_csv`` or
                ``download_prices``.

        Returns:
            A float Series on the same date index, with values from 0 to 1.
            The value on day t may use only data up to and including day t;
            the engine trades on it the following day, which avoids
            look-ahead bias.

        Raises:
            StrategyError: If the result has the wrong dates, missing values
                or values outside 0 to 1.
        """
        if "close" not in prices.columns:
            raise DataError("Price data must have a 'close' column")

        positions = self.compute_positions(prices)

        if not isinstance(positions, pd.Series) or not positions.index.equals(
            prices.index
        ):
            raise StrategyError(
                f"{self.name} must return a Series on the same dates as the prices"
            )
        if positions.isna().any():
            raise StrategyError(f"{self.name} returned missing positions")
        if ((positions < 0) | (positions > 1)).any():
            raise StrategyError(f"{self.name} returned positions outside 0 to 1")

        return positions.astype(float).rename("position")

    @abstractmethod
    def compute_positions(self, prices: pd.DataFrame) -> pd.Series:
        """Trading logic. Subclasses return one position per date."""


class BuyAndHold(Strategy):
    """Stay fully invested every day. The usual benchmark to beat."""

    def compute_positions(self, prices: pd.DataFrame) -> pd.Series:
        return pd.Series(1.0, index=prices.index)


class MovingAverageCrossover(Strategy):
    """Invest when the short moving average of the close is above the long one.

    A rising short-term average relative to the long-term one is a classic
    trend-following signal. Until enough history exists to compute the long
    average (the warm-up period), the strategy stays in cash.

    Args:
        short_window: Days in the fast moving average.
        long_window: Days in the slow moving average. Must be larger.
    """

    def __init__(self, short_window: int = 50, long_window: int = 200):
        for label, window in (
            ("short_window", short_window),
            ("long_window", long_window),
        ):
            if not isinstance(window, int) or isinstance(window, bool) or window < 1:
                raise StrategyError(
                    f"{label} must be a positive integer, got {window!r}"
                )
        if short_window >= long_window:
            raise StrategyError(
                f"short_window ({short_window}) must be smaller than "
                f"long_window ({long_window})"
            )
        self.short_window = short_window
        self.long_window = long_window

    @property
    def name(self) -> str:
        return f"MA crossover ({self.short_window}/{self.long_window})"

    def compute_positions(self, prices: pd.DataFrame) -> pd.Series:
        close = prices["close"]
        # rolling().mean() looks backward only, so day t never sees day t+1.
        short_ma = close.rolling(self.short_window).mean()
        long_ma = close.rolling(self.long_window).mean()
        # During warm-up the long average is NaN, and NaN > x is False: cash.
        return (short_ma > long_ma).astype(float)
