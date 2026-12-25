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
from backtester.indicators import bollinger_bands, rolling_zscore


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
        _check_positive_int("short_window", short_window)
        _check_positive_int("long_window", long_window)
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


def _check_positive_int(label: str, value: object) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise StrategyError(f"{label} must be a positive integer, got {value!r}")


class Momentum(Strategy):
    """Invest when the price is higher than it was ``lookback`` days ago.

    Time-series momentum: assets that have gone up recently tend to keep
    going up for a while. Example with ``lookback=3``: if the close was 100
    three days ago and is 104 today, the 3-day return is +4%, which is above
    the default threshold of 0, so the strategy is invested.

    Args:
        lookback: Days between the two closes being compared.
        threshold: Minimum return over the lookback to be invested, e.g. 0.02
            to require at least +2%.
    """

    def __init__(self, lookback: int = 126, threshold: float = 0.0):
        _check_positive_int("lookback", lookback)
        self.lookback = lookback
        self.threshold = float(threshold)

    @property
    def name(self) -> str:
        return f"Momentum ({self.lookback}d)"

    def compute_positions(self, prices: pd.DataFrame) -> pd.Series:
        close = prices["close"]
        # shift() moves old closes forward, so day t compares with day t - lookback.
        past_return = close / close.shift(self.lookback) - 1
        # The first `lookback` days have no past close (NaN), so stay in cash.
        return (past_return > self.threshold).astype(float)


class MeanReversion(Strategy):
    """Buy unusually low prices and sell once they return to normal.

    Each day the close is turned into a z-score: how many standard deviations
    it sits from its recent moving average. The strategy buys when the z-score
    drops below ``entry_z`` and holds until it rises back above ``exit_z``.

    Example with a 20-day average of 100 and standard deviation of 5: a close
    of 92 has z = (92 - 100) / 5 = -1.6. That is below the default entry of
    -1.0, so the strategy buys. It keeps holding at 98 (z = -0.4) and sells
    once the close is back above 100 (z above 0).

    Args:
        window: Days in the moving average and standard deviation.
        entry_z: Buy when the z-score falls below this.
        exit_z: Sell when the z-score rises above this. Must be larger.
    """

    def __init__(self, window: int = 20, entry_z: float = -1.0, exit_z: float = 0.0):
        _check_positive_int("window", window)
        if window < 2:
            raise StrategyError("window must be at least 2 to measure spread")
        if entry_z >= exit_z:
            raise StrategyError(
                f"entry_z ({entry_z}) must be smaller than exit_z ({exit_z})"
            )
        self.window = window
        self.entry_z = float(entry_z)
        self.exit_z = float(exit_z)

    @property
    def name(self) -> str:
        return f"Mean reversion ({self.window}d)"

    def compute_positions(self, prices: pd.DataFrame) -> pd.Series:
        z_score = rolling_zscore(prices["close"], self.window)

        # Mark only the days where the decision changes, then carry each
        # decision forward until the next change. Days in between keep holding.
        signal = pd.Series(float("nan"), index=prices.index)
        signal[z_score < self.entry_z] = 1.0
        signal[z_score > self.exit_z] = 0.0
        return signal.ffill().fillna(0.0)


class BollingerReversion(Strategy):
    """Buy when the close drops below the lower Bollinger band.

    The bands sit ``num_std`` standard deviations above and below a moving
    average. A close below the lower band is unusually low for the recent
    past, so the strategy buys and expects a bounce. It sells when the close
    gets back to the middle band, or with ``exit_at="upper"`` only once it
    reaches the upper band, which holds longer and aims for a bigger move.

    Unlike ``MeanReversion``, it can also skip quiet markets: with
    ``min_bandwidth=0.05`` it only buys when the bands are at least 5% of the
    price apart, since a dip in a very calm market is often too small to pay
    for trading costs.

    Example with a 20-day average of 100, standard deviation of 2 and
    ``num_std=2``: the bands are 96 and 104. A close of 95 is below 96, so
    the strategy buys; it sells at 100 or above (middle exit) or at 104 or
    above (upper exit).

    Args:
        window: Days in the moving average and standard deviation.
        num_std: Band distance in standard deviations.
        exit_at: "middle" or "upper".
        min_bandwidth: Minimum band width, as a fraction of the middle band,
            needed to buy. 0 turns the filter off.
    """

    EXITS = ("middle", "upper")

    def __init__(
        self,
        window: int = 20,
        num_std: float = 2.0,
        exit_at: str = "middle",
        min_bandwidth: float = 0.0,
    ):
        _check_positive_int("window", window)
        if window < 2:
            raise StrategyError("window must be at least 2 to measure spread")
        if num_std <= 0:
            raise StrategyError(f"num_std must be positive, got {num_std}")
        if exit_at not in self.EXITS:
            raise StrategyError(f"exit_at must be 'middle' or 'upper', got {exit_at!r}")
        if min_bandwidth < 0:
            raise StrategyError(f"min_bandwidth can't be negative, got {min_bandwidth}")
        self.window = window
        self.num_std = float(num_std)
        self.exit_at = exit_at
        self.min_bandwidth = float(min_bandwidth)

    @property
    def name(self) -> str:
        return f"Bollinger reversion ({self.window}d, {self.num_std:g} std)"

    def compute_positions(self, prices: pd.DataFrame) -> pd.Series:
        close = prices["close"]
        bands = bollinger_bands(close, self.window, self.num_std)

        enter = (close < bands["lower"]) & (bands["bandwidth"] >= self.min_bandwidth)
        leave = close >= bands[self.exit_at]

        # Same idea as MeanReversion: mark changes, then carry them forward.
        signal = pd.Series(float("nan"), index=prices.index)
        signal[enter] = 1.0
        signal[leave] = 0.0
        return signal.ffill().fillna(0.0)
