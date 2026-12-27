"""Position sizing: decide how much to invest, not just whether to invest.

A strategy says "be in" or "be out". A sizer turns that into how much of the
account to put in, so a strategy can risk less when markets are wild.

Three sizers, each returning a scale from 0 to 1 for every day:

    FixedFraction(0.5)          always 50% of the signal
    VolatilityTarget(0.15)      aim for 15% yearly volatility
    FractionalKelly(0.5)        half of the Kelly bet

Worked example for ``VolatilityTarget(0.15)``: if the stock's recent daily
returns have a standard deviation of 1.89%, its yearly volatility is about
1.89% * sqrt(252) = 30%. Holding half a position gives 15%, so the scale is
0.15 / 0.30 = 0.5. When volatility falls to 10%, the scale would be 1.5, but
it is capped at 1 because the portfolio doesn't borrow.

Wrap any strategy with ``SizedStrategy`` to use a sizer:

    SizedStrategy(MovingAverageCrossover(50, 200), VolatilityTarget(0.15))
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

import pandas as pd

from backtester.metrics import TRADING_DAYS_PER_YEAR
from backtester.strategy import Strategy, StrategyError, _check_positive_int


class Sizer(ABC):
    """Turns price history into a position scale from 0 to 1 for each day."""

    @property
    def name(self) -> str:
        return type(self).__name__

    def scale(self, prices: pd.DataFrame) -> pd.Series:
        """The scale for each date. Uses data up to and including that date."""
        scale = self.compute_scale(prices)
        # Not enough history yet (NaN) means stay in cash.
        return scale.fillna(0.0).clip(lower=0.0, upper=1.0).rename("scale")

    @abstractmethod
    def compute_scale(self, prices: pd.DataFrame) -> pd.Series:
        """Sizing logic. May return NaN during warm-up and values above 1."""


class FixedFraction(Sizer):
    """Invest a fixed share of each signal, e.g. 0.5 for at most half in."""

    def __init__(self, fraction: float):
        if not 0 < fraction <= 1:
            raise StrategyError(f"fraction must be in (0, 1], got {fraction}")
        self.fraction = float(fraction)

    @property
    def name(self) -> str:
        return f"{self.fraction:.0%} fixed"

    def compute_scale(self, prices: pd.DataFrame) -> pd.Series:
        return pd.Series(self.fraction, index=prices.index)


def realized_volatility(
    close: pd.Series, window: int, periods_per_year: int = TRADING_DAYS_PER_YEAR
) -> pd.Series:
    """Yearly volatility of the last ``window`` daily returns, for each day."""
    daily = close.pct_change()
    return daily.rolling(window).std() * math.sqrt(periods_per_year)


class VolatilityTarget(Sizer):
    """Scale positions so expected yearly volatility is about ``target``.

    Args:
        target: Yearly volatility to aim for, e.g. 0.15 for 15%.
        window: Days of returns used to measure recent volatility.
    """

    def __init__(self, target: float = 0.15, window: int = 20):
        if target <= 0:
            raise StrategyError(f"target must be positive, got {target}")
        _check_positive_int("window", window)
        if window < 2:
            raise StrategyError("window must be at least 2 to measure volatility")
        self.target = float(target)
        self.window = window

    @property
    def name(self) -> str:
        return f"{self.target:.0%} vol target"

    def compute_scale(self, prices: pd.DataFrame) -> pd.Series:
        volatility = realized_volatility(prices["close"], self.window)
        return self.target / volatility.where(volatility > 0)


class FractionalKelly(Sizer):
    """Bet a fraction of the Kelly size estimated from recent returns.

    The Kelly bet for returns with average ``mean`` and variance ``var`` is
    ``mean / var``. Example: daily returns averaging 0.05% with a standard
    deviation of 1% give 0.0005 / 0.0001 = 5, which is far more than the
    account. Full Kelly is very aggressive and the estimates are noisy, so
    ``fraction=0.5`` bets half of it, and the result is capped at 1. A
    negative average gives 0: stay out.

    Args:
        fraction: Share of the Kelly bet, e.g. 0.5 for "half Kelly".
        window: Days of returns used to estimate mean and variance.
    """

    def __init__(self, fraction: float = 0.5, window: int = 60):
        if not 0 < fraction <= 1:
            raise StrategyError(f"fraction must be in (0, 1], got {fraction}")
        _check_positive_int("window", window)
        if window < 2:
            raise StrategyError("window must be at least 2 to measure variance")
        self.fraction = float(fraction)
        self.window = window

    @property
    def name(self) -> str:
        return f"{self.fraction:g} Kelly"

    def compute_scale(self, prices: pd.DataFrame) -> pd.Series:
        daily = prices["close"].pct_change()
        mean = daily.rolling(self.window).mean()
        variance = daily.rolling(self.window).var()
        return self.fraction * mean / variance.where(variance > 0)


class SizedStrategy(Strategy):
    """A strategy whose positions are scaled by a sizer.

    The final position is the strategy's position times the sizer's scale.
    Example: the crossover says 1 (fully in) and the volatility target says
    0.5, so the backtest holds 50%. When the crossover says 0, the position
    is 0 whatever the sizer says.
    """

    def __init__(self, strategy: Strategy, sizer: Sizer):
        self.strategy = strategy
        self.sizer = sizer

    @property
    def name(self) -> str:
        return f"{self.strategy.name}, {self.sizer.name}"

    def compute_positions(self, prices: pd.DataFrame) -> pd.Series:
        signal = self.strategy.target_positions(prices)
        return (signal * self.sizer.scale(prices)).clip(0.0, 1.0)
