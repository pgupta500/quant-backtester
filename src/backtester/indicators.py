"""Technical indicators shared by strategies and the dashboard.

Every indicator here looks backward only: the value on day t uses closes up
to and including day t, never later ones.

Worked example with closes 10, 12, 11, 13, 9 and a 4-day window:

    day 4: average of 10, 12, 11, 13 = 11.5, sample std = 1.29
           z-score = (13 - 11.5) / 1.29 = 1.16
    day 5: average of 12, 11, 13, 9 = 11.25, sample std = 1.71
           z-score = (9 - 11.25) / 1.71 = -1.32

With ``num_std=2``, day 5's Bollinger bands are 11.25 +/- 2 * 1.71, so
7.83 to 14.67. A close of 9 sits 17% of the way from the lower band to the
upper one, which is its %B of 0.17.
"""

from __future__ import annotations

import pandas as pd


def rolling_zscore(close: pd.Series, window: int) -> pd.Series:
    """How many standard deviations each close is from its moving average.

    The first ``window - 1`` days have no value (NaN). A window with no
    variation also gives NaN, since every close equals the average there.
    """
    average = close.rolling(window).mean()
    spread = close.rolling(window).std()
    return ((close - average) / spread.where(spread > 0)).rename("z_score")


def bollinger_bands(
    close: pd.Series, window: int = 20, num_std: float = 2.0
) -> pd.DataFrame:
    """Bollinger bands: a moving average with bands ``num_std`` deviations away.

    Returns a DataFrame with columns:
        middle: The moving average.
        upper, lower: middle plus or minus ``num_std`` standard deviations.
        percent_b: Where the close sits between the bands. 0 is the lower
            band, 1 the upper band, and values outside 0 to 1 are outside them.
        bandwidth: Band width as a fraction of the middle, a volatility gauge.
    """
    middle = close.rolling(window).mean()
    spread = close.rolling(window).std()
    upper = middle + num_std * spread
    lower = middle - num_std * spread
    width = (upper - lower).where(spread > 0)
    return pd.DataFrame(
        {
            "middle": middle,
            "upper": upper,
            "lower": lower,
            "percent_b": (close - lower) / width,
            "bandwidth": width / middle,
        }
    )
