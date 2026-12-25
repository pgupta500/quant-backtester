import math

import pandas as pd
import pytest

from backtester.indicators import bollinger_bands, rolling_zscore

CLOSES = pd.Series([10, 12, 11, 13, 9], dtype=float)


def test_zscore_matches_the_worked_example():
    z = rolling_zscore(CLOSES, window=4)
    assert z.iloc[:3].isna().all()
    assert z.iloc[3] == pytest.approx((13 - 11.5) / CLOSES.iloc[:4].std())
    assert z.iloc[4] == pytest.approx(-1.3175, abs=1e-4)


def test_zscore_is_nan_when_prices_do_not_move():
    z = rolling_zscore(pd.Series([5.0] * 6), window=3)
    assert z.isna().all()


def test_bollinger_bands_match_the_worked_example():
    bands = bollinger_bands(CLOSES, window=4, num_std=2)
    last = bands.iloc[-1]
    std = CLOSES.iloc[1:].std()
    assert last["middle"] == pytest.approx(11.25)
    assert last["upper"] == pytest.approx(11.25 + 2 * std)
    assert last["lower"] == pytest.approx(11.25 - 2 * std)
    assert last["percent_b"] == pytest.approx(0.1706, abs=1e-4)
    assert last["bandwidth"] == pytest.approx(4 * std / 11.25)


def test_close_above_the_upper_band_has_percent_b_above_one():
    closes = pd.Series([10, 10, 11, 10, 18], dtype=float)
    # Last window: average 12.25, std 3.86, so the 1-std upper band is 16.11.
    bands = bollinger_bands(closes, window=4, num_std=1)
    assert bands["percent_b"].iloc[-1] > 1


def test_indicators_have_no_look_ahead():
    longer = pd.concat([CLOSES, pd.Series([20.0, 1.0])], ignore_index=True)
    short_bands = bollinger_bands(CLOSES, window=3)
    long_bands = bollinger_bands(longer, window=3).iloc[: len(CLOSES)]
    pd.testing.assert_frame_equal(short_bands, long_bands)


def test_flat_prices_give_no_percent_b():
    bands = bollinger_bands(pd.Series([5.0] * 5), window=3)
    assert math.isnan(bands["percent_b"].iloc[-1])
    assert bands["upper"].iloc[-1] == bands["lower"].iloc[-1] == 5.0
