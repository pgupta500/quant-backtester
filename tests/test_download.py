from datetime import date

import pandas as pd
import pytest

from backtester.data import DataError
from backtester.download import cache_file, download_prices


def yahoo_like_frame() -> pd.DataFrame:
    """Data shaped like yfinance's Ticker.history(): capitalized columns,
    extra columns and a time-zone-aware index."""
    index = pd.DatetimeIndex(
        ["2024-01-02 00:00", "2024-01-03 00:00", "2024-01-04 00:00"],
        tz="America/New_York",
        name="Date",
    )
    return pd.DataFrame(
        {
            "Open": [100.0, 101.0, 100.5],
            "High": [101.5, 102.0, 101.0],
            "Low": [99.5, 100.2, 99.8],
            "Close": [101.0, 100.6, 100.9],
            "Volume": [1_000_000, 1_100_000, 950_000],
            "Dividends": [0.0, 0.0, 0.0],
            "Stock Splits": [0.0, 0.0, 0.0],
        },
        index=index,
    )


class FakeFetcher:
    """Stands in for Yahoo Finance and records every call it gets."""

    def __init__(self, frame: pd.DataFrame | None = None):
        self.frame = yahoo_like_frame() if frame is None else frame
        self.calls = []

    def __call__(self, ticker, start, end):
        self.calls.append((ticker, start, end))
        return self.frame.copy()


def test_downloads_and_normalizes(tmp_path):
    fetcher = FakeFetcher()

    prices = download_prices(
        "spy", "2024-01-02", "2024-01-05", cache_dir=tmp_path, fetcher=fetcher
    )

    assert fetcher.calls == [("SPY", date(2024, 1, 2), date(2024, 1, 5))]
    assert list(prices.columns) == ["open", "high", "low", "close", "volume"]
    assert prices.index.tz is None
    assert prices.index[0] == pd.Timestamp("2024-01-02")
    assert prices.loc["2024-01-03", "close"] == pytest.approx(100.6)


def test_writes_cache_file(tmp_path):
    download_prices(
        "SPY", "2024-01-02", "2024-01-05", cache_dir=tmp_path, fetcher=FakeFetcher()
    )

    path = cache_file("SPY", date(2024, 1, 2), date(2024, 1, 5), tmp_path)
    assert path.name == "SPY_2024-01-02_2024-01-05.csv"
    assert path.is_file()


def test_second_call_reads_cache_instead_of_downloading(tmp_path):
    fetcher = FakeFetcher()
    args = ("SPY", "2024-01-02", "2024-01-05")

    first = download_prices(*args, cache_dir=tmp_path, fetcher=fetcher)
    second = download_prices(*args, cache_dir=tmp_path, fetcher=fetcher)

    assert len(fetcher.calls) == 1
    pd.testing.assert_frame_equal(first, second)


def test_refresh_downloads_again(tmp_path):
    fetcher = FakeFetcher()
    args = ("SPY", "2024-01-02", "2024-01-05")

    download_prices(*args, cache_dir=tmp_path, fetcher=fetcher)
    download_prices(*args, cache_dir=tmp_path, fetcher=fetcher, refresh=True)

    assert len(fetcher.calls) == 2


def test_accepts_date_objects(tmp_path):
    fetcher = FakeFetcher()

    download_prices(
        "SPY", date(2024, 1, 2), date(2024, 1, 5), cache_dir=tmp_path, fetcher=fetcher
    )

    assert fetcher.calls[0][1:] == (date(2024, 1, 2), date(2024, 1, 5))


def test_empty_download_raises_and_caches_nothing(tmp_path):
    fetcher = FakeFetcher(frame=pd.DataFrame())

    with pytest.raises(DataError, match="No price data returned for XYZ"):
        download_prices(
            "XYZ", "2024-01-02", "2024-01-05", cache_dir=tmp_path, fetcher=fetcher
        )

    assert list(tmp_path.iterdir()) == []


def test_missing_columns_raise(tmp_path):
    fetcher = FakeFetcher(frame=yahoo_like_frame().drop(columns=["Volume"]))

    with pytest.raises(DataError, match="missing columns: volume"):
        download_prices(
            "SPY", "2024-01-02", "2024-01-05", cache_dir=tmp_path, fetcher=fetcher
        )


def test_bad_downloaded_data_is_rejected(tmp_path):
    frame = yahoo_like_frame()
    frame.loc[frame.index[1], "Close"] = -1.0
    fetcher = FakeFetcher(frame=frame)

    with pytest.raises(DataError, match="Non-positive prices on: 2024-01-03"):
        download_prices(
            "SPY", "2024-01-02", "2024-01-05", cache_dir=tmp_path, fetcher=fetcher
        )


@pytest.mark.parametrize(
    "ticker, start, end, message",
    [
        ("  ", "2024-01-02", "2024-01-05", "Ticker must not be empty"),
        ("SPY", "2024-01-05", "2024-01-02", "must be before"),
        ("SPY", "2024-01-02", "2024-01-02", "must be before"),
        ("SPY", "not-a-date", "2024-01-05", "Invalid date"),
    ],
)
def test_invalid_arguments_raise_before_downloading(
    tmp_path, ticker, start, end, message
):
    fetcher = FakeFetcher()

    with pytest.raises(DataError, match=message):
        download_prices(ticker, start, end, cache_dir=tmp_path, fetcher=fetcher)

    assert fetcher.calls == []
