"""Download daily prices from Yahoo Finance, with a local CSV cache.

Downloading the same history on every run is slow and makes results depend on
the network. The first download for a ticker and date range is saved as a CSV
file; later calls read that file instead, so tests and reruns work offline and
always see exactly the same data.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from pathlib import Path

import pandas as pd

from backtester.data import REQUIRED_COLUMNS, DataError, load_csv, validate_ohlcv

DEFAULT_CACHE_DIR = Path("data/cache")

# A fetcher takes (ticker, start, end) and returns raw daily price data.
Fetcher = Callable[[str, date, date], pd.DataFrame]


def download_prices(
    ticker: str,
    start: str | date,
    end: str | date,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    refresh: bool = False,
    fetcher: Fetcher | None = None,
) -> pd.DataFrame:
    """Return validated daily OHLCV data for a ticker, using the cache if possible.

    Args:
        ticker: Symbol such as "SPY" or "AAPL". Case doesn't matter.
        start: First date to include, e.g. "2020-01-01".
        end: Date to stop before (exclusive), matching Yahoo Finance.
        cache_dir: Folder where downloaded CSV files are kept.
        refresh: If True, download again even when a cached file exists.
        fetcher: Function that does the actual download. Defaults to Yahoo
            Finance; tests pass a fake one so they never touch the network.

    Returns:
        The same format as ``load_csv``: a date-indexed DataFrame with float
        columns open, high, low, close and volume.

    Raises:
        DataError: If the arguments are invalid, nothing was returned, or the
            downloaded data fails validation.
    """
    ticker = ticker.strip().upper()
    if not ticker:
        raise DataError("Ticker must not be empty")

    start_date, end_date = _to_date(start), _to_date(end)
    if start_date >= end_date:
        raise DataError(f"Start date {start_date} must be before end date {end_date}")

    cache_path = cache_file(ticker, start_date, end_date, cache_dir)
    if cache_path.is_file() and not refresh:
        return load_csv(cache_path)

    fetch = fetcher or fetch_from_yahoo
    raw = fetch(ticker, start_date, end_date)
    if raw is None or raw.empty:
        raise DataError(f"No price data returned for {ticker}")

    prices = validate_ohlcv(_normalize(raw))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(cache_path, index_label="date")
    return prices


def cache_file(
    ticker: str, start: date, end: date, cache_dir: str | Path = DEFAULT_CACHE_DIR
) -> Path:
    """Path of the cached CSV for one ticker and date range."""
    return Path(cache_dir) / f"{ticker}_{start.isoformat()}_{end.isoformat()}.csv"


def fetch_from_yahoo(ticker: str, start: date, end: date) -> pd.DataFrame:
    """Download daily prices from Yahoo Finance.

    Prices are adjusted for splits and dividends (``auto_adjust=True``), so
    returns computed from them reflect what an investor actually earned.
    """
    import yfinance as yf  # Imported here so the rest of the package works offline.

    return yf.Ticker(ticker).history(start=start, end=end, auto_adjust=True)


def _normalize(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn a raw download into lowercase OHLCV columns on a plain date index."""
    df = raw.rename(columns=lambda name: str(name).strip().lower().replace(" ", "_"))

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise DataError(f"Downloaded data is missing columns: {', '.join(missing)}")

    # Yahoo timestamps carry the exchange's time zone. For daily bars only the
    # calendar date matters, and dropping the zone keeps cached files simple.
    index = pd.DatetimeIndex(df.index)
    if index.tz is not None:
        index = index.tz_localize(None)
    # Drop any inferred frequency too: trading days have gaps, and a cached
    # file read back with load_csv has no frequency either.
    df.index = pd.DatetimeIndex(index.normalize().values, name="date")

    return df.loc[:, list(REQUIRED_COLUMNS)]


def _to_date(value: str | date) -> date:
    try:
        return pd.Timestamp(value).date()
    except (ValueError, TypeError) as exc:
        raise DataError(f"Invalid date: {value!r}") from exc
