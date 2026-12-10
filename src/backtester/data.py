"""Load and validate daily OHLCV (open, high, low, close, volume) price data.

Every other part of the backtester assumes its price data is clean: one row per
trading day, dates in ascending order, no gaps in the values, and prices that
make sense. This module is the single place where that is checked, so bad data
fails loudly here instead of producing misleading backtest results later.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PRICE_COLUMNS = ("open", "high", "low", "close")
REQUIRED_COLUMNS = (*PRICE_COLUMNS, "volume")


class DataError(ValueError):
    """Raised when price data is missing, malformed or inconsistent."""


def load_csv(path: str | Path, date_column: str = "date") -> pd.DataFrame:
    """Read daily OHLCV data from a CSV file and validate it.

    Column names are matched case-insensitively, and spaces become underscores,
    so a file exported from Yahoo Finance ("Date, Open, High, ...") loads as is.
    Extra columns such as "Adj Close" are dropped.

    Args:
        path: Path to the CSV file.
        date_column: Name of the column holding the trading date.

    Returns:
        A DataFrame indexed by date (ascending) with float columns
        open, high, low, close and volume.

    Raises:
        DataError: If the file is missing or the data fails validation.
    """
    path = Path(path)
    if not path.is_file():
        raise DataError(f"Price file not found: {path}")

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise DataError(f"Price file is empty: {path}") from exc

    df.columns = [_normalize_column_name(name) for name in df.columns]
    date_column = _normalize_column_name(date_column)
    if date_column not in df.columns:
        raise DataError(f"Missing date column '{date_column}' in {path}")

    try:
        dates = pd.to_datetime(df[date_column])
    except (ValueError, TypeError) as exc:
        raise DataError(f"Could not parse dates in column '{date_column}'") from exc

    df = df.drop(columns=date_column)
    df.index = pd.DatetimeIndex(dates, name="date")
    return validate_ohlcv(df)


def validate_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Check that a DataFrame holds clean daily OHLCV data.

    Args:
        df: A DataFrame indexed by date with at least the columns
            open, high, low, close and volume.

    Returns:
        A new DataFrame with only those five columns, as floats,
        sorted by date.

    Raises:
        DataError: If any check fails. The message says what is wrong and
            where, so the data can be fixed.
    """
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise DataError(f"Missing required columns: {', '.join(missing)}")
    if df.empty:
        raise DataError("Price data has no rows")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise DataError("Price data must be indexed by date (DatetimeIndex)")

    duplicates = df.index[df.index.duplicated()].unique()
    if len(duplicates) > 0:
        raise DataError(f"Duplicate dates: {_format_dates(duplicates)}")

    # Non-numeric text such as "n/a" becomes NaN and is caught just below.
    prices = df.loc[:, list(REQUIRED_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    prices = prices.astype(float).sort_index()

    _raise_if_any(prices.isna().any(axis=1), prices, "Missing or non-numeric values")
    _raise_if_any(
        (prices[list(PRICE_COLUMNS)] <= 0).any(axis=1), prices, "Non-positive prices"
    )
    _raise_if_any(prices["volume"] < 0, prices, "Negative volume")

    # The high must be the highest price of the day and the low the lowest.
    body_top = prices[["open", "close"]].max(axis=1)
    body_bottom = prices[["open", "close"]].min(axis=1)
    _raise_if_any(prices["high"] < body_top, prices, "High below open or close")
    _raise_if_any(prices["low"] > body_bottom, prices, "Low above open or close")

    return prices


def _normalize_column_name(name: object) -> str:
    return str(name).strip().lower().replace(" ", "_")


def _raise_if_any(bad_rows: pd.Series, prices: pd.DataFrame, problem: str) -> None:
    if bad_rows.any():
        raise DataError(f"{problem} on: {_format_dates(prices.index[bad_rows])}")


def _format_dates(dates: pd.Index, limit: int = 3) -> str:
    shown = ", ".join(date.strftime("%Y-%m-%d") for date in dates[:limit])
    extra = len(dates) - limit
    return f"{shown} (and {extra} more)" if extra > 0 else shown
