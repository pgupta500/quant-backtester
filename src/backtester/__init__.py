"""A backtesting engine for trading strategies."""

from backtester.data import PRICE_COLUMNS, DataError, load_csv, validate_ohlcv
from backtester.download import download_prices
from backtester.strategy import (
    BuyAndHold,
    MovingAverageCrossover,
    Strategy,
    StrategyError,
)

__all__ = [
    "PRICE_COLUMNS",
    "BuyAndHold",
    "DataError",
    "MovingAverageCrossover",
    "Strategy",
    "StrategyError",
    "download_prices",
    "load_csv",
    "validate_ohlcv",
]
__version__ = "0.1.0"
