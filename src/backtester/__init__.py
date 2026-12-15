"""A backtesting engine for trading strategies."""

from backtester.data import PRICE_COLUMNS, DataError, load_csv, validate_ohlcv
from backtester.download import download_prices
from backtester.engine import BacktestResult, run_backtest
from backtester.metrics import drawdown, summarize
from backtester.portfolio import Portfolio, PortfolioError, Trade
from backtester.strategy import (
    BuyAndHold,
    MovingAverageCrossover,
    Strategy,
    StrategyError,
)

__all__ = [
    "PRICE_COLUMNS",
    "BacktestResult",
    "BuyAndHold",
    "DataError",
    "MovingAverageCrossover",
    "Portfolio",
    "PortfolioError",
    "Strategy",
    "StrategyError",
    "Trade",
    "download_prices",
    "drawdown",
    "load_csv",
    "run_backtest",
    "summarize",
    "validate_ohlcv",
]
__version__ = "0.1.0"
