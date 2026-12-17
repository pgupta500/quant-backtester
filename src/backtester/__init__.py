"""A backtesting engine for trading strategies."""

from backtester.data import PRICE_COLUMNS, DataError, load_csv, validate_ohlcv
from backtester.download import download_prices
from backtester.engine import BacktestResult, run_backtest
from backtester.metrics import drawdown, summarize
from backtester.portfolio import Portfolio, PortfolioError, Trade
from backtester.strategy import (
    BuyAndHold,
    MeanReversion,
    Momentum,
    MovingAverageCrossover,
    Strategy,
    StrategyError,
)
from backtester.sweep import SweepError, parameter_sweep

__all__ = [
    "PRICE_COLUMNS",
    "BacktestResult",
    "BuyAndHold",
    "DataError",
    "MeanReversion",
    "Momentum",
    "MovingAverageCrossover",
    "Portfolio",
    "PortfolioError",
    "Strategy",
    "StrategyError",
    "SweepError",
    "Trade",
    "download_prices",
    "drawdown",
    "load_csv",
    "parameter_sweep",
    "run_backtest",
    "summarize",
    "validate_ohlcv",
]
__version__ = "0.1.0"
