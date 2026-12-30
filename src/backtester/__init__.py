"""A backtesting engine for trading strategies."""

from backtester.benchmark import BenchmarkError, compare_to_benchmark
from backtester.data import PRICE_COLUMNS, DataError, load_csv, validate_ohlcv
from backtester.download import download_prices
from backtester.engine import BacktestResult, run_backtest
from backtester.indicators import bollinger_bands, rolling_zscore
from backtester.metrics import drawdown, summarize
from backtester.multiasset import (
    PortfolioBacktestError,
    PortfolioBacktestResult,
    run_portfolio_backtest,
)
from backtester.overfitting import OverfittingReport, overfitting_report
from backtester.pairs import PairsError, PairsResult, run_pairs_backtest
from backtester.portfolio import Portfolio, PortfolioError, Trade
from backtester.risk import RiskError, RiskLimits
from backtester.sizing import (
    FixedFraction,
    FractionalKelly,
    SizedStrategy,
    Sizer,
    VolatilityTarget,
)
from backtester.strategy import (
    BollingerReversion,
    BuyAndHold,
    MeanReversion,
    Momentum,
    MovingAverageCrossover,
    Strategy,
    StrategyError,
)
from backtester.sweep import SweepError, parameter_sweep
from backtester.walkforward import WalkForwardError, WalkForwardResult, walk_forward

__all__ = [
    "PRICE_COLUMNS",
    "BacktestResult",
    "BenchmarkError",
    "BollingerReversion",
    "BuyAndHold",
    "DataError",
    "FixedFraction",
    "FractionalKelly",
    "MeanReversion",
    "Momentum",
    "MovingAverageCrossover",
    "OverfittingReport",
    "PairsError",
    "PairsResult",
    "Portfolio",
    "SizedStrategy",
    "Sizer",
    "PortfolioBacktestError",
    "PortfolioBacktestResult",
    "PortfolioError",
    "RiskError",
    "RiskLimits",
    "Strategy",
    "StrategyError",
    "SweepError",
    "Trade",
    "VolatilityTarget",
    "WalkForwardError",
    "WalkForwardResult",
    "bollinger_bands",
    "compare_to_benchmark",
    "download_prices",
    "drawdown",
    "load_csv",
    "overfitting_report",
    "parameter_sweep",
    "rolling_zscore",
    "run_pairs_backtest",
    "run_portfolio_backtest",
    "run_backtest",
    "summarize",
    "validate_ohlcv",
    "walk_forward",
]
__version__ = "0.1.0"
