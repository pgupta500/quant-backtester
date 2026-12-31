"""Building blocks for the Streamlit dashboard in ``app.py``.

Everything here is plain Python and pandas, so it can be tested without
Streamlit installed. ``app.py`` only handles the widgets and charts.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pandas as pd

from backtester.engine import BacktestResult, run_backtest
from backtester.metrics import drawdown, summarize
from backtester.risk import RiskLimits
from backtester.sizing import (
    FixedFraction,
    FractionalKelly,
    SizedStrategy,
    VolatilityTarget,
)
from backtester.strategy import (
    BollingerReversion,
    BuyAndHold,
    MeanReversion,
    Momentum,
    MovingAverageCrossover,
    Strategy,
)


@dataclass(frozen=True)
class Param:
    """One adjustable strategy setting, with the range the sidebar offers."""

    name: str
    label: str
    default: float
    min_value: float
    max_value: float
    step: float


@dataclass(frozen=True)
class StrategyChoice:
    """A strategy the dashboard can run, and the settings it takes."""

    factory: Callable[..., Any]
    params: tuple[Param, ...] = ()


STRATEGIES: dict[str, StrategyChoice] = {
    "Buy and hold": StrategyChoice(BuyAndHold),
    "Moving average crossover": StrategyChoice(
        MovingAverageCrossover,
        (
            Param("short_window", "Short window (days)", 50, 2, 200, 1),
            Param("long_window", "Long window (days)", 200, 5, 400, 1),
        ),
    ),
    "Momentum": StrategyChoice(
        Momentum,
        (
            Param("lookback", "Lookback (days)", 126, 5, 400, 1),
            Param("threshold", "Minimum return", 0.0, -0.2, 0.5, 0.01),
        ),
    ),
    "Mean reversion": StrategyChoice(
        MeanReversion,
        (
            Param("window", "Window (days)", 20, 2, 200, 1),
            Param("entry_z", "Buy below z-score", -1.0, -4.0, 0.0, 0.1),
            Param("exit_z", "Sell above z-score", 0.0, -2.0, 4.0, 0.1),
        ),
    ),
    "Bollinger band reversion": StrategyChoice(
        BollingerReversion,
        (
            Param("window", "Window (days)", 20, 2, 200, 1),
            Param("num_std", "Band width (std)", 2.0, 0.5, 4.0, 0.1),
            Param("min_bandwidth", "Minimum band width", 0.0, 0.0, 0.5, 0.01),
        ),
    ),
}


SIZERS: dict[str, StrategyChoice] = {
    "None (all in)": StrategyChoice(lambda: None),
    "Fixed fraction": StrategyChoice(
        FixedFraction, (Param("fraction", "Fraction invested", 0.5, 0.05, 1.0, 0.05),)
    ),
    "Volatility target": StrategyChoice(
        VolatilityTarget,
        (
            Param("target", "Target yearly volatility", 0.15, 0.02, 1.0, 0.01),
            Param("window", "Volatility window (days)", 20, 2, 200, 1),
        ),
    ),
    "Fractional Kelly": StrategyChoice(
        FractionalKelly,
        (
            Param("fraction", "Share of Kelly bet", 0.5, 0.05, 1.0, 0.05),
            Param("window", "Estimate window (days)", 60, 2, 400, 1),
        ),
    ),
}


def _build(choice: StrategyChoice, settings: dict[str, Any]) -> Any:
    """Call a choice's factory. Whole-number settings become ints.

    Sliders return floats such as 50.0, but window lengths must be ints, so
    a setting whose default is a whole number with step 1 is converted.
    """
    kwargs = {}
    for param in choice.params:
        value = settings.get(param.name, param.default)
        if param.step == 1 and float(param.default).is_integer():
            value = int(value)
        kwargs[param.name] = value
    return choice.factory(**kwargs)


def build_strategy(
    name: str,
    settings: dict[str, Any],
    sizer_name: str = "None (all in)",
    sizer_settings: dict[str, Any] | None = None,
) -> Strategy:
    """Create the named strategy, wrapped in the named sizer if there is one."""
    strategy = _build(STRATEGIES[name], settings)
    sizer = _build(SIZERS[sizer_name], sizer_settings or {})
    return strategy if sizer is None else SizedStrategy(strategy, sizer)


@dataclass(frozen=True)
class DashboardRun:
    """A strategy backtest next to a buy-and-hold benchmark on the same data."""

    result: BacktestResult
    benchmark: BacktestResult

    def equity_chart(self) -> pd.DataFrame:
        """Equity of both, one column each, for a line chart."""
        return pd.DataFrame(
            {
                self.result.strategy_name: self.result.equity,
                "Buy and hold": self.benchmark.equity,
            }
        )

    def drawdown_chart(self) -> pd.DataFrame:
        """Drawdown of the strategy in percent, e.g. -12.5 for -12.5%."""
        return (drawdown(self.result.equity) * 100).rename("Drawdown (%)").to_frame()

    def metrics_table(self) -> pd.DataFrame:
        """Strategy and benchmark metrics side by side, formatted for display."""
        table = pd.concat([summarize(self.result), summarize(self.benchmark)], axis=1)
        table.columns = [self.result.strategy_name, "Buy and hold"]
        return table.apply(
            lambda column: pd.Series(
                {name: format_metric(name, value) for name, value in column.items()}
            )
        )


PERCENT_METRICS = {
    "total_return",
    "annualized_return",
    "annualized_volatility",
    "max_drawdown",
    "win_rate",
}


def format_metric(name: str, value: float) -> str:
    """Show one metric the way a person reads it.

    Examples: total_return 0.1234 -> "12.34%", sharpe_ratio 1.5 -> "1.50",
    trades 3.0 -> "3", and a missing win rate -> "n/a".
    """
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    if name in PERCENT_METRICS:
        return f"{value:.2%}"
    if name == "trades":
        return f"{int(value)}"
    return f"{value:.2f}"


def build_risk_limits(
    stop_loss_pct: float = 0.0,
    take_profit_pct: float = 0.0,
    max_drawdown_pct: float = 0.0,
) -> RiskLimits | None:
    """Turn sidebar percentages into ``RiskLimits``. 0 turns a limit off.

    Example: stop loss 10 and the rest 0 gives ``RiskLimits(stop_loss=0.10)``.
    """
    limits = {
        "stop_loss": stop_loss_pct,
        "take_profit": take_profit_pct,
        "max_drawdown": max_drawdown_pct,
    }
    chosen = {name: pct / 100 for name, pct in limits.items() if pct > 0}
    return RiskLimits(**chosen) if chosen else None


def run_dashboard(
    prices: pd.DataFrame,
    strategy: Strategy,
    initial_cash: float = 100_000.0,
    commission_rate: float = 0.0,
    slippage_rate: float = 0.0,
    risk: RiskLimits | None = None,
) -> DashboardRun:
    """Backtest ``strategy`` and buy-and-hold with the same money and costs.

    Risk limits apply to the strategy only, so the benchmark stays plain
    buy-and-hold.
    """

    def backtest(chosen: Strategy, limits: RiskLimits | None = None):
        return run_backtest(
            prices,
            chosen,
            initial_cash=initial_cash,
            commission_rate=commission_rate,
            slippage_rate=slippage_rate,
            risk=limits,
        )

    return DashboardRun(
        result=backtest(strategy, risk), benchmark=backtest(BuyAndHold())
    )
