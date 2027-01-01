"""Compare a few strategies on synthetic prices, with no internet needed.

Run it from the repository root:

    python examples/quickstart.py

The prices are a random walk with a small upward drift (seeded, so every run
prints the same numbers). Swap in ``download_prices("SPY", ...)`` to try real
data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backtester import (
    BuyAndHold,
    Momentum,
    MovingAverageCrossover,
    RiskLimits,
    SizedStrategy,
    VolatilityTarget,
    run_backtest,
    summarize,
)


def synthetic_prices(days: int = 1260, seed: int = 13) -> pd.DataFrame:
    """About five years of daily prices: +0.04% a day on average, 1.2% swings."""
    rng = np.random.default_rng(seed)
    close = 100 * np.cumprod(1 + rng.normal(0.0004, 0.012, days))
    index = pd.bdate_range("2020-01-01", periods=days, name="date")
    close = pd.Series(close, index=index)
    # Open at the previous close, so the engine's next-open fills are realistic.
    open_ = close.shift(1).fillna(close.iloc[0])
    return pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close),
            "low": np.minimum(open_, close),
            "close": close,
            "volume": 1_000_000.0,
        }
    )


def main() -> pd.DataFrame:
    prices = synthetic_prices()
    strategies = [
        BuyAndHold(),
        MovingAverageCrossover(50, 200),
        Momentum(lookback=126),
        SizedStrategy(MovingAverageCrossover(50, 200), VolatilityTarget(0.10)),
    ]
    rows = [
        summarize(run_backtest(prices, strategy, commission_rate=0.001))
        for strategy in strategies
    ]
    rows.append(
        summarize(
            run_backtest(
                prices,
                MovingAverageCrossover(50, 200),
                commission_rate=0.001,
                risk=RiskLimits(stop_loss=0.08),
            )
        ).rename("MA crossover (50/200), 8% stop")
    )

    table = pd.DataFrame(rows)[
        [
            "total_return",
            "annualized_return",
            "annualized_volatility",
            "sharpe_ratio",
            "max_drawdown",
            "trades",
        ]
    ]
    shown = table.copy()
    for column in ("total_return", "annualized_return", "annualized_volatility"):
        shown[column] = table[column].map("{:.1%}".format)
    shown["max_drawdown"] = table["max_drawdown"].map("{:.1%}".format)
    shown["sharpe_ratio"] = table["sharpe_ratio"].map("{:.2f}".format)
    shown["trades"] = table["trades"].astype(int)
    print(shown.to_string())
    return table


if __name__ == "__main__":
    main()
