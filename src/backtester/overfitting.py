"""Warn when a strategy's best settings only look good on the data they were
picked from.

A parameter sweep over the whole history always finds a winner, even on
random prices. This module compares that winner's score with what the same
search earns out of sample in walk-forward testing, and raises a warning
when the gap is large.

Worked example with the Sharpe ratio:

    best setting over the whole history:   Sharpe 1.20
    walk-forward out-of-sample result:     Sharpe 0.30

The out-of-sample score keeps only 0.30 / 1.20 = 25% of the in-sample one.
With the default threshold of 50%, that is flagged as likely overfitting.

Three checks are made:

    degradation   out of sample keeps less than ``threshold`` of the score
    sign flip     positive in sample, zero or negative out of sample
    unstable      walk-forward windows keep changing their chosen setting
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from backtester.metrics import summarize
from backtester.strategy import Strategy
from backtester.sweep import parameter_sweep
from backtester.walkforward import WalkForwardResult, walk_forward


@dataclass(frozen=True)
class OverfittingReport:
    """The in-sample winner next to its walk-forward result, with warnings.

    Attributes:
        metric: The score compared, e.g. "sharpe_ratio".
        sweep: Every setting scored on the whole history, best first.
        best_params: The setting that won the full-history sweep.
        in_sample_score: Its score on the whole history.
        out_of_sample_score: The walk-forward score on unseen test periods.
        kept: out_of_sample_score / in_sample_score, NaN if in sample <= 0.
        stability: Share of walk-forward windows that chose their most
            common setting. 1.0 means every window agreed.
        walk_forward: The full walk-forward result.
        warnings: Plain-English warnings; empty when nothing looks wrong.
    """

    metric: str
    sweep: pd.DataFrame
    best_params: dict[str, Any]
    in_sample_score: float
    out_of_sample_score: float
    kept: float
    stability: float
    walk_forward: WalkForwardResult
    warnings: list[str] = field(default_factory=list)

    @property
    def likely_overfit(self) -> bool:
        return bool(self.warnings)

    def summary(self) -> str:
        """A few lines to print after a sweep."""
        lines = [
            f"Best settings in sample: {self.best_params}",
            f"{self.metric}: {self.in_sample_score:.2f} in sample, "
            f"{self.out_of_sample_score:.2f} out of sample",
        ]
        if self.warnings:
            lines += [f"Warning: {warning}" for warning in self.warnings]
        else:
            lines.append("No signs of overfitting.")
        return "\n".join(lines)


def _plain(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value


def overfitting_report(
    prices: pd.DataFrame,
    strategy_factory: Callable[..., Strategy],
    param_grid: Mapping[str, Sequence[Any]],
    train_days: int,
    test_days: int,
    metric: str = "sharpe_ratio",
    threshold: float = 0.5,
    min_stability: float = 0.5,
    **backtest_options: Any,
) -> OverfittingReport:
    """Sweep ``param_grid`` on all of ``prices`` and check it walk-forward.

    Args:
        prices: Daily OHLCV data.
        strategy_factory: Builds a strategy from settings, e.g. ``Momentum``.
        param_grid: Settings to search.
        train_days, test_days: Walk-forward window lengths.
        metric: Score to compare; larger must be better.
        threshold: Warn when out of sample keeps less than this share of the
            in-sample score, e.g. 0.5 for half.
        min_stability: Warn when fewer than this share of windows chose the
            same setting.
        **backtest_options: Costs passed to every backtest.
    """
    if not 0 < threshold <= 1:
        raise ValueError(f"threshold must be in (0, 1], got {threshold}")
    names = list(param_grid)

    sweep = parameter_sweep(
        prices, strategy_factory, param_grid, sort_by=metric, **backtest_options
    )
    best_params = {name: _plain(sweep.at[0, name]) for name in names}
    in_sample = float(sweep.at[0, metric])

    walk = walk_forward(
        prices,
        strategy_factory,
        param_grid,
        train_days=train_days,
        test_days=test_days,
        metric=metric,
        **backtest_options,
    )
    out_of_sample = float(summarize(walk.out_of_sample)[metric])

    choices = walk.windows[names].astype(str).agg(", ".join, axis=1)
    stability = float(choices.value_counts().iloc[0] / len(choices))
    kept = out_of_sample / in_sample if in_sample > 0 else math.nan

    warnings = []
    if in_sample > 0 and out_of_sample <= 0:
        warnings.append(
            f"{metric} is {in_sample:.2f} in sample but {out_of_sample:.2f} out "
            "of sample, so the edge disappears on unseen data."
        )
    elif in_sample > 0 and kept < threshold:
        warnings.append(
            f"Out of sample keeps only {kept:.0%} of the in-sample {metric} "
            f"({out_of_sample:.2f} vs {in_sample:.2f})."
        )
    if len(choices) > 1 and stability < min_stability:
        warnings.append(
            f"The chosen settings change from window to window: the most "
            f"common choice won only {stability:.0%} of {len(choices)} windows."
        )

    return OverfittingReport(
        metric=metric,
        sweep=sweep,
        best_params=best_params,
        in_sample_score=in_sample,
        out_of_sample_score=out_of_sample,
        kept=kept,
        stability=stability,
        walk_forward=walk,
        warnings=warnings,
    )
