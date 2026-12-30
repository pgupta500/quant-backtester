import numpy as np
import pandas as pd
import pytest

from backtester.overfitting import overfitting_report
from backtester.strategy import Momentum

GRID = {"lookback": [3, 5, 10, 20, 40, 60]}


def make_prices(closes) -> pd.DataFrame:
    index = pd.bdate_range("2020-01-01", periods=len(closes), name="date")
    close = pd.Series(closes, index=index, dtype=float)
    return pd.DataFrame(
        {"open": close, "high": close, "low": close, "close": close, "volume": 1000.0}
    )


def random_walk(seed: int, drift: float = 0.0, spread: float = 0.01) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return make_prices(100 * np.cumprod(1 + drift + rng.normal(0, spread, 600)))


def report(prices):
    return overfitting_report(prices, Momentum, GRID, train_days=200, test_days=100)


def test_flags_a_sweep_on_pure_noise():
    # Random prices have no real edge, yet the sweep still finds a winner.
    result = report(random_walk(seed=0))

    assert result.in_sample_score > 0
    assert result.out_of_sample_score <= 0
    assert result.likely_overfit
    assert any("disappears on unseen data" in w for w in result.warnings)
    assert any("change from window to window" in w for w in result.warnings)


def test_flags_a_big_drop_in_score():
    result = report(random_walk(seed=3))

    assert 0 < result.kept < 0.5
    assert any("keeps only" in w for w in result.warnings)


def test_no_warning_for_a_steady_trend():
    # A strong, steady uptrend: every lookback stays invested, so the
    # in-sample winner does just as well out of sample.
    result = report(random_walk(seed=1, drift=0.002, spread=0.003))

    assert result.warnings == []
    assert not result.likely_overfit
    assert result.kept == pytest.approx(1.0, abs=0.2)
    assert "No signs of overfitting." in result.summary()


def test_report_holds_the_sweep_table_and_best_settings():
    result = report(random_walk(seed=0))

    assert list(result.sweep["lookback"]) != []
    assert result.sweep["sharpe_ratio"].is_monotonic_decreasing
    assert result.best_params == {"lookback": int(result.sweep.at[0, "lookback"])}
    assert isinstance(result.best_params["lookback"], int)
    assert len(result.walk_forward.windows) == 4  # tests on days 200-599
    assert 0 < result.stability <= 1


def test_summary_lists_each_warning():
    result = report(random_walk(seed=0))
    text = result.summary()
    assert text.count("Warning:") == len(result.warnings)


def test_rejects_bad_threshold():
    with pytest.raises(ValueError, match="threshold"):
        overfitting_report(random_walk(seed=0), Momentum, GRID, 200, 100, threshold=0)
