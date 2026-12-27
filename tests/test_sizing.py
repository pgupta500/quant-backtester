import math

import numpy as np
import pandas as pd
import pytest

from backtester.engine import run_backtest
from backtester.metrics import annualized_volatility
from backtester.sizing import (
    FixedFraction,
    FractionalKelly,
    SizedStrategy,
    VolatilityTarget,
    realized_volatility,
)
from backtester.strategy import BuyAndHold, Strategy, StrategyError


def make_prices(closes) -> pd.DataFrame:
    index = pd.bdate_range("2024-01-01", periods=len(closes), name="date")
    close = pd.Series(closes, index=index, dtype=float)
    return pd.DataFrame(
        {"open": close, "high": close, "low": close, "close": close, "volume": 1000.0}
    )


def alternating(daily_move: float, days: int, start: float = 100.0) -> list[float]:
    """Prices that go up then down by ``daily_move`` each day."""
    closes = [start]
    for day in range(days - 1):
        step = daily_move if day % 2 == 0 else -daily_move
        closes.append(closes[-1] * (1 + step))
    return closes


def test_fixed_fraction_scales_every_day():
    prices = make_prices([100, 101, 102])
    assert FixedFraction(0.4).scale(prices).tolist() == [0.4, 0.4, 0.4]


def test_realized_volatility_annualizes_daily_spread():
    prices = make_prices(alternating(0.01, 30))
    volatility = realized_volatility(prices["close"], window=10)
    daily = prices["close"].pct_change().iloc[-10:].std()
    assert volatility.iloc[-1] == pytest.approx(daily * math.sqrt(252))


def test_volatility_target_halves_a_stock_twice_as_volatile():
    prices = make_prices(alternating(0.02, 40))
    stock_vol = realized_volatility(prices["close"], window=20).iloc[-1]

    scale = VolatilityTarget(target=stock_vol / 2, window=20).scale(prices)

    assert scale.iloc[-1] == pytest.approx(0.5)


def test_volatility_target_never_borrows():
    prices = make_prices(alternating(0.001, 40))  # about 1.6% a year
    scale = VolatilityTarget(target=0.15, window=20).scale(prices)
    assert scale.iloc[-1] == 1.0


def test_sizers_stay_in_cash_during_warm_up():
    prices = make_prices(alternating(0.01, 30))
    assert (VolatilityTarget(window=20).scale(prices).iloc[:20] == 0).all()
    assert (FractionalKelly(window=20).scale(prices).iloc[:20] == 0).all()


def test_kelly_matches_mean_over_variance():
    rng = np.random.default_rng(7)
    closes = 100 * np.cumprod(1 + rng.normal(0.002, 0.02, 80))
    prices = make_prices(closes)

    scale = FractionalKelly(fraction=0.25, window=60).scale(prices)

    daily = prices["close"].pct_change().iloc[-60:]
    expected = 0.25 * daily.mean() / daily.var()
    assert scale.iloc[-1] == pytest.approx(min(max(expected, 0), 1))


def test_kelly_stays_out_when_returns_are_negative():
    closes = [100 * 0.99**day * (1.005 if day % 2 else 1) for day in range(40)]
    scale = FractionalKelly(window=20).scale(make_prices(closes))
    assert scale.iloc[-1] == 0.0


def test_sized_strategy_multiplies_signal_by_scale():
    class InOut(Strategy):
        def compute_positions(self, prices):
            return pd.Series([1.0, 0.0, 1.0], index=prices.index)

    prices = make_prices([100, 101, 102])
    sized = SizedStrategy(InOut(), FixedFraction(0.5))

    assert sized.target_positions(prices).tolist() == [0.5, 0.0, 0.5]
    assert sized.name == "InOut, 50% fixed"


def test_volatility_target_lowers_backtest_volatility():
    rng = np.random.default_rng(3)
    closes = 100 * np.cumprod(1 + rng.normal(0.0005, 0.03, 300))  # ~48% a year
    prices = make_prices(closes)

    plain = run_backtest(prices, BuyAndHold())
    sized = run_backtest(prices, SizedStrategy(BuyAndHold(), VolatilityTarget(0.15)))

    plain_vol = annualized_volatility(plain.returns.iloc[30:])
    sized_vol = annualized_volatility(sized.returns.iloc[30:])
    assert sized_vol < plain_vol / 2
    assert sized_vol == pytest.approx(0.15, abs=0.05)


@pytest.mark.parametrize(
    "make, message",
    [
        (lambda: FixedFraction(0), r"fraction must be in \(0, 1\]"),
        (lambda: FixedFraction(1.5), r"fraction must be in \(0, 1\]"),
        (lambda: VolatilityTarget(target=0), "target must be positive"),
        (lambda: VolatilityTarget(window=1), "at least 2"),
        (lambda: FractionalKelly(fraction=2), r"fraction must be in \(0, 1\]"),
        (lambda: FractionalKelly(window=0), "positive integer"),
    ],
)
def test_rejects_bad_settings(make, message):
    with pytest.raises(StrategyError, match=message):
        make()


def test_sizer_names():
    assert VolatilityTarget(0.15).name == "15% vol target"
    assert FractionalKelly(0.5).name == "0.5 Kelly"
