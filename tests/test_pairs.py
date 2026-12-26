import math

import numpy as np
import pandas as pd
import pytest

from backtester.pairs import (
    PairsError,
    next_position,
    run_pairs_backtest,
    spread_zscore,
)

DAYS = 250
T = np.arange(DAYS)
# Both stocks share a big common move; A also has a small gap that keeps
# opening and closing (3% up and down, about every 38 days).
COMMON = 0.2 * (np.sin(T / 2.3) + np.sin(T / 4.1) + 0.5 * np.sin(T / 1.3))
GAP = 0.03 * np.sin(T / 6)


def make_prices(closes, start="2024-01-01") -> pd.DataFrame:
    index = pd.bdate_range(start, periods=len(closes), name="date")
    close = pd.Series(closes, index=index, dtype=float)
    return pd.DataFrame(
        {"open": close, "high": close, "low": close, "close": close, "volume": 1000.0}
    )


A = make_prices(50 * np.exp(COMMON + GAP))
B = make_prices(100 * np.exp(COMMON))


def run(**kwargs):
    options = {"window": 40, "entry_z": 1.0, "exit_z": 0.2}
    options.update(kwargs)
    return run_pairs_backtest(A, B, **options)


@pytest.mark.parametrize(
    "current, z, expected",
    [
        (0, -2.3, 1),  # A cheap: long the spread
        (0, 2.3, -1),  # A expensive: short the spread
        (0, 1.0, 0),  # not unusual enough
        (1, -1.0, 1),  # gap still open: keep holding
        (1, -0.4, 0),  # gap mostly closed: exit
        (-1, 0.4, 0),
        (1, 2.5, -1),  # swung all the way over: flip
        (1, math.nan, 1),  # no data: keep what we have
    ],
)
def test_next_position(current, z, expected):
    assert next_position(current, z, entry_z=2.0, exit_z=0.5) == expected


def test_hedge_ratio_finds_the_shared_move():
    beta, z = spread_zscore(A["close"], B["close"], window=40)
    # log A = log B + gap, so the fitted ratio should be close to 1.
    assert beta.dropna().median() == pytest.approx(1.0, abs=0.05)
    assert z.iloc[:39].isna().all()


def test_profits_when_the_gap_keeps_closing():
    result = run()

    summary = result.summary()
    assert summary["total_return"] > 0.1
    assert summary["win_rate"] == 1.0
    assert summary["trades"] >= 5
    assert set(result.positions.unique()) <= {-1, 0, 1}
    assert {"long spread", "short spread"} <= set(result.trades["direction"])


def test_trades_happen_one_day_after_the_decision():
    result = run()
    expected = result.decisions.shift(1).fillna(0).astype(int)
    assert result.positions.tolist() == expected.tolist()


def test_no_look_ahead():
    full = run()
    cut = run_pairs_backtest(
        A.iloc[:150], B.iloc[:150], window=40, entry_z=1.0, exit_z=0.2
    )
    pd.testing.assert_series_equal(full.equity.iloc[:150], cut.equity)


def test_commission_lowers_the_result():
    free = run()
    costly = run(commission_rate=0.002)
    assert costly.equity.iloc[-1] < free.equity.iloc[-1]
    assert costly.turnover_value > 0


def test_flat_when_the_spread_never_moves():
    result = run_pairs_backtest(
        make_prices(50 * np.exp(COMMON)), B, window=40, entry_z=1.0, exit_z=0.2
    )
    assert (result.positions == 0).all()
    assert result.equity.iloc[-1] == 100_000
    assert result.trades.empty


def test_uses_only_shared_dates():
    later_b = make_prices(100 * np.exp(COMMON), start="2024-01-15")
    result = run_pairs_backtest(A, later_b, window=40)
    assert result.equity.index[0] == pd.Timestamp("2024-01-15")


def test_name_uses_tickers():
    assert run(names=("KO", "PEP")).name == "Pairs KO/PEP"


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"window": 2}, "at least 3"),
        ({"entry_z": 1.0, "exit_z": 1.0}, "exit_z < entry_z"),
        ({"exit_z": -0.1}, "0 <= exit_z"),
        ({"window": 300}, "Need more than 300 shared dates"),
    ],
)
def test_rejects_bad_settings(kwargs, message):
    with pytest.raises(PairsError, match=message):
        run_pairs_backtest(A, B, **kwargs)
