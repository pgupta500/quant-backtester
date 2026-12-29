"""Backtest a portfolio of several tickers held at target weights.

Example: 60% SPY and 40% TLT with $100,000 buys $60,000 of SPY and $40,000
of TLT. If SPY then rises 20% and TLT stays flat, the account is worth
$72,000 + $40,000 = $112,000, and SPY has drifted to 64% of it. At the next
rebalance the backtest sells $4,800 of SPY and buys $4,800 of TLT, which puts
both back on target: $67,200 is 60% and $44,800 is 40% of $112,000.

Timing: the first purchase happens at the first day's open. After that, the
portfolio is rebalanced at the open of the first trading day of each new
period (week, month or quarter). Weights are fixed in advance, so no future
price is ever used.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd

from backtester.data import validate_ohlcv
from backtester.metrics import (
    TRADING_DAYS_PER_YEAR,
    annualized_return,
    annualized_volatility,
    max_drawdown,
    sharpe_ratio,
    total_return,
    win_rate,
)
from backtester.portfolio import TRADE_COLUMNS

REBALANCE_PERIODS = {
    "never": None,
    "daily": "D",
    "weekly": "W",
    "monthly": "M",
    "quarterly": "Q",
}
PORTFOLIO_TRADE_COLUMNS = ("ticker", *TRADE_COLUMNS)


class PortfolioBacktestError(ValueError):
    """Raised when a multi-ticker backtest is misconfigured."""


@dataclass(frozen=True)
class PortfolioBacktestResult:
    """Everything a multi-ticker backtest produced.

    Attributes:
        name: Label listing the target weights.
        equity: Account value at each close.
        weights: Each ticker's share of equity at each close (cash excluded).
        trades: One row per fill, with the ticker it was for.
        target_weights: The weights the portfolio rebalances back to.
        initial_cash: Starting cash.
    """

    name: str
    equity: pd.Series
    weights: pd.DataFrame
    trades: pd.DataFrame
    target_weights: dict[str, float]
    initial_cash: float

    @property
    def returns(self) -> pd.Series:
        previous = self.equity.shift(1).fillna(self.initial_cash)
        return (self.equity / previous - 1).rename("returns")

    def summary(self, risk_free_rate: float = 0.0) -> pd.Series:
        """The usual metrics for the whole portfolio."""
        sells = wins = 0.0
        for _, trades in self.trades.groupby("ticker"):
            ticker_sells = int((trades["side"] == "sell").sum())
            if ticker_sells:
                sells += ticker_sells
                wins += win_rate(trades) * ticker_sells
        years = len(self.equity) / TRADING_DAYS_PER_YEAR
        traded = float(self.trades["value"].sum()) if len(self.trades) else 0.0
        return pd.Series(
            {
                "total_return": total_return(self.equity, self.initial_cash),
                "annualized_return": annualized_return(self.equity, self.initial_cash),
                "annualized_volatility": annualized_volatility(self.returns),
                "sharpe_ratio": sharpe_ratio(self.returns, risk_free_rate),
                "max_drawdown": max_drawdown(self.equity),
                "win_rate": wins / sells if sells else float("nan"),
                "turnover": traded / float(self.equity.mean()) / years,
                "trades": float(len(self.trades)),
            },
            name=self.name,
        )


def _check_weights(
    tickers: list[str], weights: Mapping[str, float] | None
) -> dict[str, float]:
    if weights is None:
        return {ticker: 1 / len(tickers) for ticker in tickers}
    unknown = set(weights) - set(tickers)
    if unknown:
        raise PortfolioBacktestError(f"No prices for: {', '.join(sorted(unknown))}")
    if any(weight < 0 for weight in weights.values()):
        raise PortfolioBacktestError("Weights can't be negative")
    total = sum(weights.values())
    if total > 1 + 1e-9:
        raise PortfolioBacktestError(f"Weights add up to {total:.2f}, more than 1")
    if total == 0:
        raise PortfolioBacktestError("At least one weight must be positive")
    return {ticker: float(weights.get(ticker, 0.0)) for ticker in tickers}


def _rebalance_days(index: pd.DatetimeIndex, rebalance: str) -> set[pd.Timestamp]:
    """First trading day of each new period, e.g. Feb 3 if Feb 1-2 is a weekend."""
    if rebalance not in REBALANCE_PERIODS:
        options = ", ".join(REBALANCE_PERIODS)
        raise PortfolioBacktestError(f"rebalance must be one of: {options}")
    frequency = REBALANCE_PERIODS[rebalance]
    if frequency is None:
        return set()
    periods = index.to_period(frequency)
    new_period = periods != pd.Series(periods).shift(1).to_numpy()
    return set(index[new_period][1:])  # The first day is the initial purchase.


def run_portfolio_backtest(
    prices: Mapping[str, pd.DataFrame],
    weights: Mapping[str, float] | None = None,
    rebalance: str = "monthly",
    initial_cash: float = 100_000.0,
    commission_rate: float = 0.0,
    slippage_rate: float = 0.0,
    min_trade_value: float = 1.0,
) -> PortfolioBacktestResult:
    """Hold several tickers at target weights, rebalancing on a schedule.

    Args:
        prices: Ticker to its daily OHLCV data. Only shared dates are used.
        weights: Ticker to target share of the account, e.g.
            {"SPY": 0.6, "TLT": 0.4}. Weights adding up to less than 1 keep
            the rest in cash. Leave out for equal weights.
        rebalance: "daily", "weekly", "monthly", "quarterly" or "never".
        initial_cash: Starting cash.
        commission_rate: Fee as a fraction of each trade's value.
        slippage_rate: Fill price penalty as a fraction of the open.
        min_trade_value: Trades smaller than this are skipped, so drifts of a
            few dollars don't cause a stream of tiny trades.
    """
    if not prices:
        raise PortfolioBacktestError("Give prices for at least one ticker")
    tickers = list(prices)
    targets = _check_weights(tickers, weights)

    frames = {ticker: validate_ohlcv(prices[ticker]) for ticker in tickers}
    opens = pd.concat({t: f["open"] for t, f in frames.items()}, axis=1, join="inner")
    closes = pd.concat({t: f["close"] for t, f in frames.items()}, axis=1, join="inner")
    if opens.empty:
        raise PortfolioBacktestError("The tickers share no trading dates")
    rebalance_days = _rebalance_days(opens.index, rebalance)

    cash = float(initial_cash)
    shares = dict.fromkeys(tickers, 0.0)
    trades, equity_path, weight_rows = [], [], []

    for i, date in enumerate(opens.index):
        if i == 0 or date in rebalance_days:
            open_prices = opens.loc[date]
            value = cash + sum(shares[t] * open_prices[t] for t in tickers)
            change = {
                t: targets[t] * value / open_prices[t] - shares[t] for t in tickers
            }
            # Sell first, so the cash is there for the buys.
            for ticker in sorted(tickers, key=lambda t: change[t]):
                price = open_prices[ticker]
                if abs(change[ticker]) * price <= min_trade_value:
                    continue
                if change[ticker] < 0:
                    fill = price * (1 - slippage_rate)
                    amount = min(-change[ticker], shares[ticker])
                    trade_value = amount * fill
                    fee = trade_value * commission_rate
                    cash += trade_value - fee
                    shares[ticker] -= amount
                    side = "sell"
                else:
                    fill = price * (1 + slippage_rate)
                    affordable = cash / (fill * (1 + commission_rate))
                    amount = min(change[ticker], affordable)
                    if amount * fill <= min_trade_value:
                        continue
                    trade_value = amount * fill
                    fee = trade_value * commission_rate
                    cash = max(cash - trade_value - fee, 0.0)
                    shares[ticker] += amount
                    side = "buy"
                trades.append(
                    {
                        "ticker": ticker,
                        "date": date,
                        "side": side,
                        "shares": amount,
                        "price": fill,
                        "value": trade_value,
                        "commission": fee,
                    }
                )

        close_prices = closes.loc[date]
        holdings = {t: shares[t] * close_prices[t] for t in tickers}
        value = cash + sum(holdings.values())
        equity_path.append(value)
        weight_rows.append({t: holdings[t] / value for t in tickers})

    label = ", ".join(f"{t} {w:.0%}" for t, w in targets.items() if w > 0)
    return PortfolioBacktestResult(
        name=f"Portfolio ({label}, {rebalance})",
        equity=pd.Series(equity_path, index=opens.index, name="equity"),
        weights=pd.DataFrame(weight_rows, index=opens.index),
        trades=pd.DataFrame(trades, columns=list(PORTFOLIO_TRADE_COLUMNS)),
        target_weights=targets,
        initial_cash=float(initial_cash),
    )
