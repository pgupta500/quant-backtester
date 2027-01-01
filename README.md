# quant-backtester

[![CI](https://github.com/pgupta500/quant-backtester/actions/workflows/ci.yml/badge.svg)](https://github.com/pgupta500/quant-backtester/actions/workflows/ci.yml)

A backtesting engine for trading strategies, written in Python. It replays
historical market data day by day, lets a strategy decide what to hold,
simulates the trades with commissions and slippage, and reports how the
strategy would have done: returns, risk, drawdowns and every trade.

What it covers:

- **Data:** CSV loading with validation, and Yahoo Finance downloads with a
  local cache.
- **Strategies:** buy-and-hold, moving-average crossover, momentum, z-score and
  Bollinger band mean reversion, and pairs trading.
- **Sizing and risk:** fixed fraction, volatility targeting and fractional
  Kelly sizing, plus stop-loss, take-profit and drawdown limits.
- **Portfolios:** several tickers at target weights with scheduled
  rebalancing.
- **Evaluation:** Sharpe ratio, drawdown and other metrics, benchmark
  comparison (beta, alpha), parameter sweeps, walk-forward testing and
  overfitting warnings.
- **Dashboard:** a Streamlit app to run all of this from the browser.
- **Quality:** over 230 tests with about 98% coverage, plus lint and type
  checks, run by GitHub Actions on Python 3.10 to 3.13.

## Quick start

Requires Python 3.10 or newer.

```bash
git clone https://github.com/pgupta500/quant-backtester.git
cd quant-backtester
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python examples/quickstart.py
```

[`examples/quickstart.py`](examples/quickstart.py) backtests five setups on
about five years of synthetic prices (a seeded random walk, so it runs
offline and prints the same numbers every time), with a 0.1% commission:

```text
                                      total_return annualized_return annualized_volatility sharpe_ratio max_drawdown  trades
BuyAndHold                                   42.4%              7.3%                 19.0%         0.47       -32.4%       1
MA crossover (50/200)                        21.5%              4.0%                 12.4%         0.38       -15.8%       6
Momentum (126d)                              14.2%              2.7%                 13.3%         0.27       -22.9%      33
MA crossover (50/200), 10% vol target         9.3%              1.8%                  6.9%         0.29        -9.7%     552
MA crossover (50/200), 8% stop               23.2%              4.3%                 12.3%         0.40       -14.6%       6
```

How to read it: buy-and-hold made the most, 42.4%, but fell 32.4% from its
peak along the way. The 50/200 crossover made about half as much, 21.5%,
with half the drawdown, 15.8%, because it moves to cash when the trend
turns down. Targeting 10% volatility cut the drawdown to 9.7%, but it traded
552 times, since the position size changes a little every day. These are
synthetic prices, so they show how the tools behave, not how any real stock
did. Swap in `download_prices("SPY", "2015-01-01", "2025-01-01")` for real
data.

## How it fits together

```mermaid
flowchart LR
    A[CSV or Yahoo Finance] --> B[Validated OHLCV prices]
    B --> C[Strategy: target position each close]
    C --> D[Sizer and risk limits]
    D --> E[Engine: trade at next open]
    E --> F[Portfolio: cash, shares, costs]
    F --> G[Equity curve and trades]
    G --> H[Metrics, benchmark, walk-forward]
```

Each day the strategy looks at prices up to that day's close and picks a
target position from 0 (cash) to 1 (fully invested). Sizers and risk limits
can scale it down or force it to 0. The engine trades to that target at the
next day's open, so no decision ever uses a price it couldn't have known.

| Module | Role |
| --- | --- |
| `data.py`, `download.py` | Load, validate and cache daily OHLCV prices |
| `strategy.py`, `indicators.py` | Strategies and the indicators they use |
| `sizing.py`, `risk.py` | Position sizing and risk limits |
| `portfolio.py` | Cash, shares, fills, commission, slippage, trade log |
| `engine.py` | The day-by-day backtest loop |
| `metrics.py`, `benchmark.py` | Performance and benchmark metrics |
| `sweep.py`, `walkforward.py`, `overfitting.py` | Parameter search and validation |
| `pairs.py`, `multiasset.py` | Pairs trading and multi-ticker portfolios |
| `dashboard.py`, `app.py` | Streamlit dashboard |

## Data

Load and validate a CSV of daily prices (for example, one exported from Yahoo
Finance):

```python
from backtester import load_csv

prices = load_csv("tests/fixtures/sample_prices.csv")
print(prices.head())
```

`load_csv` returns a DataFrame indexed by date with float columns `open`,
`high`, `low`, `close` and `volume`. It raises `DataError` with the offending
dates if the file has missing values, duplicate dates, non-positive prices or
highs and lows that don't fit the day's open and close.

Download daily prices from Yahoo Finance instead:

```python
from backtester import download_prices

spy = download_prices("SPY", "2020-01-01", "2025-01-01")
```

Prices are adjusted for splits and dividends. The first call saves the data
to `data/cache/SPY_2020-01-01_2025-01-01.csv`; later calls with the same ticker
and dates read that file, so reruns are fast and work offline. Pass
`refresh=True` to download again.

## Strategies

Turn prices into daily target positions with a strategy. A position is the
fraction of the portfolio to hold, from 0 (all cash) to 1 (fully invested):

```python
from backtester import BuyAndHold, MovingAverageCrossover

strategy = MovingAverageCrossover(short_window=50, long_window=200)
positions = strategy.target_positions(spy)
```

Five strategies are built in:

| Strategy | Invested when |
| --- | --- |
| `BuyAndHold()` | Always |
| `MovingAverageCrossover(50, 200)` | The 50-day average close is above the 200-day one |
| `Momentum(lookback=126)` | The close is higher than 126 trading days ago |
| `MeanReversion(window=20, entry_z=-1, exit_z=0)` | From a close more than 1 standard deviation below its 20-day average until it is back above that average |
| `BollingerReversion(window=20, num_std=2)` | From a close below the lower Bollinger band until it is back at the middle band (or the upper band with `exit_at="upper"`) |

The indicators behind them are available too:

```python
from backtester import bollinger_bands, rolling_zscore

bands = bollinger_bands(prices["close"], window=20, num_std=2)
bands.tail()  # middle, upper, lower, percent_b, bandwidth
```

For closes of 12, 11, 13 and 9 with a 4-day window, the average is 11.25 and
the standard deviation 1.71, so the 2-std bands are 7.83 and 14.67. The last
close of 9 sits 17% of the way up from the lower band: its `percent_b` is 0.17.

To write your own, subclass `Strategy` and implement `compute_positions`.
`target_positions` checks the result: one value per date, nothing missing,
everything between 0 and 1. A position on day t may only use data up to day t.

## Running a backtest

A `Portfolio` turns target positions into trades, with costs:

```python
from backtester import Portfolio

portfolio = Portfolio(initial_cash=100_000, commission_rate=0.001, slippage_rate=0.0005)
portfolio.rebalance(date, price=470.0, target_position=1.0)
portfolio.equity(480.0)  # cash plus holdings at a given price
portfolio.trade_log()  # one row per trade
```

Buys are capped by available cash including commission, so cash never goes
negative. Fractional shares are allowed, and trades smaller than
`min_trade_value` are skipped.

`run_backtest` puts it all together:

```python
from backtester import MovingAverageCrossover, download_prices, run_backtest

prices = download_prices("SPY", "2015-01-01", "2025-01-01")
result = run_backtest(
    prices,
    MovingAverageCrossover(50, 200),
    initial_cash=100_000,
    commission_rate=0.001,
)
print(f"{result.strategy_name}: {result.total_return:.1%}")
result.equity  # portfolio value at each close
result.trades  # every buy and sell
```

The strategy decides at each day's close, and the engine trades at the next
day's open. Acting on a signal only after it could really be known avoids
look-ahead bias. For example, if the signal turns on at Monday's close, the
buy happens at Tuesday's open, and Monday's equity is still all cash.

## Position sizing and risk limits

A sizer decides how much to invest when a strategy is in. Wrap any strategy
with `SizedStrategy`:

```python
from backtester import SizedStrategy, VolatilityTarget

strategy = SizedStrategy(MovingAverageCrossover(50, 200), VolatilityTarget(0.15))
result = run_backtest(prices, strategy, commission_rate=0.001)
```

| Sizer | Invests |
| --- | --- |
| `FixedFraction(0.5)` | Half of each signal |
| `VolatilityTarget(target=0.15, window=20)` | Enough to aim for 15% yearly volatility, never more than all in |
| `FractionalKelly(fraction=0.5, window=60)` | Half the Kelly bet, mean / variance of recent daily returns, capped at all in |

For example, if a stock's recent daily returns swing by 1.89%, its yearly
volatility is 1.89% * sqrt(252) = 30%, so a 15% target holds half a position.
Sizers that change every day also trade a little every day, so check the
turnover in `summarize` when costs matter. The dashboard has a sizing menu
too.

Risk limits can override any strategy. Pass them to `run_backtest`:

```python
from backtester import RiskLimits

result = run_backtest(
    prices,
    MovingAverageCrossover(50, 200),
    risk=RiskLimits(stop_loss=0.10, take_profit=0.30, max_drawdown=0.20),
)
result.risk_events  # date, rule, price and equity each time a limit fired
```

| Limit | Effect |
| --- | --- |
| `stop_loss=0.10` | Sell if the close is 10% below the average buy price |
| `take_profit=0.30` | Sell if the close is 30% above the average buy price |
| `max_drawdown=0.20` | Go to cash for good once equity is 20% below its peak |
| `max_position=0.8` | Never hold more than 80% of the account |

Limits are checked at each close and acted on at the next open, like every
other trade. For example, buy at 100 with a 10% stop and the stop sits at 90:
a close of 89 sells at the next day's open. After a stop or a take-profit,
the strategy has to switch its signal off before it can buy again, so it
doesn't jump straight back into the same falling stock.

## Measuring results

`summarize` scores a finished backtest:

```python
from backtester import summarize

summarize(result, risk_free_rate=0.04)
```

| Metric | Meaning |
| --- | --- |
| `total_return` | Growth over the whole period, e.g. 0.25 for +25% |
| `annualized_return` | The yearly rate that compounds to the total return |
| `annualized_volatility` | Standard deviation of daily returns, scaled to a year |
| `sharpe_ratio` | Yearly return above the risk-free rate, per unit of volatility |
| `max_drawdown` | Worst fall from a previous high, e.g. -0.20 for -20% |
| `win_rate` | Share of sells that made money after commissions |
| `turnover` | Value traded per year divided by average equity |
| `trades` | Number of trades |

For example, equity of 100, 110 and 99 has a total return of -1% and a max
drawdown of -10%, because 99 is 10% below the earlier high of 110.

`compare_to_benchmark` measures a backtest against buying and holding another
asset, such as SPY:

```python
from backtester import compare_to_benchmark

spy = download_prices("SPY", "2015-01-01", "2025-01-01")
compare_to_benchmark(result, spy)
```

| Metric | Meaning |
| --- | --- |
| `excess_return` | Annualized return minus the benchmark's |
| `beta` | How much the strategy moves per 1% move in the benchmark |
| `alpha` | Yearly return not explained by beta |
| `correlation` | From -1 to 1, how closely the two move together |
| `tracking_error` | Yearly volatility of the daily return difference |
| `information_ratio` | Excess return per unit of tracking error |

For example, if the benchmark returns +1%, -1%, +2% and 0% over four days and
the strategy returns +2%, -1%, +3% and 0%, the strategy's beta is 1.4: it
moves 1.4 times as much as the benchmark.

## Parameter sweeps and validation

`parameter_sweep` backtests every combination of settings and ranks them:

```python
from backtester import MovingAverageCrossover, parameter_sweep

table = parameter_sweep(
    prices,
    MovingAverageCrossover,
    {"short_window": [10, 20, 50], "long_window": [100, 200]},
    commission_rate=0.001,
)
table.head()  # one row per setting, best Sharpe ratio first
```

Combinations a strategy rejects, like a short window longer than the long one,
are skipped. A sweep shows how sensitive a strategy is to its settings. The
top row is not a fair estimate of future results, because it was picked using
the same data it is scored on.

`walk_forward` gives a fairer estimate than a single sweep. It picks settings
on a training window, trades them on the following test window, then moves
both windows forward and repeats:

```python
from backtester import Momentum, summarize, walk_forward

wf = walk_forward(
    prices,
    Momentum,
    {"lookback": [21, 63, 126, 252]},
    train_days=504,  # about two years to choose settings
    test_days=126,  # about six months to trade them
    commission_rate=0.001,
)
wf.windows  # dates, chosen settings and test return for each window
summarize(wf.out_of_sample)  # metrics of the joined test periods
```

With 1,000 days, 504 training days and 126 test days, the first window picks
settings on days 0 to 503 and trades days 504 to 629, the second picks on
days 126 to 629 and trades days 630 to 755, and so on. No test day is ever
used to pick the settings it is traded with.

`overfitting_report` puts the two side by side and warns when the sweep's
winner falls apart on unseen data:

```python
from backtester import Momentum, overfitting_report

report = overfitting_report(
    prices,
    Momentum,
    {"lookback": [21, 63, 126, 252]},
    train_days=504,
    test_days=126,
)
print(report.summary())
report.sweep  # every setting scored on the whole history, best first
```

Example output for a strategy that fades on new data:

```text
Best settings in sample: {'lookback': 63}
sharpe_ratio: 1.20 in sample, 0.30 out of sample
Warning: Out of sample keeps only 25% of the in-sample sharpe_ratio (0.30 vs 1.20).
```

It warns in three cases: the out-of-sample score keeps less than half of the
in-sample one (as above, 0.30 / 1.20 = 25%), a positive in-sample score turns
zero or negative out of sample, or the walk-forward windows keep picking
different settings. On random prices it usually fires, which is the point:
a sweep always finds a winner, even when there is nothing to find.

## Pairs trading

`run_pairs_backtest` trades the gap between two related stocks. When one
falls behind the other by more than usual, it buys the laggard and sells the
leader short, then exits once the gap closes:

```python
from backtester import download_prices, run_pairs_backtest

ko = download_prices("KO", "2015-01-01", "2025-01-01")
pep = download_prices("PEP", "2015-01-01", "2025-01-01")
pairs = run_pairs_backtest(
    ko,
    pep,
    window=60,
    entry_z=2.0,
    exit_z=0.5,
    commission_rate=0.001,
    names=("KO", "PEP"),
)
pairs.summary()  # the usual metrics; win rate is per round trip
pairs.trades  # entry, exit, direction, hedge ratio and return of each trade
```

Each day a regression of log(KO) on log(PEP) over the last 60 days gives a
hedge ratio, and the spread is how far today's KO price sits from what that
fit predicts. A spread z-score of -2.3 means KO is unusually cheap, so the
backtest buys KO and shorts PEP. With a hedge ratio of 0.8, that is
1 / 1.8 = 56% of the account long KO and 0.8 / 1.8 = 44% short PEP. It exits
when the z-score is back within 0.5. A decision made at one close is traded
at the next close, and the hedge ratio is fixed for the life of each trade.
The window should cover a full cycle of the gap: too short a window keeps
chasing the gap instead of waiting for it to close.

## Multi-ticker portfolios

`run_portfolio_backtest` holds several tickers at target weights and
rebalances them on a schedule:

```python
from backtester import download_prices, run_portfolio_backtest

prices = {
    ticker: download_prices(ticker, "2015-01-01", "2025-01-01")
    for ticker in ("SPY", "TLT", "GLD")
}
portfolio = run_portfolio_backtest(
    prices,
    {"SPY": 0.6, "TLT": 0.3, "GLD": 0.1},
    rebalance="monthly",  # or "daily", "weekly", "quarterly", "never"
    commission_rate=0.001,
)
portfolio.summary()
portfolio.weights  # each ticker's share of the account at every close
```

For example, 60% SPY and 40% TLT with $100,000 starts as $60,000 and
$40,000. If SPY rises 20% and TLT stays flat, the account is $112,000 with
SPY at 64% of it, so the next rebalance sells $4,800 of SPY and buys $4,800
of TLT to get back to 60/40. Weights that add up to less than 1 keep the rest
in cash, and leaving out the weights splits the account equally.

## Dashboard

A Streamlit app runs a backtest from the browser:

```bash
pip install -e ".[dashboard]"
streamlit run app.py
```

Pick a ticker and dates (or the bundled sample file), a strategy and its
settings, and the trading costs. The page shows the equity curve next to
buy-and-hold on the same data, the drawdown chart, every metric for both, and
the list of trades. Downloads are cached, so changing a setting reruns the
backtest without downloading again.

## Development

Install the package with its development tools, then run the checks:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Lint and format checks use [ruff](https://docs.astral.sh/ruff/), type checks
use [mypy](https://mypy-lang.org/), and test coverage uses pytest-cov:

```bash
ruff check .
ruff format --check .
mypy
pytest --cov --cov-report=term-missing
```

The coverage report lists, for each module, the share of lines and branches
the tests run and the line numbers they miss. For example, `92%` with
`41-43` missing means lines 41 to 43 never ran during the tests.

GitHub Actions runs all of these on every push to `main` and every pull
request: lint, types, and the tests with coverage on Python 3.10 to 3.13.

## Roadmap

The project is built in small, self-contained milestones. Each one lands with its
own tests.

- [x] **1. Project setup and CSV data loader.** Package layout, a loader that
  reads daily OHLCV price data from CSV and validates it, and pytest tests.
- [x] **2. Market data download.** Fetch daily prices from Yahoo Finance
  (yfinance) and cache them locally as CSV so tests and reruns work offline.
- [x] **3. Strategy interface.** A base `Strategy` class that turns price
  history into target positions, plus buy-and-hold and moving-average
  crossover as first examples.
- [x] **4. Portfolio accounting.** Cash, positions, order fills, commissions
  and slippage, with a full trade log.
- [x] **5. Backtest engine.** The main loop that ties data, strategy and
  portfolio together without look-ahead bias, producing an equity curve.
- [x] **6. Performance metrics.** Total and annualized return, volatility,
  Sharpe ratio, maximum drawdown, win rate and turnover.
- [x] **7. Continuous integration.** GitHub Actions running tests and linting
  on every push and pull request.
- [x] **8. More strategies and parameter sweeps.** Momentum and mean-reversion
  strategies, and a grid search over strategy parameters.
- [x] **9. Dashboard.** A Streamlit app to pick a ticker, strategy and dates,
  then view the equity curve, drawdown chart, metrics and trades.
- [x] **10. Benchmarking and validation.** Comparison against a buy-and-hold
  benchmark such as SPY, and walk-forward testing to check for overfitting.

### Phase 2

- [x] **11. Bollinger band mean reversion.** Shared indicators (rolling
  z-score, Bollinger bands with %B and bandwidth) and a strategy that buys
  below the lower band, with a middle or upper band exit and a filter that
  skips quiet markets.
- [x] **12. Pairs trading.** Trade the spread between two related tickers when
  it moves unusually far from its normal level.
- [x] **13. Position sizing.** Size positions by volatility targeting or a
  fraction of the Kelly bet instead of always going all in.
- [x] **14. Risk limits.** Stop-losses, a maximum position size and a
  drawdown limit that moves to cash after a large loss.
- [x] **15. Multi-ticker portfolio.** Hold several tickers at once with target
  weights and periodic rebalancing.
- [x] **16. Overfitting warnings.** Flag sweep results whose best settings do
  much worse in walk-forward testing than in sample.
- [x] **17. Stronger CI.** Test coverage reporting and type checking on top of
  the existing lint and test jobs.
- [x] **18. README refresh.** Architecture overview, example results and a
  quick-start walkthrough.
