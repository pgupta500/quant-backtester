"""Streamlit dashboard for the backtester.

Run it with:

    pip install -e ".[dashboard]"
    streamlit run app.py
"""

from __future__ import annotations

from datetime import date

import streamlit as st

from backtester import DataError, StrategyError, download_prices, load_csv
from backtester.dashboard import (
    SIZERS,
    STRATEGIES,
    build_risk_limits,
    build_strategy,
    run_dashboard,
)

SAMPLE_DATA = "tests/fixtures/sample_prices.csv"

st.set_page_config(page_title="Quant Backtester", layout="wide")
st.title("Quant Backtester")


@st.cache_data(show_spinner="Downloading prices...")
def get_prices(ticker: str, start: date, end: date):
    return download_prices(ticker, start, end)


with st.sidebar:
    st.header("Data")
    source = st.radio("Prices from", ["Yahoo Finance", "Sample file"], key="source")
    if source == "Yahoo Finance":
        ticker = st.text_input("Ticker", "SPY").strip().upper()
        start = st.date_input("Start", date(2015, 1, 1))
        end = st.date_input("End", date(2025, 1, 1))

    st.header("Strategy")
    strategy_name = st.selectbox("Strategy", list(STRATEGIES))
    settings = {}
    for param in STRATEGIES[strategy_name].params:
        settings[param.name] = st.number_input(
            param.label,
            min_value=param.min_value,
            max_value=param.max_value,
            value=param.default,
            step=param.step,
        )

    st.header("Position sizing")
    sizer_name = st.selectbox("Sizing", list(SIZERS))
    sizer_settings = {}
    for param in SIZERS[sizer_name].params:
        sizer_settings[param.name] = st.number_input(
            param.label,
            min_value=param.min_value,
            max_value=param.max_value,
            value=param.default,
            step=param.step,
            key=f"sizer_{param.name}",
        )

    st.header("Risk limits")
    st.caption("0 turns a limit off.")
    stop_loss = st.number_input("Stop loss (%)", 0.0, 99.0, 0.0, step=1.0)
    take_profit = st.number_input("Take profit (%)", 0.0, 1000.0, 0.0, step=5.0)
    max_drawdown = st.number_input("Max drawdown (%)", 0.0, 99.0, 0.0, step=5.0)

    st.header("Costs")
    initial_cash = st.number_input(
        "Starting cash ($)", 1_000.0, 10_000_000.0, 100_000.0
    )
    commission = st.number_input("Commission (%)", 0.0, 5.0, 0.1, step=0.05) / 100
    slippage = st.number_input("Slippage (%)", 0.0, 5.0, 0.05, step=0.05) / 100

try:
    if source == "Yahoo Finance":
        if not ticker:
            st.info("Enter a ticker to start.")
            st.stop()
        try:
            prices = get_prices(ticker, start, end)
        except (DataError, ValueError):
            raise
        except Exception as error:  # Network problems, Yahoo outages, etc.
            st.error(f"Couldn't download {ticker}: {error}")
            st.stop()
    else:
        prices = load_csv(SAMPLE_DATA)
    strategy = build_strategy(strategy_name, settings, sizer_name, sizer_settings)
    risk = build_risk_limits(stop_loss, take_profit, max_drawdown)
    run = run_dashboard(prices, strategy, initial_cash, commission, slippage, risk)
except (DataError, StrategyError, ValueError) as error:
    st.error(str(error))
    st.stop()

result = run.result
first_day, last_day = prices.index[0].date(), prices.index[-1].date()
st.caption(f"{result.strategy_name}, {first_day} to {last_day}, {len(prices)} days")

left, middle, right = st.columns(3)
left.metric("Final equity", f"${result.final_equity:,.0f}")
middle.metric(
    "Total return",
    f"{result.total_return:.1%}",
    f"{result.total_return - run.benchmark.total_return:+.1%} vs buy and hold",
)
right.metric("Trades", len(result.trades))

st.subheader("Equity curve")
st.line_chart(run.equity_chart())

st.subheader("Drawdown")
st.area_chart(run.drawdown_chart())

st.subheader("Metrics")
st.table(run.metrics_table())

if not result.risk_events.empty:
    st.subheader("Risk limits that fired")
    st.dataframe(result.risk_events, hide_index=True)

st.subheader("Trades")
if result.trades.empty:
    st.write("No trades.")
else:
    st.dataframe(result.trades, hide_index=True)
