import pandas as pd
import pytest

from backtester.portfolio import Portfolio, PortfolioError, Trade

DAY1 = pd.Timestamp("2024-01-02")
DAY2 = pd.Timestamp("2024-01-03")


def test_starts_all_cash():
    portfolio = Portfolio(initial_cash=10_000)

    assert portfolio.cash == 10_000
    assert portfolio.shares == 0
    assert portfolio.equity(50.0) == 10_000
    assert portfolio.position(50.0) == 0
    assert portfolio.trade_log().empty


def test_full_buy_without_costs_invests_everything():
    portfolio = Portfolio(initial_cash=10_000)

    trade = portfolio.rebalance(DAY1, price=100.0, target_position=1.0)

    assert trade == Trade(DAY1, "buy", 100.0, 100.0, 10_000.0, 0.0)
    assert portfolio.shares == pytest.approx(100.0)
    assert portfolio.cash == pytest.approx(0.0)
    assert portfolio.position(100.0) == pytest.approx(1.0)


def test_partial_target():
    portfolio = Portfolio(initial_cash=10_000)

    portfolio.rebalance(DAY1, price=50.0, target_position=0.25)

    assert portfolio.shares == pytest.approx(50.0)
    assert portfolio.cash == pytest.approx(7_500.0)
    assert portfolio.position(50.0) == pytest.approx(0.25)


def test_equity_follows_the_price():
    portfolio = Portfolio(initial_cash=10_000)
    portfolio.rebalance(DAY1, price=100.0, target_position=0.5)

    # 50 shares plus 5,000 cash.
    assert portfolio.equity(120.0) == pytest.approx(11_000.0)
    assert portfolio.equity(80.0) == pytest.approx(9_000.0)


def test_buy_with_commission_never_overspends():
    portfolio = Portfolio(initial_cash=10_000, commission_rate=0.01)

    trade = portfolio.rebalance(DAY1, price=100.0, target_position=1.0)

    assert trade.commission == pytest.approx(trade.value * 0.01)
    assert trade.value + trade.commission == pytest.approx(10_000.0)
    assert portfolio.cash >= 0
    assert portfolio.cash == pytest.approx(0.0)


def test_slippage_makes_buys_dearer_and_sells_cheaper():
    portfolio = Portfolio(initial_cash=10_000, slippage_rate=0.002)

    buy = portfolio.rebalance(DAY1, price=100.0, target_position=1.0)
    sell = portfolio.rebalance(DAY2, price=100.0, target_position=0.0)

    assert buy.price == pytest.approx(100.2)
    assert sell.price == pytest.approx(99.8)
    # A round trip at an unchanged price loses money to slippage.
    assert portfolio.cash < 10_000


def test_sell_to_cash_with_costs():
    portfolio = Portfolio(initial_cash=10_000, commission_rate=0.001)
    portfolio.rebalance(DAY1, price=100.0, target_position=1.0)
    shares_held = portfolio.shares

    trade = portfolio.rebalance(DAY2, price=110.0, target_position=0.0)

    assert trade.side == "sell"
    assert trade.shares == pytest.approx(shares_held)
    assert portfolio.shares == 0
    expected_cash = shares_held * 110.0 * (1 - 0.001)
    assert portfolio.cash == pytest.approx(expected_cash)


def test_no_trade_when_already_at_target():
    portfolio = Portfolio(initial_cash=10_000)
    portfolio.rebalance(DAY1, price=100.0, target_position=1.0)

    assert portfolio.rebalance(DAY2, price=105.0, target_position=1.0) is None
    assert len(portfolio.trades) == 1


def test_tiny_trades_are_skipped():
    portfolio = Portfolio(initial_cash=10_000, min_trade_value=50.0)
    portfolio.rebalance(DAY1, price=100.0, target_position=0.5)

    # Moving from 50% to 50.3% means a 30-dollar trade: below the minimum.
    assert portfolio.rebalance(DAY2, price=100.0, target_position=0.503) is None


def test_trade_log_lists_trades_in_order():
    portfolio = Portfolio(initial_cash=10_000)
    portfolio.rebalance(DAY1, price=100.0, target_position=1.0)
    portfolio.rebalance(DAY2, price=100.0, target_position=0.5)

    log = portfolio.trade_log()

    assert list(log.columns) == [
        "date",
        "side",
        "shares",
        "price",
        "value",
        "commission",
    ]
    assert log["side"].tolist() == ["buy", "sell"]
    assert log["date"].tolist() == [DAY1, DAY2]
    assert log["shares"].tolist() == pytest.approx([100.0, 50.0])


def test_cash_and_shares_never_go_negative():
    portfolio = Portfolio(
        initial_cash=10_000, commission_rate=0.005, slippage_rate=0.003
    )
    prices = [100, 104, 97, 110, 90, 95, 120, 118]
    targets = [1.0, 0.3, 1.0, 0.0, 0.7, 1.0, 0.2, 1.0]

    for day, (price, target) in enumerate(zip(prices, targets, strict=True)):
        portfolio.rebalance(DAY1 + pd.Timedelta(days=day), float(price), target)
        assert portfolio.cash >= 0
        assert portfolio.shares >= 0


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"initial_cash": 0}, "initial_cash must be positive"),
        ({"commission_rate": -0.01}, "commission_rate"),
        ({"commission_rate": 1.0}, "commission_rate"),
        ({"slippage_rate": -0.001}, "slippage_rate"),
        ({"min_trade_value": -1}, "min_trade_value"),
    ],
)
def test_rejects_bad_settings(kwargs, message):
    with pytest.raises(PortfolioError, match=message):
        Portfolio(**kwargs)


@pytest.mark.parametrize("target", [-0.1, 1.1])
def test_rejects_target_outside_zero_to_one(target):
    with pytest.raises(PortfolioError, match="between 0 and 1"):
        Portfolio().rebalance(DAY1, price=100.0, target_position=target)


@pytest.mark.parametrize("price", [0.0, -5.0])
def test_rejects_non_positive_price(price):
    with pytest.raises(PortfolioError, match="price must be positive"):
        Portfolio().rebalance(DAY1, price=price, target_position=1.0)
