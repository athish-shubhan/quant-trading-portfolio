import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mmsim import BUY, SELL, OrderBook, Params, run_many
from mmsim.sim import quotes


def test_resting_orders_and_best_prices():
    b = OrderBook()
    b.submit("a", BUY, 99, 5)
    b.submit("a", BUY, 100, 5)
    b.submit("b", SELL, 102, 5)
    b.submit("b", SELL, 101, 5)
    assert (b.best_bid(), b.best_ask()) == (100, 101)


def test_price_priority_then_time_priority():
    b = OrderBook()
    b.submit("late_better", SELL, 100, 1)
    b.submit("first", SELL, 101, 1)
    b.submit("second", SELL, 101, 1)
    _, trades = b.submit("taker", BUY, 101, 3)
    assert [t.maker for t in trades] == ["late_better", "first", "second"]
    assert [t.price for t in trades] == [100, 101, 101]  # fills at maker prices


def test_partial_fill_rests_remainder():
    b = OrderBook()
    b.submit("m", SELL, 100, 2)
    oid, trades = b.submit("t", BUY, 100, 5)
    assert sum(t.qty for t in trades) == 2
    assert oid is not None and b.best_bid() == 100 and b.depth(BUY, 100) == 3
    assert b.best_ask() is None


def test_ioc_and_market_orders_never_rest():
    b = OrderBook()
    b.submit("m", SELL, 100, 1)
    oid, trades = b.submit("t", BUY, 100, 5, ioc=True)
    assert oid is None and len(trades) == 1 and b.best_bid() is None
    b.submit("m", BUY, 90, 2)
    b.submit("m", BUY, 80, 2)
    oid, trades = b.submit("t", SELL, None, 3)
    assert oid is None and [(t.price, t.qty) for t in trades] == [(90, 2), (80, 1)]


def test_non_crossing_order_does_not_trade():
    b = OrderBook()
    b.submit("m", SELL, 101, 1)
    _, trades = b.submit("t", BUY, 100, 1, ioc=True)
    assert trades == [] and b.depth(SELL, 101) == 1


def test_cancel():
    b = OrderBook()
    oid, _ = b.submit("m", BUY, 100, 1)
    assert b.cancel(oid) and not b.cancel(oid)
    assert b.best_bid() is None and len(b) == 0


def test_quantity_is_conserved_under_random_flow():
    rng = np.random.default_rng(0)
    b = OrderBook()
    submitted = traded = 0
    for _ in range(3000):
        side = BUY if rng.random() < 0.5 else SELL
        qty = int(rng.integers(1, 5))
        _, trades = b.submit("x", side, int(rng.integers(95, 106)), qty)
        submitted += qty
        traded += 2 * sum(t.qty for t in trades)
        if b.best_bid() is not None and b.best_ask() is not None:
            assert b.best_bid() < b.best_ask()  # book never left crossed
    resting = sum(o.qty for o in b._orders.values())
    assert submitted == traded + resting


def test_inventory_skew_direction():
    p = Params()
    flat = quotes("inventory", 100, 0, 0.5, p)
    long = quotes("inventory", 100, 5, 0.5, p)
    assert long[0] < flat[0] and long[1] < flat[1]  # long -> shade quotes down
    assert long[1] - long[0] == pytest.approx(flat[1] - flat[0])


def test_inventory_strategy_cuts_risk():
    p = Params()
    sym = run_many("symmetric", p, n_sims=150, seed=1)
    inv = run_many("inventory", p, n_sims=150, seed=1)
    assert sym["mean_pnl"] > 0 and inv["mean_pnl"] > 0
    assert inv["std_pnl"] < 0.7 * sym["std_pnl"]
    assert inv["mean_abs_inventory"] < sym["mean_abs_inventory"]
