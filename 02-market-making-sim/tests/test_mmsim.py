import json
from pathlib import Path

import numpy as np
import pytest

from mmsim import BUY, SELL, OrderBook, Params, run_many
from mmsim.sim import quotes
from mmsim.toxic import Plain, Toxic


ROOT = Path(__file__).parents[1]
README = (ROOT / "README.md").read_text()


def saved(name):
    return json.loads((ROOT / "results" / name).read_text())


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


def test_avellaneda_stoikov_by_hand():
    """q=2, half the session left, gamma=0.1, sigma=2, k=1.5: reservation price
    100 - 2*0.1*4*0.5 = 99.6, spread 0.1*4*0.5 + 20 ln(1 + 1/15) = 1.490771."""
    want = (98.854615, 100.345385)
    assert quotes("inventory", 100, 2, 0.5, Params()) == pytest.approx(want, abs=1e-6)
    bid, ask = Plain(Toxic(), 1).quote(2, 0.5)      # distances from the mid
    assert (100 - bid, 100 + ask) == pytest.approx(want, abs=1e-6)


def test_readme_figures_are_the_saved_results():
    r = saved("strategies.json")
    assert r["sessions"] == 1000
    for name in ("symmetric", "inventory"):
        cells = [f"{r[name][k]:.2f}" for k in
                 ("mean_pnl", "std_pnl", "sharpe", "p05_pnl", "mean_abs_inventory")]
        assert f"| {name.title()} | {' | '.join(cells)} |" in README
    floor = saved("floor.json")
    assert floor["sessions"] == 2000 and len(floor["rows"]) == 4
    diffs = [row["mean_diff"][0] for row in floor["rows"]]
    assert f"{min(diffs):+.2f} to {max(diffs):+.2f}" in README
    f = lambda t: f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"
    for r in saved("toxic.json")["rows"][1:]:
        assert (f"| {r['informed']} | {r['plain_mean']:.2f} / {r['plain_sd']:.2f} | {r['aware_mean']:.2f} / {r['aware_sd']:.2f} "
                f"| {f(r['mean_diff'])} | {f(r['ce_diff'])} |") in README
