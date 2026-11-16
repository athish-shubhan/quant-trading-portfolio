import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from options import (asian_mc, crr_price, european_mc, geometric_asian_price,
                     greeks, implied_vol, price)

BASE = dict(S=100.0, K=105.0, T=0.5, r=0.04, sigma=0.25)


def test_known_value():
    # Hull's textbook example: S=42, K=40, r=10%, sigma=20%, T=0.5
    assert price(42, 40, 0.5, 0.10, 0.20, "call") == pytest.approx(4.76, abs=0.005)
    assert price(42, 40, 0.5, 0.10, 0.20, "put") == pytest.approx(0.81, abs=0.005)


@pytest.mark.parametrize("q", [0.0, 0.03])
def test_put_call_parity(q):
    S, K, T, r = BASE["S"], BASE["K"], BASE["T"], BASE["r"]
    c = price(**BASE, kind="call", q=q)
    p = price(**BASE, kind="put", q=q)
    assert c - p == pytest.approx(S * math.exp(-q * T) - K * math.exp(-r * T), abs=1e-10)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_greeks_match_finite_differences(kind):
    g = greeks(**BASE, kind=kind, q=0.01)
    f = lambda **kw: price(**{**BASE, **kw}, kind=kind, q=0.01)
    h = 1e-4
    S, sig, T, r = BASE["S"], BASE["sigma"], BASE["T"], BASE["r"]
    assert g["delta"] == pytest.approx((f(S=S + h) - f(S=S - h)) / (2 * h), abs=1e-6)
    assert g["gamma"] == pytest.approx((f(S=S + h) - 2 * f() + f(S=S - h)) / h**2, abs=1e-4)
    assert g["vega"] == pytest.approx((f(sigma=sig + h) - f(sigma=sig - h)) / (2 * h), abs=1e-5)
    assert g["theta"] == pytest.approx(-(f(T=T + h) - f(T=T - h)) / (2 * h), abs=1e-5)
    assert g["rho"] == pytest.approx((f(r=r + h) - f(r=r - h)) / (2 * h), abs=1e-5)


@pytest.mark.parametrize("K", [60, 90, 100, 110, 160])
@pytest.mark.parametrize("vol", [0.05, 0.3, 1.2])
def test_implied_vol_round_trip(K, vol):
    p = price(100, K, 0.75, 0.03, vol, "put")
    intrinsic = max(K * math.exp(-0.03 * 0.75) - 100, 0.0)
    if p - intrinsic < 1e-6:
        pytest.skip("no time value left, so the price carries no vol information")
    assert implied_vol(p, 100, K, 0.75, 0.03, "put") == pytest.approx(vol, abs=1e-5)


def test_implied_vol_rejects_arbitrage():
    with pytest.raises(ValueError):
        implied_vol(0.5, 100, 80, 1.0, 0.0, "call")  # below intrinsic


def test_tree_converges_to_black_scholes():
    for kind in ("call", "put"):
        assert crr_price(**BASE, kind=kind, steps=2000) == pytest.approx(
            price(**BASE, kind=kind), abs=5e-3)


def test_american_exercise():
    eu = crr_price(**BASE, kind="put", steps=500)
    am = crr_price(**BASE, kind="put", steps=500, american=True)
    assert am > eu  # early exercise has value for a put when r > 0
    # American call with no dividends is never exercised early.
    assert crr_price(**BASE, kind="call", steps=500, american=True) == pytest.approx(
        crr_price(**BASE, kind="call", steps=500), abs=1e-10)
    assert am >= BASE["K"] - BASE["S"]


def test_monte_carlo_agrees_with_closed_form():
    mc, se = european_mc(**BASE, kind="call", n_paths=200_000, seed=7)
    assert abs(mc - price(**BASE, kind="call")) < 4 * se


def test_antithetic_reduces_error():
    _, se_plain = european_mc(**BASE, n_paths=100_000, seed=3, antithetic=False)
    _, se_anti = european_mc(**BASE, n_paths=100_000, seed=3, antithetic=True)
    assert se_anti < se_plain


def test_asian_control_variate():
    res = asian_mc(**BASE, n_paths=20_000, seed=5)
    assert res["variance_reduction"] > 50
    assert abs(res["price"] - res["plain"]) < 4 * res["plain_se"]
    # Arithmetic mean >= geometric mean, so the arithmetic call is worth more.
    assert res["price"] > geometric_asian_price(**BASE)
    # Averaging lowers volatility, so an Asian call is cheaper than a vanilla.
    assert res["price"] < price(**BASE, kind="call")
