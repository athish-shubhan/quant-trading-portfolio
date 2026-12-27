import math

import pytest

from options import (asian_mc, crr_price, european_mc, geometric_asian_price,
                     greeks, implied_vol, price)
from options.black_scholes import _d1d2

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
    if (K, vol) in ((60, 0.05), (160, 0.05)):
        with pytest.raises(ValueError, match="too little time value"):
            implied_vol(p, 100, K, 0.75, 0.03, "put")
    else:
        assert implied_vol(p, 100, K, 0.75, 0.03, "put") == pytest.approx(vol, abs=1e-6)


def test_implied_vol_is_right_or_refused():
    """Every answer over a wide range is close to the truth; the rest raise."""
    answered = refused = 0
    for K in (40, 50, 70, 100, 130, 200):
        for T in (0.02, 0.25, 2.0):
            for vol in (0.03, 0.1, 0.4, 2.0, 8.0):
                for kind in ("call", "put"):
                    p = price(100, K, T, 0.03, vol, kind, 0.02)
                    try:
                        found = implied_vol(p, 100, K, T, 0.03, kind, 0.02)
                    except ValueError:
                        refused += 1
                        continue
                    answered += 1
                    assert found == pytest.approx(vol, abs=1e-4), (K, T, vol, kind)
    assert answered > 100 and refused > 20


def test_implied_vol_refuses_what_it_cannot_reach():
    with pytest.raises(ValueError, match="above"):
        implied_vol(price(100, 100, 0.1, 0, 12.0), 100, 100, 0.1, 0)
    with pytest.raises(ValueError, match="arbitrage"):
        implied_vol(100.0, 100, 100, 1.0, 0)


@pytest.mark.parametrize("pricer", [
    lambda kind: price(100, 60, 1, 0.02, 0.2, kind),
    lambda kind: greeks(100, 60, 1, 0.02, 0.2, kind),
    lambda kind: implied_vol(41.3, 100, 60, 1, 0.02, kind),
    lambda kind: crr_price(100, 60, 1, 0.02, 0.2, kind),
    lambda kind: european_mc(100, 60, 1, 0.02, 0.2, kind, n_paths=10),
    lambda kind: asian_mc(100, 60, 1, 0.02, 0.2, kind, n_paths=10),
    lambda kind: geometric_asian_price(100, 60, 1, 0.02, 0.2, kind),
])
def test_a_misspelt_option_type_is_an_error(pricer):
    with pytest.raises(ValueError, match="kind"):
        pricer("Call")


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("K", [80, 120])
def test_expiry_day(kind, K):
    intrinsic = max((100 - K) * (1 if kind == "call" else -1), 0)
    assert price(100, K, 0, 0.05, 0.2, kind) == intrinsic
    assert crr_price(100, K, 0, 0.05, 0.2, kind) == intrinsic
    # the limit of the ordinary formula, one second before expiry
    now, before = (greeks(100, K, T, 0.05, 0.2, kind, 0.01) for T in (0, 1 / (365 * 86400)))
    assert now == pytest.approx(before, abs=1e-4)
    with pytest.raises(ValueError, match="kink"):
        greeks(100, 100, 0, 0.05, 0.2, kind)


def test_impossible_inputs():
    for bad in (dict(S=0), dict(K=-1), dict(T=-0.1), dict(sigma=-0.2), dict(S=math.nan)):
        with pytest.raises(ValueError):
            price(**{**BASE, **bad})


def test_dividends():
    """With a dividend yield an American call is worth more than a European one, and
    all three methods still agree."""
    q = 0.08
    for kind in ("call", "put"):
        exact = price(**BASE, kind=kind, q=q)
        assert crr_price(**BASE, kind=kind, q=q, steps=2000) == pytest.approx(exact, abs=5e-3)
        mc, se = european_mc(**BASE, kind=kind, q=q, seed=11)
        assert abs(mc - exact) < 4 * se
    american = crr_price(**BASE, kind="call", q=q, american=True)
    assert american > crr_price(**BASE, kind="call", q=q) + 0.05
    asian = asian_mc(**BASE, q=q, n_paths=20_000, seed=5)
    assert abs(asian["price"] - asian["plain"]) < 4 * asian["plain_se"]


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


@pytest.mark.parametrize("T, sigma", [(0.0, 0.2), (1.0, 0.0)])
@pytest.mark.parametrize("kind, sign", [("call", 1), ("put", -1)])
def test_asian_without_time_or_volatility_is_the_certain_payoff(T, sigma, kind, sign):
    from options.monte_carlo import asian_mc, geometric_asian_price

    path = [100 * math.exp(0.05 * T * (i + 1) / 50) for i in range(50)]
    for K in (90, 110):
        mean = sum(path) / 50
        want = math.exp(-0.05 * T) * max(sign * (mean - K), 0)
        assert asian_mc(100, K, T, 0.05, sigma, kind, n_paths=100)["price"] == pytest.approx(want)
        geo = math.exp(sum(map(math.log, path)) / 50)
        want = math.exp(-0.05 * T) * max(sign * (geo - K), 0)
        assert geometric_asian_price(100, K, T, 0.05, sigma, kind) == pytest.approx(want)


def test_d1_d2_against_the_textbook_example():
    """Put-call parity holds for any d1, d2, so it cannot check them. Hull prints
    d1 = 0.7693, d2 = 0.6278, N(d1) = 0.7791 for the example above."""
    assert _d1d2(42, 40, 0.5, 0.10, 0.20, 0) == pytest.approx((0.7693, 0.6278), abs=5e-5)
    h = 1e-4
    slope = (price(42 + h, 40, 0.5, 0.10, 0.20) - price(42 - h, 40, 0.5, 0.10, 0.20)) / (2 * h)
    assert slope == pytest.approx(0.7791, abs=5e-5)
