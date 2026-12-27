"""Black-Scholes-Merton pricing, Greeks and implied volatility.

Conventions: S spot, K strike, T years to expiry, r continuously compounded
risk-free rate, q continuous dividend yield, sigma annualised volatility.
"""
from __future__ import annotations

import math


def _N(x: float) -> float:
    """Standard normal CDF."""
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _n(x: float) -> float:
    """Standard normal PDF."""
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _check_kind(kind: str) -> int:
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    return 1 if kind == "call" else -1


def _d1d2(S, K, T, r, sigma, q):
    vol = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / vol
    return d1, d1 - vol


def _check(S, K, T, sigma=0.0):
    if not all(map(math.isfinite, (S, K, T, sigma))) or S <= 0 or K <= 0 or T < 0 or sigma < 0:
        raise ValueError("need S > 0, K > 0, T >= 0 and sigma >= 0, all finite")


def price(S, K, T, r, sigma, kind="call", q=0.0) -> float:
    sign = _check_kind(kind)
    _check(S, K, T, sigma)
    if T == 0 or sigma == 0:
        # No randomness left: the discounted forward intrinsic value.
        return max(sign * (S * math.exp(-q * T) - K * math.exp(-r * T)), 0.0)
    d1, d2 = _d1d2(S, K, T, r, sigma, q)
    return sign * (
        S * math.exp(-q * T) * _N(sign * d1) - K * math.exp(-r * T) * _N(sign * d2)
    )


def greeks(S, K, T, r, sigma, kind="call", q=0.0) -> dict:
    """Analytic Greeks. Vega and rho are per 1.00 change (not per 1%),
    theta is per year. At expiry or with zero volatility they are the slopes of
    the discounted payoff, which has a kink (no delta) exactly at the money."""
    sign = _check_kind(kind)
    _check(S, K, T, sigma)
    dq, dr = math.exp(-q * T), math.exp(-r * T)
    if T == 0 or sigma == 0:
        forward = sign * (S * dq - K * dr)
        if forward == 0:
            raise ValueError("Greeks do not exist at the kink of the payoff")
        on = float(forward > 0)
        return {"delta": sign * dq * on, "gamma": 0.0, "vega": 0.0,
                "theta": sign * on * (q * S * dq - r * K * dr), "rho": sign * on * K * T * dr}
    d1, d2 = _d1d2(S, K, T, r, sigma, q)
    sqrtT = math.sqrt(T)
    delta = sign * dq * _N(sign * d1)
    gamma = dq * _n(d1) / (S * sigma * sqrtT)
    vega = S * dq * _n(d1) * sqrtT
    theta = (
        -S * dq * _n(d1) * sigma / (2 * sqrtT)
        - sign * r * K * dr * _N(sign * d2)
        + sign * q * S * dq * _N(sign * d1)
    )
    rho = sign * K * T * dr * _N(sign * d2)
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}


def implied_vol(target, S, K, T, r, kind="call", q=0.0, price_error=1e-8,
                max_vol_error=1e-4) -> float:
    """Invert Black-Scholes for sigma, or raise ValueError.

    Newton's method inside a bisection bracket. The search stops when sigma, not
    the price, has settled: far from the money many volatilities give nearly the
    same price, so a small price difference proves nothing.

    The answer is refused if a price error of `price_error` would move it by more
    than `max_vol_error`. Such a price says nothing useful about volatility.
    """
    sign = _check_kind(kind)
    _check(S, K, T)
    if T == 0:
        raise ValueError("no implied vol at expiry")
    lower = max(sign * (S * math.exp(-q * T) - K * math.exp(-r * T)), 0.0)
    upper = S * math.exp(-q * T) if kind == "call" else K * math.exp(-r * T)
    if not lower <= target < upper:
        raise ValueError("price violates no-arbitrage bounds; no implied vol exists")

    lo, hi = 1e-6, 10.0
    if target > price(S, K, T, r, hi, kind, q):
        raise ValueError(f"implied vol is above {hi:.0%}")
    sigma = 0.2
    for _ in range(200):
        diff = price(S, K, T, r, sigma, kind, q) - target
        vega = greeks(S, K, T, r, sigma, kind, q)["vega"]
        if diff > 0:
            hi = sigma
        else:
            lo = sigma
        step = sigma - diff / vega if vega > 1e-12 else math.nan
        # Accept the Newton step only if it stays inside the bracket.
        new = step if lo < step < hi else 0.5 * (lo + hi)
        done = abs(new - sigma) < 1e-12
        sigma = new
        if done:
            break
    vega = greeks(S, K, T, r, sigma, kind, q)["vega"]
    if price_error > max_vol_error * vega:
        raise ValueError("the price has too little time value to imply a volatility")
    return sigma
