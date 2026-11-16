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


def price(S, K, T, r, sigma, kind="call", q=0.0) -> float:
    sign = _check_kind(kind)
    if T <= 0 or sigma <= 0:
        # Degenerate case: value is the discounted forward intrinsic.
        return max(sign * (S * math.exp(-q * T) - K * math.exp(-r * T)), 0.0)
    d1, d2 = _d1d2(S, K, T, r, sigma, q)
    return sign * (
        S * math.exp(-q * T) * _N(sign * d1) - K * math.exp(-r * T) * _N(sign * d2)
    )


def greeks(S, K, T, r, sigma, kind="call", q=0.0) -> dict:
    """Analytic Greeks. Vega and rho are per 1.00 change (not per 1%),
    theta is per year."""
    sign = _check_kind(kind)
    d1, d2 = _d1d2(S, K, T, r, sigma, q)
    dq, dr = math.exp(-q * T), math.exp(-r * T)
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


def implied_vol(target, S, K, T, r, kind="call", q=0.0, tol=1e-10, max_iter=100) -> float:
    """Invert Black-Scholes for sigma.

    Newton's method (fast when vega is healthy) safeguarded by a bisection
    bracket, so deep ITM/OTM options with tiny vega still converge.
    """
    sign = _check_kind(kind)
    lower_bound = max(sign * (S * math.exp(-q * T) - K * math.exp(-r * T)), 0.0)
    upper_bound = S * math.exp(-q * T) if kind == "call" else K * math.exp(-r * T)
    if not (lower_bound - 1e-12 <= target <= upper_bound + 1e-12):
        raise ValueError("price violates no-arbitrage bounds; no implied vol exists")

    lo, hi = 1e-6, 5.0
    sigma = 0.2
    for _ in range(max_iter):
        diff = price(S, K, T, r, sigma, kind, q) - target
        if abs(diff) < tol:
            return sigma
        if diff > 0:
            hi = sigma
        else:
            lo = sigma
        vega = greeks(S, K, T, r, sigma, kind, q)["vega"]
        step = sigma - diff / vega if vega > 1e-12 else None
        # Accept the Newton step only if it stays inside the bracket.
        sigma = step if step is not None and lo < step < hi else 0.5 * (lo + hi)
    return sigma
