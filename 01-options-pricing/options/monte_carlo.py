"""Monte Carlo pricing under geometric Brownian motion with variance reduction."""
from __future__ import annotations

import math

import numpy as np

from .black_scholes import _N, _check, _check_kind


def european_mc(S, K, T, r, sigma, kind="call", q=0.0, n_paths=200_000, seed=0,
                antithetic=True):
    """European option by simulating the terminal price.

    Returns (price, standard_error). With antithetic=True each normal draw z
    is paired with -z, which cancels the odd part of the payoff's dependence
    on z and shrinks the standard error.
    """
    sign = _check_kind(kind)
    _check(S, K, T, sigma)
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n_paths // 2 if antithetic else n_paths)
    drift = (r - q - 0.5 * sigma**2) * T
    vol = sigma * math.sqrt(T)

    def payoff(z):
        return np.maximum(sign * (S * np.exp(drift + vol * z) - K), 0.0)

    samples = 0.5 * (payoff(z) + payoff(-z)) if antithetic else payoff(z)
    samples = math.exp(-r * T) * samples
    return float(samples.mean()), float(samples.std(ddof=1) / math.sqrt(len(samples)))


def geometric_asian_price(S, K, T, r, sigma, kind="call", q=0.0, n_steps=50) -> float:
    """Closed form for a discretely monitored geometric-average Asian option.

    The log of the geometric mean of lognormals is normal, so the price is a
    Black-Scholes-style formula with adjusted mean m and variance v.
    """
    sign = _check_kind(kind)
    _check(S, K, T, sigma)
    n = n_steps
    m = math.log(S) + (r - q - 0.5 * sigma**2) * T * (n + 1) / (2 * n)
    v = sigma**2 * T * (n + 1) * (2 * n + 1) / (6 * n**2)
    if v == 0:                               # expiry today or no volatility: the average is certain
        return math.exp(-r * T) * max(sign * (math.exp(m) - K), 0.0)
    sv = math.sqrt(v)
    d1 = (m - math.log(K) + v) / sv
    d2 = d1 - sv
    return math.exp(-r * T) * sign * (
        math.exp(m + 0.5 * v) * _N(sign * d1) - K * _N(sign * d2)
    )


def asian_mc(S, K, T, r, sigma, kind="call", q=0.0, n_steps=50, n_paths=50_000, seed=0):
    """Arithmetic-average Asian option (no closed form).

    Uses the geometric Asian, whose price is known exactly, as a control
    variate. Returns a dict with the plain and controlled estimates so the
    variance reduction is visible.
    """
    sign = _check_kind(kind)
    _check(S, K, T, sigma)
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    z = rng.standard_normal((n_paths, n_steps))
    log_paths = math.log(S) + np.cumsum(
        (r - q - 0.5 * sigma**2) * dt + sigma * math.sqrt(dt) * z, axis=1
    )
    disc = math.exp(-r * T)
    arith = disc * np.maximum(sign * (np.exp(log_paths).mean(axis=1) - K), 0.0)
    geo = disc * np.maximum(sign * (np.exp(log_paths.mean(axis=1)) - K), 0.0)

    cov = np.cov(arith, geo)
    beta = cov[0, 1] / cov[1, 1] if cov[1, 1] > 0 else 0.0
    geo_exact = geometric_asian_price(S, K, T, r, sigma, kind, q, n_steps)
    controlled = arith - beta * (geo - geo_exact)

    se = lambda x: float(x.std(ddof=1) / math.sqrt(n_paths))
    return {
        "plain": float(arith.mean()), "plain_se": se(arith),
        "price": float(controlled.mean()), "se": se(controlled),
        "variance_reduction": float(arith.var() / controlled.var()) if controlled.var() > 0 else 1.0,
    }
