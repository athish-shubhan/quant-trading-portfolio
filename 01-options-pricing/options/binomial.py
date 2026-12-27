"""Cox-Ross-Rubinstein binomial tree for European and American options."""
from __future__ import annotations

import math

import numpy as np

from .black_scholes import _check, _check_kind


def crr_price(S, K, T, r, sigma, kind="call", q=0.0, steps=500, american=False) -> float:
    sign = _check_kind(kind)
    _check(S, K, T, sigma)
    if steps < 1 or sigma == 0:
        raise ValueError("the tree needs at least one step and a positive volatility")
    if T == 0:
        return max(sign * (S - K), 0.0)
    dt = T / steps
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    disc = math.exp(-r * dt)
    p = (math.exp((r - q) * dt) - d) / (u - d)  # risk-neutral up probability
    if not 0.0 < p < 1.0:
        raise ValueError("risk-neutral probability outside (0,1); increase steps")

    j = np.arange(steps + 1)
    values = np.maximum(sign * (S * u**j * d ** (steps - j) - K), 0.0)
    # Backward induction: each pass collapses one layer of the tree.
    for n in range(steps - 1, -1, -1):
        values = disc * (p * values[1:] + (1 - p) * values[:-1])
        if american:
            j = np.arange(n + 1)
            exercise = sign * (S * u**j * d ** (n - j) - K)
            values = np.maximum(values, exercise)
    return float(values[0])
