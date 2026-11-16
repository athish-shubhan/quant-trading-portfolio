"""Cox-Ross-Rubinstein binomial tree for European and American options."""
from __future__ import annotations

import math

import numpy as np


def crr_price(S, K, T, r, sigma, kind="call", q=0.0, steps=500, american=False) -> float:
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    sign = 1 if kind == "call" else -1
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
