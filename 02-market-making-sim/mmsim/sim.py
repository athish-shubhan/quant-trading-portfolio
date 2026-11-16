"""Market-making simulation on top of the order book.

Compares two quoting strategies under identical market conditions:

  symmetric  quotes centred on the mid price
  inventory  Avellaneda-Stoikov (2008): quotes centred on a reservation
             price that is skewed against current inventory

Market model
  * Mid price: arithmetic random walk, step +/- sigma*sqrt(dt).
  * Liquidity takers: on each side one arrives per step with probability
    A*dt, willing to pay up to mid + X where X ~ Exponential(k). They send an
    immediate-or-cancel order at that limit, so the chance of filling a quote
    at distance delta from mid is A*dt*exp(-k*delta), the intensity assumed
    in the paper.
  * Optional informed flow: with probability `informed`, the taker knows the
    direction of the next mid move and only trades in that direction
    (adverse selection).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .lob import BUY, SELL, OrderBook

TICK = 0.01


@dataclass
class Params:
    s0: float = 100.0
    T: float = 1.0
    sigma: float = 2.0
    dt: float = 0.005
    gamma: float = 0.1     # risk aversion
    k: float = 1.5         # decay of fill probability with quote distance
    A: float = 140.0       # arrival rate of takers
    informed: float = 0.0  # fraction of takers who know the next move


def quotes(strategy, mid, inventory, time_left, p: Params):
    """Return (bid, ask) in price units."""
    spread = p.gamma * p.sigma**2 * time_left + (2 / p.gamma) * math.log(1 + p.gamma / p.k)
    if strategy == "inventory":
        centre = mid - inventory * p.gamma * p.sigma**2 * time_left
    elif strategy == "symmetric":
        centre = mid
    else:
        raise ValueError(strategy)
    return centre - spread / 2, centre + spread / 2


def simulate(strategy, p: Params, rng) -> dict:
    book = OrderBook()
    n = int(round(p.T / p.dt))
    mid, cash, inv = p.s0, 0.0, 0
    resting = []
    inv_path = np.empty(n)
    step = p.sigma * math.sqrt(p.dt)

    for i in range(n):
        for oid in resting:
            book.cancel(oid)
        bid, ask = quotes(strategy, mid, inv, p.T - i * p.dt, p)
        bid_t = math.floor(bid / TICK)
        ask_t = max(math.ceil(ask / TICK), bid_t + 1)
        resting = [book.submit("mm", BUY, bid_t, 1)[0], book.submit("mm", SELL, ask_t, 1)[0]]

        move = step if rng.random() < 0.5 else -step

        for side in (BUY, SELL):
            if rng.random() >= p.A * p.dt:
                continue
            if rng.random() < p.informed and side * move < 0:
                continue  # informed taker will not trade against the next move
            reservation = mid + side * rng.exponential(1 / p.k)
            limit = math.floor(reservation / TICK) if side == BUY else math.ceil(reservation / TICK)
            _, trades = book.submit("taker", side, limit, 1, ioc=True)
            for t in trades:
                cash += side * t.price * TICK * t.qty   # taker buys -> we sell
                inv -= side * t.qty

        mid += move
        inv_path[i] = inv

    return {
        "pnl": cash + inv * mid,
        "final_inventory": inv,
        "mean_abs_inventory": float(np.abs(inv_path).mean()),
        "max_abs_inventory": int(np.abs(inv_path).max()),
    }


def run_many(strategy, p: Params, n_sims=1000, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    runs = [simulate(strategy, p, rng) for _ in range(n_sims)]
    pnl = np.array([r["pnl"] for r in runs])
    return {
        "pnl": pnl,
        "mean_pnl": float(pnl.mean()),
        "std_pnl": float(pnl.std(ddof=1)),
        "sharpe": float(pnl.mean() / pnl.std(ddof=1)),
        "p05_pnl": float(np.percentile(pnl, 5)),
        "std_final_inventory": float(np.std([r["final_inventory"] for r in runs], ddof=1)),
        "mean_abs_inventory": float(np.mean([r["mean_abs_inventory"] for r in runs])),
    }
