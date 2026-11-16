"""Bet sizing on a biased coin: the Kelly criterion against the alternatives.

Setup follows Haghani & Dewey (2016), "Rational Decision-Making under
Uncertainty: Observed Betting Patterns on a Biased Coin": start with $25,
a coin lands heads 60% of the time, bet any amount at even odds for 300
flips, winnings capped at $250.

Run: python kelly.py
"""
from __future__ import annotations

import math

import numpy as np

P_WIN, START, FLIPS, CAP = 0.6, 25.0, 300, 250.0
RUIN = 1.0  # below $1 we call the player effectively ruined


def kelly_fraction(p: float, b: float = 1.0) -> float:
    """Fraction of wealth maximising expected log growth; b = net odds."""
    return (p * (b + 1) - 1) / b


def growth_rate(f: float, p: float = P_WIN, b: float = 1.0) -> float:
    """Expected log growth per bet when staking fraction f."""
    if f >= 1:
        return -math.inf
    return p * math.log(1 + b * f) + (1 - p) * math.log(1 - f)


def fraction(f):
    return lambda wealth, last_bet, won: f * wealth


def constant(amount):
    return lambda wealth, last_bet, won: np.minimum(amount, wealth)


def martingale(base):
    """Double the stake after every loss, reset after a win."""
    def bet(wealth, last_bet, won):
        stake = np.where(won | (last_bet == 0), base, 2 * last_bet)
        return np.minimum(stake, wealth)
    return bet


def simulate(strategy, n_players=20_000, flips=FLIPS, cap=CAP, seed=0) -> dict:
    """Vectorised over players. Play stops for a player at the cap or at ruin."""
    rng = np.random.default_rng(seed)
    wealth = np.full(n_players, START)
    last_bet = np.zeros(n_players)
    won = np.ones(n_players, dtype=bool)
    for _ in range(flips):
        active = (wealth < cap) & (wealth >= RUIN) if cap else wealth >= RUIN
        bet = np.where(active, strategy(wealth, last_bet, won), 0.0)
        won = rng.random(n_players) < P_WIN
        wealth = wealth + np.where(won, bet, -bet)
        if cap:
            wealth = np.minimum(wealth, cap)
        last_bet = bet
    return {
        "mean": float(wealth.mean()),
        "median": float(np.median(wealth)),
        "p_ruin": float((wealth < RUIN).mean()),
        "p_cap": float((wealth >= cap).mean()) if cap else float("nan"),
        "wealth": wealth,
    }


STRATEGIES = {
    "Half Kelly (10%)": fraction(0.10),
    "Full Kelly (20%)": fraction(0.20),
    "Double Kelly (40%)": fraction(0.40),
    "Reckless (80%)": fraction(0.80),
    "All in (100%)": fraction(1.00),
    "Constant $5": constant(5.0),
    "Martingale from $1": martingale(1.0),
}


if __name__ == "__main__":
    f_star = kelly_fraction(P_WIN)
    print(f"Kelly fraction f* = 2p - 1 = {f_star:.2f}\n")
    print("Expected log growth per flip")
    for f in (0.05, 0.10, 0.20, 0.30, 0.40, 0.60, 0.80):
        g = growth_rate(f)
        print(f"  f = {f:.2f}   g = {g:+.4f}   wealth x{math.exp(g * FLIPS):.3g} per {FLIPS} flips (typical)")

    print(f"\nCapped game: ${START:.0f} start, {FLIPS} flips, ${CAP:.0f} cap, 20,000 players")
    print(f"  {'strategy':20s} {'mean':>8s} {'median':>8s} {'P(ruin)':>8s} {'P(cap)':>8s}")
    for name, strat in STRATEGIES.items():
        r = simulate(strat, seed=1)
        print(f"  {name:20s} {r['mean']:8.2f} {r['median']:8.2f} {r['p_ruin']:8.1%} {r['p_cap']:8.1%}")

    print(f"\nUncapped game, 100 flips: mean and median tell different stories")
    print(f"  {'strategy':20s} {'mean':>14s} {'median':>10s} {'P(end < $25)':>13s}")
    for name in ("Half Kelly (10%)", "Full Kelly (20%)", "Double Kelly (40%)", "Reckless (80%)"):
        r = simulate(STRATEGIES[name], flips=100, cap=None, seed=1, n_players=200_000)
        below = float((r["wealth"] < START).mean())
        print(f"  {name:20s} {r['mean']:14,.0f} {r['median']:10,.2f} {below:13.1%}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fs = np.linspace(0, 0.6, 200)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(fs, [growth_rate(f) for f in fs], color="#4c72b0")
        ax.axhline(0, color="grey", lw=0.8)
        ax.axvline(f_star, color="#c44e52", ls="--", lw=1)
        ax.annotate("Kelly f* = 0.20", (f_star, growth_rate(f_star)),
                    textcoords="offset points", xytext=(8, 6))
        ax.set_xlabel("Fraction of wealth staked")
        ax.set_ylabel("Expected log growth per flip")
        ax.set_title("Overbetting is worse than underbetting")
        fig.tight_layout()
        fig.savefig("growth_curve.png", dpi=150)
        print("\nSaved growth_curve.png")
    except ImportError:
        pass
