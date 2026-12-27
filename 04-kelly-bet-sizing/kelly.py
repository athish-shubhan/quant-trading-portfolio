"""Bet sizing on a biased coin: the Kelly criterion against the alternatives.

Setup follows Haghani & Dewey (2016), "Rational Decision-Making under
Uncertainty: Observed Betting Patterns on a Biased Coin": start with $25,
a coin lands heads 60% of the time, bet any amount at even odds for 300
flips, winnings capped at $250. No bet is larger than what would reach the cap.

Run: python kelly.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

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


# ---- when the edge has to be estimated -------------------------------------
# Expected log growth is linear in p, so with a belief about p the best fraction
# is Kelly's formula at the mean of that belief. Each rule below turns `wins` out
# of `seen` flips into a bet; none bets when it sees no edge.

def bet_estimate(wins, seen):
    """Full Kelly on the estimate, starting from "p could be anything"."""
    return max(0.0, kelly_fraction((wins + 1) / (seen + 2)))


def bet_half(wins, seen):
    return bet_estimate(wins, seen) / 2


def bet_sceptic(wins, seen, weight=100):
    """Full Kelly for someone who starts out as sure that the coin is fair as if
    they had already seen `weight` flips, half of them heads."""
    return max(0.0, kelly_fraction((wins + weight / 2) / (seen + weight)))


def growth_with_estimate(rule, p, seen) -> float:
    """Expected log growth per later flip, averaged over what the first `seen`
    flips can show. Exact: a sum over the binomial distribution."""
    return sum(math.comb(seen, w) * p**w * (1 - p) ** (seen - w) * growth_rate(rule(w, seen), p)
               for w in range(seen + 1))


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
        if cap:
            bet = np.minimum(bet, cap - wealth)     # winning more than the cap is worth nothing
        won = rng.random(n_players) < P_WIN
        wealth = wealth + np.where(won, bet, -bet)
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
    results = {"capped": {}, "uncapped": {}, "estimate": []}
    for name, strat in STRATEGIES.items():
        r = simulate(strat, seed=1)
        results["capped"][name] = {k: r[k] for k in ("mean", "median", "p_ruin", "p_cap")}
        print(f"  {name:20s} {r['mean']:8.2f} {r['median']:8.2f} {r['p_ruin']:8.1%} {r['p_cap']:8.1%}")

    print(f"\nUncapped game, 100 flips: mean and median tell different stories")
    print(f"  {'strategy':20s} {'mean':>14s} {'median':>10s} {'P(end < $25)':>13s}")
    for name in ("Half Kelly (10%)", "Full Kelly (20%)", "Double Kelly (40%)", "Reckless (80%)"):
        r = simulate(STRATEGIES[name], flips=100, cap=None, seed=1, n_players=200_000)
        below = float((r["wealth"] < START).mean())
        results["uncapped"][name] = {"mean": r["mean"], "median": r["median"], "p_below": below}
        print(f"  {name:20s} {r['mean']:14,.0f} {r['median']:10,.2f} {below:13.1%}")

    print("\nUnknown p: watch some flips, then bet. Growth per 100 flips, in % (log)")
    print(f"  {'true p':>6s} {'watched':>8s} {'known p':>8s} {'estimate':>9s} {'half':>7s} {'sceptic':>8s}")
    for p in (0.6, 0.55, 0.5):
        for seen in (10, 50, 200):
            g = [growth_with_estimate(rule, p, seen) for rule in (bet_estimate, bet_half, bet_sceptic)]
            best = growth_rate(kelly_fraction(p), p)
            results["estimate"].append([p, seen, best, *g])
            print(f"  {p:6.2f} {seen:8d} {1e4 * best:8.1f} {1e4 * g[0]:9.1f} {1e4 * g[1]:7.1f} {1e4 * g[2]:8.1f}")

    out = Path(__file__).with_name("results")
    out.mkdir(exist_ok=True)
    (out / "kelly.json").write_text(json.dumps(results, indent=1) + "\n")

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
