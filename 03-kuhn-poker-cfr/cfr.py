"""Counterfactual Regret Minimisation (CFR) for Kuhn poker.

Kuhn poker: three cards (J < Q < K), two players, each antes 1 and is dealt
one card. Player 1 may pass or bet 1. Facing a bet, a player may fold (pass)
or call (bet). It is the smallest poker game in which bluffing and
slow-playing are part of optimal play.

Histories are strings of 'p' (pass/fold) and 'b' (bet/call).

Run: python cfr.py [iterations]
"""
from __future__ import annotations

import json
import sys
from itertools import permutations
from pathlib import Path

ACTIONS = "pb"
CARDS = "JQK"
DEALS = list(permutations(range(3), 2))
TERMINAL = {"pp", "bp", "bb", "pbp", "pbb"}
INFOSET_HISTORIES = {0: ["", "pb"], 1: ["p", "b"]}


def payoff(h: str, cards) -> int:
    """Utility to player 0 at terminal history h."""
    if h == "bp":
        return 1            # player 1 folded to a bet
    if h == "pbp":
        return -1           # player 0 folded to a bet
    win = 1 if cards[0] > cards[1] else -1
    return win if h == "pp" else 2 * win


class Node:
    def __init__(self):
        self.regret_sum = [0.0, 0.0]
        self.new_regret = [0.0, 0.0]     # collected during the current iteration
        self.strategy_sum = [0.0, 0.0]

    def strategy(self):
        """Regret matching: play actions in proportion to positive regret."""
        pos = [max(r, 0.0) for r in self.regret_sum]
        total = sum(pos)
        return [x / total for x in pos] if total > 0 else [0.5, 0.5]

    def average_strategy(self):
        total = sum(self.strategy_sum)
        return [x / total for x in self.strategy_sum] if total > 0 else [0.5, 0.5]


class KuhnCFR:
    def __init__(self):
        self.nodes: dict[tuple[int, str], Node] = {}

    def _cfr(self, cards, h, reach0, reach1):
        """Returns expected utility to player 0 under the current strategies."""
        if h in TERMINAL:
            return payoff(h, cards)
        player = len(h) % 2
        node = self.nodes.setdefault((cards[player], h), Node())
        strat = node.strategy()
        utils = [0.0, 0.0]
        for i, a in enumerate(ACTIONS):
            if player == 0:
                utils[i] = self._cfr(cards, h + a, reach0 * strat[i], reach1)
            else:
                utils[i] = self._cfr(cards, h + a, reach0, reach1 * strat[i])
        node_util = strat[0] * utils[0] + strat[1] * utils[1]

        my_reach, opp_reach = (reach0, reach1) if player == 0 else (reach1, reach0)
        sign = 1 if player == 0 else -1
        for i in range(2):
            # Counterfactual regret: how much better action i would have been,
            # weighted by the probability the opponent lets us get here.
            node.new_regret[i] += opp_reach * sign * (utils[i] - node_util)
            node.strategy_sum[i] += my_reach * strat[i]
        return node_util

    def train(self, iterations, checkpoints=()):
        """Returns [(iteration, exploitability)] at the requested checkpoints."""
        trace = []
        for t in range(1, iterations + 1):
            for cards in DEALS:
                self._cfr(cards, "", 1.0, 1.0)
            # Only now, so that every deal of an iteration meets the same strategy.
            for node in self.nodes.values():
                node.regret_sum = [r + n for r, n in zip(node.regret_sum, node.new_regret)]
                node.new_regret = [0.0, 0.0]
            if t in checkpoints:
                trace.append((t, exploitability(self.average())))
        return trace

    def average(self):
        return {key: node.average_strategy() for key, node in self.nodes.items()}


def game_value(strategy) -> float:
    """Exact expected utility to player 0 when both players follow `strategy`."""
    def ev(cards, h):
        if h in TERMINAL:
            return payoff(h, cards)
        s = strategy[(cards[len(h) % 2], h)]
        return s[0] * ev(cards, h + "p") + s[1] * ev(cards, h + "b")
    return sum(ev(c, "") for c in DEALS) / len(DEALS)


def best_response_value(strategy, player) -> float:
    """Value `player` gets by playing a best response to `strategy`.

    The responder cannot see the opponent's card, so the choice at each
    information set must maximise the value summed over the opponent cards
    consistent with it, weighted by how likely the opponent is to reach it.
    Deeper information sets are solved first.
    """
    opp = 1 - player
    br: dict[tuple[int, str], str] = {}

    def ev(cards, h):
        if h in TERMINAL:
            u = payoff(h, cards)
            return u if player == 0 else -u
        mover = len(h) % 2
        if mover == player:
            return ev(cards, h + br[(cards[player], h)])
        s = strategy[(cards[opp], h)]
        return s[0] * ev(cards, h + "p") + s[1] * ev(cards, h + "b")

    def opp_reach(cards, h):
        prob = 1.0
        for j, a in enumerate(h):
            if j % 2 == opp:
                prob *= strategy[(cards[opp], h[:j])][ACTIONS.index(a)]
        return prob

    for h in sorted(INFOSET_HISTORIES[player], key=len, reverse=True):
        for card in range(3):
            deals = [d for d in DEALS if d[player] == card]
            values = {}
            for a in ACTIONS:
                values[a] = sum(opp_reach(d, h) * ev(d, h + a) for d in deals)
            br[(card, h)] = max(values, key=values.get)

    return sum(ev(d, "") for d in DEALS) / len(DEALS)


def exploitability(strategy) -> float:
    """What both players together could gain by switching to a best response.

    Zero exactly at a Nash equilibrium (the game is zero-sum). Papers often call
    this sum NashConv and define exploitability as half of it.
    """
    return best_response_value(strategy, 0) + best_response_value(strategy, 1)


def describe(strategy):
    names = {"": "P1 opening", "pb": "P1 after pass-bet",
             "p": "P2 after pass", "b": "P2 facing bet"}
    verbs = {"": "bet", "pb": "call", "p": "bet", "b": "call"}
    lines = []
    for h in ("", "pb", "p", "b"):
        probs = "  ".join(f"{CARDS[c]}: {strategy[(c, h)][1]:.3f}" for c in range(3))
        lines.append(f"  {names[h]:18s} P({verbs[h]:4s})  {probs}")
    return "\n".join(lines)


if __name__ == "__main__":
    iterations = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
    checkpoints = [10**k for k in range(1, 8) if 10**k <= iterations]
    solver = KuhnCFR()
    trace = solver.train(iterations, checkpoints)
    avg = solver.average()

    print("Convergence (exploitability = total gain available to best responders)")
    for t, e in trace:
        print(f"  {t:>8,d} iterations   {e:.6f}")
    print(f"\nAverage strategy after {iterations:,} iterations")
    print(describe(avg))
    print(f"\nGame value for player 1: {game_value(avg):+.5f}   (theory: -1/18 = {-1/18:+.5f})")
    alpha = avg[(0, "")][1]
    print(f"\nTheory check, with alpha = P(P1 bluffs J) = {alpha:.3f}:")
    print(f"  P1 bets K        {avg[(2, '')][1]:.3f}   theory 3*alpha     = {3 * alpha:.3f}")
    print(f"  P1 calls with Q  {avg[(1, 'pb')][1]:.3f}   theory alpha + 1/3 = {alpha + 1/3:.3f}")
    print(f"  P2 bluffs J      {avg[(0, 'p')][1]:.3f}   theory 1/3         = 0.333")
    print(f"  P2 calls with Q  {avg[(1, 'b')][1]:.3f}   theory 1/3         = 0.333")

    out = Path(__file__).with_name("results")
    out.mkdir(exist_ok=True)
    learned = {"alpha": alpha, "k_bet": avg[(2, "")][1], "q_call": avg[(1, "pb")][1],
               "p2_bluff": avg[(0, "p")][1], "p2_call": avg[(1, "b")][1]}
    (out / "cfr.json").write_text(json.dumps(
        {"iterations": iterations, "trace": trace, "game_value": game_value(avg), **learned},
        indent=1) + "\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.loglog(*zip(*trace), marker="o", color="#4c72b0")
        ax.set_xlabel("CFR iterations")
        ax.set_ylabel("Exploitability")
        ax.set_title("Kuhn poker: convergence to Nash equilibrium")
        fig.tight_layout()
        fig.savefig("convergence.png", dpi=150)
        print("\nSaved convergence.png")
    except ImportError:
        pass
