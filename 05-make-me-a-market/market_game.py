"""Make me a market: a quoting game against an informed counterparty.

You are asked to make a two-sided market (a bid and an ask) on a quantity
you are unsure about. A counterparty with a noisy private estimate of the
true value then buys at your ask, sells at your bid, or passes. You quote
three times per question, each time forced tighter (40%, 20%, 10% of your
mid), so you have to update on what the counterparty just did.

Score is PnL marked to the true value, in percent of the true value.

Play:      python market_game.py
Bot demo:  python market_game.py --auto
"""
from __future__ import annotations

import math
import random
import sys

QUESTIONS = [
    ("Keys on a standard piano", 88),
    ("Bones in the adult human body", 206),
    ("Height of Mount Everest in metres", 8849),
    ("Speed of sound in air at 20 C, in m/s", 343),
    ("UN member states", 193),
    ("Mean diameter of the Earth in km", 12742),
    ("Length of a marathon in metres", 42195),
    ("Seconds in a day", 86400),
    ("Sum of the integers 1 to 100", 5050),
    ("Primes below 1000", 168),
    ("Squares of all sizes on a chessboard", 204),
    ("Distinct 5-card hands from a 52-card deck", 2598960),
    ("5-card hands that are flushes (including straight flushes)", 5148),
    ("Expected flips of a fair coin to see two heads in a row", 6),
    ("Ways to arrange 8 non-attacking rooks on a chessboard (8!)", 40320),
]

WIDTHS = (0.40, 0.20, 0.10)
NOISE = 0.10  # counterparty's estimate is within roughly +/-10% of the truth


def valid_quote(bid, ask, max_width) -> bool:
    return 0 < bid < ask and (ask - bid) <= max_width * (bid + ask) / 2 * (1 + 1e-9)


def play_question(truth, quoter, rng, widths=WIDTHS, noise=NOISE):
    """quoter(max_width, history) -> (bid, ask). Returns (pnl_pct, history)."""
    signal = truth * math.exp(rng.gauss(0, noise))
    pnl, history = 0.0, []
    for w in widths:
        bid, ask = quoter(w, history)
        if not valid_quote(bid, ask, w):
            raise ValueError(f"invalid quote {bid} / {ask} for max width {w:.0%}")
        if signal > ask:
            action, pnl = "buy", pnl + (ask - truth)    # we sold at our ask
        elif signal < bid:
            action, pnl = "sell", pnl + (truth - bid)   # we bought at our bid
        else:
            action = "pass"
        history.append((bid, ask, action))
    return 100 * pnl / truth, history


# ---- reference bots ---------------------------------------------------------

def make_bot(prior_mid, update=True):
    """A quoter starting from prior_mid.

    update=True: after being lifted, the counterparty's estimate is above our
    ask, so re-centre above it (and symmetrically after being hit). After a
    pass the estimate is inside our market, so keep the mid.
    update=False: ignores the information in trades and just tightens.
    """
    def quoter(max_width, history):
        mid = prior_mid
        if update:
            for bid, ask, action in history:
                if action == "buy":
                    mid = ask * (1 + max_width / 2)
                elif action == "sell":
                    mid = bid * (1 - max_width / 2)
                else:
                    mid = (bid + ask) / 2
        return mid * (1 - max_width / 2), mid * (1 + max_width / 2)
    return quoter


def bot_experiment(n=20_000, prior_error=0.30, seed=0):
    """Average PnL per question of the updating and non-updating bots,
    when the bot's own prior is off by a lognormal error."""
    results = {}
    for update in (False, True):
        rng = random.Random(seed)
        total = 0.0
        for _ in range(n):
            truth = 1000.0
            prior = truth * math.exp(rng.gauss(0, prior_error))
            total += play_question(truth, make_bot(prior, update), rng)[0]
        results["updating" if update else "stubborn"] = total / n
    return results


# ---- interactive ------------------------------------------------------------

def human_quoter(max_width, history):
    while True:
        raw = input(f"  Max width {max_width:.0%} of mid. Your bid and ask: ").replace(",", " ").split()
        try:
            bid, ask = float(raw[0]), float(raw[1])
        except (IndexError, ValueError):
            print("  Enter two numbers, e.g. 180 220")
            continue
        if valid_quote(bid, ask, max_width):
            return bid, ask
        print(f"  Invalid. Need 0 < bid < ask and width <= {max_width:.0%} of the mid.")


def main():
    if "--auto" in sys.argv:
        r = bot_experiment()
        print("Average PnL per question (% of true value), prior off by ~30%:")
        for name, v in r.items():
            print(f"  {name:9s} {v:+.2f}")
        return
    rng = random.Random()
    total = 0.0
    for text, truth in rng.sample(QUESTIONS, 5):
        print(f"\n{text}?")
        shown = []

        def quoter(w, history):
            for h in history[len(shown):]:
                print({"buy": "  -> Counterparty BUYS at your ask.",
                       "sell": "  -> Counterparty SELLS at your bid.",
                       "pass": "  -> Counterparty passes."}[h[2]])
                shown.append(h)
            return human_quoter(w, history)

        pnl, history = play_question(truth, quoter, rng)
        print({"buy": "  -> Counterparty BUYS at your ask.",
               "sell": "  -> Counterparty SELLS at your bid.",
               "pass": "  -> Counterparty passes."}[history[-1][2]])
        print(f"  True value: {truth:,}. PnL: {pnl:+.1f}%")
        total += pnl
    print(f"\nTotal PnL over 5 questions: {total:+.1f}%")


if __name__ == "__main__":
    main()
