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

# Things most people can bracket but not recall. tests/ computes the ones that can
# be computed.
QUESTIONS = [
    ("Bones in the adult human body", 206),
    ("Height of Mount Everest in metres", 8849),
    ("Speed of sound in air at 20 C, in m/s", 343),
    ("Mean diameter of the Earth in km", 12742),
    ("Primes below 1000", 168),
    ("Primes below 100,000", 9592),
    ("Squares of all sizes on a chessboard", 204),
    ("Distinct 5-card hands from a 52-card deck", 2598960),
    ("5-card hands that are flushes (including straight flushes)", 5148),
    ("Ways to arrange 8 non-attacking rooks on a chessboard", 40320),
    ("Digits in 100 factorial", 158),
    ("Ways to change one dollar into 1, 5, 10, 25 and 50 cent coins", 292),
    ("Ways to write 50 as a sum of positive whole numbers, ignoring order", 204226),
    ("Ways to seat 8 people so that nobody gets their own chair", 14833),
]

WIDTHS = (0.40, 0.20, 0.10)
NOISE = 0.10  # counterparty's estimate is within roughly +/-10% of the truth


def valid_quote(bid, ask, max_width) -> bool:
    return 0 < bid < ask < math.inf and (ask - bid) <= max_width * (bid + ask) / 2 * (1 + 1e-9)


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


def bayes_bot(prior_mid, prior_error=0.30, noise=NOISE, cells=1200):
    """Quotes the market with the best expected PnL, given everything seen so far.

    Belief: log(truth) is normal around log(prior_mid) with sd `prior_error`, and
    the counterparty's estimate is the truth times a lognormal error of sd `noise`.
    Every answer (buy, sell, pass) puts the estimate in an interval. Integrating
    over that interval on a grid gives the chance and cost of being traded with.
    It looks one quote ahead; it does not plan to learn from a quote.
    """
    spread = math.hypot(prior_error, noise)          # sd of log(estimate / prior_mid)
    grid = [(i + 0.5) / cells * 10 * spread - 5 * spread for i in range(cells)]
    weight = [math.exp(-0.5 * (x / spread) ** 2) for x in grid]
    keep = prior_error**2 / spread**2                # how far to believe the estimate
    # E[1 / truth | estimate], in units of prior_mid; PnL is in percent of the truth
    inverse = [math.exp(-keep * x + prior_error**2 * noise**2 / spread**2 / 2) for x in grid]

    def quoter(max_width, history):
        lo, hi = -math.inf, math.inf
        for bid, ask, action in history:
            b, a = math.log(bid / prior_mid), math.log(ask / prior_mid)
            if action == "buy":
                lo = max(lo, a)
            elif action == "sell":
                hi = min(hi, b)
            else:
                lo, hi = max(lo, b), min(hi, a)
        inside = [k for k, x in enumerate(grid) if lo <= x <= hi]
        if not inside:                               # further out than the grid reaches
            edge = lo if lo > -math.inf else hi
            return _around(prior_mid * math.exp(edge), max_width)
        # running totals from the left: probability, and probability * E[1/truth]
        p, v = [0.0], [0.0]
        for k in inside:
            p.append(p[-1] + weight[k])
            v.append(v[-1] + weight[k] * inverse[k])
        first, step = inside[0], grid[1] - grid[0]

        def below(level):
            return min(max(round((math.log(level) - grid[first]) / step + 0.5), 0), len(inside))

        best, best_mid = -math.inf, None
        for k in range(0, cells, 2):   # the best centre can lie outside `inside`: buy back cheaply after a sale
            mid = math.exp(grid[k])
            bid, ask = _around(mid, max_width)
            i, j = below(bid), below(ask)
            gain = ask * (v[-1] - v[j]) - (p[-1] - p[j]) + p[i] - bid * v[i]
            if gain > best:
                best, best_mid = gain, mid
        return _around(prior_mid * best_mid, max_width)
    return quoter


def _around(mid, width):
    return mid * (1 - width / 2), mid * (1 + width / 2)


BOTS = {
    "stubborn": lambda prior, sd: make_bot(prior, update=False),
    "last trade": lambda prior, sd: make_bot(prior, update=True),
    "Bayes": lambda prior, sd: bayes_bot(prior, sd),
}


def _replay(quoter, prior_mid):
    """Bots scale with their prior, so each of the 1 + 3 + 9 quotes is worked out once."""
    unit, memo = quoter(1.0), {}

    def quote(max_width, history):
        key = tuple(action for _, _, action in history)
        if key not in memo:
            memo[key] = unit(max_width, history)
        return memo[key]
    return quote


def bot_experiment(n=20_000, prior_error=0.30, seed=0, noise=NOISE):
    """Average PnL per question in % of the truth, as (mean, standard error), when
    the bot's prior is off by a lognormal error. All bots get the same questions."""
    results = {}
    for name, make in BOTS.items():
        rng = random.Random(seed)
        quote = _replay(lambda prior, make=make: make(prior, prior_error), 1.0)
        pnl = []
        for _ in range(n):
            # in units of the prior: truth = exp(-error)
            truth = math.exp(-rng.gauss(0, prior_error))
            pnl.append(play_question(truth, quote, rng, noise=noise)[0])
        mean = sum(pnl) / n
        sd = math.sqrt(sum((x - mean) ** 2 for x in pnl) / (n - 1))
        results[name] = (mean, sd / math.sqrt(n))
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
        print("Average PnL per question, in % of the true value (standard error)")
        for prior_error in (0.10, 0.30):
            print(f"  prior off by about {prior_error:.0%}, counterparty by about {NOISE:.0%}")
            for name, (mean, se) in bot_experiment(prior_error=prior_error).items():
                print(f"    {name:10s} {mean:+7.2f} ({se:.2f})")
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
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\nStopped.")
