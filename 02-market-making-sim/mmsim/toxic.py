"""Informed takers who really hurt the market maker, and a defence.

The market is the one in sim.py plus price jumps of +J or -J, with J larger
than the half-spread. A jump is known `lead` steps before it happens to
informed takers, for example because they read the news first. In every step
one arrives with probability `informed`. It buys if the price after the jumps
it knows about is above the ask, sells if it is below the bid, and otherwise
stays out. So its trades always gain on what it knows.

The maker never sees who traded or what will happen. It sees its own fills.
A buyer is a hint that the price will jump up, and `FlowAware` turns that hint
into a probability with Bayes' rule and moves its quotes.

Many sessions run at once as NumPy arrays. There is no order book here: the
maker is the only one quoting, and tests/test_toxic.py checks that without
jumps the results agree with the order-book simulator.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

from .sim import Params, as_half_spread


@dataclass
class Toxic(Params):
    jump: float = 1.5            # J; the half-spread is about 0.65 to 0.85
    jumps: float = 10.0          # expected number per session
    lead: int = 5                # steps between knowing and happening
    informed: float = 0.3        # chance per step that an informed taker arrives
    random_direction: bool = False   # control: same arrivals, but they know nothing
    lean: float = 1.0            # 1 = lean against inventory as Avellaneda-Stoikov do, 0 = never
    half_spread: float | None = None    # None = the Avellaneda-Stoikov width

    @property
    def steps(self):
        return int(round(self.T / self.dt))

    @property
    def p_jump(self):
        return self.jumps * self.dt


def half_spread(p, time_left):
    if p.half_spread is not None:
        return p.half_spread
    return as_half_spread(p, time_left)


def fill_probability(p, distance):
    """Chance that an ordinary taker reaches a quote this far from the mid."""
    return np.minimum(1.0, p.A * p.dt * np.exp(-p.k * np.maximum(distance, 0.0)))


class Plain:
    """Avellaneda-Stoikov: leans against inventory, ignores who trades."""

    def __init__(self, p, n):
        self.p = p

    def quote(self, inventory, time_left):
        p = self.p
        lean = -p.lean * inventory * p.gamma * p.sigma**2 * time_left
        h = half_spread(p, time_left)
        return h - lean, h + lean            # distance of bid and ask from the mid

    def observe(self, bid, ask, sold, bought, jump):
        pass


class FlowAware(Plain):
    """Avellaneda-Stoikov plus the price of being picked off.

    Belief: a probability for every combination of the next `lead` jumps
    (down, none, up in each step). Fills change it by Bayes' rule; every step
    the first jump becomes visible and a new unknown one is added.

    Quotes: each side maximises P(fill) * (gain at fill - expected jump given
    the fill). The constant c is chosen so that without informed takers the
    answer is the Avellaneda-Stoikov quote, except that a distance below zero
    (through the mid) comes out as zero: ordinary takers fill it no more often,
    so it only gives money away.
    """

    GRID = np.arange(-1.0, 6.0, 0.05)        # added to the plain distance

    def __init__(self, p, n, believed_informed=None):
        super().__init__(p, n)
        self.phi = p.informed if believed_informed is None else believed_informed
        self.states = np.array(list(itertools.product((-1, 0, 1), repeat=p.lead)))
        self.new = np.array([p.p_jump / 2, 1 - p.p_jump, p.p_jump / 2])
        prior = np.prod(self.new[self.states + 1], axis=1)
        self.belief = np.tile(prior, (n, 1))
        self.total = self.states.sum(axis=1)                 # jumps still to come, net
        self.levels = np.arange(-p.lead, p.lead + 1)
        self.sum_to_level = (self.total[:, None] == self.levels[None, :]).astype(float)

    def _fill(self, distance, level):
        """P(fill) when the pending jumps add up to `level` against the quote."""
        u = fill_probability(self.p, distance)
        return 1 - (1 - u) * (1 - self.phi * (level * self.p.jump > distance))

    def _side(self, plain, h, by_level):
        d = plain[:, None] + self.GRID[None, :]              # sessions x grid
        c = h - 1 / self.p.k
        value = np.zeros_like(d)
        for j, level in enumerate(self.levels):
            # leaning against inventory is part of `plain`, so gains are counted from it
            gain = d - (plain[:, None] - h) - c - level * self.p.jump
            value += by_level[:, j, None] * self._fill(d, level) * gain
        return plain + self.GRID[np.argmax(value, axis=1)]

    def quote(self, inventory, time_left):
        bid, ask = super().quote(inventory, time_left)
        if self.phi == 0:
            return bid, ask
        h = half_spread(self.p, time_left)
        by_level = self.belief @ self.sum_to_level
        return self._side(bid, h, by_level[:, ::-1]), self._side(ask, h, by_level)

    def observe(self, bid, ask, sold, bought, jump):
        if self.phi == 0:
            return
        up = self._fill(ask[:, None], self.total[None, :])
        down = self._fill(bid[:, None], -self.total[None, :])
        like = np.where(sold[:, None], up, 1 - up) * np.where(bought[:, None], down, 1 - down)
        b = (self.belief * like).reshape(len(bid), 3, -1)
        # the first pending jump has just happened (or not), in plain sight
        b = b[np.arange(len(bid)), jump + 1]
        b /= b.sum(axis=1, keepdims=True)
        self.belief = (b[:, :, None] * self.new[None, None, :]).reshape(len(bid), -1)


@dataclass
class Result:
    pnl: np.ndarray
    spread: np.ndarray           # earned at the moment of each fill, against the mid
    revaluation: np.ndarray      # what the mid did to the position afterwards
    inventory: np.ndarray        # average absolute position
    markouts: dict = field(default_factory=dict)   # (taker, horizon) -> per session (sum, fills)


def simulate_many(maker, p: Toxic, n, seed, horizons=(1, 5, 20), **maker_args) -> Result:
    """Run n sessions. The same seed gives every maker the same market."""
    rng = np.random.default_rng(seed)
    steps = p.steps
    walk = p.sigma * math.sqrt(p.dt) * rng.choice((-1.0, 1.0), size=(steps, n))
    u = rng.random((steps + p.lead, n))
    jumps = np.where(u < p.p_jump / 2, -1, np.where(u > 1 - p.p_jump / 2, 1, 0))
    jumps[steps:] = 0
    arrive = rng.random((steps, 2, n)) < p.A * p.dt          # ordinary takers: buyers, sellers
    reach = rng.exponential(1 / p.k, size=(steps, 2, n))
    insider = rng.random((steps, n)) < p.informed
    coin = rng.choice((-1, 1), size=(steps, n))

    mids = np.empty((steps + 1, n))
    mids[0] = p.s0
    np.cumsum(walk + p.jump * jumps[:steps], axis=0, out=mids[1:])
    mids[1:] += p.s0

    m = maker(p, n, **maker_args)
    inv, cash = np.zeros(n), np.zeros(n)
    spread, reval, held = np.zeros(n), np.zeros(n), np.zeros(n)
    marks = {(who, h): [np.zeros(n), np.zeros(n)] for who in ("informed", "ordinary") for h in horizons}

    for i in range(steps):
        mid = mids[i]
        bid, ask = m.quote(inv, p.T - i * p.dt)
        known = p.jump * jumps[i:i + p.lead].sum(axis=0)      # jumps from now on
        if p.random_direction:
            known = np.abs(known) * coin[i]
        in_buys = insider[i] & (known > ask)
        in_sells = insider[i] & (-known > bid)
        # one unit is offered on each side; the informed taker is faster
        out_buys = arrive[i, 0] & (reach[i, 0] >= ask) & ~in_buys
        out_sells = arrive[i, 1] & (reach[i, 1] >= bid) & ~in_sells
        sold, bought = in_buys | out_buys, in_sells | out_sells

        cash += sold * (mid + ask) - bought * (mid - bid)
        spread += sold * ask + bought * bid
        inv += bought.astype(float) - sold
        for who, b, s in (("informed", in_buys, in_sells), ("ordinary", out_buys, out_sells)):
            for h in horizons:
                later = mids[min(i + h, steps)] - mid
                total, count = marks[(who, h)]
                total += b * (ask - later) + s * (bid + later)
                count += b.astype(float) + s
        reval += inv * (mids[i + 1] - mid)
        held += np.abs(inv)
        m.observe(bid, ask, sold, bought, jumps[i])

    return Result(cash + inv * mids[steps], spread, reval, held / steps, marks)


def mean_ci(x, z=1.96):
    """Mean and 95% interval; one value per session, so sessions are independent."""
    x = np.asarray(x, float)
    m, se = float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x)))
    return m, m - z * se, m + z * se


def markout_ci(total, count, z=1.96):
    """Average markout per fill. Fills of one session depend on each other, so the
    error comes from sessions (ratio estimator)."""
    r = total.sum() / count.sum()
    se = math.sqrt(((total - r * count) ** 2).sum() * len(total) / (len(total) - 1)) / count.sum()
    return float(r), float(r - z * se), float(r + z * se)


def certainty_equivalent(pnl, gamma):
    """The sure amount worth as much as this PnL under exponential utility, the
    objective Avellaneda and Stoikov optimise. About mean - gamma/2 * variance."""
    x = -gamma * np.asarray(pnl, float)
    top = x.max()
    return float(-(top + math.log(np.exp(x - top).mean())) / gamma)


def paired_ce_ci(a, b, gamma, seed=0, draws=2000):
    """certainty_equivalent(a) - certainty_equivalent(b) with a 95% bootstrap interval;
    a and b are the same sessions with two makers, so they are resampled together."""
    rng = np.random.default_rng(seed)
    n = len(a)
    diffs = []
    for _ in range(draws):
        i = rng.integers(0, n, n)
        diffs.append(certainty_equivalent(a[i], gamma) - certainty_equivalent(b[i], gamma))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return certainty_equivalent(a, gamma) - certainty_equivalent(b, gamma), float(lo), float(hi)
