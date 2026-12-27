import numpy as np
import pytest

from mmsim import Params, run_many
from mmsim.toxic import (FlowAware, Plain, Toxic, certainty_equivalent, markout_ci,
                         mean_ci, paired_ce_ci, simulate_many)

N = 300


def test_agrees_with_the_order_book_simulator_without_jumps():
    ours = simulate_many(Plain, Toxic(jumps=0, informed=0), 3000, seed=1).pnl
    book = run_many("inventory", Params(), n_sims=400, seed=3)["pnl"]
    se = (ours.var() / len(ours) + book.var() / len(book)) ** 0.5
    assert abs(ours.mean() - book.mean()) < 4 * se
    assert ours.std() == pytest.approx(book.std(), rel=0.15)


@pytest.mark.parametrize("maker", [Plain, FlowAware])
def test_pnl_is_spread_plus_revaluation(maker):
    r = simulate_many(maker, Toxic(), N, seed=2)
    assert np.abs(r.pnl - r.spread - r.revaluation).max() < 1e-9


def test_informed_fills_lose_money_and_others_do_not():
    r = simulate_many(Plain, Toxic(), N, seed=3)
    assert markout_ci(*r.markouts[("informed", 5)])[2] < 0
    assert markout_ci(*r.markouts[("ordinary", 5)])[1] > 0


def test_informed_takers_know_the_very_next_move():
    r = simulate_many(Plain, Toxic(lead=1, jumps=40), N, seed=3)
    assert markout_ci(*r.markouts[("informed", 1)])[2] < 0


def test_it_is_the_knowledge_that_costs_the_maker():
    """Same takers at the same moments, but trading in a random direction."""
    informed = simulate_many(Plain, Toxic(), N, seed=4)
    control = simulate_many(Plain, Toxic(random_direction=True), N, seed=4)
    fills = [r.markouts[("informed", 5)][1].mean() for r in (informed, control)]
    assert fills[0] == pytest.approx(fills[1], rel=0.15)
    assert mean_ci(control.pnl - informed.pnl)[1] > 0
    assert markout_ci(*control.markouts[("informed", 5)])[1] > 0


@pytest.mark.parametrize("inventory", [0, 5])
def test_optimiser_when_it_expects_nobody_informed(inventory):
    """A belief of 1e-12 and not 0, which would skip the optimiser."""
    q = np.array([inventory])
    plain = np.concatenate(Plain(Toxic(), 1).quote(q, 1.0))
    aware = np.concatenate(FlowAware(Toxic(), 1, believed_informed=1e-12).quote(q, 1.0))
    assert aware == pytest.approx(np.maximum(plain, 0), abs=0.05)


def test_defence_reacts_to_a_buyer():
    p = Toxic()
    m = FlowAware(p, 1)
    bid0, ask0 = m.quote(np.zeros(1), 0.5)
    yes, no, none = np.array([True]), np.array([False]), np.array([0])
    m.observe(bid0, ask0, yes, no, none)
    bid1, ask1 = m.quote(np.zeros(1), 0.5)
    assert ask1 > ask0 and bid1 <= bid0      # sells dearer, buys no lower
    assert m.belief.sum() == pytest.approx(1)


def test_belief_is_calibrated():
    """When the defence says 20%, it happens about 20% of the time."""
    p, seen = Toxic(), []

    class Spy(FlowAware):
        def observe(self, bid, ask, sold, bought, jump):
            seen.append((self.belief[:, self.states[:, 0] == 1].sum(axis=1), jump == 1))
            super().observe(bid, ask, sold, bought, jump)

    simulate_many(Spy, p, 800, seed=6)
    said, happened = (np.concatenate(x) for x in zip(*seen))
    for lo, hi in ((0.0, 0.03), (0.03, 0.06), (0.06, 0.12), (0.12, 0.3)):
        m = (said >= lo) & (said < hi)
        assert m.sum() > 300
        se = (said[m].mean() * (1 - said[m].mean()) / m.sum()) ** 0.5
        assert abs(happened[m].mean() - said[m].mean()) < 4.5 * se, (lo, hi)


def test_certainty_equivalent():
    x = np.random.default_rng(0).normal(50, 4, 400_000)
    assert certainty_equivalent(x, 0.1) == pytest.approx(50 - 0.05 * 16, abs=0.05)
    assert certainty_equivalent(np.full(5, 7.0), 0.1) == pytest.approx(7)
    d, lo, hi = paired_ce_ci(x[:500] + 1, x[:500], 0.1, draws=200)
    assert d == pytest.approx(1) and lo == pytest.approx(1) and hi == pytest.approx(1)
