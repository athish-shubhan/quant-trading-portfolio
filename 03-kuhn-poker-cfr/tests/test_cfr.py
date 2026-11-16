import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cfr import (DEALS, KuhnCFR, best_response_value, exploitability,
                 game_value, payoff)


@pytest.fixture(scope="module")
def solved():
    solver = KuhnCFR()
    solver.train(20_000)
    return solver.average()


def uniform():
    return {(c, h): [0.5, 0.5] for c in range(3) for h in ("", "pb", "p", "b")}


def test_payoffs():
    assert payoff("pp", (2, 0)) == 1 and payoff("pp", (0, 2)) == -1
    assert payoff("bb", (2, 0)) == 2 and payoff("pbb", (0, 1)) == -2
    assert payoff("bp", (0, 2)) == 1 and payoff("pbp", (2, 0)) == -1


def test_twelve_information_sets(solved):
    assert len(solved) == 12


def test_game_value_is_minus_one_eighteenth(solved):
    assert game_value(solved) == pytest.approx(-1 / 18, abs=2e-3)


def test_converges_to_nash(solved):
    assert exploitability(uniform()) > 0.4      # random play is very exploitable
    assert 0 <= exploitability(solved) < 5e-3


def test_equilibrium_structure(solved):
    alpha = solved[(0, "")][1]                   # P1 bluff frequency with J
    assert 0 <= alpha <= 1 / 3 + 0.02
    assert solved[(2, "")][1] == pytest.approx(3 * alpha, abs=0.03)
    assert solved[(1, "pb")][1] == pytest.approx(alpha + 1 / 3, abs=0.03)
    assert solved[(0, "p")][1] == pytest.approx(1 / 3, abs=0.03)   # P2 bluffs J
    assert solved[(1, "b")][1] == pytest.approx(1 / 3, abs=0.03)   # P2 calls Q
    assert solved[(2, "b")][1] > 0.99            # always call with K
    assert solved[(0, "b")][1] < 0.01            # never call with J


def test_best_response_beats_or_matches_any_strategy(solved):
    for strat in (uniform(), solved):
        v = game_value(strat)
        assert best_response_value(strat, 0) >= v - 1e-9
        assert best_response_value(strat, 1) >= -v - 1e-9


def test_deals():
    assert len(DEALS) == 6
