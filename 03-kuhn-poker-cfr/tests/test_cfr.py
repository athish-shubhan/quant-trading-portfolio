import json
import random
from itertools import product
from pathlib import Path

import pytest

from cfr import (KuhnCFR, best_response_value, exploitability,
                 game_value, payoff)


ROOT = Path(__file__).parents[1]
README = (ROOT / "README.md").read_text()


def saved(name):
    return json.loads((ROOT / "results" / name).read_text())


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


def test_known_exploitability():
    """By hand. Player 1 always passes; player 2 always passes and always folds.
    Best replies: player 1 bets everything and wins the ante (1). Player 2 bets
    everything against a player 1 who folds, and also wins 1."""
    fold = {(c, h): [1.0, 0.0] for c in range(3) for h in ("", "pb", "p", "b")}
    assert best_response_value(fold, 0) == best_response_value(fold, 1) == 1
    assert exploitability(fold) == 2


def test_one_strategy_per_iteration():
    """After one iteration the average is the first strategy, 50/50 everywhere:
    regrets found on the first deals must not change play on the later ones."""
    solver = KuhnCFR()
    solver.train(1)
    assert all(s == [0.5, 0.5] for s in solver.average().values())


def equilibrium(alpha):
    """Kuhn's family: P(bet or call) with J, Q, K at each decision."""
    bet = {"": (alpha, 0, min(3 * alpha, 1)), "pb": (0, alpha + 1 / 3, 1),
           "p": (1 / 3, 0, 1), "b": (0, 1 / 3, 1)}
    return {(c, h): [1 - p, p] for h, cards in bet.items() for c, p in enumerate(cards)}


@pytest.mark.parametrize("alpha", [0, 0.2, 1 / 3])
def test_the_analytic_equilibria_cannot_be_exploited(alpha):
    assert abs(exploitability(equilibrium(alpha))) < 1e-12
    assert game_value(equilibrium(alpha)) == pytest.approx(-1 / 18)


def test_bluffing_more_than_a_third_can_be_exploited():
    assert exploitability(equilibrium(0.5)) > 0.08


def test_readme_figures_are_the_saved_results():
    r = saved("cfr.json")
    assert r["iterations"] == 100_000
    for t, e in r["trace"]:
        assert f"| {t:,} | {e:.4f} |" in README
    assert abs(r["game_value"] + 1 / 18) < 5e-5          # "four decimal places"
    assert f"first player: {r['game_value']:.5f}" in README
    for key in ("k_bet", "q_call", "p2_bluff", "p2_call"):
        assert f"| {r[key]:.3f} |" in README
    assert f"checked {1 - r['k_bet']:.0%} of the time" in README


def test_best_response_against_every_pure_strategy():
    """Off equilibrium, where the responder's choices are not indifferent."""
    rng = random.Random(0)
    for _ in range(20):
        strat = {k: [1 - p, p] for k in uniform() for p in [rng.random()]}
        for player in (0, 1):
            mine = [(c, h) for c in range(3) for h in ("", "pb", "p", "b") if len(h) % 2 == player]
            best = max((1 - 2 * player) * game_value({**strat, **{k: [1 - a, a] for k, a in zip(mine, pure)}})
                       for pure in product((0, 1), repeat=len(mine)))
            assert best_response_value(strat, player) == pytest.approx(best)
