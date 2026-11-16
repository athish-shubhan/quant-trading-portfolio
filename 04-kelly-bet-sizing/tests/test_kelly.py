import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from kelly import (START, constant, fraction, growth_rate, kelly_fraction,
                   martingale, simulate)


def test_kelly_fraction():
    assert kelly_fraction(0.6) == pytest.approx(0.2)
    assert kelly_fraction(0.5) == pytest.approx(0.0)        # no edge, no bet
    assert kelly_fraction(0.25, b=5) == pytest.approx(0.1)  # 5-to-1 odds


def test_kelly_maximises_growth():
    fs = np.linspace(0.001, 0.99, 2000)
    best = fs[np.argmax([growth_rate(f) for f in fs])]
    assert best == pytest.approx(0.2, abs=1e-3)


def test_double_kelly_has_roughly_zero_growth():
    assert abs(growth_rate(0.4)) < 0.005
    assert growth_rate(0.5) < 0 < growth_rate(0.3)


def test_simulated_growth_matches_theory():
    r = simulate(fraction(0.2), n_players=50_000, flips=100, cap=None, seed=3)
    realised = np.log(r["wealth"] / START).mean() / 100
    assert realised == pytest.approx(growth_rate(0.2), abs=0.002)


def test_all_in_survives_only_by_hitting_the_cap():
    # $25 -> 50 -> 100 -> 200 -> cap needs four straight wins: 0.6^4 = 13%.
    r = simulate(fraction(1.0), n_players=20_000, seed=0)
    assert r["p_ruin"] == pytest.approx(1 - 0.6**4, abs=0.01)
    assert r["p_ruin"] + r["p_cap"] == pytest.approx(1.0)


def test_kelly_beats_overbetting_in_capped_game():
    kelly = simulate(fraction(0.2), n_players=10_000, seed=2)
    reckless = simulate(fraction(0.8), n_players=10_000, seed=2)
    assert kelly["median"] > reckless["median"]
    assert kelly["p_ruin"] < reckless["p_ruin"]
    assert kelly["p_cap"] > 0.9


def test_wealth_never_negative_or_above_cap():
    for strat in (fraction(0.4), constant(5.0), martingale(1.0)):
        w = simulate(strat, n_players=5000, seed=4)["wealth"]
        assert w.min() >= 0 and w.max() <= 250.0
