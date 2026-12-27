import json
from pathlib import Path

import numpy as np
import pytest

from kelly import (START, STRATEGIES, bet_estimate, bet_half, bet_sceptic, constant, fraction,
                   growth_rate, growth_with_estimate, kelly_fraction, martingale, simulate)


ROOT = Path(__file__).parents[1]
README = (ROOT / "README.md").read_text()


def saved(name):
    return json.loads((ROOT / "results" / name).read_text())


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


def test_all_in_reaches_the_cap_as_often_as_the_exact_chain_says():
    # 25 -> 50 -> 100, then stake only what reaches 250. From 100:
    # x = p * (p + q * (p + q * p * x)), solved for x.
    p, q = 0.6, 0.4
    exact = p**2 * (p**2 + p**2 * q) / (1 - p**2 * q**2)
    r = simulate(fraction(1.0), n_players=20_000, seed=0)
    assert r["p_cap"] == pytest.approx(exact, abs=0.01)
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


def test_growth_with_an_estimate_matches_simulation():
    rng = np.random.default_rng(8)
    wins = rng.binomial(50, 0.6, 200_000)
    heads = rng.random(200_000) < 0.6
    f = np.array([bet_estimate(w, 50) for w in range(51)])[wins]
    log_growth = np.log(np.where(heads, 1 + f, 1 - f))
    exact = growth_with_estimate(bet_estimate, 0.6, 50)
    assert abs(log_growth.mean() - exact) < 4 * log_growth.std() / 200_000**0.5


def test_an_estimated_edge_is_worth_less_than_a_known_one():
    best = growth_rate(0.2)
    few, many = (growth_with_estimate(bet_estimate, 0.6, n) for n in (10, 1000))
    assert few < many < best
    assert many > 0.9 * best
    assert few < 0                       # ten flips and full Kelly: negative average log growth


def test_betting_less_helps_when_little_is_known():
    assert growth_with_estimate(bet_half, 0.6, 10) > growth_with_estimate(bet_estimate, 0.6, 10)
    assert bet_sceptic(6, 10) < bet_half(6, 10)


def test_no_rule_wins_on_a_fair_coin():
    for rule in (bet_estimate, bet_half, bet_sceptic):
        assert growth_with_estimate(rule, 0.5, 50) < 0


def test_martingale_needs_more_flips_to_reach_the_cap():
    # A win cycle earns $1, so 300 flips (about 180 wins) cannot earn $225.
    assert simulate(martingale(1.0), n_players=5000, seed=1)["p_cap"] == 0
    assert simulate(martingale(1.0), n_players=5000, flips=1000, seed=1)["p_cap"] > 0.5


def test_nobody_stakes_more_than_reaches_the_cap():
    w = simulate(fraction(1.0), n_players=1000, flips=1, cap=30.0)["wealth"]
    assert set(w) == {20.0, 30.0}       # $5 reaches the cap, so a loss costs $5


def test_readme_figures_are_the_saved_results():
    r = saved("kelly.json")
    for name, row in r["capped"].items():
        assert row == {k: simulate(STRATEGIES[name], seed=1)[k] for k in row}, name   # not stale
        assert (f"| {name} | ${row['mean']:.2f} | ${row['median']:.2f} "
                f"| {row['p_ruin']:.1%} | {row['p_cap']:.1%} |") in README
    for name, row in r["uncapped"].items():
        assert (f"| {name.split(' (')[0] if 'Kelly' in name else name} | ${row['mean']:,.0f} "
                f"| ${row['median']:,.2f} | {row['p_below']:.1%} |") in README
    for p, seen, best, full, half, sceptic in r["estimate"]:
        if p != 0.5 or seen == 50:
            cells = [f"{1e4 * x:.0f}" for x in (best, full, half, sceptic)]
            row = f"| {p:.2f} | {seen} | {' | '.join(cells)} |"
            assert row in README.replace("**", ""), row
    ruin = r["capped"]["Double Kelly (40%)"]["p_ruin"]
    assert f"Double Kelly ruins {ruin:.0%}" in (ROOT.parent / "README.md").read_text()
