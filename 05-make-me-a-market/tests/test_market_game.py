import os
import random
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from market_game import (QUESTIONS, bot_experiment, make_bot, play_question,
                         valid_quote)


def test_quote_validation():
    assert valid_quote(90, 110, 0.20)
    assert not valid_quote(80, 120, 0.20)   # too wide
    assert not valid_quote(110, 90, 0.40)   # crossed
    assert not valid_quote(0, 10, 2.0)


def test_pnl_accounting():
    # No noise: counterparty knows the truth (100) exactly.
    fixed = iter([(60, 80), (95, 105), (120, 132)])
    pnl, history = play_question(100, lambda w, h: next(fixed), random.Random(0),
                                 widths=(0.4, 0.2, 0.1), noise=0.0)
    assert [h[2] for h in history] == ["buy", "pass", "sell"]
    assert pnl == pytest.approx((80 - 100) + (100 - 120))  # lost 20 each way


def test_perfect_prior_never_loses_to_a_perfect_counterparty():
    pnl, history = play_question(100, make_bot(100), random.Random(0), noise=0.0)
    assert pnl == 0 and all(h[2] == "pass" for h in history)


def test_updating_on_trades_beats_ignoring_them():
    r = bot_experiment(n=5000, seed=1)
    assert r["updating"] > r["stubborn"]
    assert r["stubborn"] < 0   # a wrong, stubborn market maker gets picked off


def test_questions_are_well_formed():
    assert len(QUESTIONS) >= 10
    assert all(isinstance(t, str) and v > 0 for t, v in QUESTIONS)
