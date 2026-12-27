import math
import random

import pytest

from market_game import (QUESTIONS, WIDTHS, bayes_bot, bot_experiment, make_bot,
                         play_question, valid_quote)


def test_quote_validation():
    assert valid_quote(90, 110, 0.20)
    assert not valid_quote(80, 120, 0.20)   # too wide
    assert not valid_quote(110, 90, 0.40)   # crossed
    assert not valid_quote(0, 10, 2.0)
    assert not valid_quote(100, math.inf, 0.1)
    assert not valid_quote(math.nan, 10, 0.1)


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


@pytest.mark.parametrize("prior_error", [0.10, 0.30])
def test_using_all_the_information_beats_using_some(prior_error):
    r = bot_experiment(prior_error=prior_error, seed=1)
    (stubborn, a), (last, b), (bayes, c) = r["stubborn"], r["last trade"], r["Bayes"]
    assert last - stubborn > 3 * math.hypot(a, b)
    assert bayes - last > 3 * math.hypot(b, c)


@pytest.mark.parametrize("prior_error", [0.10, 0.30])
@pytest.mark.parametrize("action", ["buy", "sell"])
def test_bayes_quote_is_the_best_one_by_simulation(prior_error, action):
    """After one trade, no other centre earns more against simulated truths."""
    bot = bayes_bot(1.0, prior_error)
    first = bot(WIDTHS[0], [])
    bid, ask = bot(WIDTHS[1], [(*first, action)])
    rng = random.Random(4)
    cases = []
    while len(cases) < 40_000:
        truth = math.exp(rng.gauss(0, prior_error))
        signal = truth * math.exp(rng.gauss(0, 0.10))
        if signal > first[1] if action == "buy" else signal < first[0]:
            cases.append((truth, signal))

    def value(mid):
        b, a = mid * (1 - WIDTHS[1] / 2), mid * (1 + WIDTHS[1] / 2)
        return sum((a / t - 1) if s > a else (1 - b / t) if s < b else 0 for t, s in cases) / len(cases)

    chosen = value((bid + ask) / 2)
    assert (bid + ask) / 2 > 1 if action == "buy" else (bid + ask) / 2 < 1   # it moves the right way
    # 0.15 of a percentage point is the simulation error of the difference
    assert chosen > max(value(0.6 + 0.04 * i) for i in range(26)) - 0.0015


def test_bots_scale_with_their_prior():
    """bot_experiment relies on this."""
    for make in (make_bot, bayes_bot):
        one, big = make(1.0), make(500.0)
        h1, h500 = [], []
        for w, action in zip(WIDTHS, ("sell", "pass", "buy")):
            q1, q500 = one(w, h1), big(w, h500)
            assert q500 == pytest.approx([500 * x for x in q1])
            h1.append((*q1, action))
            h500.append((*q500, action))


def test_answers_that_can_be_computed():
    known = dict(QUESTIONS)

    def primes(n):
        sieve = bytearray([1]) * n
        sieve[:2] = b"\0\0"
        for i in range(2, int(n**0.5) + 1):
            if sieve[i]:
                sieve[i * i::i] = bytes(len(range(i * i, n, i)))
        return sum(sieve)

    def ways(total, parts):
        table = [1] + [0] * total
        for part in parts:
            for t in range(part, total + 1):
                table[t] += table[t - part]
        return table[total]

    assert known["Primes below 1000"] == primes(1000)
    assert known["Primes below 100,000"] == primes(100_000)
    assert known["Squares of all sizes on a chessboard"] == sum(k * k for k in range(1, 9))
    assert known["Distinct 5-card hands from a 52-card deck"] == math.comb(52, 5)
    assert known["5-card hands that are flushes (including straight flushes)"] == 4 * math.comb(13, 5)
    assert known["Ways to arrange 8 non-attacking rooks on a chessboard"] == math.factorial(8)
    assert known["Digits in 100 factorial"] == len(str(math.factorial(100)))
    assert known["Ways to change one dollar into 1, 5, 10, 25 and 50 cent coins"] == ways(100, (1, 5, 10, 25, 50))
    assert known["Ways to write 50 as a sum of positive whole numbers, ignoring order"] == ways(50, range(1, 51))
    assert known["Ways to seat 8 people so that nobody gets their own chair"] == sum(
        (-1) ** k * math.factorial(8) // math.factorial(k) for k in range(9))
