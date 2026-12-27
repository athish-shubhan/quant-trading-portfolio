# Options Pricing Toolkit

Prices options three independent ways and uses each method to check the others.

- **Black-Scholes-Merton** closed form with analytic Greeks and an implied volatility solver (`options/black_scholes.py`)
- **Binomial tree** (Cox-Ross-Rubinstein) for European and American exercise (`options/binomial.py`)
- **Monte Carlo** with antithetic sampling, plus an arithmetic Asian option priced with a control variate (`options/monte_carlo.py`)

## Results

`python demo.py`, for S=100, K=105, T=0.5, r=4%, vol=25%:

| | Black-Scholes | Tree (2,000 steps) | Monte Carlo (400k paths) |
|---|---|---|---|
| Call | 5.7799 | 5.7800 | 5.7627 ± 0.0139 |
| Put | 8.7008 | 8.7009 | 8.6872 ± 0.0092 |

- **Early exercise:** the American put is worth 8.9943 against 8.7009 for the European, a premium of 0.29. The American call with no dividends prices identically to the European, as theory says it should. With an 8% dividend yield it is worth 4.2395 against 4.1095: now it can pay to exercise before the dividends are gone.
- **Implied vol:** recovers 0.317300 from a price generated at 0.3173.
- **Control variate:** the arithmetic Asian call has no closed form, but the geometric Asian does, and the two payoffs are highly correlated. Using the geometric option as a control takes the standard error from 0.0232 to 0.0007 on the same 50,000 paths, a variance reduction of about 1,200x.

## Design notes

- The implied vol solver uses Newton's method inside a bisection bracket. Pure Newton fails for deep in- or out-of-the-money options where vega is close to zero and the step overshoots; the bracket catches that. The search stops when the volatility has settled, not when the price is close: a deep out-of-the-money option has almost the same price at 5% and at 10% volatility.
- The solver refuses rather than guesses. It raises an error for prices outside the no-arbitrage bounds, for volatilities above 1,000%, and when an error of 1e-8 in the price would move the answer by more than 0.0001.
- On expiry day the Greeks are the slopes of the payoff; exactly at the money they do not exist, and that is an error too.
- The tree's backward induction is vectorised with NumPy: one array operation per time step.

## Tests

d1 and d2 against Hull's printed example (put-call parity holds even when they are wrong), put-call parity, every Greek against a finite difference, implied vol over 180 contracts (each answer is right or refused), tree convergence, all three methods with dividends, expiry day, and Monte Carlo agreement within its own standard error.

Not covered: discrete dividends, implied volatility of American options, and a volatility smile.
