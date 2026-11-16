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

- **Early exercise:** the American put is worth 8.9943 against 8.7009 for the European, a premium of 0.29. The American call with no dividends prices identically to the European, as theory says it should.
- **Implied vol:** recovers 0.317300 from a price generated at 0.3173.
- **Control variate:** the arithmetic Asian call has no closed form, but the geometric Asian does, and the two payoffs are highly correlated. Using the geometric option as a control takes the standard error from 0.0232 to 0.0007 on the same 50,000 paths, a variance reduction of about 1,200x.

## Design notes

- The implied vol solver uses Newton's method inside a bisection bracket. Pure Newton fails for deep in- or out-of-the-money options where vega is close to zero and the step overshoots; the bracket guarantees convergence.
- Prices outside no-arbitrage bounds raise an error instead of returning a meaningless volatility.
- The tree's backward induction is vectorised with NumPy: one array operation per time step.

## Tests

`pytest` runs 24 checks, including put-call parity, every Greek against a finite difference, implied vol round trips across strikes and vol levels, tree convergence, and Monte Carlo agreement within its own standard error.
