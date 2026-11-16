# Market-Making Simulator

A limit order book with price-time priority, and a simulation that uses it to compare two quoting strategies for a market maker.

- `mmsim/lob.py`: the matching engine. Limit, market and immediate-or-cancel orders, partial fills, cancels.
- `mmsim/sim.py`: the market model and the two strategies.

## The question

A market maker earns the spread but ends up holding inventory, and inventory is exposed to price moves. Should quotes stay centred on the mid price, or lean against the position?

- **Symmetric:** bid and ask centred on the mid.
- **Inventory:** the Avellaneda-Stoikov (2008) rule. Quotes are centred on a reservation price `mid - q * gamma * sigma^2 * (T - t)`, so a long position shades both quotes down (more likely to sell, less likely to buy).

Both use the same spread, so the only difference is the skew.

## Results

`python run.py`, 1,000 simulated sessions each:

| Flow | Strategy | Mean PnL | Std PnL | Mean / Std | 5th pct PnL | Mean abs. inventory |
|---|---|---|---|---|---|---|
| Uninformed | Symmetric | 68.09 | 14.18 | 4.80 | 46.82 | 4.40 |
| Uninformed | Inventory | 64.98 | 6.47 | 10.04 | 54.58 | 1.00 |
| 30% informed | Symmetric | 56.19 | 12.68 | 4.43 | 35.86 | 4.01 |
| 30% informed | Inventory | 53.07 | 6.12 | 8.67 | 43.02 | 1.00 |

![PnL distribution](pnl_distribution.png)

- Skewing gives up about 5% of mean PnL and removes 54% of its volatility. The bad sessions improve most: the 5th percentile rises from 46.8 to 54.6.
- The shape of this result (slightly lower mean, roughly half the standard deviation) reproduces the simulation in the original paper, which uses the same parameters.
- Adding informed traders, who know the direction of the next price move, costs both strategies about 12 of PnL. That is adverse selection: the fills you get are disproportionately the ones you did not want. Inventory skew does not fix it, because it manages the position after the trade and does nothing about who you trade with.

## Market model

- Mid price follows a random walk.
- On each side a liquidity taker arrives with probability `A*dt` and is willing to trade up to `mid ± X`, with `X` exponentially distributed. This makes the fill probability decay as `exp(-k * distance)`, the assumption in the paper, while every fill still goes through the real matching engine.

## Limitations

One market maker, unit order size, no queue competition and no fees. The order book supports multiple participants (see the tests), so competing market makers would be the natural extension.

## Tests

`pytest` runs 9 checks: price then time priority, partial fills, IOC and market orders, cancels, a 3,000-order random stress test asserting quantity is conserved and the book never stays crossed, and the risk reduction result itself.
