# Market-Making Simulator

A limit order book with price-time priority (`mmsim/lob.py`) and a simulated market on top of it (`mmsim/sim.py`). Should a market maker keep its quotes centred on the mid price, or lean against its position as Avellaneda and Stoikov (2008) do, around `mid - q * gamma * sigma^2 * (T - t)` with the same spread?

## Results

`python run.py`, 1,000 simulated sessions each:

| Strategy | Mean PnL | Std PnL | Mean / Std | 5th pct PnL | Mean abs. inventory |
|---|---|---|---|---|---|
| Symmetric | 67.76 | 13.94 | 4.86 | 46.94 | 4.42 |
| Inventory | 64.91 | 6.67 | 9.73 | 54.11 | 0.99 |

![PnL distribution](pnl_distribution.png)

Skewing gives up about 4% of mean PnL and removes 52% of its volatility. The parameters are the paper's; its own figures are not compared here.

## Traders who know more than you

`mmsim/toxic.py` adds price jumps of 1.5, about twice the half-spread, and takers who know a jump up to five steps early and trade only when it makes the maker's quote wrong. `python toxic_run.py`, 2,000 sessions. Markout is what a fill has earned the plain maker some steps later, with an informed taker arriving with probability 0.3 per step:

| Taker | After 1 step | After 5 steps | After 20 steps |
|---|---|---|---|
| Informed | +0.48 | **-0.76** | -0.74 |
| Ordinary | +0.68 | +0.74 | +0.74 |
| Same arrivals as informed, random direction | +0.73 | +0.72 | +0.72 |

The last line is the control: the same arrival moments, but the takers know nothing, and the maker ends with 11.0 more PnL (95% interval 10.7 to 11.4). So the damage comes from what they know.

### The defence, and where it fails

`FlowAware` keeps a probability for every pattern of the next five jumps, updates it by Bayes' rule after each fill or missed fill, and sets each quote to the best expected gain.

![Defence against informed takers](toxic_flow.png)

| Informed arrivals | Plain: mean / std | Defence: mean / std | Difference in mean | Difference in risk-adjusted value |
|---|---|---|---|---|
| 0.1 | 63.50 / 9.30 | 62.52 / 8.72 | -0.98 [-1.13, -0.83] | -0.49 [-0.70, -0.28] |
| 0.2 | 62.05 / 9.32 | 60.60 / 8.09 | -1.46 [-1.68, -1.24] | -0.30 [-0.66, +0.04] |
| 0.3 | 60.75 / 9.52 | 59.46 / 7.56 | -1.29 [-1.56, -1.02] | +0.74 [+0.23, +1.25] |
| 0.5 | 58.31 / 9.99 | 57.78 / 7.34 | -0.53 [-0.89, -0.17] | +2.64 [+1.82, +3.47] |

- **It failed the test I set for it.** Before the first full run I wrote down that it had to raise mean PnL at 0.3. It lowers it by 1.29.
- **It does lower risk.** By certainty equivalent under exponential utility (the paper's objective) it loses at 0.1, is unclear at 0.2 and wins from 0.3. I added this measure after a small trial run, so give it less weight.
- **Why the mean falls.** Leaning against inventory is already half a defence. On three other seeds (`python lean_check.py`) the defence adds 1.1 to 3.7 to a maker that does not lean, 0.2 to 0.7 at half the usual lean (on seed 21 the intervals at no lean and at half lean include zero), and takes 0.8 to 1.3 from one with the full lean.
- **Not all of the difference is information.** The defence stops at the mid, to within its 0.05 price grid; the plain rule can quote well through it. With a believed informed share of 1e-12, the same optimiser still differs from plain by +0.03 to +0.09 mean PnL across the four rows (`python floor_check.py`). That small part is not a reaction to information.
- **Expecting informed traders who are not there is expensive:** it costs 4.9 of mean PnL.

## Limits

- Both makers use the paper's rule with the random-walk variance only (4 per session); the jumps add 22.5 more, which neither lean nor width accounts for.
- The defence is given the true jump size, jump rate and informed share, so these results are its best case.
- No theoretical result anchors the adverse-selection numbers (such as a break-even spread); the control is the check.
- One maker, unit orders, no competing quotes, fees or latency; the final position is valued at the mid. Only the maker's own orders rest in the book, so the matching engine matters for correctness, not for the results.

## Tests

Order book priority, fills, cancels and a 3,000-order stress test; the quotes against a hand-computed Avellaneda-Stoikov case; PnL splits into spread plus revaluation; informed fills lose money and the control's do not; the belief is calibrated; without jumps the array version agrees with the order-book version.
