# Kelly Bet Sizing

You have $25 and a coin that lands heads 60% of the time. You may bet any amount at even odds, 300 times, and keep up to $250. No bet is larger than what would reach $250. How much do you bet?

This is the experiment from Haghani & Dewey (2016), who ran it on 61 finance students and young professionals: 28% went bust and only 21% reached the cap, with a guaranteed edge.

## The answer

Maximising expected log wealth gives the Kelly fraction `f* = 2p - 1 = 20%` of current wealth per flip.

![Growth curve](growth_curve.png)

Betting half Kelly keeps 75% of the growth rate. Betting double Kelly (40%) takes the growth rate to roughly zero, and anything beyond that loses money in the long run even though every single bet has positive expected value.

## Simulation

`python kelly.py`, 20,000 simulated players in the capped game:

| Strategy | Mean | Median | P(ruin) | P(reach cap) |
|---|---|---|---|---|
| Half Kelly (10%) | $241.80 | $250.00 | 0.0% | 94.5% |
| Full Kelly (20%) | $235.39 | $250.00 | 2.9% | 93.3% |
| Double Kelly (40%) | $145.31 | $250.00 | 42.0% | 58.0% |
| Reckless (80%) | $62.67 | $0.65 | 75.1% | 24.9% |
| All in (100%) | $47.60 | $0.00 | 81.0% | 19.0% |
| Constant $5 | $211.87 | $250.00 | 13.1% | 76.8% |
| Martingale from $1 | $126.83 | $187.00 | 34.1% | 0.0% |

Ruin means finishing below $1.

- **With a cap, half Kelly beats full Kelly** on mean and on ruin: the cap removes the upside that justifies full Kelly's volatility.
- **All in reaches the cap 19% of the time.** Four straight wins (0.6⁴ = 13%) get there directly, and a loss at $200 costs only the $50 that was staked.
- **Martingale** (double after a loss) never reaches the cap here: each winning cycle earns $1, too little in 300 flips.

## Mean versus median

Without the cap, over 100 flips (200,000 players):

| Strategy | Mean | Median | P(finish below $25) |
|---|---|---|---|
| Half Kelly | $181 | $112.51 | 6.3% |
| Full Kelly | $1,266 | $187.25 | 17.8% |
| Double Kelly | $42,632 | $8.39 | 58.3% |
| Reckless (80%) | $837 | $0.49 | 99.9% |

Expected wealth always rises with bet size (at 80% it is about $70 million), but it sits in outcomes too rare to appear even in 200,000 players. Kelly maximises the typical outcome, not the expectation.

## What if you have to estimate p?

A trader is not told the edge. Here you watch some flips, then bet a fixed fraction. Expected log growth per 100 later flips, in percent, as an exact sum over everything the first flips can show:

| True p | Flips watched | p known | Full Kelly on the estimate | Half of that | Sceptic |
|---|---|---|---|---|---|
| 0.60 | 10 | 201 | **-45** | 102 | 40 |
| 0.60 | 50 | 201 | 118 | 130 | 104 |
| 0.60 | 200 | 201 | 177 | 144 | 168 |
| 0.55 | 10 | 50 | -158 | 5 | 13 |
| 0.55 | 50 | 50 | -13 | 26 | 25 |
| 0.55 | 200 | 50 | 29 | 33 | 35 |
| 0.50 | 50 | 0 | -48 | -12 | -6 |

The sceptic also bets full Kelly, but starts out as sure that the coin is fair as if it had already seen 100 flips, half of them heads.

- **Full Kelly on ten flips has negative average log growth, even though the coin is 60/40.** The one in six who see 8 or more heads bet far too much. That is an average over players, not the fate of each one.
- **When you know little, bet much less than the estimate says.** For a small edge, 200 flips are still not enough to trust the estimate at full size.

## Limits

Flips are independent, the odds are even and p never changes. The sceptic's weight of 100 flips was picked by hand, not tuned or tested against other values.

## Tests

Simulated log growth matches the formula, 20% is the numerical maximum of the growth curve, all-in reaches the cap as often as an exact calculation says, the estimated-edge sum agrees with a simulation, and the tables above match `results/kelly.json`.
