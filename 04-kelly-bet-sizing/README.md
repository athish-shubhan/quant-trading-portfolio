# Kelly Bet Sizing

You have $25 and a coin that lands heads 60% of the time. You may bet any amount at even odds, 300 times, and keep up to $250. How much do you bet?

This is the experiment from Haghani & Dewey (2016). They ran it on 61 finance students and young professionals: 28% went bust and only 21% reached the cap, with a guaranteed edge.

## The answer

Maximising expected log wealth gives the Kelly fraction `f* = 2p - 1 = 20%` of current wealth per flip.

![Growth curve](growth_curve.png)

The curve is asymmetric. Betting half Kelly keeps 75% of the growth rate. Betting double Kelly (40%) takes the growth rate to roughly zero, and anything beyond that loses money in the long run even though every single bet has positive expected value.

## Simulation

`python kelly.py`, 20,000 simulated players in the capped game:

| Strategy | Mean | Median | P(ruin) | P(reach cap) |
|---|---|---|---|---|
| Half Kelly (10%) | $241.58 | $250.00 | 0.0% | 94.4% |
| Full Kelly (20%) | $234.69 | $250.00 | 3.0% | 93.0% |
| Double Kelly (40%) | $140.61 | $250.00 | 43.8% | 56.1% |
| Reckless (80%) | $56.15 | $0.65 | 77.7% | 22.3% |
| All in (100%) | $32.46 | $0.00 | 87.0% | 13.0% |
| Constant $5 | $211.87 | $250.00 | 13.1% | 76.8% |
| Martingale from $1 | $126.83 | $187.00 | 34.1% | 0.0% |

Ruin means finishing below $1.

- **With a cap, half Kelly beats full Kelly.** The cap removes the upside that justifies full Kelly's volatility, so the smaller bet wins on mean and on ruin.
- **All in survives 13% of the time**, which is exactly 0.6⁴: four straight wins takes $25 past the cap.
- **Martingale** (double after a loss) never reaches the cap and is ruined a third of the time.

## Mean versus median

Without the cap, over 100 flips (200,000 players):

| Strategy | Mean | Median | P(finish below $25) |
|---|---|---|---|
| Half Kelly | $181 | $112.51 | 6.3% |
| Full Kelly | $1,266 | $187.25 | 17.8% |
| Double Kelly | $42,632 | $8.39 | 58.3% |
| Reckless (80%) | $837 | $0.49 | 99.9% |

Expected wealth always rises with bet size: at 80% it is 25 × 1.16¹⁰⁰, about $70 million. But 99.9% of players lose money, and even 200,000 simulated players average only $837, because the expectation sits in outcomes too rare to appear in the sample. Maximising expected value and maximising what typically happens are different objectives, and Kelly targets the typical outcome: it maximises the long-run median.

## Tests

`pytest` runs 7 checks, including that simulated log growth matches the formula and that 20% is the numerical maximum of the growth curve.
