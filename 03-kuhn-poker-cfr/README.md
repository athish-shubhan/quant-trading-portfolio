# Kuhn Poker Solver (Counterfactual Regret Minimisation)

Finds the Nash equilibrium of Kuhn poker by self-play, then verifies it against the known analytic solution.

Kuhn poker has three cards (J, Q, K), two players, one card each and a single bet. It is the smallest poker game where optimal play requires bluffing.

## Method

Counterfactual Regret Minimisation (Zinkevich et al., 2007), the algorithm family behind superhuman poker AIs. At every decision point the solver tracks regret: how much better each action would have done than the strategy actually played. It then plays actions in proportion to their positive regret. The average strategy over many iterations converges to a Nash equilibrium.

`cfr.py` also contains an exact best-response calculator. Exploitability is how much an opponent who knows your strategy can win against it; it is zero only at equilibrium, so it measures convergence directly.

## Results

`python cfr.py`, 100,000 iterations:

| Iterations | Exploitability |
|---|---|
| 10 | 0.1823 |
| 100 | 0.0466 |
| 1,000 | 0.0130 |
| 10,000 | 0.0030 |
| 100,000 | 0.0013 |

![Convergence](convergence.png)

**Game value for the first player: -0.05555. Theory: -1/18 = -0.05556.** Acting first is a disadvantage, because the second player gets to see your action.

The learned strategy matches the analytic equilibrium family, parameterised by how often player 1 bluffs with the Jack (alpha, here 0.220):

| Decision | Learned | Theory |
|---|---|---|
| P1 bets King | 0.663 | 3 × alpha = 0.660 |
| P1 calls with Queen | 0.555 | alpha + 1/3 = 0.553 |
| P2 bluffs Jack after a pass | 0.332 | 1/3 |
| P2 calls with Queen | 0.336 | 1/3 |

## What the solution says

- **Bluffing is required, at a precise frequency.** Player 2 bets the Jack, the worst hand, one third of the time. With a pot of 2 and a bet of 1, that makes the opponent's Queen exactly indifferent between calling and folding.
- **Value bets and bluffs come in a fixed ratio.** Player 1 bets the King three times as often as the Jack.
- **The King is often checked.** Slow-playing the best hand induces bluffs from the Jack.
- Nobody programmed any of this in. It falls out of regret minimisation.

## Tests

`pytest` runs 7 checks: payoffs, game value, exploitability below 0.005, the equilibrium relationships above, and that a best response never does worse than the strategy it responds to.
