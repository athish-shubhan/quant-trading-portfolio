# Kuhn Poker Solver (Counterfactual Regret Minimisation)

Finds the Nash equilibrium of Kuhn poker by self-play, then verifies it against the known analytic solution.

Kuhn poker has three cards (J, Q, K), two players, one card each and a single bet. It is the smallest poker game where optimal play requires bluffing.

## Method

Counterfactual Regret Minimisation (Zinkevich et al., 2007), the algorithm family behind superhuman poker AIs. At every decision point the solver tracks regret: how much better each action would have done than the strategy actually played. It then plays actions in proportion to their positive regret. The average strategy over many iterations converges to a Nash equilibrium.

`cfr.py` also contains an exact best-response calculator. Exploitability is how much an opponent who knows your strategy can win against it; it is zero only at equilibrium, so it measures convergence directly. The table shows the sum for both players (papers often call it NashConv); some define exploitability as half of it. It falls roughly tenfold for every hundredfold more iterations, in line with the 1/√T bound for CFR.

## Results

`python cfr.py`, 100,000 iterations:

| Iterations | Exploitability |
|---|---|
| 10 | 0.1924 |
| 100 | 0.0513 |
| 1,000 | 0.0145 |
| 10,000 | 0.0046 |
| 100,000 | 0.0014 |

![Convergence](convergence.png)

**Game value for the first player: -0.05555. Theory: -1/18 = -0.05556.** Acting first is a disadvantage, because the second player gets to see your action.

The learned strategy matches the analytic equilibrium family, parameterised by how often player 1 bluffs with the Jack (alpha, here 0.205):

| Decision | Learned | Theory |
|---|---|---|
| P1 bets King | 0.624 | 3 × alpha = 0.616 |
| P1 calls with Queen | 0.541 | alpha + 1/3 = 0.539 |
| P2 bluffs Jack after a pass | 0.336 | 1/3 |
| P2 calls with Queen | 0.333 | 1/3 |

## What the solution says

- **Bluffing is required, at a precise frequency.** Player 2 bets the Jack, the worst hand, one third of the time. With a pot of 2 and a bet of 1, that makes the opponent's Queen exactly indifferent between calling and folding.
- **Value bets and bluffs come in a fixed ratio.** Player 1 bets the King three times as often as the Jack.
- **How often the King is checked depends on the equilibrium.** There is a whole family of them, one for each alpha from 0 to 1/3. In this run the King is checked 38% of the time; at alpha = 1/3 it is always bet. All of them are worth the same.
- Nobody programmed any of this in. It falls out of regret minimisation.

## Limits

Twelve information sets, full tree walks, no sampling or abstraction: this says nothing about larger games. Alpha is where this run happened to land; other equilibria are equally good.

## Tests

Payoffs, game value, exploitability below 0.005, zero exploitability for the analytic equilibria, best response against every pure strategy, a strategy whose exploitability is known by hand, the equilibrium relationships above, and that a best response never does worse than the strategy it responds to.
