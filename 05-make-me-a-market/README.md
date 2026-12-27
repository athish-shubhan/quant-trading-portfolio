# Make Me a Market

A command-line game for practising two-sided quoting under uncertainty.

You are asked for a bid and an ask on a quantity you are unsure of ("Primes below 1000?"). A counterparty with a noisy private estimate of the truth buys at your ask, sells at your bid, or passes. You quote three times per question and must tighten each time: 40%, then 20%, then 10% of your mid. Your score is PnL marked to the true value.

```
python market_game.py          # play five questions
python market_game.py --auto   # run the bot experiment
```

```
Primes below 1000?
  Max width 40% of mid. Your bid and ask: 120 170
  -> Counterparty BUYS at your ask.
  Max width 20% of mid. Your bid and ask: 165 195
  -> Counterparty passes.
  ...
```

## Why it is interesting

The counterparty's action is information. If they buy at 170, their estimate is above 170, and since their estimate is good, the truth probably is too. Keeping the same mid and simply tightening means selling to them again at a price you already have evidence is too low.

The bot experiment measures this. Three bots answer the same 20,000 questions, starting from a prior that is off by some percentage:

- **Stubborn** ignores trades and only tightens.
- **Last trade** re-centres beyond the price it was just traded at.
- **Bayes** keeps the full probability distribution of the counterparty's estimate, given every buy, sell and pass so far, and quotes where its expected PnL is highest. After a sale to it, that can be above the last price: the bot expects the truth to be higher and buys again.

| Average PnL per question, % of true value | Prior off by 10% | Prior off by 30% |
|---|---|---|
| Stubborn | -0.05 | -40.65 |
| Last trade | +1.57 | -11.80 |
| Bayes | **+5.51** | **-10.95** |

Standard errors are 0.05 to 0.10 in the first column and 0.16 to 0.38 in the second. The counterparty's estimate is off by about 10% in both.

- **When you know as much as the counterparty, using all the information turns nothing into a profit.**
- **When you know far less, moving at all is most of the gain.** Following the last trade gets you nearly as far as the full calculation, and every bot still loses: you are paying for information.

**+5.51% is a best case.** The bot's model is exactly right: it knows that both errors are lognormal and how large they are, and the counterparty trades on its raw estimate with no margin and never learns. The cost of a wrong model is not measured. The bot also looks one quote ahead. It does not choose a worse quote now to learn more for the next one.

## Tests

Quote validation, PnL accounting on a hand-worked example, the bot comparison, the Bayes quote against a brute-force simulation of alternatives, and the answers to the game's questions where they can be computed.
