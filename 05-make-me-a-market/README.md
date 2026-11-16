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

The bot experiment measures this. Two bots start with the same wrong prior (off by about 30%). One ignores trades and only tightens; the other re-centres its market beyond the price it was just traded at.

| Bot | Average PnL per question (% of true value) |
|---|---|
| Stubborn | -40.65 |
| Updating | -11.80 |

Updating removes about 70% of the loss. Both still lose: a market maker with a worse estimate than the counterparty pays for information, and the remaining skill is paying as little as possible.

## Tests

`pytest` runs 5 checks: quote validation, PnL accounting on a hand-worked example, and the bot comparison.
