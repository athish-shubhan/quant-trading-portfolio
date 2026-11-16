# Quantitative Trading Projects

Five small projects on the ideas behind options market making: pricing, quoting, game theory, bet sizing and updating on information. Each one is self-contained, tested, and checks its output against a known theoretical result.

| # | Project | Question it answers | Headline result |
|---|---------|--------------------|-----------------|
| 1 | [Options pricing](01-options-pricing) | Do three independent pricing methods agree? | Closed form, binomial tree and Monte Carlo agree to within a cent; a control variate cuts Asian-option variance by about 1,200x |
| 2 | [Market-making simulator](02-market-making-sim) | What does skewing quotes against inventory buy you? | 5% less mean PnL, 54% less PnL volatility |
| 3 | [Kuhn poker solver](03-kuhn-poker-cfr) | Can self-play find optimal bluffing frequencies? | Converges to the Nash equilibrium; game value matches the theoretical -1/18 to four decimal places |
| 4 | [Kelly bet sizing](04-kelly-bet-sizing) | How much should you bet when you have an edge? | Betting double Kelly ruins 44% of players in a game where the coin is 60/40 in their favour |
| 5 | [Make me a market](05-make-me-a-market) | How should a quote move after someone trades on it? | Updating on the counterparty's trades cuts losses from a wrong prior by about 70% |

## Running

```
pip install -r requirements.txt
cd 01-options-pricing && pytest && python demo.py
cd ../02-market-making-sim && pytest && python run.py
cd ../03-kuhn-poker-cfr && pytest && python cfr.py
cd ../04-kelly-bet-sizing && pytest && python kelly.py
cd ../05-make-me-a-market && pytest && python market_game.py
```

Python 3.10+. Only NumPy is required; Matplotlib is used for the charts and pytest for the tests (52 in total).
