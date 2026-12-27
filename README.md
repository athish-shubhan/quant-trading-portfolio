# Quantitative Trading Projects

Five small projects on the ideas behind options market making: pricing, quoting, game theory, bet sizing and updating on information. Each one is self-contained and tested, against a known theoretical result where there is one.

| # | Project | Question it answers | Headline result |
|---|---------|--------------------|-----------------|
| 1 | [Options pricing](01-options-pricing) | Do three independent pricing methods agree? | The tree is within 0.01 cent of the closed form and Monte Carlo within 2 standard errors; a control variate cuts Asian-option variance by about 1,200x |
| 2 | [Market-making simulator](02-market-making-sim) | What does leaning against inventory buy you, and can you defend against traders who know more? | Leaning: 4% less mean PnL, 52% less volatility. The defence I built failed its first test (it lowers mean PnL) and helps only when informed flow is heavy and risk counts |
| 3 | [Kuhn poker solver](03-kuhn-poker-cfr) | Can self-play find optimal bluffing frequencies? | Converges to the Nash equilibrium; game value matches the theoretical -1/18 to four decimal places |
| 4 | [Kelly bet sizing](04-kelly-bet-sizing) | How much should you bet, and what if you have to estimate your edge? | Double Kelly ruins 42% of players on a 60/40 coin; after watching only 10 flips, full Kelly on the estimate has negative average log growth, because the one in six who see 8 or more heads bet far too much |
| 5 | [Make me a market](05-make-me-a-market) | How should a quote move after someone trades on it? | With a prior as good as the counterparty's estimate and an exactly correct model (a best case), a Bayesian quoter earns +5.5% a question, against +1.6% for simply following the last trade |

![Project 2: effect of the defence against informed traders on mean profit and on risk-adjusted value](02-market-making-sim/toxic_flow.png)

Project 2: the defence costs average profit at every level of informed trading tested above zero. It pays off after adjusting for risk only when informed traders are common.

## Running

```
pip install -r requirements.txt
pytest                                                         # everything, under a minute
cd 01-options-pricing && python demo.py
cd ../02-market-making-sim && python run.py && python toxic_run.py   # the second takes several minutes
cd ../03-kuhn-poker-cfr && python cfr.py
cd ../04-kelly-bet-sizing && python kelly.py
cd ../05-make-me-a-market && python market_game.py             # you play; --auto runs the bots
```

Python 3.11+. Only NumPy is required; Matplotlib is used for the charts and pytest for the tests (107 in total).
