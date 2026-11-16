"""Run: python run.py [n_sims]"""
import sys

from mmsim import Params, run_many

n_sims = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
results = {}

for label, informed in (("No informed flow", 0.0), ("30% informed flow", 0.3)):
    print(f"\n{label} ({n_sims} simulated sessions)")
    print(f"{'strategy':10s} {'mean PnL':>9s} {'std PnL':>8s} {'mean/std':>8s} "
          f"{'5% PnL':>8s} {'std final inv':>14s} {'mean |inv|':>11s}")
    for strat in ("symmetric", "inventory"):
        r = run_many(strat, Params(informed=informed), n_sims=n_sims, seed=42)
        results[(label, strat)] = r
        print(f"{strat:10s} {r['mean_pnl']:9.2f} {r['std_pnl']:8.2f} {r['sharpe']:8.2f} "
              f"{r['p05_pnl']:8.2f} {r['std_final_inventory']:14.2f} {r['mean_abs_inventory']:11.2f}")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import numpy as np
    both = np.concatenate([results[("No informed flow", s)]["pnl"] for s in ("symmetric", "inventory")])
    bins = np.linspace(both.min(), both.max(), 50)  # shared bins so heights compare
    fig, ax = plt.subplots(figsize=(7, 4))
    for strat, colour in (("symmetric", "#c44e52"), ("inventory", "#4c72b0")):
        ax.hist(results[("No informed flow", strat)]["pnl"], bins=bins, alpha=0.6,
                label=strat, color=colour)
    ax.set_xlabel("End-of-session PnL")
    ax.set_ylabel("Sessions")
    ax.set_title("Inventory skew: similar mean, much tighter distribution")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig("pnl_distribution.png", dpi=150)
    print("\nSaved pnl_distribution.png")
except ImportError:
    pass
