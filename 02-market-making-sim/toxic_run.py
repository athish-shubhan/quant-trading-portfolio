"""Informed takers and a defence. Run: python toxic_run.py [sessions]

The pass marks, seed and number of sessions were fixed before the first full run.
The certainty equivalent was added after a 200-session trial on another seed.
"""
import json
import sys
from pathlib import Path

import numpy as np

from mmsim.toxic import (FlowAware, Plain, Toxic, certainty_equivalent, markout_ci,
                         mean_ci, paired_ce_ci, simulate_many)

SEED = 2027
SHARES = (0.0, 0.1, 0.2, 0.3, 0.5)


def ci(t):
    return f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"


def main(n):
    rows, table = [], []
    print(f"{n} sessions per line, the same market for both makers\n")
    print(f"{'informed':>8s}  {'plain':>6s} {'sd':>5s} {'CE':>5s}   {'aware':>6s} {'sd':>5s} {'CE':>5s}   "
          f"{'mean PnL, aware - plain':>25s}   {'CE, aware - plain':>22s}")
    for share in SHARES:
        p = Toxic(informed=share)
        a, b = (simulate_many(m, p, n, SEED) for m in (Plain, FlowAware))
        d, ce = mean_ci(b.pnl - a.pnl), paired_ce_ci(b.pnl, a.pnl, p.gamma)
        rows.append((share, d, ce))
        table.append({"informed": share, "mean_diff": d, "ce_diff": ce,
                      **{f"{name}_{k}": v for name, r in (("plain", a), ("aware", b))
                         for k, v in (("mean", float(r.pnl.mean())), ("sd", float(r.pnl.std(ddof=1))))}})
        cells = "   ".join(f"{r.pnl.mean():6.2f} {r.pnl.std(ddof=1):5.2f} "
                           f"{certainty_equivalent(r.pnl, p.gamma):5.1f}" for r in (a, b))
        print(f"{share:8.1f}  {cells}   {ci(d):>25s}   {ci(ce):>22s}")
        if share == 0.3:
            main_a, main_b = a, b

    p = Toxic()
    control = simulate_many(Plain, Toxic(random_direction=True), n, SEED)
    fooled = simulate_many(FlowAware, Toxic(informed=0.0), n, SEED, believed_informed=0.3)
    calm = simulate_many(Plain, Toxic(informed=0.0), n, SEED)
    print("\nMarkout per fill for the plain maker (positive = good for the maker), informed 0.3")
    for who, r in (("informed", main_a), ("ordinary", main_a), ("random", control)):
        key = "informed" if who == "random" else who
        print(f"  {who:9s}" + "".join(f"  after {h:2d} steps {ci(markout_ci(*r.markouts[(key, h)]))}" for h in (1, 5, 20)))

    diff = control.pnl - main_a.pnl
    z = diff.mean() / (diff.std(ddof=1) / np.sqrt(n))
    worst = max(np.abs(r.pnl - r.spread - r.revaluation).max() for r in (main_a, main_b, control, fooled, calm))
    gain = mean_ci(main_b.pnl - main_a.pnl)
    wrong = mean_ci(fooled.pnl - calm.pnl)
    m5 = markout_ci(*main_a.markouts[("informed", 5)])
    print("\nPass marks")
    for text, value, ok in (
        ("1 spread + revaluation = PnL", f"largest error {worst:.1e}", worst < 1e-9),
        ("2 informed fills lose money after 5 steps", ci(m5), m5[2] < 0),
        ("3 knowing the future costs the maker", f"{ci(mean_ci(diff))}, {z:.1f} SE", z > 3),
        ("4 defence raises mean PnL at 0.3", ci(gain), gain[1] > 0),
        ("5 expecting informed takers who are not there does not pay", ci(wrong), wrong[1] <= 0),
    ):
        print(f"  {'PASS' if ok else 'FAIL'}  {text}: {value}")
    ce = paired_ce_ci(fooled.pnl, calm.pnl, p.gamma)
    print(f"  risk-adjusted cost of that wrong belief: {ci(ce)}")
    out = Path(__file__).with_name("results")
    out.mkdir(exist_ok=True)
    markouts = {who: {h: markout_ci(*r.markouts[(key, h)]) for h in (1, 5, 20)}
                for who, r, key in (("informed", main_a, "informed"), ("ordinary", main_a, "ordinary"),
                                    ("random", control, "informed"))}
    (out / "toxic.json").write_text(json.dumps(
        {"sessions": n, "rows": table, "markouts": markouts, "control_minus_informed": mean_ci(diff),
         "wrong_belief": wrong}, indent=1) + "\n")
    plot(rows)


def plot(rows):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True)
    x = [r[0] for r in rows]
    for ax, i, title in ((axes[0], 1, "Mean PnL"), (axes[1], 2, "Risk-adjusted value (certainty equivalent)")):
        y = np.array([r[i] for r in rows])
        ax.axhline(0, color="#898781", lw=1)
        ax.errorbar(x, y[:, 0], yerr=[y[:, 0] - y[:, 1], y[:, 2] - y[:, 0]], color="#2a78d6",
                    lw=2, marker="o", ms=7, capsize=3)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("Chance per step that an informed taker arrives")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Defence minus plain, 95% interval")
    fig.tight_layout()
    fig.savefig("toxic_flow.png", dpi=150)
    print("\nSaved toxic_flow.png")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2000)
