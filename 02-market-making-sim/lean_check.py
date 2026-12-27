"""Why does the defence lower mean PnL? Run: python lean_check.py [sessions]

The maker's leaning against inventory is turned up from nothing, with the spread fixed at
the most profitable width for ordinary takers (1/k), so that only the lean changes.
If leaning already does part of the defence's work, the defence should add less and less.
"""
import sys

from mmsim.toxic import FlowAware, Plain, Toxic, mean_ci, simulate_many


def main(n):
    leans = (0.0, 0.25, 0.5, 1.0)
    print(f"Mean PnL, defence minus plain, {n} sessions, informed 0.3")
    print("seed " + "".join(f"  lean {x:<18g}" for x in leans))
    for seed in (5, 11, 21):
        cells = []
        for lean in leans:
            p = Toxic(lean=lean, half_spread=1 / Toxic().k)
            a, b = (simulate_many(m, p, n, seed) for m in (Plain, FlowAware))
            m, lo, hi = mean_ci(b.pnl - a.pnl)
            cells.append(f"{m:+5.2f} [{lo:+5.2f}, {hi:+5.2f}]")
        print(f"{seed:4d}   " + "    ".join(cells), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1000)
