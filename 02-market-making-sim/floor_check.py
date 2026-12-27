"""How much of "defence minus plain" is not information? Run: python floor_check.py [sessions] [informed share ...]

The defence's optimiser stops at the mid (to within its 0.05 grid), and the plain rule does not. Here the
defence believes the informed share is 1e-12 (0 would skip the optimiser), in the same
markets as toxic_run.py.
"""
import json
import sys
from pathlib import Path

from mmsim.toxic import FlowAware, Plain, Toxic, mean_ci, paired_ce_ci, simulate_many
from toxic_run import SEED, SHARES, ci


def main(n, shares):
    out = Path(__file__).with_name("results") / "floor.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    rows = {r["informed"]: r for r in old.get("rows", [])} if old.get("sessions") == n else {}
    print(f"Defence believing nobody is informed, minus plain, {n} sessions")
    for share in shares:
        p = Toxic(informed=share)
        a = simulate_many(Plain, p, n, SEED)
        b = simulate_many(FlowAware, p, n, SEED, believed_informed=1e-12)
        d, ce = mean_ci(b.pnl - a.pnl), paired_ce_ci(b.pnl, a.pnl, p.gamma)
        rows[share] = {"informed": share, "mean_diff": d, "ce_diff": ce}
        print(f"{share:4.1f}  mean PnL {ci(d)}   CE {ci(ce)}", flush=True)
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"sessions": n, "rows": [rows[k] for k in sorted(rows)]}, indent=1) + "\n")


if __name__ == "__main__":
    args = sys.argv[1:]
    main(int(args[0]) if args else 2000, [float(x) for x in args[1:]] or SHARES[1:])
