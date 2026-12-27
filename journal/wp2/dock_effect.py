"""Why tau changes the handling cost once the re-auction round is on.

Splits the cost of every Stage-D plan of run_factory.py into
  dock     aisle distance between the two docks on the floor without machines
           (the least any route can cost), and
  detour   cost - dock, what the machine placement adds.
Every plan is regenerated and must have the cost stored in factory_runs.jsonl.

    python journal/wp2/dock_effect.py --workers 3      # ~4 min
Writes journal/wp2/results/dock_effect.json; exits 1 on any mismatch.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_factory as RF  # noqa: E402
from pcg import factory as FA  # noqa: E402


def one(r):
    row, g = RF.run_one((r["source"], r["H"], r["W"], r["k"], r["tau"], True, r["seed"], True))
    g = np.array(g)
    free = FA.passable(g) | (g >= FA.BODY0)
    start, end = (tuple(np.argwhere(g == t)[0]) for t in (FA.F_IN, FA.F_OUT))
    return row["cost"] == r["cost"], int(FA.bfs_dist(free, start)[end])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    with open(os.path.join(RF.OUT, "factory_runs.jsonl")) as fh:
        runs = [r for r in map(json.loads, fh) if r["polish"]]
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(one, runs, chunksize=4))
    same = sum(ok for ok, _ in res)
    print(f"costs reproduced: {same}/{len(runs)}")
    by = {}
    for r, (_, d) in zip(runs, res):
        key = (r["source"], r["H"], r["W"], r["k"], r["seed"])
        by.setdefault(r["tau"], {})[key] = (r["cost"], d, r["cost"] - d)
    out = {"reproduced": same, "n": len(runs), "mean": {}}
    print("| tau | n | cost | dock distance | detour |\n|---|---|---|---|---|")
    for tau, m in by.items():
        c, d, x = np.mean(list(m.values()), axis=0)
        out["mean"][str(tau)] = {"cost": c, "dock": d, "detour": x}
        print(f"| {tau:g} | {len(m)} | {c:.1f} | {d:.1f} | {x:.1f} |")
    for k in (4, 6, 8):
        print(f"k={k}: " + "; ".join(
            f"tau {t:g}: dock {np.mean([v[1] for q, v in m.items() if q[3] == k]):.1f}, "
            f"detour {np.mean([v[2] for q, v in m.items() if q[3] == k]):.1f}"
            for t, m in by.items()))
    diff = np.array([by[2.0][q][2] - by[0.0][q][2] for q in by[0.0]])
    p = float(wilcoxon(diff).pvalue)
    out["detour_tau2_minus_tau0"] = {"mean": float(diff.mean()), "lower": int((diff < 0).sum()),
                                     "equal": int((diff == 0).sum()),
                                     "higher": int((diff > 0).sum()), "p": p}
    print("detour, tau 2 minus tau 0:", out["detour_tau2_minus_tau0"])
    with open(os.path.join(RF.OUT, "dock_effect.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    return 0 if same == len(runs) else 1


if __name__ == "__main__":
    sys.exit(main())
