"""WP3a: optimality gap of PARLEY's factory layouts on handling cost.

Same grid as WP2 (journal/wp2/run_factory.py): WFC and 30%-noise drafts, floors
of 20x36 and 28x48, k = 4, 6, 8 machines, the first 15 of its 30 seeds. For every PARLEY plan the
floor (walls and docks) is kept, the machines are lifted off, and
pcg/factory_cpsat.py places them again at proven minimum cost. Two plans per
draft and seed:

  tau = 0, Stage D off   the machine auctions alone, on the floor they saw
  tau = 0, Stage D on    the full pipeline, on its own final floor

    python journal/wp3/run_factory_gap.py --procs 2 --workers 2      # resumable
Appends to results/factory_gap_runs.jsonl.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "journal", "wp2")]
from pcg import factory as FA, factory_cpsat as FC  # noqa: E402
from run_factory import draft  # noqa: E402

RES = os.path.join(ROOT, "journal", "wp3", "results")
KEY = ("source", "H", "W", "k", "tau", "polish", "seed")


def run_one(job, workers, limit, target_limit, reauction=False):
    source, H, W, k, tau, pol, s = job
    agent = FA.FactoryPARLEY(k=k, reauction=reauction)
    d = draft(source, H, W, s)
    t0 = time.perf_counter()
    g, _ = agent.generate(H, W, np.random.default_rng(1000 + s), init_grid=d, temp=tau, polish=pol)
    ms = 1000 * (time.perf_counter() - t0)
    best, st = FC.solve_placement(g, k, time_limit=limit, target_limit=target_limit, workers=workers)
    dock_in, dock_out = FA._cells(g, FA.F_IN)[0], FA._cells(g, FA.F_OUT)[0]
    return {**dict(zip(KEY, job)), "parley_cost": FA.handling_cost(g, k), "parley_ms": ms,
            "fallback": agent.last["fallback"], "moves": agent.last.get("moves", 0),
            "dock_distance": int(FA.bfs_dist(g != FA.F_WALL, dock_in)[dock_out]),
            "exact_valid": bool(FA.is_valid(best, k)), "exact_cost": st["cost"],
            "lower": st["lower"], "relaxed": st["relaxed"], "status": st["status"],
            "solves": st["solves"], "cuts": st["cuts"], "exact_time": st["time"],
            "parley_grid": g.tolist(), "exact_grid": best.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=15)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=float, default=45.0)
    ap.add_argument("--target-limit", type=float, default=15.0)
    ap.add_argument("--reauction", action="store_true",
                    help="re-auction round on; Stage D on only (the Stage D off floors and optima are unchanged)")
    ap.add_argument("--out", default="factory_gap_runs.jsonl")
    args = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    out = os.path.join(RES, args.out)
    done = set()
    if os.path.exists(out):
        done = {tuple(json.loads(l)[x] for x in KEY) for l in open(out)}
    jobs = [(src, H, W, k, tau, pol, s) for s in range(args.seeds) for src in ("wfc", "noise")
            for H, W in ((20, 36), (28, 48)) for k in (4, 6, 8)
            for tau, pol in ((0.0, True), (0.0, False))]
    if args.reauction:
        jobs = [j for j in jobs if j[5]]
    jobs = [j for j in jobs if j not in done]
    with ProcessPoolExecutor(max_workers=args.procs) as ex, open(out, "a") as fh:
        futs = [ex.submit(run_one, j, args.workers, args.limit, args.target_limit,
                          args.reauction) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"{i:>4}/{len(jobs)} {r['source']:>5} {r['H']}x{r['W']} k={r['k']} tau={r['tau']:g} "
                  f"{'D' if r['polish'] else '-'} seed {r['seed']:>2}  PARLEY {r['parley_cost']:>3}  "
                  f"exact {r['exact_cost']:>3} (>= {r['lower']}) {r['status']} {r['exact_time']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
