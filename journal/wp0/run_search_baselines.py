"""WP0: re-run the slow search baselines (Evolutionary WFC, Random search).

Uses exactly the seeds of ``experiments/run_main.py --full`` (EA: 3000+s,
Random: 4000+s), so the outcomes are identical to that script. Differences:

* seeds run in parallel worker processes (same results, less wall time);
* every run's full evaluation and its wall-clock time are kept, so the
  journal can report measured search cost instead of a projected one.

    python journal/wp0/run_search_baselines.py --seeds 30 --workers 2

Writes journal/wp0/results/search_baselines.json
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from pcg import baselines, zelda  # noqa: E402

OUT = os.path.join(ROOT, "journal", "wp0", "results")


def _clean(d):
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in d.items()}


def run_one(job):
    method, s, size = job
    t = time.perf_counter()
    if method == "Evolutionary WFC":
        grid, _, tele = baselines.evolutionary_wfc(size, size, np.random.default_rng(3000 + s))
    else:
        grid, _, tele = baselines.random_search(size, size, np.random.default_rng(4000 + s))
    secs = time.perf_counter() - t
    ev = _clean(zelda.evaluate(grid))
    return {"method": method, "seed": s, "time_s": secs, "evals": tele["evals"], **ev}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    jobs = [(m, s, args.size) for s in range(args.seeds)
            for m in ("Evolutionary WFC", "Random search")]
    rows = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(run_one, jobs), 1):
            rows.append(r)
            print(f"[{i}/{len(jobs)}] {r['method']:<17} seed {r['seed']:>2} "
                  f"play={r['playable']} fit={r['fitness']:.3f} {r['time_s']:.1f}s",
                  flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "search_baselines.json"), "w") as fh:
        json.dump({"config": vars(args), "wall_s": time.time() - t0, "runs": rows}, fh, indent=2)
    print("saved journal/wp0/results/search_baselines.json")


if __name__ == "__main__":
    main()
