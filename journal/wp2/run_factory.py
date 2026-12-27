"""WP2, domain 4: industrial production-floor layout.

k = 4, 6, 8 machines in process order; floors of 20x36 and 28x48; two draft
sources (WFC drafts of the factory example, and uniform noise with 30%
obstacles); tau = 0, 2 and 1000. Since the contest rule tends to a uniform
choice over feasible sites as tau grows, tau = 1000 is a random-but-valid
placement reference. Stage D on and off. 30 seeds per cell.

The re-auction round is on, except for the tau = 1000 reference, which must stay
random. ``--no-reauction`` gives the first WP2 runs (results/factory_first.json).

Metrics per run
  valid       pcg/factory.is_valid (docks, machines, access points, one aisle network)
  cost        material-handling cost: aisle distance dock -> M0 -> ... -> dock
  fallback    no feasible site for some machine; canonical row layout used
  moves       machines moved by the re-auction round
  machine_share  machine area / (machine area + aisle area)
  fidelity    share of 2x2 windows that are learned patterns
  time_ms     PARLEY time for one floor plan
Set-level: pairwise diversity.

    python journal/wp2/run_factory.py --seeds 30 --workers 2
Writes journal/wp2/results/factory.json and factory_runs.jsonl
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
from pcg import diversity, factory as FA, wfc  # noqa: E402

OUT = os.path.join(ROOT, "journal", "wp2", "results")
TEMPS = (0.0, 2.0, 1000.0)


def fidelity(agent, g):
    a = agent.alias[g]
    code = (a[:-1, :-1] * agent._win_w[0] + a[:-1, 1:] * agent._win_w[1]
            + a[1:, :-1] * agent._win_w[2] + a[1:, 1:] * agent._win_w[3])
    return float(agent.valid_win[code].mean())


def draft(source, H, W, s):
    if source == "wfc":
        model = wfc.WFCModel(FA.FACTORY_EXAMPLE, N=2, periodic_input=True, symmetry=1)
        return model.generate(H, W, np.random.default_rng(1000 + s), max_restarts=30)[0]
    return (np.random.default_rng(5000 + s).random((H, W)) < 0.7).astype(np.int64)


def run_one(job):
    source, H, W, k, tau, pol, s, reauction = job
    agent = FA.FactoryPARLEY(k=k, reauction=reauction and tau <= 100)
    d = draft(source, H, W, s)
    t0 = time.perf_counter()
    g, tel = agent.generate(H, W, np.random.default_rng(1000 + s), init_grid=d, temp=tau,
                            polish=pol)
    ms = 1000 * (time.perf_counter() - t0)
    mach = int((g >= FA.BODY0).sum() - (g >= FA.ACCESS0).sum())
    aisle = int(FA.passable(g).sum())
    row = {"source": source, "H": H, "W": W, "k": k, "tau": tau, "polish": pol, "seed": s,
           "valid": bool(FA.is_valid(g, k)), "cost": FA.handling_cost(g, k),
           "fallback": agent.last["fallback"], "moves": agent.last.get("moves", 0),
           "machine_share": mach / max(1, mach + aisle),
           "fidelity": fidelity(agent, g), "time_ms": ms,
           "polish_commits": tel["polish_commits"]}
    return row, g.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-reauction", action="store_true")
    args = ap.parse_args()
    name = "factory_first" if args.no_reauction else "factory"
    os.makedirs(OUT, exist_ok=True)
    cells = [(src, H, W, k, tau, pol) for src in ("wfc", "noise") for H, W in ((20, 36), (28, 48))
             for k in (4, 6, 8) for tau in TEMPS for pol in (True, False)]
    jobs = [c + (s, not args.no_reauction) for c in cells for s in range(args.seeds)]
    res = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for row, g in ex.map(run_one, jobs, chunksize=4):
            res.setdefault(tuple(row[x] for x in ("source", "H", "W", "k", "tau", "polish")),
                           []).append((row, np.array(g)))
    summary = {}
    with open(os.path.join(OUT, name + "_runs.jsonl"), "w") as fh:
        print(f"{'src':>5} {'size':>6} {'k':>2} {'tau':>6} {'D':>2} | {'valid':>6} {'cost':>7} "
              f"{'fallbk':>6} {'mach%':>6} {'fid':>6} {'div':>6} {'ms':>5}")
        for c in cells:
            rows = [r for r, _ in res[c]]
            for r in rows:
                fh.write(json.dumps(r) + "\n")
            d = {"valid": float(np.mean([r["valid"] for r in rows])),
                 "cost": float(np.mean([r["cost"] for r in rows])),
                 "cost_sd": float(np.std([r["cost"] for r in rows])),
                 "fallback": float(np.mean([r["fallback"] for r in rows])),
                 "moves": float(np.mean([r["moves"] for r in rows])),
                 "machine_share": float(np.mean([r["machine_share"] for r in rows])),
                 "fidelity": float(np.mean([r["fidelity"] for r in rows])),
                 "time_ms": float(np.mean([r["time_ms"] for r in rows])),
                 "diversity": float(diversity.pairwise_diversity([g for _, g in res[c]]))}
            summary["|".join(map(str, c))] = d
            print(f"{c[0]:>5} {c[1]:>2}x{c[2]:<3} {c[3]:>2} {c[4]:>6g} {'D' if c[5] else '-':>2} | "
                  f"{d['valid']:>6.0%} {d['cost']:>7.1f} {d['fallback']:>6.0%} "
                  f"{d['machine_share']:>6.1%} {d['fidelity']:>6.3f} {d['diversity']:>6.3f} "
                  f"{d['time_ms']:>5.0f}")
    with open(os.path.join(OUT, name + ".json"), "w") as fh:
        json.dump({"config": vars(args), "summary": summary}, fh, indent=2)
    print(f"saved journal/wp2/results/{name}.json")


if __name__ == "__main__":
    main()
