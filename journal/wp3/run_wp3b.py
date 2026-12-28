"""WP3b: the remaining baselines on the dungeon domain.

Same WFC drafts and seeds as run_solver_baseline.py. Methods that repair a draft
get PARLEY's (tau = 0) enemy count on that draft, as the solvers did.

  PARLEY tau=0, 2     Stage D on
  PARLEY-random tau=0, 2  the same with enemies placed at random (PARLEY before WP3b)
  Keep-largest        keep the largest open region, wall off the rest, random entities
  MGM, DSA            classic DCOP algorithms on one shared utility (pcg/dcop.py)
  EA-repair           genetic algorithm on the draft, --limit seconds
  EA-budget           the same with at most as many changes as PARLEY made
  PCGRL-<n>           narrow PCGRL policy, training seed n (train_pcgrl.py)
  Hetero-<kind>       PARLEY with unlike agents (pcg/hetero.py), tau = 0
  Hybrid              PARLEY tau = 0, then CP-SAT warm-started from it, --limit seconds
Whole-level generators (no shared draft):
  cWFC-retry          constrained WFC restarted until valid, --limit seconds
  EWFC                Evolutionary WFC as published; EWFC-best keeps its best level
  EWFC+               Evolutionary WFC with PARLEY's example, count repair, connectivity term

    python journal/wp3/run_wp3b.py --workers 3                      # everything, resumable
    python journal/wp3/run_wp3b.py --sizes 16 --seeds 2 --limit 5 --out smoke.jsonl
Appends to results/wp3b_runs.jsonl.
"""
import argparse
import glob
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_solver_baseline import RES, measure  # noqa: E402
from pcg import baselines, dcop, hetero, parley, strong_baselines as SB, tiles as T, wfc, zelda  # noqa: E402

INP = T.ZELDA_CANONICAL
AGENT = parley.PARLEY(INP)
MODEL = wfc.WFCModel(INP, N=2, periodic_input=True, symmetry=1)
QUICK = ["PARLEY tau=0", "PARLEY tau=2", "PARLEY-random tau=0", "PARLEY-random tau=2", "Keep-largest", "MGM", "DSA",
         "Hetero-ability", "Hetero-preference", "Hetero-role"]
SLOW = ["cWFC-retry", "EA-repair", "EA-budget", "EWFC", "EWFC+"]


def get_draft(S, s):
    path = os.path.join(RES, "drafts", f"{S}_{s}.npy")
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        g = MODEL.generate(S, S, np.random.default_rng(1000 + s), max_restarts=30)[0]
        tmp = f"{path}.{os.getpid()}.npy"
        np.save(tmp, g.astype(np.int8))
        os.replace(tmp, path)
    return np.load(path).astype(np.int64)


def published_ewfc(S, s):
    """baselines.evolutionary_wfc with the seeds of WP0; also its best level."""
    best = [-1.0, None]
    real = zelda.evaluate

    def spy(g):
        ev = real(g)
        if ev["fitness"] > best[0]:
            best[:] = [ev["fitness"], np.array(g)]
        return ev
    baselines.zelda.evaluate = spy
    try:
        t0 = time.perf_counter()
        g, _, tel = baselines.evolutionary_wfc(S, S, np.random.default_rng(3000 + s))
        sec = time.perf_counter() - t0
    finally:
        baselines.zelda.evaluate = real
    return [("EWFC", g, {"time": sec, **tel}), ("EWFC-best", best[1], {"time": sec, **tel})]


def run_one(job):
    name, S, s, limit = job
    d = get_draft(S, s)
    base, tb = AGENT.generate(S, S, np.random.default_rng(1000 + s), init_grid=d, temp=0.0)
    ne = int((base == T.Z_ENEMY).sum())
    budget = int(((base != T.Z_SOLID) != (d != T.Z_SOLID)).sum())
    rng = np.random.default_rng(1000 + s)
    trace, extra = [], {}
    if name.startswith("PARLEY-random"):
        out = [(name, *parley.PARLEY(INP, enemy_auction=False).generate(
            S, S, rng, init_grid=d, temp=float(name[-1])))]
    elif name.startswith("PARLEY"):
        out = [(name, *AGENT.generate(S, S, rng, init_grid=d, temp=float(name[-1])))]
    elif name == "Keep-largest":
        out = [(name, *SB.keep_largest(d, rng, ne))]
    elif name in ("MGM", "DSA"):
        dcop.solve(AGENT, d[:8, :8], np.random.default_rng(0), 3, method=name.lower())   # compile
        out = [(name, *dcop.solve(AGENT, d, rng, ne, method=name.lower(), time_limit=limit))]
    elif name.startswith("Hetero"):
        out = [(name, *hetero.HeteroPARLEY(INP, name[7:]).generate(S, S, rng, init_grid=d, temp=0.0))]
    elif name in ("EA-repair", "EA-budget"):
        dcop.utility(d, AGENT.valid_win.astype(np.int64), AGENT.num_tiles, 5.0, 5.0, ne)
        out = [(name, *SB.evolutionary_repair(AGENT, d, rng, ne, time_limit=limit, trace=trace,
                                              max_changes=budget if name == "EA-budget" else None))]
    elif name == "cWFC-retry":
        out = [(name, *SB.constrained_retry(AGENT, MODEL, S, S, np.random.default_rng(2000 + s), limit))]
    elif name == "EWFC":
        out = published_ewfc(S, s)
    elif name == "EWFC+":
        out = [(name, *SB.evolutionary_wfc_plus(AGENT, S, S, np.random.default_rng(3000 + s)))]
    elif name.startswith("PCGRL"):
        from pcg import pcgrl
        p = pcgrl.load(os.path.join(RES, f"pcgrl_seed{name[6:]}.pkl"))
        out = [(name, *pcgrl.repair(AGENT, p, d, ne, rng))]
    elif name == "Hybrid":
        from pcg import cpsat
        g, st = cpsat.solve_dungeon(AGENT, d, ne, mode="fidelity", time_limit=limit, seed=s,
                                    hint_grid=base, trace=trace)
        extra = {"status": st["status"], "parley_time": tb["time"]}
        out = [(name, g, {"time": st["time"]})]
    rows = []
    for nm, g, tel in out:
        row = {"method": nm, "size": S, "seed": s, "n_enemy_target": ne, "trace": trace, **extra,
               **{k: v for k, v in tel.items() if isinstance(v, (int, float))}}
        if g is not None:
            row.update(measure(AGENT, np.asarray(g), d))
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[16, 32, 64])
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--seeds64", type=int, default=10)
    ap.add_argument("--limit", type=float, default=60.0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--methods", nargs="+")
    ap.add_argument("--out", default="wp3b_runs.jsonl")
    a = ap.parse_args()
    path = os.path.join(RES, a.out)
    done = set()
    if os.path.exists(path):
        with open(path) as fh:
            done = {(r["method"], r["size"], r["seed"]) for r in map(json.loads, fh)}
    rl = sorted("PCGRL-" + re.search(r"seed(\d+)", f)[1]
                for f in glob.glob(os.path.join(RES, "pcgrl_seed*.pkl")))
    names = a.methods or QUICK + rl + SLOW + ["Hybrid"]
    jobs = []
    for name in names:
        for S in a.sizes:
            if name in ("EWFC", "EWFC+") and S > 16:
                continue                    # 1,000 WFC runs per level
            if name == "cWFC-retry" and S > 32:
                continue                    # one WFC run takes ~13 s
            n = a.seeds64 if S == 64 else a.seeds
            jobs += [(name, S, s, a.limit) for s in range(n) if (name, S, s) not in done]
    print(f"{len(jobs)} jobs", flush=True)
    with ProcessPoolExecutor(a.workers) as ex, open(path, "a") as fh:
        for f in as_completed([ex.submit(run_one, j) for j in jobs]):
            for r in f.result():
                fh.write(json.dumps(r) + "\n")
                fh.flush()
                if r["method"] not in QUICK:
                    print(f"{r['size']:>3} {r['seed']:>3} {r['method']:<18} {r['time']:7.2f}s "
                          + (f"valid {r['valid']} fid {r['fidelity']:.3f} changes {r['changes']}"
                             if "valid" in r else "no level"), flush=True)


if __name__ == "__main__":
    main()
