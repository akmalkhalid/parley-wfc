"""WP3a: complete-solver baselines (CP-SAT and clingo ASP) on the dungeon domain.

Every solver gets the same WFC draft PARLEY repairs, the same enemy count PARLEY
placed on it, and the same global constraints (exactly one player, key and door;
one connected passable region; reachability from the player). Variants:

  ASP-repair    clingo, fewest passability changes to the draft, then most valid 2x2 windows
  ASP-fidelity  clingo, most valid windows, then fewest changes
  CPSAT-repair  CP-SAT, same lexicographic objectives as ASP-repair
  CPSAT-fidelity CP-SAT, same as ASP-fidelity
  ASP-repair-cg core-guided clingo (pcg/asp.py strategy "usc-anytime"), objective of ASP-repair
  ASP-budget    clingo, most valid windows with at most as many changes as PARLEY made
  ASP-wfc, CPSAT-wfc (16x16 only)  every window a learned pattern (hard), fewest changes;
                ASP-wfc-pf is the same with a mixed solver portfolio

Each solver run has a wall-clock limit (default 60 s) on the 2-core workspace and
records every improving solution, so results at 1, 10 and 30 s are read from the
same run. PARLEY (tau = 0 and 2, Stage D on) runs on the same drafts.

    python journal/wp3/run_solver_baseline.py                 # ~2 h
    python journal/wp3/run_solver_baseline.py --sizes 16 --seeds 2 --limit 5   # smoke test
    python journal/wp3/run_solver_baseline.py --limit 600 --threads 4 --seeds 3 --seeds64 3 \
        --out solver_runs_long.jsonl                          # long-budget run

Appends one JSON line per run to results/solver_runs.jsonl (resumable: runs
already in the file are skipped).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from pcg import asp, cpsat, parley, tiles as T, wfc, zelda  # noqa: E402

RES = os.path.join(ROOT, "journal", "wp3", "results")


def fidelity(agent, g):
    g = g.astype(np.int64)
    code = (g[:-1, :-1] * agent._win_w[0] + g[:-1, 1:] * agent._win_w[1]
            + g[1:, :-1] * agent._win_w[2] + g[1:, 1:] * agent._win_w[3])
    return float(agent.valid_win[code].mean())


def measure(agent, g, draft):
    ev = zelda.evaluate(g)
    pas = np.isin(g, T.ZELDA_PASSABLE)
    return {"valid": bool(agent.is_valid(g)), "playable": bool(ev["playable"]),
            "fitness": float(ev["fitness"]), "fidelity": fidelity(agent, g),
            "changes": int(np.sum(pas != np.isin(draft, T.ZELDA_PASSABLE))),
            "floor_frac": float(pas.mean()), "n_enemy": int(ev["n_enemy"]),
            "path_len": int(ev["path_len"]), "grid": g.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[16, 32, 64])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seeds64", type=int, default=5)
    ap.add_argument("--limit", type=float, default=60.0)
    ap.add_argument("--threads", type=int, default=2, help="clingo threads")
    ap.add_argument("--methods", nargs="+", help="only these solver variants")
    ap.add_argument("--out", default="solver_runs.jsonl")
    args = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    out = os.path.join(RES, args.out)
    done = set()
    if os.path.exists(out):
        for line in open(out):
            r = json.loads(line)
            done.add((r["method"], r["size"], r["seed"]))

    def save(row):
        with open(out, "a") as fh:
            fh.write(json.dumps(row) + "\n")

    inp = T.ZELDA_CANONICAL
    agent = parley.PARLEY(inp)
    model = wfc.WFCModel(inp, N=2, periodic_input=True, symmetry=1)
    for S in args.sizes:
        n = args.seeds64 if S == 64 else args.seeds
        for s in range(n):
            draft = model.generate(S, S, np.random.default_rng(1000 + s), max_restarts=30)[0]
            ne = None
            for tau in (0.0, 2.0):
                g, tel = agent.generate(S, S, np.random.default_rng(1000 + s), init_grid=draft, temp=tau)
                if tau == 0.0:
                    budget = measure(agent, g, draft)["changes"]
                    ne = int((g == T.Z_ENEMY).sum())
                name = f"PARLEY tau={tau:g}"
                if (name, S, s) not in done:
                    save({"method": name, "size": S, "seed": s, "status": "done",
                          "time": tel["time"], "trace": [], **measure(agent, g, draft)})
            variants = [("ASP-repair", asp.solve_dungeon, {"mode": "repair", "hint": False}),
                        ("ASP-fidelity", asp.solve_dungeon, {"mode": "fidelity", "hint": False}),
                        ("CPSAT-repair", cpsat.solve_dungeon, {"mode": "repair"}),
                        ("CPSAT-fidelity", cpsat.solve_dungeon, {"mode": "fidelity"})]
            if S == 16 or (args.methods and "ASP-wfc-pf" in args.methods):
                variants += [("ASP-wfc", asp.solve_dungeon, {"mode": "wfc", "hint": False}),
                             ("ASP-wfc-pf", asp.solve_dungeon,
                              {"mode": "wfc", "hint": False, "strategy": "bb-model"}),
                             ("CPSAT-wfc", cpsat.solve_dungeon, {"mode": "wfc"})]
            variants += [("ASP-repair-cg", asp.solve_dungeon,
                          {"mode": "repair", "hint": False, "strategy": "usc-anytime"}),
                         ("ASP-budget", asp.solve_dungeon,
                          {"mode": "fidelity", "hint": False, "strategy": "bb-model",
                           "max_changes": budget})]
            for name, fn, kw in variants:
                if args.methods and name not in args.methods:
                    continue
                if fn is asp.solve_dungeon:
                    kw = {**kw, "threads": args.threads}
                if (name, S, s) in done:
                    continue
                trace = []
                g, st = fn(agent, draft, ne, time_limit=args.limit, seed=s, trace=trace, **kw)
                row = {"method": name, "size": S, "seed": s, "status": st["status"],
                       "time": st["time"], "limit": args.limit, "trace": trace,
                       "bound": st.get("bound"), "n_enemy_target": ne}
                if g is not None:
                    row.update(measure(agent, g, draft))
                save(row)
                print(f"{S:>3} seed {s:>2} {name:<15} {st['status']:<9} {st['time']:6.1f}s "
                      + (f"fid {row['fidelity']:.3f} changes {row['changes']:>4} valid {row['valid']}"
                         if g is not None else ""), flush=True)


if __name__ == "__main__":
    main()
