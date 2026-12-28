"""WP2, domain 1: ordered lock-and-key dungeons.

For q = 1, 2, 3 key-door pairs, two draft sources (WFC drafts from the
dungeon example, and uniform 50/50 wall-floor noise), two sizes and two
temperatures, with Stage D (validity-preserving repair) on and off. Every run's
outcome is kept.

Metrics per run
  valid          ordered lock-and-key validity (pcg/lockkey.is_valid)
  solution       steps of the intended route P -> K1 -> D1 -> ... -> Dq -> goal
  walls_added    share of the support turned into wall to make the gates
  pruned         share of the support dropped as unreachable
  fidelity       share of 2x2 windows that are learned patterns (new tiles
                 scored as the example's key/door tiles)
  guard          the support was too shallow and every wall was opened
  time_ms        end-to-end PARLEY time (repair of a given draft)
Set-level: pairwise diversity (pcg.diversity) over the levels of a cell.

    python journal/wp2/run_lockkey.py --seeds 30
Writes journal/wp2/results/lockkey.json and lockkey_runs.jsonl
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from pcg import diversity, lockkey as LK, tiles as T, wfc  # noqa: E402

OUT = os.path.join(ROOT, "journal", "wp2", "results")


def fidelity(agent, g):
    a = agent.alias[g]
    code = (a[:-1, :-1] * agent._win_w[0] + a[:-1, 1:] * agent._win_w[1]
            + a[1:, :-1] * agent._win_w[2] + a[1:, 1:] * agent._win_w[3])
    return float(agent.valid_win[code].mean())


def drafts_for(source, S, seeds, model):
    if source == "wfc":
        return [model.generate(S, S, np.random.default_rng(1000 + s), max_restarts=30)[0]
                for s in range(seeds)]
    return [(np.random.default_rng(5000 + s).random((S, S)) < 0.5).astype(np.int64)
            for s in range(seeds)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--sizes", type=int, nargs="+", default=[16, 32])
    ap.add_argument("--qs", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--temps", type=float, nargs="+", default=[0.0, 2.0])
    ap.add_argument("--random-enemies", action="store_true",
                    help="enemies on random cells, as in the first runs (lockkey_first*)")
    args = ap.parse_args()
    out = "lockkey_first" if args.random_enemies else "lockkey"
    model = wfc.WFCModel(T.ZELDA_CANONICAL, N=2, periodic_input=True, symmetry=1)
    os.makedirs(OUT, exist_ok=True)
    runs_fh = open(os.path.join(OUT, out + "_runs.jsonl"), "w")
    summary = {}
    print(f"{'src':>5} {'S':>3} {'q':>2} {'tau':>4} {'D':>3} | {'valid':>6} {'sol':>6} "
          f"{'walls':>6} {'prune':>6} {'fid':>6} {'div':>6} {'ms':>6} {'guard':>5}")
    for source in ("wfc", "noise"):
        for S in args.sizes:
            drafts = drafts_for(source, S, args.seeds, model)
            for q in args.qs:
                agent = LK.LockKeyPARLEY(T.ZELDA_CANONICAL, q=q, enemy_auction=not args.random_enemies)
                for tau in args.temps:
                    for pol in (True, False):
                        rows, levels = [], []
                        for s in range(args.seeds):
                            t0 = time.perf_counter()
                            g, tel = agent.generate(S, S, np.random.default_rng(1000 + s),
                                                    init_grid=drafts[s], temp=tau, polish=pol)
                            ms = 1000 * (time.perf_counter() - t0)
                            last = agent.last
                            walls = int(((drafts[s] != T.Z_SOLID) & (g == T.Z_SOLID)).sum())
                            row = {"source": source, "S": S, "q": q, "tau": tau, "polish": pol,
                                   "seed": s, "valid": bool(LK.is_valid(g, q)),
                                   "solution": LK.solution_length(g, q),
                                   "support": int((g != T.Z_SOLID).sum()),
                                   "support_before": last["support_before"],
                                   "pruned": last["pruned"] / last["support_before"],
                                   "walls_added": walls / max(1, int((drafts[s] != T.Z_SOLID).sum())),
                                   "fidelity": fidelity(agent, g), "guard": last["guard"],
                                   "depth": last["depth"], "time_ms": ms,
                                   "polish_commits": tel["polish_commits"]}
                            rows.append(row)
                            levels.append(g)
                            runs_fh.write(json.dumps(row) + "\n")
                        key = f"{source}|{S}|{q}|{tau}|{'D' if pol else 'noD'}"
                        summary[key] = {
                            "valid": float(np.mean([r["valid"] for r in rows])),
                            "solution": float(np.mean([r["solution"] for r in rows])),
                            "walls_added": float(np.mean([r["walls_added"] for r in rows])),
                            "pruned": float(np.mean([r["pruned"] for r in rows])),
                            "fidelity": float(np.mean([r["fidelity"] for r in rows])),
                            "diversity": float(diversity.pairwise_diversity(levels)),
                            "time_ms": float(np.mean([r["time_ms"] for r in rows])),
                            "guard": float(np.mean([r["guard"] for r in rows])),
                            "depth": float(np.mean([r["depth"] for r in rows]))}
                        d = summary[key]
                        print(f"{source:>5} {S:>3} {q:>2} {tau:>4} {'D' if pol else '-':>3} | "
                              f"{d['valid']:>6.0%} {d['solution']:>6.1f} {d['walls_added']:>6.1%} "
                              f"{d['pruned']:>6.1%} {d['fidelity']:>6.3f} {d['diversity']:>6.3f} "
                              f"{d['time_ms']:>6.0f} {d['guard']:>5.0%}", flush=True)
    runs_fh.close()
    with open(os.path.join(OUT, out + ".json"), "w") as fh:
        json.dump({"config": vars(args), "summary": summary}, fh, indent=2)
    print(f"saved journal/wp2/results/{out}.json")


if __name__ == "__main__":
    main()
