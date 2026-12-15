"""WP2, domain 2: Sokoban with a solvability certificate.

For m = 1, 2, 3 boxes, two draft sources (WFC drafts from the Sokoban example,
and uniform 50/50 wall-floor noise), sizes 10x10 and 14x14 and tau 0 and 2,
with Stage D (validity-preserving repair) on and off.

Metrics per run
  valid        counts, one region, non-trivial, and the stored certificate
               solves the level (pcg/sokoban.is_valid)
  optimal      minimum number of pushes from the exact solver (Stage D on
               only; state cap 300k; None if the cap is hit)
  cert_pushes  pushes in the certificate; cert_moves walking steps + pushes
  boxes_off    boxes that start off a goal
  fidelity     share of 2x2 windows that are learned patterns
  time_ms      PARLEY time for one level
Set-level: pairwise diversity.

    python journal/wp2/run_sokoban.py --seeds 30 --workers 2
    python journal/wp2/run_sokoban.py --seeds 30 --workers 2 --variant first --no-ablation
Writes journal/wp2/results/sokoban[_first].json and sokoban[_first]_runs.jsonl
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
from pcg import diversity, sokoban as SK, wfc  # noqa: E402

OUT = os.path.join(ROOT, "journal", "wp2", "results")


def fidelity(agent, g):
    a = agent.alias[g]
    code = (a[:-1, :-1] * agent._win_w[0] + a[:-1, 1:] * agent._win_w[1]
            + a[1:, :-1] * agent._win_w[2] + a[1:, 1:] * agent._win_w[3])
    return float(agent.valid_win[code].mean())


def draft(source, S, s):
    if source == "wfc":
        model = wfc.WFCModel(SK.SOKOBAN_EXAMPLE, N=2, periodic_input=True, symmetry=1)
        return model.generate(S, S, np.random.default_rng(1000 + s), max_restarts=30)[0]
    return (np.random.default_rng(5000 + s).random((S, S)) < 0.5).astype(np.int64)


def run_one(job):
    source, S, m, tau, pol, s, variant = job
    agent = SK.SokobanPARLEY(m=m, **(SK.SokobanPARLEY.FIRST_VERSION if variant == "first" else {}))
    d = draft(source, S, s)
    t0 = time.perf_counter()
    g, tel = agent.generate(S, S, np.random.default_rng(1000 + s), init_grid=d, temp=tau,
                            polish=pol)
    ms = 1000 * (time.perf_counter() - t0)
    row = {"source": source, "S": S, "m": m, "tau": tau, "polish": pol, "seed": s,
           "valid": bool(SK.is_valid(g, agent.certificate)),
           "cert_pushes": len(agent.certificate),
           "cert_moves": SK.certificate_moves(g, agent.certificate),
           "boxes_off": agent.last["boxes_off_goal"], "guard": agent.last["guard"],
           "fidelity": fidelity(agent, g), "time_ms": ms,
           "polish_commits": tel["polish_commits"], "optimal": None, "solve_s": None}
    if pol:
        t1 = time.perf_counter()
        st = {}
        row["optimal"] = SK.solve(g, stats=st)
        row["solve_s"] = time.perf_counter() - t1
        row["solver_states"] = st.get("states")
    return row, g.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--sizes", type=int, nargs="+", default=[10, 14])
    ap.add_argument("--ms", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--temps", type=float, nargs="+", default=[0.0, 2.0])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--variant", choices=["final", "first"], default="final",
                    help="final: current defaults; first: SokobanPARLEY.FIRST_VERSION")
    ap.add_argument("--no-ablation", action="store_true",
                    help="run Stage D on only (skip the Stage D off cells)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    pols = (True,) if args.no_ablation else (True, False)
    cells = [(src, S, m, tau, pol) for src in ("wfc", "noise") for S in args.sizes
             for m in args.ms for tau in args.temps for pol in pols]
    jobs = [c + (s, args.variant) for c in cells for s in range(args.seeds)]
    tag = "" if args.variant == "final" else "_first"
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for row, g in ex.map(run_one, jobs, chunksize=4):
            results.setdefault(tuple(row[k] for k in ("source", "S", "m", "tau", "polish")),
                               []).append((row, np.array(g)))
    summary = {}
    with open(os.path.join(OUT, f"sokoban{tag}_runs.jsonl"), "w") as fh:
        print(f"{'src':>5} {'S':>3} {'m':>2} {'tau':>4} {'D':>2} | {'valid':>6} {'solved':>7} "
              f"{'opt':>5} {'triv':>5} {'cert':>5} {'moves':>6} {'off':>4} {'fid':>6} "
              f"{'div':>6} {'ms':>5}")
        for c in cells:
            rows = [r for r, _ in results[c]]
            for r in rows:
                fh.write(json.dumps(r) + "\n")
            opts = [r["optimal"] for r in rows if r["optimal"] is not None]
            d = {"valid": float(np.mean([r["valid"] for r in rows])),
                 "solver_checked": len(opts) / len(rows) if c[4] else None,
                 "solver_solvable": (float(np.mean([o > 0 for o in opts])) if opts else None),
                 "optimal_mean": float(np.mean(opts)) if opts else None,
                 "trivial_share": float(np.mean([o <= 2 for o in opts])) if opts else None,
                 "solver_states": (float(np.median([r["solver_states"] for r in rows
                                                    if r.get("solver_states") is not None]))
                                   if c[4] else None),
                 "cert_pushes": float(np.mean([r["cert_pushes"] for r in rows])),
                 "cert_moves": float(np.mean([r["cert_moves"] for r in rows])),
                 "boxes_off": float(np.mean([r["boxes_off"] for r in rows])),
                 "fidelity": float(np.mean([r["fidelity"] for r in rows])),
                 "diversity": float(diversity.pairwise_diversity([g for _, g in results[c]])),
                 "time_ms": float(np.mean([r["time_ms"] for r in rows])),
                 "guard": float(np.mean([r["guard"] for r in rows]))}
            summary["|".join(map(str, c))] = d
            f = lambda v, fmt: format(v, fmt) if v is not None else "-"  # noqa: E731
            print(f"{c[0]:>5} {c[1]:>3} {c[2]:>2} {c[3]:>4} {'D' if c[4] else '-':>2} | "
                  f"{d['valid']:>6.0%} {f(d['solver_solvable'], '>7.0%')} "
                  f"{f(d['optimal_mean'], '>5.1f')} {f(d['trivial_share'], '>5.0%')} "
                  f"{d['cert_pushes']:>5.1f} {d['cert_moves']:>6.1f} {d['boxes_off']:>4.1f} "
                  f"{d['fidelity']:>6.3f} {d['diversity']:>6.3f} {d['time_ms']:>5.0f}")
    with open(os.path.join(OUT, f"sokoban{tag}.json"), "w") as fh:
        json.dump({"config": vars(args), "summary": summary}, fh, indent=2)
    print(f"saved journal/wp2/results/sokoban{tag}.json")


if __name__ == "__main__":
    main()
