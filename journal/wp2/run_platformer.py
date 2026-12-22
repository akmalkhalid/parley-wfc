"""WP2, domain 3: side-view platformer with a traversal certificate.

Sizes 12x32 and 16x48, two draft sources (WFC drafts of the platformer example,
non-periodic; and uniform 50/50 solid-air noise), tau 0 and 2, Stage D on
and off, 30 seeds per cell.

Metrics per run
  valid        full validity under the movement model (pcg/platformer.is_valid:
               reachability search, independent of the certificate)
  cert_valid   the certificate (golden-path moves) still holds
  moves, jumps, falls, longest_jump (columns)
  carved       share of cells changed to realise the golden path
  reach_share  share of standing cells reachable from the start (room to explore)
  fidelity     share of 2x2 windows that are learned (non-periodic) patterns
  time_ms      PARLEY time for one level
Set-level: pairwise diversity.

    python journal/wp2/run_platformer.py --seeds 30 --workers 2
Writes journal/wp2/results/platformer.json and platformer_runs.jsonl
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
from pcg import diversity, platformer as PL, wfc  # noqa: E402

OUT = os.path.join(ROOT, "journal", "wp2", "results")


def fidelity(agent, g):
    code = (g[:-1, :-1] * agent._win_w[0] + g[:-1, 1:] * agent._win_w[1]
            + g[1:, :-1] * agent._win_w[2] + g[1:, 1:] * agent._win_w[3])
    return float(agent.valid_win[code].mean())


def draft(source, H, W, s):
    if source == "wfc":
        model = wfc.WFCModel(PL.PLATFORMER_EXAMPLE, N=2, periodic_input=False, symmetry=1)
        return model.generate(H, W, np.random.default_rng(1000 + s), max_restarts=30)[0]
    return (np.random.default_rng(5000 + s).random((H, W)) < 0.5).astype(np.int64)


def run_one(job):
    source, H, W, tau, pol, s = job
    agent = PL.PlatformerPARLEY()
    d = draft(source, H, W, s)
    t0 = time.perf_counter()
    g, tel = agent.generate(H, W, np.random.default_rng(1000 + s), init_grid=d, temp=tau,
                            polish=pol)
    ms = 1000 * (time.perf_counter() - t0)
    cert = agent.certificate
    start = PL.find(g, PL.P_START)[0]
    stand = [(r, c) for r in range(H - 1) for c in range(W) if PL.standing(g, r, c)]
    reach = PL.reachable(g, start)
    row = {"source": source, "H": H, "W": W, "tau": tau, "polish": pol, "seed": s,
           "valid": bool(PL.is_valid(g)), "cert_valid": bool(agent.is_valid(g)),
           "moves": len(cert), "jumps": agent.last["jumps"], "falls": agent.last["falls"],
           "longest_jump": max((abs(m[1][1] - m[0][1]) for m in cert if m[2] == "jump"), default=0),
           "carved": agent.last["carved"] / (H * W),
           "reach_share": len(reach) / max(1, len(stand)),
           "fidelity": fidelity(agent, g), "time_ms": ms,
           "polish_commits": tel["polish_commits"]}
    return row, g.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    cells = [(src, H, W, tau, pol) for src in ("wfc", "noise") for H, W in ((12, 32), (16, 48))
             for tau in (0.0, 2.0) for pol in (True, False)]
    jobs = [c + (s,) for c in cells for s in range(args.seeds)]
    res = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for row, g in ex.map(run_one, jobs, chunksize=4):
            res.setdefault(tuple(row[k] for k in ("source", "H", "W", "tau", "polish")),
                           []).append((row, np.array(g)))
    summary = {}
    with open(os.path.join(OUT, "platformer_runs.jsonl"), "w") as fh:
        print(f"{'src':>5} {'size':>6} {'tau':>4} {'D':>2} | {'valid':>6} {'cert':>5} {'moves':>6} "
              f"{'jumps':>6} {'maxJ':>5} {'carved':>7} {'reach':>6} {'fid':>6} {'div':>6} {'ms':>5}")
        for c in cells:
            rows = [r for r, _ in res[c]]
            for r in rows:
                fh.write(json.dumps(r) + "\n")
            mean = lambda k: float(np.mean([r[k] for r in rows]))  # noqa: E731
            d = {k: mean(k) for k in ("valid", "cert_valid", "moves", "jumps", "falls",
                                      "longest_jump", "carved", "reach_share", "fidelity", "time_ms")}
            d["diversity"] = float(diversity.pairwise_diversity([g for _, g in res[c]]))
            summary["|".join(map(str, c))] = d
            print(f"{c[0]:>5} {c[1]:>2}x{c[2]:<3} {c[3]:>4} {'D' if c[4] else '-':>2} | "
                  f"{d['valid']:>6.0%} {d['cert_valid']:>5.0%} {d['moves']:>6.1f} {d['jumps']:>6.1f} "
                  f"{d['longest_jump']:>5.1f} {d['carved']:>7.1%} {d['reach_share']:>6.1%} "
                  f"{d['fidelity']:>6.3f} {d['diversity']:>6.3f} {d['time_ms']:>5.0f}")
    with open(os.path.join(OUT, "platformer.json"), "w") as fh:
        json.dump({"config": vars(args), "summary": summary}, fh, indent=2)
    print("saved journal/wp2/results/platformer.json")


if __name__ == "__main__":
    main()
