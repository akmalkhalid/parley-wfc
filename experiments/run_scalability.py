"""Scalability of PARLEY across level sizes (Table 4 / Fig).

PARLEY is measured directly. Search-baseline times are *projected* as the
measured search time at 16x16 scaled by the measured WFC unit-generation cost
at each size (each search evaluation is a full WFC generation), matching the
paper. Pass --measure-search to instead measure a full search run per size
(very slow).
"""
import argparse, json, os, time
import numpy as np
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pcg import tiles, wfc, zelda, parley

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--sizes", type=int, nargs="+", default=[16, 24, 32, 48, 64])
    ap.add_argument("--ea16", type=float, default=61.4, help="measured EA time at 16x16 (s)")
    args = ap.parse_args()
    inp = tiles.ZELDA_CANONICAL
    model = wfc.WFCModel(inp, N=2, periodic_input=True, symmetry=1)
    agent = parley.PARLEY(inp)
    out = {}
    print(f"{'size':>6}{'Play':>7}{'Fit':>7}{'PARLEY':>10}{'WFCgen':>10}{'EA(proj)':>10}")
    base_gen = None
    for S in args.sizes:
        pt, pf, pl, wt = [], [], [], []
        for s in range(args.seeds):
            t = time.perf_counter()
            g0, _ = model.generate(S, S, np.random.default_rng(2000 + s), max_restarts=30)
            wt.append(time.perf_counter() - t)
            t = time.perf_counter()
            gm, _ = agent.generate(S, S, np.random.default_rng(2000 + s), init_grid=g0, temp=2.0)
            pt.append(time.perf_counter() - t)
            e = zelda.evaluate(gm); pf.append(e["fitness"]); pl.append(e["playable"])
        wfc_gen = float(np.mean(wt))
        if base_gen is None:
            base_gen = wfc_gen
        ea_proj = args.ea16 * (wfc_gen / base_gen)
        d = {"cells": S * S, "playable": float(np.mean(pl)), "fitness": float(np.mean(pf)),
             "parley_time_ms": float(np.mean(pt) * 1000), "wfc_gen_ms": wfc_gen * 1000,
             "ea_projected_s": ea_proj}
        out[str(S)] = d
        print(f"{str(S)+'^2':>6}{d['playable']:>6.0%}{d['fitness']:>7.3f}"
              f"{d['parley_time_ms']:>8.0f}ms{d['wfc_gen_ms']:>8.0f}ms{ea_proj:>8.0f}s")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results", "scalability.json"), "w"), indent=2)
    print("saved results/scalability.json")


if __name__ == "__main__":
    main()
