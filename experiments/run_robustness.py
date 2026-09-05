"""Robustness to the input example: repeat the Zelda comparison on a second,
structurally different designed example (Table 6)."""
import argparse, json, os
import numpy as np
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pcg import tiles, wfc, zelda, parley, baselines

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--size", type=int, default=16); args = ap.parse_args()
    H = W = args.size
    inp = tiles.ZELDA_CANONICAL_2
    model = wfc.WFCModel(inp, N=2, periodic_input=True, symmetry=1)
    agent = parley.PARLEY(inp)
    res = {"Vanilla WFC": [], "Constrained WFC": [], "PARLEY (ours)": []}
    for s in range(args.seeds):
        g0, _ = model.generate(H, W, np.random.default_rng(1000 + s), max_restarts=30)
        res["Vanilla WFC"].append(zelda.evaluate(g0))
        res["Constrained WFC"].append(
            zelda.evaluate(baselines.constrained_wfc(model, H, W, np.random.default_rng(2000 + s))[0]))
        gm, _ = agent.generate(H, W, np.random.default_rng(1000 + s), init_grid=g0, temp=2.0)
        res["PARLEY (ours)"].append(zelda.evaluate(gm))
    out = {}
    print(f"{'Method':<18}{'Play':>6}{'Excl1':>7}{'Reach':>7}{'1-reg':>7}{'Fit':>7}")
    for m, rows in res.items():
        d = {k: float(np.mean([r[k2] for r in rows])) for k, k2 in
             [("playable", "playable"), ("exactly_one", "exactly_one"),
              ("reachable", "reachable_key_door"), ("single_region", "single_region"),
              ("fitness", "fitness")]}
        out[m] = d
        print(f"{m:<18}{d['playable']:>5.0%}{d['exactly_one']:>7.0%}{d['reachable']:>7.0%}"
              f"{d['single_region']:>7.0%}{d['fitness']:>7.3f}")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results", "robustness.json"), "w"), indent=2)
    print("saved results/robustness.json")


if __name__ == "__main__":
    main()
