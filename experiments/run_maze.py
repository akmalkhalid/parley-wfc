"""Maze control: PARLEY does no harm where WFC already succeeds (Table 5)."""
import argparse, json, os
import numpy as np
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pcg import tiles, wfc, zelda, parley

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--size", type=int, default=16); args = ap.parse_args()
    H = W = args.size
    inp = tiles.MAZE_CANONICAL
    model = wfc.WFCModel(inp, N=2, periodic_input=True, symmetry=2)
    agent = parley.PARLEY(inp)
    res = {"Vanilla WFC": [], "PARLEY (ours)": []}
    for s in range(args.seeds):
        g0, _ = model.generate(H, W, np.random.default_rng(5000 + s), max_restarts=30)
        res["Vanilla WFC"].append(zelda.evaluate_maze(g0))
        gm, _ = agent.generate(H, W, np.random.default_rng(5000 + s), init_grid=g0)
        res["PARLEY (ours)"].append(zelda.evaluate_maze(gm))
    out = {}
    print(f"{'Method':<16}{'Fit':>7}{'1-reg':>8}{'Connect':>9}{'Valid':>7}")
    for m, rows in res.items():
        d = {"fitness": float(np.mean([r["fitness"] for r in rows])),
             "single_region": float(np.mean([r["single_region"] for r in rows])),
             "connectivity": float(np.mean([r["connectivity"] for r in rows])),
             "valid": float(np.mean([r["valid"] for r in rows]))}
        out[m] = d
        print(f"{m:<16}{d['fitness']:>7.3f}{d['single_region']:>7.0%}{d['connectivity']:>9.3f}{d['valid']:>6.0%}")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results", "maze.json"), "w"), indent=2)
    print("saved results/maze.json")


if __name__ == "__main__":
    main()
