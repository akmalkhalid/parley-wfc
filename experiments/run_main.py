"""Main comparison on the Zelda domain (Table 1 in the paper).

By default this runs only the fast methods (Vanilla WFC, Constrained WFC,
PARLEY). Add --full to also run the slow search baselines (Evolutionary WFC
and Random search), each ~1 minute per level.

    python experiments/run_main.py --seeds 30
    python experiments/run_main.py --seeds 30 --full
"""
import argparse
import json
import os
import numpy as np
from scipy.stats import mannwhitneyu

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pcg import tiles, wfc, zelda, parley, baselines

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def summarize(rows):
    f = np.array([r["fitness"] for r in rows])
    return {
        "playable": float(np.mean([r["playable"] for r in rows])),
        "exactly_one": float(np.mean([r["exactly_one"] for r in rows])),
        "reachable": float(np.mean([r["reachable_key_door"] for r in rows])),
        "single_region": float(np.mean([r["single_region"] for r in rows])),
        "fitness_mean": float(f.mean()),
        "fitness_std": float(f.std()),
        "fitness": f.tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--size", type=int, default=16)
    ap.add_argument("--temp", type=float, default=2.0)
    ap.add_argument("--full", action="store_true", help="also run EA and random (slow)")
    args = ap.parse_args()

    H = W = args.size
    inp = tiles.ZELDA_CANONICAL
    model = wfc.WFCModel(inp, N=2, periodic_input=True, symmetry=1)
    agent = parley.PARLEY(inp)

    methods = {"Vanilla WFC": [], "Constrained WFC": [], "PARLEY (ours)": []}
    if args.full:
        methods["Evolutionary WFC"] = []
        methods["Random search"] = []

    for s in range(args.seeds):
        g0, _ = model.generate(H, W, np.random.default_rng(1000 + s), max_restarts=30)
        methods["Vanilla WFC"].append(zelda.evaluate(g0))
        methods["Constrained WFC"].append(
            zelda.evaluate(baselines.constrained_wfc(model, H, W, np.random.default_rng(2000 + s))[0]))
        gm, _ = agent.generate(H, W, np.random.default_rng(1000 + s), init_grid=g0, temp=args.temp)
        methods["PARLEY (ours)"].append(zelda.evaluate(gm))
        if args.full:
            g, _, _ = baselines.evolutionary_wfc(H, W, np.random.default_rng(3000 + s))
            methods["Evolutionary WFC"].append(zelda.evaluate(g))
            g2, _, _ = baselines.random_search(H, W, np.random.default_rng(4000 + s))
            methods["Random search"].append(zelda.evaluate(g2))
        print(f"seed {s + 1}/{args.seeds} done", end="\r", flush=True)
    print()

    summ = {m: summarize(rows) for m, rows in methods.items()}

    # statistics vs PARLEY
    pf = np.array(summ["PARLEY (ours)"]["fitness"])
    stats = {}
    for m in methods:
        if m == "PARLEY (ours)":
            continue
        bf = np.array(summ[m]["fitness"])
        try:
            U, p = mannwhitneyu(pf, bf, alternative="greater")
            A = U / (len(pf) * len(bf))
        except ValueError:
            p, A = 1.0, 0.5
        stats[m] = {"p": float(p), "A12": float(A)}

    print(f"\n{'Method':<18}{'Play':>6}{'Excl1':>7}{'Reach':>7}{'1-reg':>7}{'Fitness':>9}")
    order = ["Random search", "Vanilla WFC", "Evolutionary WFC", "Constrained WFC", "PARLEY (ours)"]
    for m in [x for x in order if x in summ]:
        d = summ[m]
        print(f"{m:<18}{d['playable']:>5.0%}{d['exactly_one']:>7.0%}{d['reachable']:>7.0%}"
              f"{d['single_region']:>7.0%}{d['fitness_mean']:>7.3f}")
    print("\nvs PARLEY (Mann-Whitney one-sided, Vargha-Delaney A12):")
    for m, st in stats.items():
        print(f"  {m:<18} p={st['p']:.2e}  A12={st['A12']:.3f}")

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    out = {"summary": {m: {k: v for k, v in d.items() if k != "fitness"} for m, d in summ.items()},
           "stats": stats, "config": vars(args)}
    with open(os.path.join(HERE, "results", "main.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("\nsaved results/main.json")


if __name__ == "__main__":
    main()
