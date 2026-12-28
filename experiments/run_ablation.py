"""Ablation of PARLEY's negotiation phases (Table 2)."""
import argparse, json, os
import numpy as np
from scipy.stats import mannwhitneyu
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pcg import tiles, wfc, zelda, parley

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VARIANTS = {
    "Full PARLEY": {},
    "- Phase A (local repair)": {"do_local": False},
    "- Phase B (connectivity)": {"do_connect": False},
    "- Phase C (bidding->random)": {"resource_mode": "random"},
    "- Enemy bids (random enemy cells)": {"enemy_auction": False},
    "- Stage D (validity-preserving repair)": {"polish": False},
}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--size", type=int, default=16); args = ap.parse_args()
    H = W = args.size
    inp = tiles.ZELDA_CANONICAL
    model = wfc.WFCModel(inp, N=2, periodic_input=True, symmetry=1)
    seeds = [model.generate(H, W, np.random.default_rng(1000 + s), max_restarts=30)[0]
             for s in range(args.seeds)]
    res = {}
    for name, kw in VARIANTS.items():
        kw = dict(kw)
        agent = parley.PARLEY(inp, enemy_auction=kw.pop("enemy_auction", True))
        rows = []
        for s in range(args.seeds):
            gm, _ = agent.generate(H, W, np.random.default_rng(1000 + s),
                                   init_grid=seeds[s], temp=0.0, **kw)
            rows.append({**zelda.evaluate(gm), "fidelity": agent.fidelity(gm)})
        f = np.array([r["fitness"] for r in rows])
        res[name] = {"playable": float(np.mean([r["playable"] for r in rows])),
                     "single_region": float(np.mean([r["single_region"] for r in rows])),
                     "fidelity": float(np.mean([r["fidelity"] for r in rows])),
                     "fitness_mean": float(f.mean()), "fitness": f.tolist()}
    full = np.array(res["Full PARLEY"]["fitness"])
    print(f"{'Variant':<30}{'Play':>6}{'1-reg':>7}{'Fit':>7}{'Fid':>7}{'p':>10}{'A12':>7}")
    for name, d in res.items():
        if name == "Full PARLEY":
            p_s, a_s = "--", "--"
        else:
            U, p = mannwhitneyu(full, np.array(d["fitness"]), alternative="greater")
            p_s, a_s = f"{p:.1e}", f"{U/(len(full)**2):.2f}"
        print(f"{name:<30}{d['playable']:>5.0%}{d['single_region']:>7.0%}{d['fitness_mean']:>7.3f}{d['fidelity']:>7.3f}{p_s:>10}{a_s:>7}")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump({k: {kk: vv for kk, vv in v.items() if kk != "fitness"} for k, v in res.items()},
              open(os.path.join(HERE, "results", "ablation.json"), "w"), indent=2)
    print("saved results/ablation.json")


if __name__ == "__main__":
    main()
