"""Quality-diversity sweep over negotiation temperature (Table 3 / Fig)."""
import argparse, json, os
import numpy as np
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pcg import tiles, wfc, zelda, parley, diversity

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--size", type=int, default=16)
    ap.add_argument("--temps", type=float, nargs="+",
                    default=[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0])
    args = ap.parse_args()
    H = W = args.size
    inp = tiles.ZELDA_CANONICAL
    model = wfc.WFCModel(inp, N=2, periodic_input=True, symmetry=1)
    agent = parley.PARLEY(inp)
    seeds = [model.generate(H, W, np.random.default_rng(1000 + s), max_restarts=30)[0]
             for s in range(args.seeds)]
    out = {}
    print(f"{'tau':>5}{'Play':>7}{'Fit':>7}{'Div':>7}{'Uniq':>7}{'Rounds':>8}{'Yield':>7}")
    for temp in args.temps:
        gs, ev, rounds, conc = [], [], [], []
        for s in range(args.seeds):
            gm, tel = agent.generate(H, W, np.random.default_rng(1000 + s),
                                     init_grid=seeds[s], temp=temp)
            gs.append(gm); ev.append(zelda.evaluate(gm))
            rounds.append(tel["local_rounds"]); conc.append(tel["concessions"])
        d = {"playable": float(np.mean([e["playable"] for e in ev])),
             "fitness": float(np.mean([e["fitness"] for e in ev])),
             "pairwise_div": diversity.pairwise_diversity(gs),
             "unique_rate": diversity.unique_rate(gs),
             "rounds": float(np.mean(rounds)), "concessions": float(np.mean(conc))}
        out[str(temp)] = d
        print(f"{temp:>5}{d['playable']:>6.0%}{d['fitness']:>7.3f}{d['pairwise_div']:>7.3f}"
              f"{d['unique_rate']:>6.0%}{d['rounds']:>8.1f}{d['concessions']:>7.0f}")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results", "quality_diversity.json"), "w"), indent=2)
    print("saved results/quality_diversity.json")


if __name__ == "__main__":
    main()
