"""WP1b: what Stage A buys, and how much of WFC's diversity PARLEY keeps.

1. Diversity of the WFC drafts themselves versus PARLEY's levels built on them.
2. On drafts that are not WFC output (uniform wall/floor noise), the share of
   2x2 windows that are learned patterns ("pattern fidelity") with and without
   Stage A, and the resulting fitness and playability.

    python journal/wp1b/stage_a_value.py --seeds 30
"""
import argparse, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from pcg import diversity, parley, tiles as T, wfc, zelda  # noqa: E402


def fidelity(agent, g):
    g = g.astype(np.int64)
    code = (g[:-1, :-1] * agent._win_w[0] + g[:-1, 1:] * agent._win_w[1]
            + g[1:, :-1] * agent._win_w[2] + g[1:, 1:] * agent._win_w[3])
    return float(agent.valid_win[code].mean())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=30)
    args = ap.parse_args()
    inp = T.ZELDA_CANONICAL
    model = wfc.WFCModel(inp, N=2, periodic_input=True, symmetry=1)
    agent = parley.PARLEY(inp, enemy_auction=False)   # as when this study was run
    out = {}
    drafts = [model.generate(16, 16, np.random.default_rng(1000 + s), max_restarts=30)[0]
              for s in range(args.seeds)]
    for tau in (0.0, 2.0):
        lv = [agent.generate(16, 16, np.random.default_rng(1000 + s), init_grid=drafts[s],
                             temp=tau)[0] for s in range(args.seeds)]
        out[f"wfc_drafts_tau{tau}"] = {
            "draft_diversity": float(diversity.pairwise_diversity(drafts)),
            "parley_diversity": float(diversity.pairwise_diversity(lv)),
            "draft_fidelity": float(np.mean([fidelity(agent, d) for d in drafts])),
            "parley_fidelity": float(np.mean([fidelity(agent, l) for l in lv]))}
    for p in (0.3, 0.5, 0.7):
        noise = [(np.random.default_rng(5000 + s).random((16, 16)) < p).astype(np.int64)
                 for s in range(args.seeds)]
        for local in (True, False):
            lv = [agent.generate(16, 16, np.random.default_rng(s), init_grid=noise[s], temp=2.0,
                                 do_local=local)[0] for s in range(args.seeds)]
            ev = [zelda.evaluate(l) for l in lv]
            out[f"noise{p}_stageA_{'on' if local else 'off'}"] = {
                "draft_fidelity": float(np.mean([fidelity(agent, d) for d in noise])),
                "fidelity": float(np.mean([fidelity(agent, l) for l in lv])),
                "fitness": float(np.mean([e["fitness"] for e in ev])),
                "playable": float(np.mean([e["playable"] for e in ev])),
                "diversity": float(diversity.pairwise_diversity(lv))}
    for k, v in out.items():
        print(k, {a: round(b, 3) for a, b in v.items()})
    os.makedirs(os.path.join(ROOT, "journal", "wp1b", "results"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "journal", "wp1b", "results", "stage_a_value.json"), "w"),
              indent=2)


if __name__ == "__main__":
    main()
