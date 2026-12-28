"""WP1: which stages respond to the temperature, and what happens without the
concession clamp. Diversity, fitness and playability over tau, with Stage A on
(clamped as released, or unclamped p = 0.3*tau) and with Stage A off.

    python journal/wp1/tau_range.py --seeds 30
"""
import argparse, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pcg import diversity, parley, tiles as T, wfc, zelda  # noqa: E402
import phase_a_rules as P  # noqa: E402


def run_stage_a_unclamped(agent, g, rng, tau):
    """Released rule but p_concede = 0.3*tau with no upper clamp."""
    p = 0.3 * tau
    for _ in range(40):
        gains, best = P.gains_and_moves(agent, g)
        sel = P.movers("current", gains, rng)
        if p > 0:
            sel &= rng.random(sel.shape) >= p      # never true once p >= 1
        if not sel.any():
            break
        g[sel] = best[sel]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=30)
    args = ap.parse_args()
    inp = T.ZELDA_CANONICAL
    model = wfc.WFCModel(inp, N=2, periodic_input=True, symmetry=1)
    agent = parley.PARLEY(inp, enemy_auction=False)   # as when this study was run
    drafts = [model.generate(16, 16, np.random.default_rng(1000 + s), max_restarts=30)[0]
              for s in range(args.seeds)]
    out = {}
    print(f"{'tau':>5} | {'clamped (released)':^22} | {'unclamped':^22} | {'Stage A off':^22}")
    print(f"{'':>5} | {'div   fit   play':^22} | {'div   fit   play':^22} | {'div   fit   play':^22}")
    for tau in (0.0, 0.5, 1.0, 2.0, 3.0, 3.5, 4.0, 6.0, 10.0, 100.0):
        row = {}
        for mode in ("clamped", "unclamped", "off"):
            lv = []
            for s in range(args.seeds):
                rng = np.random.default_rng(1000 + s)
                if mode == "clamped":
                    g, _ = agent.generate(16, 16, rng, init_grid=drafts[s], temp=tau)
                else:
                    g = drafts[s].copy()
                    for t in T.ZELDA_UNIQUE:
                        g[g == t] = T.Z_FLOOR
                    if mode == "unclamped":
                        run_stage_a_unclamped(agent, g, rng, tau)
                    g, _ = agent.generate(16, 16, rng, init_grid=g, temp=tau, do_local=False)
                lv.append(g)
            ev = [zelda.evaluate(g) for g in lv]
            row[mode] = {"diversity": float(diversity.pairwise_diversity(lv)),
                         "fitness": float(np.mean([e["fitness"] for e in ev])),
                         "playable": float(np.mean([e["playable"] for e in ev])),
                         "finite": bool(all(np.isfinite(e["fitness"]) for e in ev))}
        out[str(tau)] = row
        cells = " | ".join(f"{row[m]['diversity']:.3f} {row[m]['fitness']:.3f} {row[m]['playable']:4.0%}"
                           .center(22) for m in ("clamped", "unclamped", "off"))
        print(f"{tau:>5} | {cells}", flush=True)
    os.makedirs(os.path.join(ROOT, "journal", "wp1", "results"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "journal", "wp1", "results", "tau_range.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
