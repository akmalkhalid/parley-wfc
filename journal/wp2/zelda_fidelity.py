"""Pattern fidelity on the dungeon: what Stage D and the enemy bids each add.

    python journal/wp2/zelda_fidelity.py --seeds 30      # writes zelda/results/fidelity.json
WFC drafts of run_wp3b.py (30 seeds; 10 at 64x64), Stage D and enemy bids on and off,
tau = 0 and 2; then uniform noise with 70% floor, Stage A on and off, Stage D off.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "journal", "wp3"))
from pcg import parley, tiles as T, zelda  # noqa: E402
from run_wp3b import get_draft  # noqa: E402


def cell(agent, drafts, tau, **kw):
    rows = []
    for s, d in enumerate(drafts):
        t = time.perf_counter()
        g, _ = agent.generate(*d.shape, np.random.default_rng(1000 + s), init_grid=d, temp=tau, **kw)
        ms = 1000 * (time.perf_counter() - t)
        ev = zelda.evaluate(g)
        rows.append((agent.fidelity(g), ev["fitness"], agent.is_valid(g), ms))
    f, fit, ok, ms = map(np.array, zip(*rows))
    return {"n": len(rows), "fidelity": float(f.mean()), "fitness": float(fit.mean()),
            "valid": float(ok.mean()), "ms": float(np.median(ms))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    a = ap.parse_args()
    agents = {b: parley.PARLEY(T.ZELDA_CANONICAL, enemy_auction=b) for b in (True, False)}
    out = {}
    print("| Drafts | tau | Enemies | Repair on | n | Valid | Fidelity | Fitness | Time (ms) |\n" + "|---" * 9 + "|")

    def show(name, tau, bids, stage, d):
        out[f"{name}/tau{tau:g}/{'bids' if bids else 'random'}/{stage}"] = d
        print(f"| {name} | {tau:g} | {'bids' if bids else 'random'} | {stage} | {d['n']} | {d['valid']:.0%} | "
              f"{d['fidelity']:.3f} | {d['fitness']:.3f} | {d['ms']:.0f} |", flush=True)

    for S in (16, 32, 64):
        drafts = [get_draft(S, s) for s in range(min(a.seeds, 10) if S == 64 else a.seeds)]
        for tau in (0.0, 2.0):
            for bids in (False, True):
                for polish in (False, True):
                    show(f"WFC {S}²", tau, bids, "A+D" if polish else "A",
                         cell(agents[bids], drafts, tau, polish=polish))
    noise = [(np.random.default_rng(5000 + s).random((16, 16)) < .7).astype(np.int64) for s in range(a.seeds)]
    for local in (False, True):
        show("Noise 70% 16²", 2.0, True, "A" if local else "none",
             cell(agents[True], noise, 2.0, do_local=local, polish=False))
    with open(os.path.join(ROOT, "journal", "wp2", "zelda", "results", "fidelity.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    return 0 if all(v["valid"] == 1 for v in out.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
