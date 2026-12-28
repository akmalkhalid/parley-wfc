"""WP3b: train the PCGRL baseline (pcg/pcgrl.py) on 16x16 WFC drafts.

Training drafts use seeds 100000 upwards, apart from every evaluation draft.

    python journal/wp3/train_pcgrl.py --steps 20000000 --seed 0      # see the README for the time
Writes results/pcgrl_seed<seed>.pkl and logs one line per 2% of the steps.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from pcg import parley, tiles as T, wfc  # noqa: E402

RES = os.path.join(ROOT, "journal", "wp3", "results")


def draft(s):
    m = wfc.WFCModel(T.ZELDA_CANONICAL, N=2, periodic_input=True, symmetry=1)
    return m.generate(16, 16, np.random.default_rng(100000 + s), max_restarts=30)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drafts", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--budget-s", type=float, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cache = os.path.join(RES, f"pcgrl_drafts_{a.drafts}.npy")
    if os.path.exists(cache):
        D = np.load(cache)
    else:
        with ProcessPoolExecutor(a.workers) as ex:
            D = np.stack(list(ex.map(draft, range(a.drafts), chunksize=16))).astype(np.int8)
        np.save(cache, D)
    print("training drafts", D.shape, flush=True)
    from pcg import pcgrl
    agent = parley.PARLEY(T.ZELDA_CANONICAL)
    ne = [int((agent.generate(16, 16, np.random.default_rng(100000 + s), init_grid=d,
                              temp=0.0)[0] == T.Z_ENEMY).sum()) for s, d in enumerate(D)]
    pcgrl.train(agent, D, ne, a.steps,
                a.out or os.path.join(RES, f"pcgrl_seed{a.seed}.pkl"), seed=a.seed,
                budget_s=a.budget_s, log=lambda r: print(json.dumps(r), flush=True))


if __name__ == "__main__":
    main()
