"""Checks on the WP3b baselines (about a minute). Exits 1 on any failure.

1. DCOP gains equal a brute-force re-evaluation of every single-cell change.
2. The utility's region count and violations agree with pcg/zelda.py and scipy.
3. Keep-largest and the unlike-agent variants stay valid on adversarial inputs.
4. PCGRL's running utility equals a fresh evaluation at the end of an episode.
5. Every stored run's metrics are reproduced from its stored level.
"""
import json
import os
import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_wp3b import AGENT, INP, RES, get_draft, measure  # noqa: E402
from pcg.parley import PARLEY  # noqa: E402
from pcg import dcop, hetero, strong_baselines as SB, tiles as T, zelda  # noqa: E402

OK, K = AGENT.valid_win.astype(np.int64), AGENT.num_tiles
fails = 0


def check(name, ok, note=""):
    global fails
    fails += not ok
    print(("PASS " if ok else "FAIL ") + name, note, flush=True)


rng = np.random.default_rng(7)
bad = n = 0
for i in range(6):
    g = get_draft(16, i)[:12, :12] if i < 3 else rng.integers(0, 6, (9, 11)).astype(np.int64)
    gain, tile = np.empty(g.shape), np.empty(g.shape, np.int64)
    dcop._best_moves(g, OK, K, 5.0, 5.0, 9, gain, tile, rng.integers(0, 6, g.shape))
    u0 = dcop.utility(g, OK, K, 5.0, 5.0, 9)[0]
    for r, c in np.ndindex(g.shape):
        us = {}
        for t in range(6):
            if t != g[r, c]:
                h = g.copy()
                h[r, c] = t
                us[t] = dcop.utility(h, OK, K, 5.0, 5.0, 9)[0] - u0
        n += 1
        bad += abs(max(us.values()) - gain[r, c]) > 1e-9 or abs(us[tile[r, c]] - gain[r, c]) > 1e-9
check("DCOP gains match brute force", bad == 0, f"({n} cells)")

bad = 0
for i in range(300):
    g = rng.choice(6, (10, 10), p=[.5, .4, .025, .025, .025, .025]).astype(np.int64)
    ev, (_, v) = zelda.evaluate(g), dcop.utility(g, OK, K, 5.0, 5.0, 4)
    want = (abs(ndimage.label(g != 0)[1] - 1) + sum(abs(int((g == t).sum()) - 1) for t in T.ZELDA_UNIQUE)
            + abs(ev["n_enemy"] - 4))
    bad += v != want or (v == 0) != (AGENT.is_valid(g) and ev["n_enemy"] == 4)
check("violations match scipy and the validity predicate", bad == 0, "(300 random levels)")

bad = n = 0
for S in (4, 8, 16, 24):
    ii = np.add.outer(np.arange(S), np.arange(S))
    two = np.zeros((S, S), int)
    two[0, 0] = two[-1, -1] = 1
    cases = [np.zeros((S, S), int), np.ones((S, S), int), ii % 2, two] + \
            [(rng.random((S, S)) < q).astype(int) for q in (0.05, 0.3, 0.5)]
    for g in cases:
        g = g.astype(np.int64)
        res = [SB.keep_largest(g, rng)[0]]
        for kind in ("ability", "preference", "role"):
            for tau in (0.0, 2.0):
                res.append(hetero.HeteroPARLEY(INP, kind).generate(S, S, rng, init_grid=g, temp=tau)[0])
        for tau in (0.0, 2.0):
            res.append(PARLEY(INP, enemy_auction=False).generate(S, S, rng, init_grid=g, temp=tau)[0])
        n += len(res)
        bad += sum(not AGENT.is_valid(x) for x in res)
check("Keep-largest, Hetero-* and PARLEY-random valid on adversarial inputs", bad == 0, f"({n} levels)")

from pcg import pcgrl  # noqa: E402
D = np.stack([get_draft(16, i) for i in range(8)])
env = pcgrl.Env(AGENT, D, np.full(8, 11), rng)
env.reset(np.arange(8))
u0, tot, d = env.u.copy(), np.zeros(8), False
while not d:
    _, r, d = env.step(rng.integers(0, 7, 8))
    tot += r / pcgrl.SCALE
now = [dcop.utility(g, OK, K, 5.0, 5.0, 11) for g in env.g]
check("PCGRL rewards add up to the utility gained",
      np.allclose(u0 + tot, [a for a, _ in now], atol=1e-2) and list(env.viol) == [b for _, b in now])

path = os.path.join(RES, "wp3b_runs.jsonl")
if os.path.exists(path):
    bad = n = over = 0
    with open(path) as fh:
        for r in map(json.loads, fh):
            if "grid" not in r:
                continue
            m = measure(AGENT, np.array(r["grid"]), get_draft(r["size"], r["seed"]))
            n += 1
            bad += any(m[k] != r[k] for k in ("valid", "changes", "n_enemy")) or abs(m["fidelity"] - r["fidelity"]) > 1e-12
    check("stored metrics reproduced from stored levels", bad == 0, f"({n} runs)")
print("all passed" if not fails else f"{fails} FAILED")
sys.exit(fails > 0)
