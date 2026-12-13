"""WP1: empirical checks for every claim in journal/wp1/theory.tex.

Each check is tied to a numbered result in the theory section. The script
exits non-zero if any check fails.

    python journal/wp1/verify_theory.py            # full suite (~2 min)
    python journal/wp1/verify_theory.py --quick    # smaller grids, fewer seeds

Writes journal/wp1/results/verify_theory.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from pcg import parley, tiles as T, wfc, zelda  # noqa: E402

OUT = os.path.join(ROOT, "journal", "wp1", "results")
TEMPS = (0.0, 0.5, 1.0, 2.0, 4.0, 10.0)


def adversarial_inputs(S, rng):
    """Inputs chosen to stress Phase B and Phase C, not drawn from WFC."""
    idx = np.indices((S, S)).sum(0)
    return {
        "checkerboard (max regions)": (idx % 2).astype(np.int64),
        "all walls": np.zeros((S, S), dtype=np.int64),
        "all floor": np.ones((S, S), dtype=np.int64),
        "isolated floor cells": ((np.indices((S, S)) % 2 == 1).all(0)).astype(np.int64),
        "uniform noise p=0.3": (rng.random((S, S)) < 0.3).astype(np.int64),
        "uniform noise p=0.5": (rng.random((S, S)) < 0.5).astype(np.int64),
        "two-cell floor": np.pad(np.ones((1, 2), dtype=np.int64), ((0, S - 1), (0, S - 2))),
    }


def player_region_size(grid):
    p = np.argwhere(grid == T.Z_PLAYER)
    if len(p) == 0:
        return 0
    p = tuple(p[0])
    for comp in zelda._regions(zelda.passable_mask(grid)):
        if p in comp:
            return len(comp)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    sizes = (8, 16, 32) if args.quick else (8, 16, 32, 48, 64)
    seeds = 3 if args.quick else 5
    agent = parley.PARLEY(T.ZELDA_CANONICAL)
    model = wfc.WFCModel(T.ZELDA_CANONICAL, N=2, periodic_input=True, symmetry=1)
    checks, data = [], {}

    def check(ref, name, ok, detail=""):
        checks.append({"result": ref, "check": name, "pass": bool(ok), "detail": detail})
        print(f"{'PASS' if ok else 'FAIL'} [{ref}] {name}" + (f"  ({detail})" if detail else ""),
              flush=True)

    # ---- Theorem 1 (validity) on adversarial inputs, all temperatures, with and
    #      without Phase A, at every size --------------------------------------
    t0 = time.time()
    n_runs = n_valid = 0
    worst = None
    for S in sizes:
        rng = np.random.default_rng(S)
        for name, g in adversarial_inputs(S, rng).items():
            # large grids: fewer temperatures and seeds (Phase A is pure Python)
            taus = TEMPS if S <= 32 else (0.0, 2.0, 10.0)
            n_s = seeds if S <= 32 else 1
            for tau in taus:
                for local in (True, False):
                    for s in range(n_s):
                        out, tel = agent.generate(S, S, np.random.default_rng(10 * s + S),
                                                  init_grid=g, temp=tau, do_local=local)
                        e = zelda.evaluate(out)
                        n_runs += 1
                        n_valid += e["playable"]
                        if not e["playable"] and worst is None:
                            worst = (S, name, tau, local, s)
    data["adversarial"] = {"runs": n_runs, "valid": n_valid, "seconds": time.time() - t0}
    check("Thm 1", "every adversarial input repaired to a playable level, any tau, with or "
          "without Phase A", n_valid == n_runs, f"{n_valid}/{n_runs} runs; first failure: {worst}")

    # ---- Lemma 2 (Phase B: one merge removes >= 1 region; merges <= k0 - 1) ----
    viol, max_k0 = 0, 0
    for S in sizes:
        g = (np.indices((S, S)).sum(0) % 2).astype(np.int64)
        grid = g.copy()
        k = len(zelda._regions(zelda.passable_mask(grid)))
        max_k0 = max(max_k0, k)
        merges = agent._phase_connect(grid, np.random.default_rng(0), temp=2.0)
        if merges > k - 1:
            viol += 1
        if len(zelda._regions(zelda.passable_mask(grid))) != 1:
            viol += 1
    check("Lemma 2", "Phase B reaches one region within k0 - 1 merges (checkerboard)",
          viol == 0, f"largest k0 tested = {max_k0}")

    # the old fixed bound of 400 merges is not enough
    S = max(sizes)
    grid = (np.indices((S, S)).sum(0) % 2).astype(np.int64)
    agent._phase_connect(grid, np.random.default_rng(0), max_merges=400, temp=0.0)
    left = len(zelda._regions(zelda.passable_mask(grid)))
    check("Remark 1", f"the former fixed cap of 400 merges fails at {S}x{S} (regression guard)",
          left > 1, f"{left} regions left with cap 400")

    # ---- Merges actually used on WFC drafts (how far the experiments were from the cap)
    used = {}
    for S in sizes:
        ms = []
        for s in range(seeds):
            g0, _ = model.generate(S, S, np.random.default_rng(2000 + s), max_restarts=30)
            _, tel = agent.generate(S, S, np.random.default_rng(2000 + s), init_grid=g0, temp=2.0)
            ms.append(tel["merges"])
        used[str(S)] = {"max_merges": int(max(ms)), "mean_merges": float(np.mean(ms))}
    data["merges_on_wfc_drafts"] = used
    check("Remark 1", "WFC drafts in the experiments never came near the old cap of 400",
          all(v["max_merges"] < 400 for v in used.values()),
          ", ".join(f"{k}²: max {v['max_merges']}" for k, v in used.items()))

    # ---- Proposition 2 (without Phase B, failure iff player region < 3 cells) ---
    agree = total = 0
    for s in range(30):
        g0, _ = model.generate(16, 16, np.random.default_rng(1000 + s), max_restarts=30)
        out, _ = agent.generate(16, 16, np.random.default_rng(1000 + s), init_grid=g0,
                                temp=0.0, do_connect=False)
        e = zelda.evaluate(out)
        small = player_region_size(out) < 3
        agree += (not e["playable"]) == small
        total += 1
    check("Prop 2", "without Phase B, a level is unplayable exactly when the player's region "
          "has fewer than 3 cells", agree == total, f"{agree}/{total} seeds agree")

    # ---- Proposition 1 (Phase C needs >= 3 passable cells, one region) ---------
    ok = True
    for S in (4, 8):
        for n_floor in (3, 4, 5):
            g = np.zeros((S, S), dtype=np.int64)
            g[0, :n_floor] = 1
            for tau in TEMPS:
                out, _ = agent.generate(S, S, np.random.default_rng(1), init_grid=g, temp=tau,
                                        do_local=False)
                ok &= zelda.evaluate(out)["playable"]
    check("Prop 1", "Phase C places P, K, D validly on the smallest legal region (3 cells)", ok)

    # ---- Remark 3: the concession probability is clamped at 0.85 (tau >= 2.83) --
    tels = {}
    for tau in (2.0, 2.84, 3.0, 4.0, 10.0):
        conc = []
        for s in range(10):
            g0, _ = model.generate(16, 16, np.random.default_rng(1000 + s), max_restarts=30)
            _, tel = agent.generate(16, 16, np.random.default_rng(1000 + s), init_grid=g0,
                                    temp=tau)
            conc.append(tel["concessions"])
        tels[str(tau)] = conc
    data["concessions_by_tau"] = tels
    same = tels["2.84"] == tels["3.0"] == tels["4.0"] == tels["10.0"]
    check("Remark 3", "Phase A concessions are identical for every tau >= 2.84 "
          "(p_concede = min(0.85, 0.3 tau) saturates)", same and tels["2.0"] != tels["3.0"])

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "verify_theory.json"), "w") as fh:
        json.dump({"checks": checks, "data": data, "quick": args.quick}, fh, indent=2)
    failed = [c for c in checks if not c["pass"]]
    print(f"\n{len(checks) - len(failed)}/{len(checks)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
