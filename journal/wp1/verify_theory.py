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
from pcg import factory as FA, lockkey as LK, parley, platformer as PL, repair, sokoban as SK, tiles as T, wfc, zelda  # noqa: E402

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


def phi_alias(agent, grid):
    """Stage A/D shared objective, scoring domain tiles through agent.alias."""
    g = agent.alias[grid] if agent.alias is not None else grid.astype(np.int64)
    code = (g[:-1, :-1] * agent._win_w[0] + g[:-1, 1:] * agent._win_w[1]
            + g[1:, :-1] * agent._win_w[2] + g[1:, 1:] * agent._win_w[3])
    return float(agent.valid_win[code].sum()) + agent.prior_weight * float(agent.freq[g].sum())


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

    # ---- Proposition 1 (enemy auctions: feasible winners, exact count, best bid) ----
    n_place = bad_set = bad_greedy = n_steps = 0
    for S in (4, 8, 16):
        for name, g0 in adversarial_inputs(S, np.random.default_rng(S)).items():
            lvl, _ = agent.generate(S, S, np.random.default_rng(S), init_grid=g0, temp=0.0,
                                    n_enemies=0, polish=False)
            free = int((lvl == T.Z_FLOOR).sum())
            for tau in TEMPS:
                for n_en in {0, 1, free // 2, free}:
                    g = lvl.copy()
                    agent._enemy_auction(g, np.random.default_rng(n_en), n_en, tau)
                    diff = g != lvl
                    n_place += 1
                    bad_set += not (diff.sum() == n_en and (lvl[diff] == T.Z_FLOOR).all()
                                    and (g[diff] == T.Z_ENEMY).all())
            g = lvl.copy()                       # tau = 0 against exhaustive evaluation
            for _ in range(min(free, 5)):
                best = -1.0
                for c in map(tuple, np.argwhere(g == T.Z_FLOOR)):
                    h = g.copy()
                    h[c] = T.Z_ENEMY
                    best = max(best, agent.fidelity(h))
                agent._enemy_auction(g, np.random.default_rng(1), 1, 0.0)
                n_steps += 1
                bad_greedy += abs(agent.fidelity(g) - best) > 1e-12
    check("Prop 1", "every enemy auction ends on a free floor cell and places exactly the asked "
          "number, any tau, up to a full floor", bad_set == 0, f"{n_place} runs")
    check("Prop 1", "at tau = 0 each enemy takes a cell that keeps the most learned windows "
          "(exhaustive)", bad_greedy == 0, f"{n_steps} placements")

    # ---- Proposition 3 (Stage A is a monotone anytime repair) ------------------
    def phi(grid):
        H, W = grid.shape
        g = grid.astype(np.int64)
        code = (g[:-1, :-1] * agent._win_w[0] + g[:-1, 1:] * agent._win_w[1]
                + g[1:, :-1] * agent._win_w[2] + g[1:, 1:] * agent._win_w[3])
        return float(agent.valid_win[code].sum()) + agent.prior_weight * float(agent.freq[g].sum())

    def moore_adjacent(mask):
        H, W = mask.shape
        p = np.zeros((H + 2, W + 2), dtype=bool)
        p[1:-1, 1:-1] = mask
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if (dr or dc) and (mask & p[1 + dr:1 + dr + H, 1 + dc:1 + dc + W]).any():
                    return True
        return False

    n_rounds = drops = adjacent = unconverged = 0
    rounds_used = []
    for kind in ("wfc", "noise"):
        for S in (16, 32):
            for s in range(10):
                if kind == "wfc":
                    g, _ = model.generate(S, S, np.random.default_rng(1000 + s), max_restarts=30)
                    for t in T.ZELDA_UNIQUE:
                        g[g == t] = T.Z_FLOOR
                else:
                    g = (np.random.default_rng(5000 + s).random((S, S)) < 0.5).astype(np.int64)
                rng = np.random.default_rng(s)
                for r in range(200):
                    before, f0 = g.copy(), phi(g)
                    _, commits, _ = agent._phase_local(g, rng, max_rounds=1)
                    if commits == 0:
                        rounds_used.append(r)
                        break
                    n_rounds += 1
                    drops += phi(g) <= f0 + 1e-12
                    adjacent += moore_adjacent(g != before)
                else:
                    unconverged += 1
    data["stage_a"] = {"rounds_checked": n_rounds, "max_rounds_to_local_optimum": max(rounds_used),
                       "mean_rounds": float(np.mean(rounds_used))}
    check("Prop 3", "Stage A objective strictly increases in every round with a commit",
          drops == 0, f"{n_rounds} rounds checked, WFC and noisy drafts, 16^2 and 32^2")
    check("Prop 3", "no two agents sharing a 2x2 window ever move in the same round",
          adjacent == 0)
    check("Prop 3", "Stage A reaches a local optimum (no agent can gain) within the default "
          "40 rounds", unconverged == 0 and max(rounds_used) <= 40,
          f"max {max(rounds_used)} rounds, mean {np.mean(rounds_used):.1f}")

    # ---- Remark 2: tau acts only through the contest rule ------------------------
    # Stage A must be identical for every tau, and the enemy count must be the same
    # fixed function of the support size for every tau (the support itself may
    # differ, because Phase B's corridor contest legitimately depends on tau).
    same_a = same_e = True
    for s in range(10):
        g0, _ = model.generate(16, 16, np.random.default_rng(1000 + s), max_restarts=30)
        base = None
        for tau in (0.0, 1.0, 5.0):
            g = g0.copy()
            for t in T.ZELDA_UNIQUE:
                g[g == t] = T.Z_FLOOR
            agent._phase_local(g, np.random.default_rng(7))
            base = g.copy() if base is None else base
            same_a &= np.array_equal(base, g)
            # Stage D off: it runs after Stage C and may change the support size
            lvl, _ = agent.generate(16, 16, np.random.default_rng(7), init_grid=g0, temp=tau,
                                    polish=False)
            support = int(zelda.passable_mask(lvl).sum())
            expect = min(max(1, int(0.12 * (support - 3))), T.ZELDA_MAX_ENEMIES, support - 3)
            same_e &= int((lvl == T.Z_ENEMY).sum()) == expect
    check("Remark 2", "Stage A output is identical for every tau", same_a)
    check("Remark 2", "enemy count is the same function of support size for every tau", same_e)

    # ---- Proposition 4 (Stage D keeps validity and raises the objective) ---------
    viol_valid = viol_phi = rounds_d = 0
    for dom in ("dungeon", "lockkey"):
        ag = agent if dom == "dungeon" else LK.LockKeyPARLEY(T.ZELDA_CANONICAL, q=2)
        for kind in ("wfc", "noise"):
            for s in range(8):
                if kind == "wfc":
                    g0, _ = model.generate(16, 16, np.random.default_rng(1000 + s), max_restarts=30)
                else:
                    g0 = (np.random.default_rng(5000 + s).random((16, 16)) < 0.5).astype(np.int64)
                g, _ = ag.generate(16, 16, np.random.default_rng(s), init_grid=g0, temp=2.0,
                                   polish=False)
                rng = np.random.default_rng(s)
                blocked = np.zeros(g.shape, dtype=bool)
                for _ in range(40):
                    movers, best = ag._repair_movers(g, rng, blocked)
                    if not movers.any():
                        break
                    f0 = phi_alias(ag, g)
                    st = {"checks": 0, "rejected": 0}
                    cells = np.argwhere(movers)
                    got = repair._accept(g, cells, best[movers], ag.is_valid, st, blocked)
                    rounds_d += 1
                    viol_valid += not ag.is_valid(g)
                    if got > 0 and phi_alias(ag, g) <= f0 + 1e-12:
                        viol_phi += 1
    check("Prop 4", "Stage D leaves the level valid after every round (dungeon and "
          "lock-and-key, WFC and noisy drafts)", viol_valid == 0, f"{rounds_d} rounds checked")
    check("Prop 4", "Stage D objective strictly increases in every round that keeps a move",
          viol_phi == 0)

    # ---- Proposition 6 (ordered lock-and-key validity for every tau and input) ---
    lk_runs = lk_valid = lk_guard = 0
    lk_fail = None
    lk_sizes = (5, 8, 16) if args.quick else (5, 8, 16, 32)
    for q in (1, 2, 3):
        ag = LK.LockKeyPARLEY(T.ZELDA_CANONICAL, q=q)
        for S in lk_sizes:
            if 2 * S - 2 < 2 * q + 1:
                continue
            rng0 = np.random.default_rng(S + q)
            for name, g in adversarial_inputs(S, rng0).items():
                for tau in (0.0, 2.0, 10.0):
                    for pol in (True, False):
                        out, _ = ag.generate(S, S, np.random.default_rng(q * 100 + S), init_grid=g,
                                             temp=tau, polish=pol)
                        ok = LK.is_valid(out, q)
                        lk_runs += 1
                        lk_valid += ok
                        lk_guard += ag.last["guard"]
                        if not ok and lk_fail is None:
                            lk_fail = (q, S, name, tau, pol)
    data["lockkey_adversarial"] = {"runs": lk_runs, "valid": lk_valid, "guard_used": lk_guard}
    check("Prop 6", "every adversarial input becomes a valid ordered lock-and-key level "
          "(q = 1..3, tau 0-10, Stage D on and off, sizes from 5x5)", lk_valid == lk_runs,
          f"{lk_valid}/{lk_runs} runs, shallow-support guard used {lk_guard} times; "
          f"first failure: {lk_fail}")

    # ---- Proposition 7 (solvable Sokoban for every tau and input) ---------------
    # Two independent checks: (a) a push simulator written here, sharing no code
    # with pcg/sokoban.py, replays the certificate from the raw grid; (b) the
    # exact solver, capped at 20k states, must never find a level unsolvable or
    # already solved (levels where it hits the cap are counted as unchecked).
    def sim_solves(grid, cert):
        H, W = grid.shape
        wall = grid == SK.S_WALL
        boxes = {(int(r), int(c)) for r, c in zip(*np.nonzero(np.isin(grid, (3, 5))))}
        goals = {(int(r), int(c)) for r, c in zip(*np.nonzero(np.isin(grid, (4, 5, 6))))}
        pl = [(int(r), int(c)) for r, c in zip(*np.nonzero(np.isin(grid, (2, 6))))]
        if len(pl) != 1 or boxes == goals or len(boxes) != len(goals):
            return False
        pos = pl[0]
        for (bx, (dr, dc)) in cert:
            stand, dest = (bx[0] - dr, bx[1] - dc), (bx[0] + dr, bx[1] + dc)
            frontier, seen = [pos], {pos}
            while frontier:                       # walk (depth-first, no pushes)
                r, c = frontier.pop()
                for nr, nc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                    if (0 <= nr < H and 0 <= nc < W and not wall[nr, nc]
                            and (nr, nc) not in boxes and (nr, nc) not in seen):
                        seen.add((nr, nc))
                        frontier.append((nr, nc))
            if (bx not in boxes or stand not in seen or not (0 <= dest[0] < H and 0 <= dest[1] < W)
                    or wall[dest] or dest in boxes):
                return False
            boxes = (boxes - {bx}) | {dest}
            pos = bx
        return boxes == goals

    sk_runs = sk_valid = sk_sim = sk_conf = sk_unchecked = sk_guard = 0
    sk_fail = None
    sk_sizes = (4, 6, 8) if args.quick else (4, 6, 8, 10)
    for m in (1, 2, 3):
        ag = SK.SokobanPARLEY(m=m)
        for S in sk_sizes:
            if S * S < m + 2:
                continue
            rng0 = np.random.default_rng(S + 10 * m)
            for name, g in adversarial_inputs(S, rng0).items():
                for tau in (0.0, 2.0, 10.0):
                    for pol in (True, False):
                        out, _ = ag.generate(S, S, np.random.default_rng(m * 100 + S),
                                             init_grid=g, temp=tau, polish=pol)
                        ok = SK.is_valid(out, ag.certificate)
                        sim = sim_solves(out, ag.certificate)
                        opt = SK.solve(out, max_states=20_000)
                        sk_runs += 1
                        sk_valid += ok
                        sk_sim += sim
                        sk_guard += ag.last["guard"]
                        if opt is None:
                            sk_unchecked += 1
                        elif opt > 0:
                            sk_conf += 1
                        if (not ok or not sim or (opt is not None and opt <= 0)) and sk_fail is None:
                            sk_fail = (m, S, name, tau, pol, opt)
    data["sokoban_adversarial"] = {"runs": sk_runs, "valid": sk_valid, "simulator_solved": sk_sim,
                                   "solver_confirmed": sk_conf, "solver_unchecked": sk_unchecked,
                                   "guard_used": sk_guard}
    check("Prop 7", "every adversarial input becomes a valid Sokoban level whose certificate "
          "solves it (m = 1..3, tau 0-10, Stage D on and off, sizes from 4x4)",
          sk_valid == sk_runs, f"{sk_valid}/{sk_runs} runs; guard used {sk_guard} times; "
          f"first failure: {sk_fail}")
    check("Prop 7", "an independent push simulator confirms every certificate", sk_sim == sk_runs,
          f"{sk_sim}/{sk_runs}")
    check("Prop 7", "the exact solver never finds a level unsolvable or already solved",
          sk_conf + sk_unchecked == sk_runs,
          f"{sk_conf} confirmed solvable, {sk_unchecked} beyond the 20k-state cap")

    # ---- Proposition 8 (traversable platformer for every tau and input) ---------
    pl_runs = pl_cert = pl_full = 0
    pl_fail = None
    ag = PL.PlatformerPARLEY()
    for S in ((6, 8, 16) if args.quick else (6, 8, 16, 32)):
        rng0 = np.random.default_rng(S + 77)
        for name, g in adversarial_inputs(S, rng0).items():
            g = np.where(g == 1, PL.P_AIR, PL.P_SOLID)      # wall/floor -> solid/air
            for tau in (0.0, 2.0, 10.0):
                for pol in (True, False):
                    out, _ = ag.generate(S, S, np.random.default_rng(S + 5), init_grid=g,
                                         temp=tau, polish=pol)
                    ok_c, ok_f = ag.is_valid(out), PL.is_valid(out)
                    pl_runs += 1
                    pl_cert += ok_c
                    pl_full += ok_f
                    if not (ok_c and ok_f) and pl_fail is None:
                        pl_fail = (S, name, tau, pol, ok_c, ok_f)
    data["platformer_adversarial"] = {"runs": pl_runs, "certificate": pl_cert, "full": pl_full}
    check("Prop 8", "every adversarial input becomes a platformer level whose certificate "
          "holds (sizes 6x6 to 32x32, tau 0-10, Stage D on and off)", pl_cert == pl_runs,
          f"{pl_cert}/{pl_runs}; first failure: {pl_fail}")
    check("Prop 8", "an independent reachability search confirms every one is valid",
          pl_full == pl_runs, f"{pl_full}/{pl_runs}")

    # ---- Proposition 9 (valid floor plan for every tau and input) ---------------
    fa_runs = fa_valid = fa_fallback = 0
    fa_fail = None
    for k in (2, 4, 6):
        ag = FA.FactoryPARLEY(k=k)
        hmin, wmin = ag.min_size()
        for S in ((16, 24) if args.quick else (16, 24, 32)):
            if S < hmin or S < wmin:
                continue
            rng0 = np.random.default_rng(S + 3 * k)
            for name, g in adversarial_inputs(S, rng0).items():
                for tau in (0.0, 2.0, 1000.0):
                    for pol in (True, False):
                        out, _ = ag.generate(S, S, np.random.default_rng(S + k), init_grid=g,
                                             temp=tau, polish=pol)
                        ok = FA.is_valid(out, k)
                        fa_runs += 1
                        fa_valid += ok
                        fa_fallback += ag.last["fallback"]
                        if not ok and fa_fail is None:
                            fa_fail = (k, S, name, tau, pol)
    # the canonical layout itself, at the smallest grids the assumption allows
    canon_ok = True
    for k in range(1, 11):
        ag = FA.FactoryPARLEY(k=k)
        hmin, wmin = ag.min_size()
        g = np.zeros((hmin, wmin), dtype=np.int64)
        ag._canonical(g)
        canon_ok &= FA.is_valid(g, k)
    data["factory_adversarial"] = {"runs": fa_runs, "valid": fa_valid, "fallback": fa_fallback}
    check("Prop 9", "every adversarial input becomes a valid floor plan (k = 2, 4, 6, sizes "
          "16x16 to 32x32, tau 0/2/1000, re-auction on, Stage D on and off)", fa_valid == fa_runs,
          f"{fa_valid}/{fa_runs}; canonical fallback used {fa_fallback} times; first failure: {fa_fail}")
    check("Prop 9", "the canonical fallback layout is valid at the minimum grid size for "
          "k = 1..10", canon_ok)

    # ---- Proposition 10: factory re-auction round --------------------------------
    ra_runs = ra_moves = 0
    ra_ok = ra_stop = True
    for k in (2, 4, 6):
        ag = FA.FactoryPARLEY(k=k, reauction=False)
        hmin, wmin = ag.min_size()
        for S in ((16,) if args.quick else (16, 24)):
            if S < hmin or S < wmin:
                continue
            rng0 = np.random.default_rng(S + 3 * k)
            for name, g in adversarial_inputs(S, rng0).items():
                for tau in (0.0, 1000.0):
                    plan, _ = ag.generate(S, S, np.random.default_rng(S + k), init_grid=g,
                                          temp=tau, polish=False)
                    fixed = [plan == t for t in (FA.F_WALL, FA.F_IN, FA.F_OUT)]
                    dock_in, dock_out = FA._cells(plan, FA.F_IN)[0], FA._cells(plan, FA.F_OUT)[0]
                    delta = int(FA.bfs_dist(plan != FA.F_WALL, dock_in)[dock_out])
                    trace = [plan.copy()]
                    moves, _ = ag._reauction(plan, trace)
                    costs = [FA.handling_cost(p, k) for p in trace]
                    ra_runs += 1
                    ra_moves += moves
                    ra_ok &= (len(trace) == moves + 1 and np.array_equal(trace[-1], plan)
                              and all(FA.is_valid(p, k) for p in trace)
                              and all(a - b >= 2 for a, b in zip(costs, costs[1:]))
                              and moves <= (costs[0] - delta) // 2
                              and all(np.array_equal(p == t, f) for p in trace
                                      for t, f in zip((FA.F_WALL, FA.F_IN, FA.F_OUT), fixed)))
                    if S > 16 or k > 4:
                        continue
                    # stopping condition, by pricing every site of every machine
                    for j in range(k):
                        lifted = plan.copy()
                        lifted[(plan == FA.BODY0 + j) | (plan == FA.ACCESS0 + j)] = FA.F_AISLE
                        for r, c, h, w, a in ag._sites(lifted, j):
                            t = lifted.copy()
                            t[r:r + h, c:c + w] = FA.BODY0 + j
                            t[a] = FA.ACCESS0 + j
                            new = FA.handling_cost(t, k)
                            if new is not None and new < costs[-1] and FA.is_valid(t, k):
                                ra_stop = False
    data["factory_reauction"] = {"runs": ra_runs, "moves": ra_moves}
    check("Prop 10", "re-auction: every intermediate plan valid, walls and docks fixed, each move "
          "saves at least 2 steps, moves within the bound", ra_ok, f"{ra_runs} runs, {ra_moves} moves")
    check("Prop 10", "re-auction stops only when no single machine has a shorter valid site "
          "(exhaustive pricing, 16x16, k = 2, 4)", ra_stop)

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "verify_theory.json"), "w") as fh:
        json.dump({"checks": checks, "data": data, "quick": args.quick}, fh, indent=2)
    failed = [c for c in checks if not c["pass"]]
    print(f"\n{len(checks) - len(failed)}/{len(checks)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
