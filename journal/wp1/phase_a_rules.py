"""WP1: compare decision rules for resolving ties in Stage A (local repair).

Stage A lets every agent whose gain is not exceeded by a neighbour commit, so
two tied neighbours can move together and the shared utility can fall
(Remark 2 in theory.tex). This script compares six ways of deciding who moves:

  current      tied neighbours both commit (the released code)
  id_priority  ties broken by cell index, as in standard MGM
  rand_priority ties broken by a fresh random number per agent per round
  majority     an agent commits if its gain beats a strict majority of its
               active neighbours (local majority vote)
  dsa          each agent with positive gain moves with probability 0.7, no
               comparison with neighbours (DSA-B style)
  overseer     a central coordinator sorts all gains and commits a greedy
               set of non-adjacent cells (reference: not decentralised)

Each rule plugs into the same Stage A loop; Stages B and C are unchanged.
Reported per rule: rounds used, rounds in which the global utility fell,
final global utility, fitness, playability, diversity, and time.

    python journal/wp1/phase_a_rules.py --seeds 30                  # WFC drafts
    python journal/wp1/phase_a_rules.py --seeds 30 --drafts noise   # noisy drafts
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from pcg import diversity, parley, tiles as T, wfc, zelda  # noqa: E402

DIRS = [(-1, 0), (0, 1), (1, 0), (0, -1)]
RULES = ("current", "id_priority", "rand_priority", "majority", "dsa", "overseer")


def global_utility(agent, grid):
    """Shared Stage A objective: mean neighbour agreement + tile prior."""
    H, W = grid.shape
    tot = 0.0
    for r in range(H):
        for c in range(W):
            t = grid[r, c]
            if t in agent.struct_tiles:
                tot += agent._neighbor_agreement(grid, r, c, t) + 0.05 * agent.freq[t]
    return tot / (H * W)


def gains_and_moves(agent, grid):
    """Each agent's best alternative tile and its gain (same as parley.py)."""
    H, W = grid.shape
    gains = np.full((H, W), -1.0)
    best = grid.copy()
    for r in range(H):
        for c in range(W):
            cur = grid[r, c]
            if cur not in agent.struct_tiles:
                continue
            cu = agent._neighbor_agreement(grid, r, c, cur)
            if cu >= 1.0 - 1e-9:
                continue
            cu += 0.05 * agent.freq[cur]
            bg, bt = 0.0, cur
            for t in agent.struct_tiles:
                if t == cur:
                    continue
                u = agent._neighbor_agreement(grid, r, c, t) + 0.05 * agent.freq[t]
                if u - cu > bg + 1e-9:
                    bg, bt = u - cu, t
            gains[r, c] = bg
            best[r, c] = bt
    return gains, best


def movers(rule, gains, rng):
    H, W = gains.shape
    active = gains > 1e-9
    sel = np.zeros((H, W), dtype=bool)
    if rule == "overseer":
        order = np.argsort(-gains, axis=None, kind="stable")
        for flat in order:
            r, c = divmod(int(flat), W)
            if not active[r, c]:
                break
            if not any(0 <= r + dr < H and 0 <= c + dc < W and sel[r + dr, c + dc]
                       for dr, dc in DIRS):
                sel[r, c] = True
        return sel
    if rule == "dsa":
        return active & (rng.random((H, W)) < 0.7)
    prio = rng.random((H, W)) if rule == "rand_priority" else None
    for r in range(H):
        for c in range(W):
            if not active[r, c]:
                continue
            g = gains[r, c]
            beats = wins = n_act = 0
            ok = True
            for dr, dc in DIRS:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < H and 0 <= nc < W):
                    continue
                gn = gains[nr, nc]
                if rule == "majority":
                    if gn > 1e-9:
                        n_act += 1
                        wins += g > gn + 1e-9
                    continue
                if gn > g + 1e-9:
                    ok = False
                elif abs(gn - g) <= 1e-9 and gn > 1e-9:
                    if rule == "id_priority" and nr * W + nc < r * W + c:
                        ok = False
                    elif rule == "rand_priority" and prio[nr, nc] > prio[r, c]:
                        ok = False
            if rule == "majority":
                ok = n_act == 0 or wins > n_act / 2
            sel[r, c] = ok
    return sel


def stage_a(agent, grid, rng, rule, temp, max_rounds=40):
    p_concede = 0.0 if temp <= 1e-9 else min(0.85, temp * 0.3)
    trace = [global_utility(agent, grid)]
    rounds = 0
    for rounds in range(1, max_rounds + 1):
        gains, best = gains_and_moves(agent, grid)
        sel = movers(rule, gains, rng)
        if p_concede > 0:
            sel &= rng.random(sel.shape) >= p_concede
        if not sel.any():
            break
        grid[sel] = best[sel]
        trace.append(global_utility(agent, grid))
    return rounds, trace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--size", type=int, default=16)
    ap.add_argument("--temps", type=float, nargs="+", default=[0.0, 2.0])
    ap.add_argument("--drafts", choices=["wfc", "noise"], default="wfc",
                    help="wfc: WFC drafts as in the paper; noise: 50/50 wall-floor noise, "
                         "where local incoherence and ties are common")
    args = ap.parse_args()
    S = args.size
    inp = T.ZELDA_CANONICAL
    model = wfc.WFCModel(inp, N=2, periodic_input=True, symmetry=1)
    agent = parley.PARLEY(inp, enemy_auction=False)   # as when this study was run
    if args.drafts == "wfc":
        drafts = [model.generate(S, S, np.random.default_rng(1000 + s), max_restarts=30)[0]
                  for s in range(args.seeds)]
    else:
        drafts = [(np.random.default_rng(5000 + s).random((S, S)) < 0.5).astype(np.int64)
                  for s in range(args.seeds)]
    out = {}
    for tau in args.temps:
        for rule in RULES:
            rows, levels = [], []
            for s in range(args.seeds):
                g = drafts[s].copy()
                for t in T.ZELDA_UNIQUE:
                    g[g == t] = T.Z_FLOOR
                rng = np.random.default_rng(1000 + s)
                t0 = time.perf_counter()
                rounds, trace = stage_a(agent, g, rng, rule, tau)
                ta = time.perf_counter() - t0
                lvl, _ = agent.generate(S, S, rng, init_grid=g, temp=tau, do_local=False)
                e = zelda.evaluate(lvl)
                drops = sum(b < a - 1e-9 for a, b in zip(trace, trace[1:]))
                rows.append({"rounds": rounds, "drops": drops, "u0": trace[0], "u": trace[-1],
                             "converged": rounds < 40 or len(trace) < 41,
                             "fitness": e["fitness"], "playable": e["playable"], "time_a": ta})
                levels.append(lvl)
            fit = np.array([r["fitness"] for r in rows])
            out[f"{tau}|{rule}"] = {
                "tau": tau, "rule": rule,
                "rounds": float(np.mean([r["rounds"] for r in rows])),
                "runs_with_utility_drop": float(np.mean([r["drops"] > 0 for r in rows])),
                "utility_gain": float(np.mean([r["u"] - r["u0"] for r in rows])),
                "final_utility": float(np.mean([r["u"] for r in rows])),
                "converged": float(np.mean([r["converged"] for r in rows])),
                "fitness": float(fit.mean()), "fitness_all": fit.tolist(),
                "playable": float(np.mean([r["playable"] for r in rows])),
                "diversity": float(diversity.pairwise_diversity(levels)),
                "stage_a_ms": float(np.mean([r["time_a"] for r in rows]) * 1000),
            }
            d = out[f"{tau}|{rule}"]
            print(f"tau={tau:<3} {rule:<14} rounds={d['rounds']:5.1f} drop-runs={d['runs_with_utility_drop']:4.0%} "
                  f"dU={d['utility_gain']:+.3f} conv={d['converged']:4.0%} fit={d['fitness']:.3f} "
                  f"play={d['playable']:4.0%} div={d['diversity']:.3f} A={d['stage_a_ms']:.0f}ms",
                  flush=True)
        # paired test of each rule against the released rule, same drafts
        base = np.array(out[f"{tau}|current"]["fitness_all"])
        for rule in RULES[1:]:
            x = np.array(out[f"{tau}|{rule}"]["fitness_all"])
            try:
                p = float(wilcoxon(x, base).pvalue) if np.any(x != base) else 1.0
            except ValueError:
                p = 1.0
            out[f"{tau}|{rule}"]["p_vs_current"] = p
            print(f"    {rule:<14} fitness vs current: p={p:.3f}")
    os.makedirs(os.path.join(ROOT, "journal", "wp1", "results"), exist_ok=True)
    with open(os.path.join(ROOT, "journal", "wp1", "results", f"phase_a_rules_{args.drafts}.json"), "w") as fh:
        json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
