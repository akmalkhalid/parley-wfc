"""Classic distributed-constraint-optimisation baselines: MGM and DSA.

One agent per cell, as in PARLEY, but a single flat negotiation: every agent
picks among all six dungeon tiles to raise one shared utility

    U(x) = (valid 2x2 windows) - w_region * (regions - 1)
                               - w_count * (missing or surplus player, key, door
                                            and enemies, against 1, 1, 1 and n_enemies)

n_enemies is the number PARLEY placed on the same draft, as for the solvers in
WP3a: enemies break learned windows, so a method free to drop them would score
a higher fidelity for that reason alone.

MGM (Maheswaran et al. 2004): the agent with the largest gain moves. The region
and count terms are shared by all agents, so all are neighbours and one agent
moves per round. It stops at a local optimum.
DSA-B (Zhang et al. 2005): every agent that can gain moves with probability p,
and while a constraint is violated also on a zero gain; it returns the best
level seen.

Neither has PARLEY's corridor coalitions or auctions, so neither guarantees
validity: joining two regions through a thick wall needs several cells to move
together, and each single move gains nothing.

Needs numba (pip install "parley-wfc[baselines]").
"""
import time

import numba as nb
import numpy as np


@nb.njit(cache=True)
def _label(g, lab, stack):
    """4-connected labels of the non-wall cells; returns the region count."""
    H, W = g.shape
    lab[:] = -1
    n = 0
    for r0 in range(H):
        for c0 in range(W):
            if g[r0, c0] == 0 or lab[r0, c0] >= 0:
                continue
            top = 1
            stack[0] = r0 * W + c0
            lab[r0, c0] = n
            while top:
                top -= 1
                r, c = divmod(stack[top], W)
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    a, b = r + dr, c + dc
                    if 0 <= a < H and 0 <= b < W and g[a, b] != 0 and lab[a, b] < 0:
                        lab[a, b] = n
                        stack[top] = a * W + b
                        top += 1
            n += 1
    return n


@nb.njit(cache=True)
def _windows(g, ok, K, r, c):
    """Valid windows among those covering (r, c)."""
    H, W = g.shape
    s = 0
    for a in range(max(0, r - 1), min(H - 1, r + 1)):
        for b in range(max(0, c - 1), min(W - 1, c + 1)):
            s += ok[((g[a, b] * K + g[a, b + 1]) * K + g[a + 1, b]) * K + g[a + 1, b + 1]]
    return s


@nb.njit(cache=True)
def _count_viol(n, ne):
    return abs(n[2] - 1) + abs(n[3] - 1) + abs(n[4] - 1) + abs(n[5] - ne)


@nb.njit(cache=True)
def utility(g, ok, K, wr, wc, ne):
    H, W = g.shape
    n = np.zeros(6, np.int64)
    for v in g.ravel():
        n[v] += 1
    win = 0
    for r in range(H - 1):
        for c in range(W - 1):
            win += ok[((g[r, c] * K + g[r, c + 1]) * K + g[r + 1, c]) * K + g[r + 1, c + 1]]
    reg = _label(g, np.empty((H, W), np.int64), np.empty(H * W, np.int64))
    cv = _count_viol(n, ne)
    return win - wr * abs(reg - 1) - wc * cv, cv + abs(reg - 1)


@nb.njit(cache=True)
def _best_moves(g, ok, K, wr, wc, ne, gain, tile, rnd):
    """Each agent's best tile and its gain, all other cells fixed. Ties by `rnd`."""
    H, W = g.shape
    lab, lab2 = np.empty((H, W), np.int64), np.empty((H, W), np.int64)
    stack = np.empty(H * W, np.int64)
    reg = _label(g, lab, stack)
    n = np.zeros(6, np.int64)
    for v in g.ravel():
        n[v] += 1
    v0 = _count_viol(n, ne)
    for r in range(H):
        for c in range(W):
            old = g[r, c]
            w0 = _windows(g, ok, K, r, c)
            # region count if this cell changes passability
            seen = [-1, -1, -1, -1]
            d = 0
            deg = 0
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                a, b = r + dr, c + dc
                if 0 <= a < H and 0 <= b < W and g[a, b] != 0:
                    deg += 1
                    if lab[a, b] not in seen:
                        seen[d] = lab[a, b]
                        d += 1
            if old == 0:
                flip = reg + 1 - d
            elif deg <= 1:
                flip = reg - (deg == 0)
            else:
                g[r, c] = 0
                flip = _label(g, lab2, stack)
                g[r, c] = old
            gain[r, c] = -1e9
            best = -1e9
            start = rnd[r, c]
            for i in range(6):
                t = (start + i) % 6
                if t == old:
                    continue
                g[r, c] = t
                n[old] -= 1
                n[t] += 1
                rg = reg if (t != 0) == (old != 0) else flip
                u = (_windows(g, ok, K, r, c) - w0 - wr * (abs(rg - 1) - abs(reg - 1))
                     - wc * (_count_viol(n, ne) - v0))
                n[old] += 1
                n[t] -= 1
                g[r, c] = old
                if u > best:
                    best = u
                    gain[r, c] = u
                    tile[r, c] = t
    return v0 + abs(reg - 1)


def solve(agent, draft, rng, n_enemies, method="mgm", w_region=5.0, w_count=5.0, p=0.02,
          max_rounds=None, time_limit=60.0):
    """Returns (level, telemetry). ``agent``: a PARLEY instance (pattern table)."""
    t0 = time.perf_counter()
    g = np.asarray(draft, np.int64).copy()
    ok, K = agent.valid_win.astype(np.int64), agent.num_tiles
    gain, tile = np.empty(g.shape), np.empty(g.shape, np.int64)
    if max_rounds is None:
        max_rounds = 4 * g.size if method == "mgm" else 5000
    best, (best_u, best_v) = g.copy(), utility(g, ok, K, w_region, w_count, n_enemies)
    moves = rnd = 0
    for rnd in range(1, max_rounds + 1):
        viol = _best_moves(g, ok, K, w_region, w_count, n_enemies, gain, tile,
                           rng.integers(0, 6, g.shape))
        if method == "mgm":
            top = gain.max()
            if top <= 1e-9:
                break
            cand = np.argwhere(gain >= top - 1e-9)
            r, c = cand[rng.integers(len(cand))]
            g[r, c] = tile[r, c]
            moves += 1
        else:
            want = (gain > 1e-9) | ((viol > 0) & (np.abs(gain) <= 1e-9))
            if not want.any():
                break
            go = want & (rng.random(g.shape) < p)
            g[go] = tile[go]
            moves += int(go.sum())
            u, v = utility(g, ok, K, w_region, w_count, n_enemies)
            if (v, -u) < (best_v, -best_u):
                best, best_u, best_v = g.copy(), u, v
        if time.perf_counter() - t0 > time_limit:
            break
    if method == "mgm":
        best = g
    return best, {"rounds": rnd, "moves": moves, "time": time.perf_counter() - t0}
