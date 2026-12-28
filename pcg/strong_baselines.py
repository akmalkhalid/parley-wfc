"""Stronger and simpler baselines for the journal comparison (WP3b).

keep_largest        constructive repair: keep the largest open region, wall off the rest
constrained_retry   constrained WFC (pcg/baselines.py), restarted until the level is valid
evolutionary_wfc_plus  Evolutionary WFC given what PARLEY gets (see its docstring)
evolutionary_repair a genetic algorithm that edits the WFC draft itself
"""
import time

import numpy as np
from scipy import ndimage

from . import baselines, tiles as T, wfc, zelda


def _place_random(grid, rng, n_enemies):
    """Player, key, door and enemies on random open cells."""
    cells = np.argwhere(grid != T.Z_SOLID)
    pick = cells[rng.permutation(len(cells))[:3 + n_enemies]]
    for i, (r, c) in enumerate(pick):
        grid[r, c] = (T.ZELDA_UNIQUE + (T.Z_ENEMY,) * n_enemies)[i]
    return grid


def keep_largest(draft, rng, n_enemies=None):
    """The simplest repair with a validity guarantee (given 3 open cells)."""
    t0 = time.perf_counter()
    lab, n = ndimage.label(draft != T.Z_SOLID)
    g = np.zeros_like(draft)
    if n:
        big = 1 + int(np.argmax(np.bincount(lab.ravel())[1:]))
        g[lab == big] = T.Z_FLOOR
    if (g != T.Z_SOLID).sum() < 3:
        g[:] = T.Z_FLOOR
    free = int((g != T.Z_SOLID).sum()) - 3
    if n_enemies is None:
        n_enemies = max(1, int(0.12 * free))
    _place_random(g, rng, min(n_enemies, free, T.ZELDA_MAX_ENEMIES))
    return g, {"time": time.perf_counter() - t0}


def constrained_retry(agent, model, H, W, rng, time_limit=60.0):
    """Generate and test. Returns the first valid level, else the last one."""
    t0 = time.perf_counter()
    tries = 0
    while True:
        g, _ = baselines.constrained_wfc(model, H, W, rng)
        tries += 1
        if agent.is_valid(g) or time.perf_counter() - t0 > time_limit:
            return g, {"tries": tries, "time": time.perf_counter() - t0}


# ---- Evolutionary WFC ------------------------------------------------------
def evolutionary_wfc_plus(agent, H, W, rng, evals=1000, pop=10, k=4, seeded=True,
                          counts=True, connect=True, time_limit=None):
    """Evolutionary WFC (Rajesh et al. 2026), same genotype idea, operators and
    budget as ``baselines.evolutionary_wfc``, but

    * it returns the best *level* it saw, not a fresh sample of the best genotype;
    * ``seeded``: the population starts from k x k crops of the designed example
      (the example PARLEY's patterns come from) instead of random tiles;
    * ``counts``: entity counts are fixed after WFC, the "constraint matching"
      the authors propose as future work;
    * ``connect``: fitness also falls with the number of extra open regions, so
      connectivity has a gradient before the level is playable.
    """
    t0 = time.perf_counter()
    ex = agent.example

    def new():
        if not seeded:
            return rng.integers(0, len(T.ZELDA_TILES), size=(k, k)).astype(np.int64)
        r, c = rng.integers(ex.shape[0]), rng.integers(ex.shape[1])
        return np.roll(ex, (-r, -c), (0, 1))[:k, :k].copy()

    best = [-1e9, None]

    def fit(geno):
        model = wfc.WFCModel(geno, N=2, periodic_input=True, symmetry=1)
        if counts:
            g, _ = baselines.constrained_wfc(model, H, W, rng, max_restarts=5)
        else:
            g, _ = model.generate(H, W, rng, max_restarts=5)
        ev = zelda.evaluate(g)
        f = ev["fitness"]
        if connect:
            f -= 0.02 * abs(ev["num_regions"] - 1)
            f += 1.0 * agent.is_valid(g)
        if f > best[0]:
            best[:] = [f, g]
        return f

    genos = [new() for _ in range(pop)]
    fits = [fit(g) for g in genos]
    n, p_mut, top, top_g = pop, 0.5, max(fits), genos[int(np.argmax(fits))].copy()
    while n < evals and (time_limit is None or time.perf_counter() - t0 < time_limit):
        prev, kids = top, []
        for _ in range(pop // 2):
            cand = rng.choice(pop, size=3, replace=False)
            par = genos[cand[np.argmax([fits[i] for i in cand])]]
            child = par.copy()
            for _ in range(int(rng.integers(1, 6))):
                if rng.random() < p_mut:
                    child[rng.integers(k), rng.integers(k)] = rng.integers(0, len(T.ZELDA_TILES))
            kids += [par.copy(), child]
        genos = kids
        fits = [fit(g) for g in genos]
        n += pop
        i = int(np.argmax(fits))
        if fits[i] > top:
            top, top_g = fits[i], genos[i].copy()
        w = int(np.argmin(fits))
        genos[w], fits[w] = top_g.copy(), top
        p_mut = min(0.9, p_mut * 1.05) if top <= prev else max(0.1, p_mut * 0.95)
    return best[1], {"evals": n, "time": time.perf_counter() - t0}


# ---- direct evolutionary repair of the draft --------------------------------
def evolutionary_repair(agent, draft, rng, n_enemies, time_limit=60.0, pop=60, w_viol=5.0,
                       max_changes=None, trace=None):
    """Genetic algorithm on the level itself, started from the draft.

    Fitness: valid 2x2 windows minus ``w_viol`` per violation (extra regions,
    missing or surplus entities), as for the DCOP baselines. Steady population
    of ``pop``, tournament of 3, block crossover, and mutations that set a cell,
    a short line (a corridor) or move an entity. ``max_changes``: every passability
    change to the draft beyond this number counts as a violation.
    """
    from . import dcop
    t0 = time.perf_counter()
    ok, K = agent.valid_win.astype(np.int64), agent.num_tiles
    H, W = draft.shape
    dpass = draft != T.Z_SOLID

    def score(g):
        u, v = dcop.utility(g, ok, K, w_viol, w_viol, n_enemies)
        if max_changes is not None:
            over = max(0, int(((g != T.Z_SOLID) != dpass).sum()) - max_changes)
            u, v = u - w_viol * over, v + over
        return u, v

    def mutate(g):
        for _ in range(int(rng.integers(1, 4))):
            kind = rng.random()
            r, c = int(rng.integers(H)), int(rng.integers(W))
            if kind < 0.5:                                   # one cell
                g[r, c] = rng.integers(0, 6) if rng.random() < 0.3 else rng.integers(0, 2)
            elif kind < 0.8:                                 # a short line
                t, n = int(rng.integers(0, 2)), int(rng.integers(2, 6))
                line = g[r, c:c + n] if rng.random() < 0.5 else g[r:r + n, c]
                line[(line < 2)] = t
            else:                                            # move an entity
                e = np.argwhere(g >= 2)
                if len(e):
                    a, b = e[rng.integers(len(e))]
                    if g[r, c] == T.Z_FLOOR:
                        g[r, c], g[a, b] = g[a, b], T.Z_FLOOR
        return g

    P = [draft.astype(np.int64).copy()]
    P += [mutate(P[0].copy()) for _ in range(pop - 1)]
    S = [score(g) for g in P]
    n = pop
    key = lambda s: (-s[1], s[0]) if s[1] == 0 else (-1, s[0])   # noqa: E731  valid levels first
    best_i = max(range(pop), key=lambda i: key(S[i]))
    best, bs = P[best_i].copy(), S[best_i]
    while time.perf_counter() - t0 < time_limit:
        a = max(rng.integers(0, pop, 3), key=lambda i: S[i][0])
        g = P[a].copy()
        if rng.random() < 0.3:
            b = max(rng.integers(0, pop, 3), key=lambda i: S[i][0])
            r, c = int(rng.integers(H)), int(rng.integers(W))
            h, w = int(rng.integers(2, H // 2 + 1)), int(rng.integers(2, W // 2 + 1))
            g[r:r + h, c:c + w] = P[b][r:r + h, c:c + w]
        g = mutate(g)
        s = score(g)
        n += 1
        z = min(rng.integers(0, pop, 3), key=lambda i: S[i][0])
        if s[0] >= S[z][0]:
            P[z], S[z] = g, s
        if key(s) > key(bs):
            best, bs = g.copy(), s
            if trace is not None:
                trace.append((time.perf_counter() - t0, int(s[1]), float(s[0])))
    return best, {"evals": n, "time": time.perf_counter() - t0}
