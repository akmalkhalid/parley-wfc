"""Baselines: constrained WFC, evolutionary WFC, and random search.

Evolutionary and random search evolve/sample the small WFC *input example*
(a 4x4 genotype), using WFC as a genotype-to-phenotype map, following Rajesh
et al. (Evolutionary Wave Function Collapse).
"""
import numpy as np
from . import tiles as T
from . import wfc, zelda


# ---- B1: constrained WFC ---------------------------------------------------
def constrained_wfc(model, H, W, rng, max_restarts=30):
    """WFC output with exactly-one entity counts enforced centrally."""
    grid, _ = model.generate(H, W, rng, max_restarts=max_restarts)
    grid = grid.copy()
    floor = zelda.passable_mask(grid) & ~np.isin(grid, T.ZELDA_UNIQUE + (T.Z_ENEMY,))
    for tile in T.ZELDA_UNIQUE:
        pos = np.argwhere(grid == tile)
        if len(pos) == 0:
            cells = np.argwhere(floor)
            if len(cells):
                r, c = cells[rng.integers(len(cells))]
                grid[r, c] = tile
        elif len(pos) > 1:
            keep = pos[rng.integers(len(pos))]
            for (r, c) in pos:
                if not (r == keep[0] and c == keep[1]):
                    grid[r, c] = T.Z_FLOOR
    en = np.argwhere(grid == T.Z_ENEMY)
    if len(en) > T.ZELDA_MAX_ENEMIES:
        drop = en[rng.choice(len(en), len(en) - T.ZELDA_MAX_ENEMIES, replace=False)]
        for (r, c) in drop:
            grid[r, c] = T.Z_FLOOR
    return grid, {}


# ---- genotype -> phenotype via WFC ----------------------------------------
def _phenotype(geno, H, W, rng):
    model = wfc.WFCModel(geno, N=2, periodic_input=True, symmetry=1)
    grid, _ = model.generate(H, W, rng, max_restarts=5)
    return grid


def _random_geno(rng, k=4):
    return rng.integers(0, len(T.ZELDA_TILES), size=(k, k)).astype(np.int64)


# ---- B2: evolutionary WFC --------------------------------------------------
def evolutionary_wfc(H, W, rng, pop=10, gens=100, tourn=3, seed_evals=None):
    """Evolve 4x4 WFC inputs with tournament selection, elitism, and adaptive
    mutation. Returns (best_grid, best_geno, telemetry)."""
    genos = [_random_geno(rng) for _ in range(pop)]

    def fit(g):
        return zelda.evaluate(_phenotype(g, H, W, rng))["fitness"]

    fits = [fit(g) for g in genos]
    evals = pop
    p_mut = 0.5
    best_i = int(np.argmax(fits))
    best_g, best_f = genos[best_i].copy(), fits[best_i]
    for _ in range(gens - 1):
        prev_best = best_f
        # tournament selection of pop/2 parents
        parents = []
        for _ in range(pop // 2):
            cand = rng.choice(len(genos), size=tourn, replace=False)
            parents.append(genos[cand[np.argmax([fits[i] for i in cand])]])
        new = []
        for par in parents:
            new.append(par.copy())                       # unmutated copy
            child = par.copy()
            nmut = int(rng.integers(1, 6))               # 1..5 tiles
            for _ in range(nmut):
                if rng.random() < p_mut:
                    r = rng.integers(child.shape[0]); c = rng.integers(child.shape[1])
                    child[r, c] = rng.integers(0, len(T.ZELDA_TILES))
            new.append(child)
        genos = new[:pop]
        fits = [fit(g) for g in genos]
        evals += len(genos)
        gi = int(np.argmax(fits))
        if fits[gi] > best_f:
            best_f, best_g = fits[gi], genos[gi].copy()
        # elitism: keep best in population
        genos[int(np.argmin(fits))] = best_g.copy()
        fits[int(np.argmin(fits))] = best_f
        # adaptive mutation
        p_mut = min(0.9, p_mut * 1.05) if best_f <= prev_best else max(0.1, p_mut * 0.95)
    return _phenotype(best_g, H, W, rng), best_g, {"evals": evals}


# ---- B3: random search -----------------------------------------------------
def random_search(H, W, rng, budget=1000):
    best_f, best_g = -1.0, None
    for _ in range(budget):
        g = _random_geno(rng)
        f = zelda.evaluate(_phenotype(g, H, W, rng))["fitness"]
        if f > best_f:
            best_f, best_g = f, g
    return _phenotype(best_g, H, W, rng), best_g, {"evals": budget}
