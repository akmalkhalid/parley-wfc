"""WP3a: independent check of pcg/factory_cpsat.py by exhaustive enumeration.

On small floors every placement of every machine and every access point is
tried, using only pcg/factory.is_valid and handling_cost (no solver code), and
the cheapest valid plan is compared with the solver's optimum.

    python journal/wp3/check_factory_exact.py; echo "exit=$?"
"""
import itertools
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from pcg import factory as FA, factory_cpsat as FC  # noqa: E402


def plans(base, j):
    """Every way to add machine j to `base`, valid or not (footprint and access on aisle)."""
    H, W = base.shape
    for h, w in {FA.machine_size(j), FA.machine_size(j)[::-1]}:
        for r in range(H - h + 1):
            for c in range(W - w + 1):
                if (base[r:r + h, c:c + w] != FA.F_AISLE).any():
                    continue
                g = base.copy()
                g[r:r + h, c:c + w] = FA.BODY0 + j
                near = np.zeros_like(g, dtype=bool)
                near[max(0, r - 1):r + h + 1, c:c + w] = True
                near[r:r + h, max(0, c - 1):c + w + 1] = True
                for a in np.argwhere(near & (g == FA.F_AISLE)):
                    q = g.copy()
                    q[tuple(a)] = FA.ACCESS0 + j
                    yield q


def brute(base, k):
    best = None
    layer = [base]
    for j in range(k):
        layer = itertools.chain.from_iterable(map(plans, layer, itertools.repeat(j)))
    for g in layer:
        if FA.is_valid(g, k):
            c = FA.handling_cost(g, k)
            best = c if best is None else min(best, c)
    return best


def main():
    bad = n = moved = 0
    for H, W, k, wall, seeds in ((5, 6, 2, 0.12, 40), (4, 9, 2, 0.12, 40), (5, 5, 2, 0.0, 10)):
        for s in range(seeds):
            rng = np.random.default_rng(s)
            draft = (rng.random((H, W)) >= wall).astype(np.int64)
            agent = FA.FactoryPARLEY(k=k, reauction=False)
            # a random valid plan (tau = 1000) is the starting point, so the solver has work to do
            try:
                g, _ = agent.generate(H, W, rng, init_grid=draft, temp=1000.0, polish=False)
            except ValueError:                       # below the size Proposition 9 needs
                agent.min_size = lambda: (0, 0)
                g, _ = agent.generate(H, W, rng, init_grid=draft, temp=1000.0, polish=False)
            if not FA.is_valid(g, k) or agent.last["fallback"]:
                continue
            base = np.where(g == FA.F_WALL, FA.F_WALL, FA.F_AISLE)
            for t in (FA.F_IN, FA.F_OUT):
                base[g == t] = t
            want = brute(base, k)
            b, st = FC.solve_placement(g, k, workers=2)
            ok = st["status"] == "optimal" and FA.is_valid(b, k) and st["cost"] == want
            n += 1
            moved += want > st["relaxed"]
            bad += not ok
            if not ok:
                print("MISMATCH", H, W, s, want, st)
    print(f"{n - bad}/{n} floors match exhaustive enumeration "
          f"({moved} of them have an optimum above the relaxed bound)")
    return int(bad > 0 or n == 0)


if __name__ == "__main__":
    sys.exit(main())
