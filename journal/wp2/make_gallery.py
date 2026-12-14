"""WP2: gallery of ordered lock-and-key levels (q = 1, 2, 3; tau = 0 and 2),
all built from the same WFC draft, with the intended route drawn in magenta.

    python journal/wp2/make_gallery.py
Writes journal/wp2/figures/lockkey_gallery.png
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from pcg import lockkey as LK, render, tiles as T, wfc  # noqa: E402

S, SEED = 24, 1003


def route(grid, q):
    """Cells of the intended route P -> K1 -> D1 -> ... -> Dq -> goal."""
    mask = LK.passable(grid)
    cur = LK.find(grid, T.Z_PLAYER)
    stops = []
    for j in range(q):
        stops += [(LK.find(grid, LK.KEYS[j]), j), (LK.find(grid, LK.DOORS[j]), j + 1)]
    stops.append((LK.find(grid, LK.LK_GOAL), q))
    cells = [cur]
    for target, open_upto in stops:
        m = mask.copy()
        for d in LK.DOORS[open_upto:q]:
            m[grid == d] = False
        m[target] = True
        _, par = LK.bfs(m, cur)
        leg = [target]
        while leg[-1] != cur:
            leg.append(par[leg[-1]])
        cells += leg[::-1][1:]
        cur = target
    return cells


def main():
    model = wfc.WFCModel(T.ZELDA_CANONICAL, N=2, periodic_input=True, symmetry=1)
    draft, _ = model.generate(S, S, np.random.default_rng(SEED), max_restarts=30)
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 8.2))
    for i, tau in enumerate((0.0, 2.0)):
        for j, q in enumerate((1, 2, 3)):
            agent = LK.LockKeyPARLEY(T.ZELDA_CANONICAL, q=q)
            g, _ = agent.generate(S, S, np.random.default_rng(SEED), init_grid=draft, temp=tau)
            assert LK.is_valid(g, q)
            ax = axes[i, j]
            ax.imshow(render.to_rgb(g, "lockkey"), interpolation="nearest")
            r = np.array(route(g, q))
            ax.plot(r[:, 1], r[:, 0], "-", color="#f72585", lw=1.3, alpha=0.8)
            ax.set_title(f"q = {q}, τ = {tau:g}   route {LK.solution_length(g, q)} steps",
                         fontsize=10)
            ax.set_xticks([]), ax.set_yticks([])
    pal = render._LOCKKEY_COLORS
    names = [(2, "player"), (3, "key 1"), (4, "door 1"), (6, "key 2"), (7, "door 2"),
             (8, "key 3"), (9, "door 3"), (10, "goal"), (5, "enemy")]
    fig.legend(handles=[Patch(color=np.array(pal[t]) / 255, label=n) for t, n in names],
               loc="lower center", ncol=9, fontsize=9, frameon=False)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.95, bottom=0.08, wspace=0.06, hspace=0.16)
    out = os.path.join(ROOT, "journal", "wp2", "figures")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "lockkey_gallery.png"), dpi=150)
    print("saved journal/wp2/figures/lockkey_gallery.png")


if __name__ == "__main__":
    main()
