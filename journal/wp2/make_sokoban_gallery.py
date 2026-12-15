"""WP2: gallery of Sokoban levels (m = 1, 2, 3 boxes; tau = 0 and 2) on 10x10
WFC drafts. Each panel shows the *median-difficulty* level of its setting in
the main experiment (results/sokoban_runs.jsonl, Stage D on): the seed whose
solver push count is closest to the median, so the panels are representative,
not selected. The certificate's box paths are drawn from each box to its goal;
titles give the minimum number of pushes found by the exact solver.

    python journal/wp2/make_sokoban_gallery.py
Writes journal/wp2/figures/sokoban_gallery.png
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
from pcg import render, sokoban as SK, wfc  # noqa: E402

import json  # noqa: E402

S = 10


def median_seed(m, tau):
    """Seed whose optimal push count is closest to the median of its cell."""
    rows = []
    with open(os.path.join(ROOT, "journal", "wp2", "results", "sokoban_runs.jsonl")) as fh:
        for line in fh:
            r = json.loads(line)
            if (r["source"], r["S"], r["m"], r["tau"], r["polish"]) == ("wfc", S, m, tau, True):
                rows.append(r)
    med = float(np.median([r["optimal"] for r in rows]))
    best = min(rows, key=lambda r: (abs(r["optimal"] - med), r["seed"]))
    return best["seed"], med


def box_paths(grid, cert):
    """Positions visited by each box while the certificate is replayed."""
    _, boxes, _, _ = SK.decode(grid)
    paths = {b: [b] for b in boxes}
    where = {b: b for b in boxes}                     # current cell -> start cell
    for x, (dr, dc) in cert:
        start = where.pop(x)
        nx = (x[0] + dr, x[1] + dc)
        where[nx] = start
        paths[start].append(nx)
    return paths.values()


def main():
    model = wfc.WFCModel(SK.SOKOBAN_EXAMPLE, N=2, periodic_input=True, symmetry=1)
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.9))
    for i, tau in enumerate((0.0, 2.0)):
        for j, m in enumerate((1, 2, 3)):
            s, med = median_seed(m, tau)
            draft, _ = model.generate(S, S, np.random.default_rng(1000 + s), max_restarts=30)
            agent = SK.SokobanPARLEY(m=m)
            g, _ = agent.generate(S, S, np.random.default_rng(1000 + s), init_grid=draft, temp=tau)
            assert SK.is_valid(g, agent.certificate)
            opt = SK.solve(g)
            ax = axes[i, j]
            ax.imshow(render.to_rgb(g, "sokoban"), interpolation="nearest")
            for path in box_paths(g, agent.certificate):
                p = np.array(path)
                ax.plot(p[:, 1], p[:, 0], "-", color="#f72585", lw=1.6, alpha=0.85)
            ax.set_title(f"m = {m}, τ = {tau:g}   {opt} pushes (cell median {med:g})",
                         fontsize=10)
            ax.set_xticks([]), ax.set_yticks([])
    pal = render._SOKOBAN_COLORS
    names = [(2, "player"), (3, "box"), (4, "goal"), (5, "box on goal"), (6, "player on goal")]
    handles = [Patch(color=np.array(pal[t]) / 255, label=n) for t, n in names]
    handles.append(plt.Line2D([], [], color="#f72585", lw=1.6, label="box path (certificate)"))
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=9, frameon=False)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.95, bottom=0.08, wspace=0.06, hspace=0.16)
    out = os.path.join(ROOT, "journal", "wp2", "figures")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "sokoban_gallery.png"), dpi=150)
    print("saved journal/wp2/figures/sokoban_gallery.png")


if __name__ == "__main__":
    main()
