"""WP2: gallery of production-floor layouts (k = 6 machines, 20x36): WFC and
noise drafts by rows; tau = 0, 2 and 1000 (random-but-valid reference) by
columns; seed 0 of the main experiment in every panel. The material route
(receiving dock -> M0 -> ... -> M5 -> shipping dock, shortest aisle paths) is
drawn in magenta; titles give its length (the handling cost).

    python journal/wp2/make_factory_gallery.py
Writes journal/wp2/figures/factory_gallery.png
"""
import os
import sys
from collections import deque

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pcg import factory as FA, render  # noqa: E402
from run_factory import draft  # noqa: E402

H, W, K, SEED = 20, 36, 6, 0


def route(grid, k):
    mask = FA.passable(grid)
    stops = (FA._cells(grid, FA.F_IN) + [FA._cells(grid, FA.ACCESS0 + j)[0] for j in range(k)]
             + FA._cells(grid, FA.F_OUT))
    pts = [stops[0]]
    for a, b in zip(stops, stops[1:]):
        par = {a: None}
        dq = deque([a])
        while dq:
            x = dq.popleft()
            if x == b:
                break
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                y = (x[0] + dr, x[1] + dc)
                if 0 <= y[0] < H and 0 <= y[1] < W and mask[y] and y not in par:
                    par[y] = x
                    dq.append(y)
        leg = [b]
        while par[leg[-1]] is not None:
            leg.append(par[leg[-1]])
        pts += leg[::-1][1:]
    return np.array(pts)


def main():
    fig, axes = plt.subplots(2, 3, figsize=(15, 6.4))
    for i, src in enumerate(("wfc", "noise")):
        for j, tau in enumerate((0.0, 2.0, 1000.0)):
            agent = FA.FactoryPARLEY(k=K, reauction=tau <= 100)
            g, _ = agent.generate(H, W, np.random.default_rng(1000 + SEED),
                                  init_grid=draft(src, H, W, SEED), temp=tau)
            assert FA.is_valid(g, K)
            ax = axes[i, j]
            ax.imshow(render.to_rgb(g, "factory"), interpolation="nearest")
            p = route(g, K)
            ax.plot(p[:, 1], p[:, 0], "-", color="#f72585", lw=1.3, alpha=0.85)
            for m in range(K):
                body = np.argwhere(g == FA.BODY0 + m).mean(0)
                ax.text(body[1], body[0], f"M{m}", ha="center", va="center", fontsize=7,
                        color="white", fontweight="bold")
            label = "random valid (τ = 1000)" if tau > 100 else f"τ = {tau:g}"
            ax.set_title(f"{'WFC' if src == 'wfc' else '30% obstacle noise'} draft, {label}: "
                         f"route {FA.handling_cost(g, K)} steps", fontsize=10)
            ax.set_xticks([]), ax.set_yticks([])
    pal = render._FACTORY_COLORS
    handles = [Patch(color=np.array(pal[t]) / 255, label=n) for t, n in
               ((0, "wall / pillar"), (2, "receiving dock"), (3, "shipping dock"),
                (10, "machine (one colour each)"), (30, "access point (darker shade)"))]
    handles.append(plt.Line2D([], [], color="#f72585", lw=1.3, label="material route"))
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=9, frameon=False)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.08, wspace=0.04, hspace=0.18)
    out = os.path.join(ROOT, "journal", "wp2", "figures")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "factory_gallery.png"), dpi=150)
    print("saved journal/wp2/figures/factory_gallery.png")


if __name__ == "__main__":
    main()
