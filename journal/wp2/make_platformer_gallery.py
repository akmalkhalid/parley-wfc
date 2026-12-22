"""WP2: gallery of platformer levels (12x32): WFC and noise drafts, tau = 0 and
2, seed 0 of the main experiment in every panel (the first seed, not a
selected one). The golden path (certificate) is drawn in magenta.

    python journal/wp2/make_platformer_gallery.py
Writes journal/wp2/figures/platformer_gallery.png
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pcg import platformer as PL, render  # noqa: E402
from run_platformer import draft  # noqa: E402

H, W, SEED = 12, 32, 0


def path_xy(cert):
    """Polyline of the golden path, following each move's shape."""
    pts = [cert[0][0]]
    for (r, c), (r2, c2), kind in cert:
        if kind == "jump":
            a = min(r, r2) - 1
            pts += [(a, c), (a, c2), (r2, c2)]
        elif kind == "fall":
            pts += [(r, c2), (r2, c2)]
        else:
            pts.append((r2, c2))
    return np.array(pts)


def main():
    fig, axes = plt.subplots(2, 2, figsize=(12, 5.6))
    for i, src in enumerate(("wfc", "noise")):
        for j, tau in enumerate((0.0, 2.0)):
            agent = PL.PlatformerPARLEY()
            g, _ = agent.generate(H, W, np.random.default_rng(1000 + SEED),
                                  init_grid=draft(src, H, W, SEED), temp=tau)
            assert PL.is_valid(g)
            ax = axes[i, j]
            ax.imshow(render.to_rgb(g, "platformer"), interpolation="nearest")
            p = path_xy(agent.certificate)
            ax.plot(p[:, 1], p[:, 0], "-", color="#f72585", lw=1.4, alpha=0.85)
            ax.set_title(f"{'WFC' if src == 'wfc' else 'noise'} draft, τ = {tau:g}:  "
                         f"{agent.last['moves']} moves, {agent.last['jumps']} jumps, "
                         f"{agent.last['carved']} tiles carved", fontsize=10)
            ax.set_xticks([]), ax.set_yticks([])
    pal = render._PLATFORMER_COLORS
    handles = [Patch(color=np.array(pal[t]) / 255, label=n)
               for t, n in ((0, "solid"), (2, "start"), (3, "goal"), (4, "coin"))]
    handles.append(plt.Line2D([], [], color="#f72585", lw=1.4, label="golden path (certificate)"))
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=9, frameon=False)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.09, wspace=0.04, hspace=0.22)
    out = os.path.join(ROOT, "journal", "wp2", "figures")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "platformer_gallery.png"), dpi=150)
    print("saved journal/wp2/figures/platformer_gallery.png")


if __name__ == "__main__":
    main()
