"""Regenerate the qualitative figures (methods gallery, phase walkthrough,
temperature-diversity gallery). Fast; does not run the search baselines by
default. Saves PNGs to figures/."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pcg.tiles as T
from pcg import tiles, wfc, zelda, parley, baselines, render

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)


def _noax(a):
    a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values():
        sp.set_visible(False)


def phase_walkthrough(agent, model, seed=7, H=16, W=16):
    g0, _ = model.generate(H, W, np.random.default_rng(seed), max_restarts=30)
    grid = g0.copy().astype(np.int64)
    for t in T.ZELDA_UNIQUE:
        grid[grid == t] = T.Z_FLOOR
    rng = np.random.default_rng(seed)
    agent._phase_local(grid, rng, temp=2.0); gA = grid.copy()
    if agent._passable(grid).sum() < 3:
        grid[grid == agent.wall] = agent.floor
    agent._phase_connect(grid, rng, temp=2.0); gB = grid.copy()
    agent._phase_resources(grid, rng, temp=2.0); gC = grid.copy()
    stages = [g0, gA, gB, gC]
    titles = ["(a) WFC output\n(invalid)", "(b) after Phase A\n(local repair)",
              "(c) after Phase B\n(single region)", "(d) after Phase C\n(playable)"]
    fig, ax = plt.subplots(1, 4, figsize=(11, 3.0), dpi=150)
    for i, a in enumerate(ax):
        a.imshow(render.to_rgb(stages[i], "zelda"), interpolation="nearest")
        a.set_title(titles[i], fontsize=9); _noax(a)
    fig.suptitle("PARLEY negotiation, phase by phase "
                 "(player blue, key gold, door green, enemy red, wall dark)", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(FIG, "walkthrough.png"), bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def temp_gallery(agent, model, seeds=(1, 4, 7, 12, 19), H=16, W=16):
    fig, axes = plt.subplots(2, len(seeds), figsize=(11, 4.6), dpi=150)
    for j, s in enumerate(seeds):
        g0, _ = model.generate(H, W, np.random.default_rng(1000 + s), max_restarts=30)
        gd, _ = agent.generate(H, W, np.random.default_rng(1000 + s), init_grid=g0, temp=0.0)
        gs, _ = agent.generate(H, W, np.random.default_rng(1000 + s), init_grid=g0, temp=3.0)
        axes[0, j].imshow(render.to_rgb(gd, "zelda"), interpolation="nearest"); _noax(axes[0, j])
        axes[1, j].imshow(render.to_rgb(gs, "zelda"), interpolation="nearest"); _noax(axes[1, j])
    axes[0, 0].set_ylabel(r"$\tau=0$", fontsize=11)
    axes[1, 0].set_ylabel(r"$\tau=3$", fontsize=11)
    fig.suptitle("Temperature increases diversity at 100% playability", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG, "temp_gallery.png"), bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def methods_gallery(agent, model, seed=4, H=16, W=16, full=False):
    g0, _ = model.generate(H, W, np.random.default_rng(1000 + seed), max_restarts=30)
    panels = [(g0, "Vanilla WFC")]
    panels.append((baselines.constrained_wfc(model, H, W, np.random.default_rng(2000 + seed))[0],
                   "Constrained WFC"))
    if full:
        panels.append((baselines.evolutionary_wfc(H, W, np.random.default_rng(3000 + seed))[0],
                       "Evolutionary WFC"))
        panels.append((baselines.random_search(H, W, np.random.default_rng(4000 + seed))[0],
                       "Random search"))
    gm, _ = agent.generate(H, W, np.random.default_rng(1000 + seed), init_grid=g0, temp=2.0)
    panels.append((gm, r"PARLEY ($\tau$=2)"))
    fig, ax = plt.subplots(1, len(panels), figsize=(2.4 * len(panels), 3.0), dpi=150)
    for i, (g, name) in enumerate(panels):
        e = zelda.evaluate(g)
        tag = "playable" if e["playable"] else "unplayable"
        ax[i].imshow(render.to_rgb(g, "zelda"), interpolation="nearest")
        ax[i].set_title(f"{name}\nfit={e['fitness']:.2f} - {tag}", fontsize=9); _noax(ax[i])
    fig.suptitle("16x16 Zelda dungeons across methods", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(FIG, "methods_gallery.png"), bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="include EA/random panels (slow)")
    args = ap.parse_args()
    inp = tiles.ZELDA_CANONICAL
    model = wfc.WFCModel(inp, N=2, periodic_input=True, symmetry=1)
    agent = parley.PARLEY(inp)
    phase_walkthrough(agent, model)
    temp_gallery(agent, model)
    methods_gallery(agent, model, full=args.full)
    print("saved figures to figures/")
