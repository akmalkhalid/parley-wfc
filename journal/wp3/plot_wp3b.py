"""WP3b figure: fidelity against the share of cells changed, one panel per size.

    python journal/wp3/plot_wp3b.py     # reads results/wp3b_runs.jsonl, writes figures/wp3b_tradeoff.png
Marks are means over drafts, bars 95% t intervals. Hollow: some levels were invalid.
PCGRL's three training seeds are averaged within each draft first.
"""
import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import t as student  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
STYLE = {  # method: (label, marker, colour)
    "PARLEY tau=0": ("PARLEY", "o", "#C0392B"),
    "PARLEY-random tau=0": ("PARLEY, enemies at random", "D", "#C0392B"),
    "Hybrid": ("PARLEY + exact solver, 60 s (n = 10, 10, 5)", "*", "#C0392B"),
    "EA-budget": ("Genetic algorithm, capped changes, 60 s", "s", "#1F5A8A"),
    "EA-repair": ("Genetic algorithm, uncapped, 60 s", "^", "#1F5A8A"),
    "DSA": ("DSA (agents, no protocol)", "v", "#555555"),
    "MGM": ("MGM (agents, no protocol)", "<", "#555555"),
    "PCGRL": ("PCGRL (reinforcement learning)", "P", "#8A6D1F"),
    "Gemma 4 26B-agent": ("Gemma 4 26B with feedback (n = 30, 10)", "h", "#6B4C9A"),
    "Qwen3.5 4B-agent": ("Qwen3.5 4B with feedback (n = 30, 10)", "p", "#6B4C9A"),
    "Keep-largest": ("Keep largest region only", "X", "#8A8A8A"),
}


def interval(x):
    return student.ppf(.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def load():
    cell = defaultdict(lambda: defaultdict(list))
    with open(os.path.join(HERE, "results", "wp3b_runs.jsonl")) as fh:
        for r in map(json.loads, fh):
            m = "PCGRL" if r["method"].startswith("PCGRL") else r["method"]
            if m in STYLE and "grid" in r:
                cell[r["size"], m][r["seed"]].append((100 * r["changes"] / r["size"] ** 2, r["fidelity"], r["valid"]))
    return {k: np.array([np.mean(v, axis=0) for v in d.values()]) for k, d in cell.items()}


def draw():
    data = load()
    sizes = sorted({k[0] for k in data})
    fig, axes = plt.subplots(1, len(sizes), figsize=(7.08, 3.6), sharey=True, layout="constrained")
    handles = {}
    for ax, S in zip(axes, sizes):
        n = 0
        for m, (label, mark, col) in STYLE.items():
            if (S, m) not in data:
                continue
            a = data[S, m]
            n = max(n, len(a))
            full = a[:, 2].min() == 1
            focal = m.startswith("PARLEY")
            ax.errorbar(a[:, 0].mean(), a[:, 1].mean(), xerr=interval(a[:, 0]), yerr=interval(a[:, 1]),
                        fmt=mark, color=col, mfc=col if full else "white", mec=col, ms=9 if mark == "*" else 6,
                        lw=.9, zorder=4 if focal else 3)
            handles.setdefault(label, plt.Line2D([], [], ls="", marker=mark, color=col, ms=8 if mark == "*" else 5.5))
        ax.set_title(f"{S} × {S} (n = {n})")
        ax.set_xlabel("Cells changed (%)")
        ax.grid(lw=.4, color="#DDDDDD")
        ax.set_axisbelow(True)
        ax.set_xlim(0, None)
        ax.margins(y=.06)
    axes[0].set_ylabel("Pattern fidelity (higher is better)")
    handles["Hollow: some levels invalid"] = plt.Line2D([], [], ls="", marker="o", color="#555555", mfc="white", ms=5.5)
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncols=2)
    return fig


def main():
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.frameon": False,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig = draw()
    path = os.path.join(HERE, "figures", "wp3b_tradeoff.png")
    fig.savefig(path, dpi=400, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
