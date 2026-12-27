"""WP3a: summarise the factory optimality gap.

    python journal/wp3/analyze_factory_gap.py
Reads results/factory_gap_runs.jsonl; writes results/factory_gap_summary.json
and figures/factory_gap.png and prints Markdown tables.

gap = (PARLEY cost - optimum) / optimum on the same floor and docks. Where the
optimum is only bracketed, "gap <=" uses the proven lower bound (so it can only
overstate PARLEY's gap) and "gap >=" the best plan found.
"""
import json
import os
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "journal", "wp3", "results")
FIG = os.path.join(ROOT, "journal", "wp3", "figures")


def ci(x, n=5000):
    """95% bootstrap interval of the mean."""
    x = np.asarray(x, float)
    m = x[np.random.default_rng(0).integers(0, len(x), (n, len(x)))].mean(1)
    return [float(v) for v in np.percentile(m, [2.5, 97.5])]


def summarise(rs):
    P, E, L = (np.array([r[c] for r in rs], float) for c in ("parley_cost", "exact_cost", "lower"))
    D = np.array([r["dock_distance"] for r in rs], float)
    opt = np.array([r["status"] == "optimal" for r in rs])
    hi, lo = P / L - 1, P / E - 1
    return {"n": len(rs), "proven": float(opt.mean()), "parley": float(P.mean()),
            "exact": float(E.mean()), "lower": float(L.mean()),
            "gap_max": float(hi.mean()), "gap_max_ci": ci(hi), "gap_min": float(lo.mean()),
            "gap_median": float(np.median(hi)), "gap_proven": float(hi[opt].mean()) if opt.any() else None,
            "parley_optimal": float((P == L).mean()), "within_10pct": float((hi <= 0.10).mean()),
            "opt_is_dock_distance": float((E == D)[opt].mean()) if opt.any() else None,
            "parley_ms": float(np.median([r["parley_ms"] for r in rs])),
            "exact_s": float(np.median([r["exact_time"] for r in rs])),
            "exact_valid": float(np.mean([r["exact_valid"] for r in rs]))}


def main():
    rows = [json.loads(l) for l in open(os.path.join(RES, "factory_gap_runs.jsonl"))]
    by = defaultdict(list)
    for r in rows:
        by[r["polish"], r["source"], r["H"], r["W"], r["k"]].append(r)
        by[r["polish"], r["source"], "all", "", ""].append(r)
        by[r["polish"], "all", "all", "", ""].append(r)
    out = {}
    for pol in (True, False):
        print(f"\n### Stage D {'on (full pipeline)' if pol else 'off (machine auctions alone)'}\n")
        print("| Drafts | Floor | k | n | Proven | PARLEY | Optimum | Gap (95% CI) | Median gap | "
              "PARLEY optimal | Within 10% | PARLEY time | Solver time |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for key in sorted((c for c in by if c[0] == pol), key=lambda c: (c[1] == "all", c[2] == "all", str(c))):
            d = summarise(by[key])
            out["|".join(map(str, key))] = d
            _, src, H, W, k = key
            floor = "all" if H == "all" else f"{H}×{W}"
            lead = "" if d["proven"] == 1 else "≤ "
            opt = f"{d['exact']:.1f}" if d["proven"] == 1 else f"{d['lower']:.1f}–{d['exact']:.1f}"
            print(f"| {src} | {floor} | {k or 'all'} | {d['n']} | {d['proven']:.0%} | {d['parley']:.1f} | {opt} "
                  f"| {lead}{d['gap_max']:.0%} ({d['gap_max_ci'][0]:.0%}–{d['gap_max_ci'][1]:.0%}) "
                  f"| {d['gap_median']:.0%} | {d['parley_optimal']:.0%} | {d['within_10pct']:.0%} "
                  f"| {d['parley_ms']:.0f} ms | {d['exact_s']:.1f} s |")
    print(f"\nEvery exact plan valid: {all(r['exact_valid'] for r in rows)}; "
          f"fallback layouts: {sum(r['fallback'] for r in rows)}; "
          f"plans where a 'better' plan costs more than PARLEY's: "
          f"{sum(r['exact_cost'] > r['parley_cost'] for r in rows)}")
    json.dump(out, open(os.path.join(RES, "factory_gap_summary.json"), "w"), indent=2)
    plot(by)


def plot(by):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), sharey=True)
    rng = np.random.default_rng(0)
    for ax, src, title in zip(axes, ("wfc", "noise"), ("WFC drafts", "Noise drafts")):
        x = 0
        ticks = []
        for H, W in ((20, 36), (28, 48)):
            for k in (4, 6, 8):
                rs = by.get((True, src, H, W, k), [])
                if not rs:
                    continue
                g = np.array([100 * (r["parley_cost"] / r["lower"] - 1) for r in rs])
                opt = np.array([r["status"] == "optimal" for r in rs])
                jit = x + rng.uniform(-0.16, 0.16, len(g))
                ax.scatter(jit[opt], g[opt], s=12, color="#0072B2", alpha=0.65, lw=0, label="optimum proven")
                ax.scatter(jit[~opt], g[~opt], s=16, facecolors="none", edgecolors="#D55E00",
                           label="optimum bracketed (gap at most)")
                ax.hlines(np.median(g), x - 0.3, x + 0.3, color="k", lw=1.6, label="median")
                ticks.append((x, f"{k}\n{H}×{W}" if k == 6 else f"{k}"))
                x += 1
            x += 0.5
        ax.set_xticks([t for t, _ in ticks], [t for _, t in ticks])
        ax.set_xlabel("machines k, by floor size")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("PARLEY's cost above the optimum (%)")
    axes[0].set_ylim(bottom=-3)
    h = {}
    for ax in axes:
        for a, b in zip(*ax.get_legend_handles_labels()):
            h.setdefault(b, a)
    fig.legend(h.values(), h.keys(), loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(FIG, "factory_gap.png"), dpi=200)
    plt.close(fig)
    print("saved journal/wp3/figures/factory_gap.png")


if __name__ == "__main__":
    main()
