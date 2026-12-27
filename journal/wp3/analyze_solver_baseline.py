"""WP3a: summarise the solver-baseline runs.

    python journal/wp3/analyze_solver_baseline.py          # 60 s, 2 clingo threads
    python journal/wp3/analyze_solver_baseline.py --long   # 600 s, 4 threads

Reads results/solver_runs.jsonl (or solver_runs_long.jsonl). Writes
results/solver_summary.json, figures/solver_anytime.png (or the same names
ending in _long) and prints Markdown tables:

1. final results per size and method (solution found, valid, fidelity,
   changes to the draft, floor share, fitness, diversity, time);
2. anytime view: share of runs with a solution, and median fidelity and
   changes of the incumbent, at 1, 10, 30 and 60 s (long: 1, 10, 60, 300, 600 s);
3. paired tests PARLEY (tau = 0) versus each solver on changes and on
   fidelity (two-sided Wilcoxon, Holm over all tests).
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from pcg import diversity  # noqa: E402

RES = os.path.join(ROOT, "journal", "wp3", "results")
FIG = os.path.join(ROOT, "journal", "wp3", "figures")
ORDER = ["PARLEY tau=0", "PARLEY tau=2", "ASP-repair-cg", "ASP-repair", "ASP-budget", "ASP-fidelity",
         "CPSAT-repair", "CPSAT-fidelity", "ASP-wfc", "ASP-wfc-pf", "CPSAT-wfc"]


def incumbent(row, t):
    """(windows, changes) of the best solution found by time t, or None."""
    best = None
    for ent in row["trace"]:
        if ent[0] > t:
            break
        if row["method"].startswith("ASP"):
            cost = ent[1]
            if row["method"].startswith("ASP-repair"):
                best = (-cost[1], cost[0])
            elif row["method"] in ("ASP-fidelity", "ASP-budget"):
                best = (-cost[0], cost[1])
            else:
                best = (None, cost[0])
        else:
            best = (ent[1], ent[2])
    return best


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj


def f(x, p=3):
    return "–" if x is None else f"{x:.{p}f}"


def pct(x):
    return "–" if x is None else f"{x:.0%}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--long", action="store_true")
    suffix = "_long" if ap.parse_args().long else ""
    times = (1, 10, 60, 300, 600) if suffix else (1, 10, 30, 60)
    rows = [json.loads(l) for l in open(os.path.join(RES, f"solver_runs{suffix}.jsonl"))]
    by = defaultdict(list)
    for r in rows:
        by[(r["size"], r["method"])].append(r)
    sizes = sorted({r["size"] for r in rows})
    summary = {}

    print("### Final results (wall-clock limit per solver run)\n")
    print("| Size | Method | Solution | Valid | Fidelity | Changes | Floor | Fitness | Diversity | Time (s) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for S in sizes:
        for m in ORDER:
            rs = by.get((S, m))
            if not rs:
                continue
            ok = [r for r in rs if "grid" in r]
            d = {"n": len(rs), "solved": len(ok) / len(rs),
                 "valid": float(np.mean([r["valid"] for r in ok])) if ok else None,
                 "fidelity": float(np.mean([r["fidelity"] for r in ok])) if ok else None,
                 "changes": float(np.mean([r["changes"] for r in ok])) if ok else None,
                 "floor": float(np.mean([r["floor_frac"] for r in ok])) if ok else None,
                 "fitness": float(np.mean([r["fitness"] for r in ok])) if ok else None,
                 "diversity": float(diversity.pairwise_diversity([np.array(r["grid"]) for r in ok]))
                 if len(ok) > 1 else None,
                 "time": float(np.median([r["time"] for r in rs])),
                 "status": {s: sum(r["status"] == s for r in rs) for s in {r["status"] for r in rs}}}
            summary[f"{S}/{m}"] = d
            tm = f"{d['time']*1000:.0f} ms" if m.startswith("PARLEY") else f"{d['time']:.0f}"
            print(f"| {S}² | {m} | {d['solved']:.0%} | {pct(d['valid'])} "
                  f"| {f(d['fidelity'])} | {f(d['changes'], 1)} | {f(d['floor'], 2)} | {f(d['fitness'])} "
                  f"| {f(d['diversity'])} | {tm} |")

    print("\n### Anytime: share of runs with a solution / median fidelity / median changes of the incumbent\n")
    print("| Size | Method | " + " | ".join(f"{t} s" for t in times) + " |")
    print("|---|---|" + "---|" * len(times))
    anytime = {}
    for S in sizes:
        nwin = (S - 1) ** 2
        for m in ORDER[2:]:
            rs = by.get((S, m))
            if not rs:
                continue
            cells = []
            for t in times:
                inc = [incumbent(r, t) for r in rs]
                got = [x for x in inc if x is not None]
                fid = [x[0] / nwin for x in got if x[0] is not None]
                ch = [x[1] for x in got]
                anytime[f"{S}/{m}/{t}"] = {"solved": len(got) / len(rs),
                                           "fidelity": float(np.median(fid)) if fid else None,
                                           "changes": float(np.median(ch)) if ch else None}
                a = anytime[f"{S}/{m}/{t}"]
                cells.append(f"{a['solved']:.0%}" + ("" if not got else
                             f" / {f(a['fidelity'], 2)} / {a['changes']:.0f}"))
            print(f"| {S}² | {m} | " + " | ".join(cells) + " |")

    print("\n### PARLEY (tau = 0) versus each solver, paired by draft (Wilcoxon, Holm)\n")
    tests = []
    for S in sizes:
        P = {r["seed"]: r for r in by[(S, "PARLEY tau=0")]}
        for m in ORDER[2:]:
            rs = [r for r in by.get((S, m), []) if "grid" in r and r["seed"] in P]
            if len(rs) < 5:
                continue
            for metric in ("changes", "fidelity"):
                x = np.array([P[r["seed"]][metric] for r in rs], float)
                y = np.array([r[metric] for r in rs], float)
                p = float(wilcoxon(x, y).pvalue) if np.any(x != y) else 1.0
                tests.append({"size": S, "method": m, "metric": metric, "n": len(rs),
                              "parley": x.mean(), "solver": y.mean(),
                              "parley_better": float(np.mean(x < y) if metric == "changes" else np.mean(x > y)),
                              "p": p})
    if tests:
        for t, ph in zip(tests, holm([t["p"] for t in tests])):
            t["p_holm"] = float(ph)
        print("| Size | Solver | Metric | n | PARLEY | Solver | PARLEY better in | p (Holm) |")
        print("|---|---|---|---|---|---|---|---|")
        for t in tests:
            print(f"| {t['size']}² | {t['method']} | {t['metric']} | {t['n']} | {t['parley']:.3f} "
                  f"| {t['solver']:.3f} | {t['parley_better']:.0%} | {t['p_holm']:.3g} |")

    json.dump({"final": summary, "anytime": anytime, "tests": tests},
              open(os.path.join(RES, f"solver_summary{suffix}.json"), "w"), indent=2)
    plot(by, [S for S in sizes if not suffix or S != 16], suffix, times[-1])


def plot(by, sizes, suffix, t_max):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ts = np.geomspace(0.05, t_max, 80)
    col = {"ASP-repair-cg": "#009E73", "ASP-budget": "#CC79A7", "ASP-repair": "#1f77b4", "ASP-fidelity": "#aec7e8",
           "CPSAT-repair": "#d62728", "CPSAT-fidelity": "#ff9896"}
    fig, axes = plt.subplots(2, len(sizes), figsize=(4.2 * len(sizes), 6.4), squeeze=False)
    for j, S in enumerate(sizes):
        nwin = (S - 1) ** 2
        for m, c in col.items():
            rs = by.get((S, m))
            if not rs:
                continue
            fid, ch = [], []
            for t in ts:
                inc = [incumbent(r, t) for r in rs]
                got = [x for x in inc if x is not None]
                ok = len(got) >= len(rs) / 2      # plot the median only once half the runs have one
                fid.append(np.median([x[0] / nwin for x in got]) if ok else np.nan)
                ch.append(np.median([x[1] for x in got]) if ok else np.nan)
            axes[0, j].plot(ts, fid, color=c, label=m)
            axes[1, j].plot(ts, ch, color=c, label=m)
        for k, (m, mk) in enumerate((("PARLEY tau=0", "o"), ("PARLEY tau=2", "s"))):
            rs = by.get((S, m))
            if rs:
                t = np.median([r["time"] for r in rs])
                axes[0, j].scatter([t], [np.median([r["fidelity"] for r in rs])], color="k", marker=mk,
                                   zorder=5, label=m)
                axes[1, j].scatter([t], [np.median([r["changes"] for r in rs])], color="k", marker=mk,
                                   zorder=5, label=m)
        for i in range(2):
            axes[i, j].set_xscale("log")
            axes[i, j].set_xlim(0.005, 1.2 * t_max)
            axes[i, j].grid(alpha=0.3)
        axes[0, j].set_title(f"{S}×{S} dungeon")
        axes[1, j].set_xlabel("wall-clock time (s, log)")
    axes[0, 0].set_ylabel("pattern fidelity (median incumbent)")
    axes[1, 0].set_ylabel("cells changed from draft (median)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), fontsize=8, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(FIG, f"solver_anytime{suffix}.png"), dpi=150)
    print(f"\nsaved journal/wp3/figures/solver_anytime{suffix}.png")


if __name__ == "__main__":
    main()
