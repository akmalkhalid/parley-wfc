"""WP2: first versus final Sokoban negotiation, paired on the same drafts and
seeds (Stage D on). Difficulty = minimum pushes from the exact solver;
effort = states the solver reached; trivial = at most 2 pushes.
One-sided Wilcoxon signed-rank test (final > first) per cell, Holm-corrected
across the 24 cells.

    python journal/wp2/compare_sokoban.py
Reads results/sokoban_runs.jsonl and results/sokoban_first_runs.jsonl;
writes results/sokoban_comparison.json and prints a Markdown table.
"""
import json
import os

import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "journal", "wp2", "results")


def load(name):
    rows = {}
    with open(os.path.join(RES, name)) as fh:
        for line in fh:
            r = json.loads(line)
            if r["polish"]:
                rows[(r["source"], r["S"], r["m"], r["tau"], r["seed"])] = r
    return rows


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adj = np.empty(len(p))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj


def main():
    first, final = load("sokoban_first_runs.jsonl"), load("sokoban_runs.jsonl")
    cells = sorted({k[:4] for k in final})
    out, pv = [], []
    for c in cells:
        seeds = sorted(k[4] for k in final if k[:4] == c)
        a = np.array([first[c + (s,)]["optimal"] for s in seeds], float)
        b = np.array([final[c + (s,)]["optimal"] for s in seeds], float)
        ea = np.array([first[c + (s,)]["solver_states"] for s in seeds], float)
        eb = np.array([final[c + (s,)]["solver_states"] for s in seeds], float)
        p = float(wilcoxon(b, a, alternative="greater").pvalue) if np.any(a != b) else 1.0
        pv.append(p)
        out.append({"source": c[0], "S": c[1], "m": c[2], "tau": c[3],
                    "opt_first": a.mean(), "opt_final": b.mean(),
                    "trivial_first": float((a <= 2).mean()), "trivial_final": float((b <= 2).mean()),
                    "effort_first": float(np.median(ea)), "effort_final": float(np.median(eb)),
                    "harder_share": float((b > a).mean()), "p": p})
    for o, ph in zip(out, holm(pv)):
        o["p_holm"] = float(ph)
    with open(os.path.join(RES, "sokoban_comparison.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("| Drafts | Size | m | τ | Optimal pushes first → final | Trivial first → final "
          "| Solver states (median) first → final | p (Holm) |")
    print("|---|---|---|---|---|---|---|---|")
    for o in out:
        print(f"| {'WFC' if o['source'] == 'wfc' else 'Noise'} | {o['S']}² | {o['m']} | {o['tau']:g} "
              f"| {o['opt_first']:.1f} → **{o['opt_final']:.1f}** "
              f"| {o['trivial_first']:.0%} → {o['trivial_final']:.0%} "
              f"| {o['effort_first']:.0f} → {o['effort_final']:.0f} | {o['p_holm']:.1e} |")
    a = np.array([o["opt_final"] / o["opt_first"] for o in out])
    print(f"\nmean ratio final/first optimal pushes: {a.mean():.2f} (range {a.min():.2f}-{a.max():.2f}); "
          f"cells significant at Holm 0.05: {sum(o['p_holm'] < 0.05 for o in out)}/{len(out)}")
    tf = np.mean([o["trivial_first"] for o in out]); tl = np.mean([o["trivial_final"] for o in out])
    print(f"mean trivial share: {tf:.0%} -> {tl:.0%}")


if __name__ == "__main__":
    main()
