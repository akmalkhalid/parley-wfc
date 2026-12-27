"""WP2: how much the negotiation saves on the factory floor. Paired on the same
drafts and seeds (Stage D on): handling cost of PARLEY at tau = 0 and tau = 2
versus the random-but-valid reference (tau = 1000). One-sided Wilcoxon
signed-rank tests (PARLEY < random), Holm-corrected over all 24 comparisons.

    python journal/wp2/compare_factory.py
Reads results/factory_runs.jsonl; writes results/factory_comparison.json and
prints a Markdown table. ``--first`` does the same for the runs without the
re-auction round (factory_first*).
"""
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "journal", "wp2", "results")


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj


def main():
    name = "factory_first" if "--first" in sys.argv[1:] else "factory"
    rows = {}
    with open(os.path.join(RES, name + "_runs.jsonl")) as fh:
        for line in fh:
            r = json.loads(line)
            if r["polish"]:
                rows[(r["source"], r["H"], r["W"], r["k"], r["tau"], r["seed"])] = r["cost"]
    cells = sorted({k[:4] for k in rows})
    out, pv = [], []
    for c in cells:
        seeds = sorted(k[5] for k in rows if k[:4] == c and k[4] == 1000.0)
        rnd = np.array([rows[c + (1000.0, s)] for s in seeds], float)
        for tau in (0.0, 2.0):
            x = np.array([rows[c + (tau, s)] for s in seeds], float)
            p = float(wilcoxon(x, rnd, alternative="less").pvalue)
            pv.append(p)
            out.append({"source": c[0], "size": f"{c[1]}x{c[2]}", "k": c[3], "tau": tau,
                        "cost": x.mean(), "random": rnd.mean(),
                        "saving": float(1 - x.mean() / rnd.mean()),
                        "wins": float((x < rnd).mean()), "p": p})
    for o, ph in zip(out, holm(pv)):
        o["p_holm"] = float(ph)
    with open(os.path.join(RES, name + "_comparison.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("| Drafts | Size | k | τ | Handling cost (PARLEY) | Random valid (τ=1000) | Saving | "
          "PARLEY lower in | p (Holm) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for o in out:
        print(f"| {'WFC' if o['source'] == 'wfc' else 'Noise'} | {o['size']} | {o['k']} | {o['tau']:g} "
              f"| {o['cost']:.1f} | {o['random']:.1f} | **{o['saving']:.0%}** | {o['wins']:.0%} "
              f"| {o['p_holm']:.1e} |")
    s0 = [o["saving"] for o in out if o["tau"] == 0.0]
    s2 = [o["saving"] for o in out if o["tau"] == 2.0]
    print(f"\nsaving at tau 0: {min(s0):.0%}-{max(s0):.0%} (mean {np.mean(s0):.0%}); "
          f"at tau 2: {min(s2):.0%}-{max(s2):.0%} (mean {np.mean(s2):.0%}); "
          f"significant at Holm 0.05: {sum(o['p_holm'] < 0.05 for o in out)}/{len(out)}")


if __name__ == "__main__":
    main()
