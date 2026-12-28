"""WP3b: tables and paired tests for the remaining baselines (figure: plot_wp3b.py).

    python journal/wp3/analyze_wp3b.py | tee journal/wp3/logs/wp3b_summary.log
Reads results/wp3b_runs.jsonl. Writes results/wp3b_summary.json.
Tests: PARLEY tau = 0 against each repair method on
the same drafts, fidelity and changes, two-sided Wilcoxon, Holm over all tests.
Exits 1 if a method with a validity guarantee returned an invalid level.
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_solver_baseline import RES, holm  # noqa: E402
from pcg import diversity  # noqa: E402

P = "PARLEY tau=0"
ORDER = [P, "PARLEY tau=2", "PARLEY-random tau=0", "PARLEY-random tau=2", "Hybrid", "Keep-largest", "MGM", "DSA", "EA-budget", "EA-repair",
         "PCGRL", "Gemma 4 26B-1", "Gemma 4 26B-agent", "Qwen3.5 4B-1", "Qwen3.5 4B-agent", "Hetero-ability", "Hetero-preference", "Hetero-role",
         "cWFC-retry", "EWFC", "EWFC-best", "EWFC+"]
GENERATORS = ("cWFC-retry", "EWFC", "EWFC-best", "EWFC+")
GUARANTEED = (P, "PARLEY tau=2", "PARLEY-random tau=0", "PARLEY-random tau=2", "Hybrid", "Keep-largest", "Hetero-ability",
              "Hetero-preference", "Hetero-role")


def when(t):
    return f"{1000 * t:.0f} ms" if t < 0.95 else f"{t:.1f} s"


def main():
    with open(os.path.join(RES, "wp3b_runs.jsonl")) as fh:
        rows = [json.loads(x) for x in fh]
    by = defaultdict(dict)
    for r in rows:
        m, s = r["method"], r["seed"]
        if m.startswith("PCGRL"):                        # training seeds pooled per draft
            m, s = "PCGRL", (r["seed"], m[6:])
        by[r["size"], m][s] = r
    sizes = sorted({k[0] for k in by})
    out, bad = {}, 0
    print("### Results (means; time is the median)\n")
    print("| Size | Method | n | Valid | Fidelity | Changes | Floor | Fitness | Diversity | Time |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for S in sizes:
        for m in ORDER:
            rs = list(by.get((S, m), {}).values())
            if not rs:
                continue
            if any("grid" not in r for r in rs):
                print(f"({S} {m}: {sum('grid' not in r for r in rs)} runs without a level)")
                rs = [r for r in rs if "grid" in r]
            d = {k: float(np.mean([r[k] for r in rs]))
                 for k in ("valid", "fidelity", "changes", "floor_frac", "fitness")}
            d.update(n=len(rs), time=float(np.median([r["time"] for r in rs])),
                     diversity=float(diversity.pairwise_diversity([np.array(r["grid"]) for r in rs])))
            if m in GUARANTEED:
                bad += sum(not r["valid"] for r in rs)
            out[f"{S}/{m}"] = d
            ch = "–" if m in GENERATORS else f"{d['changes']:.1f}"
            print(f"| {S}² | {m} | {d['n']} | {d['valid']:.0%} | {d['fidelity']:.3f} | {ch} | "
                  f"{d['floor_frac']:.2f} | {d['fitness']:.3f} | {d['diversity']:.3f} | {when(d['time'])} |")

    print("\n### Search over time: share of drafts with a valid level, mean fidelity of those\n")
    print("| Size | Method | 0.1 s | 1 s | 10 s | 60 s | First valid level (median) |\n|---|---|---|---|---|---|---|")
    for S in sizes:
        nwin = (S - 1) ** 2
        for m in ("EA-budget", "EA-repair"):
            rs = by.get((S, m), {}).values()
            if not rs:
                continue
            cells, first = [], [next((t for t, v, _ in r["trace"] if v == 0), np.inf) for r in rs]
            for t in (0.1, 1, 10, 60):
                f = [[u for a, v, u in r["trace"] if a <= t and v == 0][-1:] for r in rs]
                f = [x[0] / nwin for x in f if x]
                cells.append(f"{len(f) / len(rs):.0%}" + (f", {np.mean(f):.3f}" if f else ""))
                out[f"{S}/{m}@{t}"] = {"valid": len(f) / len(rs), "fidelity": float(np.mean(f)) if f else None}
            print(f"| {S}² | {m} | " + " | ".join(cells) + f" | {when(float(np.median(first)))} |")

    tests = []
    for S in sizes:
        for m in ORDER[2:]:
            if m in GENERATORS or (S, m) not in by:
                continue
            for k in ("fidelity", "changes"):
                a = by[S, P]
                if m == "PCGRL":
                    q = defaultdict(list)
                    for (s, _), r in by[S, m].items():
                        q[s].append(r[k])
                    b = {s: float(np.mean(v)) for s, v in q.items()}
                else:
                    b = {s: r[k] for s, r in by[S, m].items() if k in r}
                ss = sorted(set(a) & set(b))
                x = np.array([a[s][k] - b[s] for s in ss])
                p = float(wilcoxon(x).pvalue) if np.any(x) else 1.0
                tests.append((S, m, k, len(ss), float(x.mean()), int((x > 0).sum()), int((x < 0).sum()), p))
    adj = holm([t[-1] for t in tests])
    print(f"\n### PARLEY τ=0 minus the other method, same drafts ({len(tests)} tests, Holm)\n")
    print("| Size | Method | Metric | n | Mean difference | PARLEY higher / lower | p (Holm) |\n|---|---|---|---|---|---|---|")
    out["tests"] = []
    for t, p in zip(tests, adj):
        S, m, k, n, d, hi, lo, _ = t
        print(f"| {S}² | {m} | {k} | {n} | {d:+.3f} | {hi} / {lo} | {p:.1e}{'' if p < .05 else ' (n.s.)'} |")
        out["tests"].append(dict(zip(("size", "method", "metric", "n", "diff", "higher", "lower", "p"), t),
                                 p_holm=float(p)))
    with open(os.path.join(RES, "wp3b_summary.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\ninvalid levels from methods with a guarantee: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
