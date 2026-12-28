"""WP0: assemble the baseline of record for the journal extension.

Reads the outputs of the released experiment scripts (results/*.json) and of
journal/wp0/run_search_baselines.py, then

1. re-generates the per-seed outcomes of the fast methods (same seeds as
   experiments/run_main.py) and checks they match results/main.json exactly;
2. measures per-level wall time for every method (search times are measured,
   not projected);
3. runs one-sided Mann-Whitney U tests of PARLEY against every baseline with
   Holm correction, plus Vargha-Delaney A12;
4. re-projects search cost at larger sizes from the *measured* EA time;
5. compares every headline number with the conference (AGENTICS 2026) value;
6. runs the validity checks and exits non-zero if any fails.

    python journal/wp0/build_baseline_record.py

Writes journal/wp0/results/baseline_record.json and
journal/wp0/BASELINE_RECORD.md, and copies results/*.json (git-ignored) into
journal/wp0/results/ so the record is versioned.
"""
import json
import os
import shutil
import sys
import time

import numpy as np
from scipy.stats import mannwhitneyu

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from pcg import baselines, parley, tiles, wfc, zelda  # noqa: E402

RES = os.path.join(ROOT, "results")
# --out selects the work-package folder (default journal/wp0); search-baseline
# runs are read from --search (they do not depend on PARLEY, so WP0's are reused)
OUT = os.path.join(ROOT, "journal", "wp0", "results")
MD = os.path.join(ROOT, "journal", "wp0", "BASELINE_RECORD.md")
SEARCH = os.path.join(ROOT, "journal", "wp0", "results", "search_baselines.json")
SEEDS, SIZE, TEMP = 30, 16, 2.0

# Conference values as recorded in the project notes for the AGENTICS 2026
# paper (main comparison at tau=2; ablation and Exp. 5 at tau=0).
CONF = {
    "main": {"Random search": (0.00, 0.671), "Vanilla WFC": (0.00, 0.696),
             "Evolutionary WFC": (0.10, 0.714), "Constrained WFC": (0.17, 0.752),
             "PARLEY (ours)": (1.00, 0.886)},
    "main_time_s": {"Random search": 56.73, "Vanilla WFC": 0.069,
                    "Evolutionary WFC": 61.38, "Constrained WFC": 0.068,
                    "PARLEY (ours)": 0.006},
    "ablation": {"Full PARLEY": (1.00, 0.894), "- Phase A (local repair)": (1.00, 0.901),
                 "- Phase B (connectivity)": (0.67, 0.810),
                 "- Phase C (bidding->random)": (1.00, 0.886)},
    "qd": {"0.0": (0.894, 0.42, 0), "1.0": (0.887, 0.43, 10), "2.0": (0.886, 0.45, 31),
           "3.0": (0.887, 0.50, 81), "4.0": (0.886, 0.51, 81)},
    "scal": {"16": (0.892, 8, 94), "24": (0.883, 20, 235), "32": (0.876, 44, 439),
             "48": (0.868, 150, 1101), "64": (0.866, 386, 2142)},
    "maze": {"Vanilla WFC": 0.577, "PARLEY (ours)": 0.573},
}
ORDER = ["Random search", "Vanilla WFC", "Evolutionary WFC", "Constrained WFC", "PARLEY (ours)"]


def load(name):
    with open(os.path.join(RES, name + ".json")) as fh:
        return json.load(fh)


def a12(x, y):
    U, _ = mannwhitneyu(x, y, alternative="greater")
    return U / (len(x) * len(y))


def holm(pvals):
    """Holm step-down adjustment; returns adjusted p-values in input order."""
    m = len(pvals)
    idx = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(idx):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def fast_methods():
    """Per-seed outcomes and times of the fast methods, seeds as run_main.py."""
    inp = tiles.ZELDA_CANONICAL
    model = wfc.WFCModel(inp, N=2, periodic_input=True, symmetry=1)
    agent = parley.PARLEY(inp)
    rows = {m: [] for m in ("Vanilla WFC", "Constrained WFC", "PARLEY (ours)")}
    for s in range(SEEDS):
        t = time.perf_counter()
        g0, _ = model.generate(SIZE, SIZE, np.random.default_rng(1000 + s), max_restarts=30)
        t_wfc = time.perf_counter() - t
        rows["Vanilla WFC"].append({**zelda.evaluate(g0), "time_s": t_wfc})
        t = time.perf_counter()
        gc = baselines.constrained_wfc(model, SIZE, SIZE, np.random.default_rng(2000 + s))[0]
        rows["Constrained WFC"].append({**zelda.evaluate(gc), "time_s": time.perf_counter() - t})
        t = time.perf_counter()
        gm, _ = agent.generate(SIZE, SIZE, np.random.default_rng(1000 + s), init_grid=g0, temp=TEMP)
        # PARLEY repairs a WFC draft: report repair time and end-to-end time
        t_rep = time.perf_counter() - t
        rows["PARLEY (ours)"].append({**zelda.evaluate(gm), "time_s": t_rep,
                                      "time_end_to_end_s": t_rep + t_wfc})
    return rows


def summarise(rows):
    f = np.array([r["fitness"] for r in rows], dtype=float)
    out = {k: float(np.mean([bool(r[k2]) for r in rows])) for k, k2 in
           [("playable", "playable"), ("exactly_one", "exactly_one"),
            ("reachable", "reachable_key_door"), ("single_region", "single_region")]}
    out.update(fitness_mean=float(f.mean()), fitness_std=float(f.std()),
               time_mean_s=float(np.mean([r["time_s"] for r in rows])), n=len(rows))
    if "time_end_to_end_s" in rows[0]:
        out["time_end_to_end_mean_s"] = float(np.mean([r["time_end_to_end_s"] for r in rows]))
    return out, f


def pct(x):
    return f"{100 * x:.0f}%"


def main():
    global OUT, MD
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="journal/wp0", help="folder for the record")
    a = ap.parse_args()
    OUT = os.path.join(ROOT, a.out, "results")
    MD = os.path.join(ROOT, a.out, "BASELINE_RECORD.md")
    checks = []

    def check(name, ok, detail=""):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    main_json = load("main")
    abl, qd, maze, rob, scal = (load(n) for n in
                                ("ablation", "quality_diversity", "maze", "robustness", "scalability"))
    with open(SEARCH) as fh:
        search = json.load(fh)

    # 1. fast methods, per seed, and agreement with results/main.json
    rows = fast_methods()
    for m in ("Evolutionary WFC", "Random search"):
        rows[m] = [r for r in search["runs"] if r["method"] == m]
    summ, fits = {}, {}
    for m in ORDER:
        summ[m], fits[m] = summarise(rows[m])
    for m in ("Vanilla WFC", "Constrained WFC", "PARLEY (ours)"):
        ref = main_json["summary"][m]
        same = all(abs(summ[m][k] - ref[k]) < 1e-9 for k in
                   ("playable", "exactly_one", "reachable", "single_region", "fitness_mean"))
        check(f"per-seed re-run matches results/main.json: {m}", same)
    for m in ("Evolutionary WFC", "Random search"):
        check(f"{m}: {SEEDS} seeds present", summ[m]["n"] == SEEDS, f"n={summ[m]['n']}")

    # 2-3. statistics, Holm-corrected over the four comparisons
    others = [m for m in ORDER if m != "PARLEY (ours)"]
    raw = []
    for m in others:
        _, p = mannwhitneyu(fits["PARLEY (ours)"], fits[m], alternative="greater")
        raw.append(p)
    adj = holm(np.array(raw))
    stats = {m: {"p": float(raw[i]), "p_holm": float(adj[i]),
                 "A12": float(a12(fits["PARLEY (ours)"], fits[m]))} for i, m in enumerate(others)}

    # 4. measured EA cost, re-projected over sizes
    ea16 = summ["Evolutionary WFC"]["time_mean_s"]
    rnd16 = summ["Random search"]["time_mean_s"]
    base = scal["16"]["wfc_gen_ms"]
    scal_rows = {}
    for S, d in scal.items():
        k = d["wfc_gen_ms"] / base
        scal_rows[S] = {**d, "ea_projected_measured_s": ea16 * k, "speedup_vs_ea":
                        ea16 * k / (d["parley_time_ms"] / 1000)}

    # 5-6. validity checks (the by-construction guarantee)
    check("PARLEY playable 100% (main, tau=2)", summ["PARLEY (ours)"]["playable"] == 1.0)
    check("PARLEY playable 100% (second input example)", rob["PARLEY (ours)"]["playable"] == 1.0)
    check("PARLEY playable 100% at every tau", all(v["playable"] == 1.0 for v in qd.values()),
          ", ".join(qd))
    check("PARLEY playable 100% at every size", all(v["playable"] == 1.0 for v in scal.values()),
          ", ".join(scal))
    check("Full PARLEY playable 100% (ablation, tau=0)", abl["Full PARLEY"]["playable"] == 1.0)
    check("Removing Phase B breaks playability", abl["- Phase B (connectivity)"]["playable"] < 1.0)
    check("Maze: PARLEY valid 100%", maze["PARLEY (ours)"]["valid"] == 1.0)
    check("PARLEY beats every baseline on fitness (Holm p<0.05)",
          all(s["p_holm"] < 0.05 for s in stats.values()))

    record = {"summary": summ, "stats": stats, "scalability": scal_rows,
              "measured_search_time_16_s": {"Evolutionary WFC": ea16, "Random search": rnd16},
              "checks": checks, "conference": CONF}
    os.makedirs(OUT, exist_ok=True)
    for n in ("main", "ablation", "quality_diversity", "maze", "robustness", "scalability"):
        shutil.copy(os.path.join(RES, n + ".json"), os.path.join(OUT, n + ".json"))
    with open(os.path.join(OUT, "baseline_record.json"), "w") as fh:
        json.dump(record, fh, indent=2)

    write_markdown(summ, stats, abl, qd, maze, rob, scal_rows, ea16, rnd16, checks)
    failed = [c for c in checks if not c["pass"]]
    for c in checks:
        print(("PASS " if c["pass"] else "FAIL ") + c["check"])
    print(f"\n{len(checks) - len(failed)}/{len(checks)} checks passed")
    print(f"wrote {os.path.relpath(MD, ROOT)} and "
          f"{os.path.relpath(os.path.join(OUT, 'baseline_record.json'), ROOT)}")
    sys.exit(1 if failed else 0)


def write_markdown(summ, stats, abl, qd, maze, rob, scal, ea16, rnd16, checks):
    L = []
    w = L.append
    w(f"# Baseline of record ({os.path.relpath(os.path.dirname(MD), ROOT)}): PARLEY re-run\n")
    w(f"_Generated by `journal/wp0/build_baseline_record.py`. {SEEDS} seeds, "
      f"{SIZE}x{SIZE} unless noted. Every number below is computed from the JSON files "
      f"in `{os.path.relpath(OUT, ROOT)}/`._\n")
    w("Conference values are those recorded in the project notes for the AGENTICS 2026 "
      "paper. Differences come from the independent re-implementation of the designed "
      "inputs and the fitness function (see README); the journal reports only the "
      "numbers below.\n")

    w("## Table 1: main comparison (Zelda, PARLEY at tau = 2)\n")
    w("| Method | Playable | Exactly-one | Reachable | Single-region | Fitness (mean ± sd) "
      "| Time per level | Conf. playable / fitness / time | p (Holm) | A12 |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for m in ORDER:
        d = summ[m]
        cp, cf = CONF["main"][m]
        ct = CONF["main_time_s"][m]
        t = d["time_mean_s"]
        ts = f"{t:.1f} s" if t >= 1 else f"{t * 1000:.0f} ms"
        if m == "PARLEY (ours)":
            ts += f" (+WFC draft: {d['time_end_to_end_mean_s'] * 1000:.0f} ms)"
        cts = f"{ct:.1f} s" if ct >= 1 else f"{ct * 1000:.0f} ms"
        st = stats.get(m)
        ps = f"{st['p_holm']:.1e}" if st else "—"
        As = f"{st['A12']:.2f}" if st else "—"
        w(f"| {m} | {pct(d['playable'])} | {pct(d['exactly_one'])} | {pct(d['reachable'])} "
          f"| {pct(d['single_region'])} | {d['fitness_mean']:.3f} ± {d['fitness_std']:.3f} "
          f"| {ts} | {pct(cp)} / {cf:.3f} / {cts} | {ps} | {As} |")
    w("\nOne-sided Mann-Whitney U (PARLEY > baseline), Holm-corrected over the four "
      "comparisons; A12 = Vargha-Delaney effect size. Search times are measured per level "
      "(single process; runs executed two at a time on a 2-core machine).\n")

    w("## Table 2: ablation of negotiation phases (tau = 0)\n")
    w("| Variant | Playable | Single-region | Fitness | Pattern fidelity | Conf. playable / fitness |")
    w("|---|---|---|---|---|---|")
    for k, d in abl.items():
        c = CONF["ablation"].get(k)
        cs = f"{pct(c[0])} / {c[1]:.3f}" if c else "— (new)"
        w(f"| {k} | {pct(d['playable'])} | {pct(d['single_region'])} | "
          f"{d['fitness_mean']:.3f} | {d.get('fidelity', float('nan')):.3f} | {cs} |")

    w("\n## Table 3: quality-diversity temperature sweep\n")
    w("| tau | Playable | Fitness | Pairwise diversity | Unique | Rounds | Concessions "
      "| Conf. fitness / diversity / concessions |")
    w("|---|---|---|---|---|---|---|---|")
    for t, d in qd.items():
        c = CONF["qd"].get(t)
        cs = f"{c[0]:.3f} / {c[1]:.2f} / {c[2]}" if c else "—"
        w(f"| {t} | {pct(d['playable'])} | {d['fitness']:.3f} | {d['pairwise_div']:.3f} | "
          f"{pct(d['unique_rate'])} | {d['rounds']:.1f} | {d['concessions']:.0f} | {cs} |")

    w("\n## Table 4: scalability (PARLEY at tau = 2)\n")
    w(f"Search cost is projected from the **measured** Evolutionary WFC time at 16x16 "
      f"({ea16:.1f} s here; random search {rnd16:.1f} s), scaled by the measured WFC "
      "generation cost at each size. The released script still projects from the "
      "conference constant (61.4 s); this table replaces it.\n")
    w("| Size | Playable | Fitness | PARLEY repair | WFC generation | EA projected | "
      "Speed-up vs EA | Conf. fitness / PARLEY ms / WFC ms |")
    w("|---|---|---|---|---|---|---|---|")
    for S, d in scal.items():
        cf, cpt, cwt = CONF["scal"][S]
        w(f"| {S}² | {pct(d['playable'])} | {d['fitness']:.3f} | {d['parley_time_ms']:.0f} ms "
          f"| {d['wfc_gen_ms']:.0f} ms | {d['ea_projected_measured_s']:.0f} s | "
          f"{d['speedup_vs_ea']:,.0f}× | {cf:.3f} / {cpt} / {cwt} |")

    w("\n## Table 5: maze control\n")
    w("| Method | Fitness | Single-region | Valid | Conf. fitness |")
    w("|---|---|---|---|---|")
    for m, d in maze.items():
        w(f"| {m} | {d['fitness']:.3f} | {pct(d['single_region'])} | {pct(d['valid'])} "
          f"| {CONF['maze'][m]:.3f} |")

    w("\n## Table 6: second input example (robustness)\n")
    w("| Method | Playable | Exactly-one | Reachable | Single-region | Fitness |")
    w("|---|---|---|---|---|---|")
    for m, d in rob.items():
        w(f"| {m} | {pct(d['playable'])} | {pct(d['exactly_one'])} | {pct(d['reachable'])} "
          f"| {pct(d['single_region'])} | {d['fitness']:.3f} |")

    w("\n## Validity and consistency checks\n")
    for c in checks:
        w(f"- {'PASS' if c['pass'] else 'FAIL'}: {c['check']}"
          + (f" ({c['detail']})" if c["detail"] else ""))
    with open(MD, "w") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
