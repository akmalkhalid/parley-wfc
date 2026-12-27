"""Factory re-auction round: route length and gap with it off and on (tau = 0).

Stage D off: both variants see the same floor and docks, so the optimum from
run_factory_gap.py is the reference for both. Stage D on: each variant has its
own final floor and its own optimum (run_factory_gap.py --reauction).

    python journal/wp3/run_factory_gap.py --reauction --out factory_gap_reauction_runs.jsonl
    python journal/wp3/compare_reauction.py
Writes results/reauction.json.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "journal", "wp2")]
from pcg import factory as FA  # noqa: E402
from run_factory import draft  # noqa: E402

RES = os.path.join(ROOT, "journal", "wp3", "results")


def generate(r, reauction, polish):
    agent = FA.FactoryPARLEY(k=r["k"], reauction=reauction)
    d = draft(r["source"], r["H"], r["W"], r["seed"])
    t0 = time.perf_counter()
    g, _ = agent.generate(r["H"], r["W"], np.random.default_rng(1000 + r["seed"]), init_grid=d,
                          temp=0.0, polish=polish)
    return g, 1000 * (time.perf_counter() - t0), agent.last


def check(r):
    """One Stage D off floor: old plan reproduced, new plan valid and never longer."""
    old, _, _ = generate(r, False, r["polish"])
    out = {"same_when_off": bool(np.array_equal(old, np.array(r["parley_grid"])))}
    if not r["polish"]:
        g, ms, last = generate(r, True, False)
        out.update(cost=FA.handling_cost(g, r["k"]), ms=ms, moves=last["moves"],
                   valid=bool(FA.is_valid(g, r["k"])),
                   same_floor=all(np.array_equal(old == t, g == t) for t in (FA.F_WALL, FA.F_IN, FA.F_OUT)))
    return out


def table(title, pairs):
    """pairs: (row off, cost off, bound off, best off, cost on, bound on, best on)"""
    print(f"\n### {title}\n")
    print("| Drafts | k | n | Route, off | Route, on | Mean gap, off | Mean gap, on | Median gap, on | Optimal, on | Within 10%, on |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    out = {}
    for src in ("wfc", "noise", "all"):
        for k in (4, 6, 8, "all"):
            o = np.array([p[1:] for p in pairs if src in (p[0]["source"], "all") and k in (p[0]["k"], "all")], float)
            c0, l0, b0, c1, l1, b1 = o.T
            g0, g1 = c0 / l0 - 1, c1 / l1 - 1
            m0, m1 = (c0 / b0 - 1).mean(), (c1 / b1 - 1).mean()
            rng = lambda lo, hi: f"{hi:.0%}" if f"{lo:.0%}" == f"{hi:.0%}" else f"{lo:.0%}–{hi:.0%}"
            print(f"| {src} | {k} | {len(o)} | {c0.mean():.1f} | {c1.mean():.1f} | {rng(m0, g0.mean())} "
                  f"| {rng(m1, g1.mean())} | {np.median(g1):.0%} | {(g1 == 0).mean():.0%} | {(g1 <= .1).mean():.0%} |")
            out[f"{src}|{k}"] = {"n": len(o), "gap_off": [m0, g0.mean()], "gap_on": [m1, g1.mean()],
                                 "optimal_on": (g1 == 0).mean()}
    print(f"\nRoute shorter / equal / longer with the round: {(c1 < c0).sum()} / {(c1 == c0).sum()} / "
          f"{(c1 > c0).sum()}; paired two-sided Wilcoxon p = {wilcoxon(c0, c1).pvalue:.1g}")
    return out


def main():
    load = lambda f: [json.loads(l) for l in open(os.path.join(RES, f))]
    off = load("factory_gap_runs.jsonl")
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
        chk = list(ex.map(check, off, chunksize=8))
    new = [(r, c) for r, c in zip(off, chk) if not r["polish"]]
    print(f"plans identical with the round off: {sum(c['same_when_off'] for c in chk)}/{len(chk)}; "
          f"round on: valid {sum(c['valid'] for _, c in new)}/{len(new)}, same floor and docks "
          f"{sum(c['same_floor'] for _, c in new)}/{len(new)}, moves per plan {np.mean([c['moves'] for _, c in new]):.1f}, "
          f"median time {np.median([r['parley_ms'] for r, _ in new]):.0f} -> {np.median([c['ms'] for _, c in new]):.0f} ms")
    res = {"stage_d_off": table("Stage D off, same floor and optimum", [
        # the round can beat the solver's best plan where the optimum is only bracketed
        (r, r["parley_cost"], r["lower"], min(r["exact_cost"], c["cost"]), c["cost"], r["lower"],
         min(r["exact_cost"], c["cost"])) for r, c in new])}
    path = os.path.join(RES, "factory_gap_reauction_runs.jsonl")
    if os.path.exists(path):
        key = lambda r: tuple(r[x] for x in ("source", "H", "W", "k", "seed"))
        on = {key(r): r for r in load("factory_gap_reauction_runs.jsonl")}
        pairs = [(r, r["parley_cost"], r["lower"], r["exact_cost"], on[key(r)]["parley_cost"],
                  on[key(r)]["lower"], on[key(r)]["exact_cost"]) for r in off if r["polish"] and key(r) in on]
        res["stage_d_on"] = table("Stage D on (full pipeline), each on its own floor", pairs)
        print(f"valid {all(FA.is_valid(np.array(r['parley_grid']), r['k']) for r in on.values())}; "
              f"optimum proven {np.mean([r['status'] == 'optimal' for r in on.values()]):.0%}; "
              f"fallback {sum(r['fallback'] for r in on.values())}; "
              f"median PARLEY time {np.median([r['parley_ms'] for r in on.values()]):.0f} ms (4 cores busy)")
    json.dump(res, open(os.path.join(RES, "reauction.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
