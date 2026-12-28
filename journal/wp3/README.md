# WP3a: complete-solver baselines (CP-SAT and ASP)

The plan calls this the critical baseline: can an off-the-shelf complete solver,
given the **same constraints**, do what PARLEY does?

## What was added

| File | What it is |
|---|---|
| `pcg/cpsat.py` | Dungeon level as one CP-SAT model (OR-Tools 9.15): one-hot tiles; exactly one player, key and door; a fixed enemy count; single passable region by single-commodity flow from the player; 2x2 pattern windows by table constraints. Objectives `repair`, `fidelity`, `wfc` (below). Optional warm start from a complete level, with a feasible flow derived from it (`hint_grid`). |
| `pcg/asp.py` | The same problem in clingo 5.8 ASP, the classic complete-solver approach to PCG (Smith & Mateas 2011). Reachability is a recursive rule. Same three objectives. |
| `pcg/factory_cpsat.py` | Exact machine placement on the factory floor (proven minimum handling cost), for the optimality gap. |
| `journal/wp3/run_factory_gap.py`, `analyze_factory_gap.py`, `check_factory_exact.py` | The gap experiment, its tables and `figures/factory_gap.png`, and an exhaustive-search check of the solver. |
| `journal/wp3/run_solver_baseline.py` | The experiment (resumable, one JSON line per run). |
| `journal/wp3/analyze_solver_baseline.py` | Tables, paired tests and `figures/solver_anytime.png`. |

**Same problem for everyone.** Each solver gets the WFC draft PARLEY repairs (same seed),
the number of enemies PARLEY placed on it, and PARLEY's global constraints. Fidelity is
the share of 2x2 windows that are learned patterns, the metric Stages A and D climb.

| Variant | Objective (lexicographic) |
|---|---|
| `repair` | fewest cells whose passability differs from the draft, then most valid windows |
| `fidelity` | most valid windows, then fewest changes |
| `budget` (ASP) | most valid windows with **at most as many changes as PARLEY made** on that draft (hard limit) |
| `wfc` | every window a learned pattern (hard, as in WFC), then fewest changes |

ASP search settings (`STRATEGIES` in `pcg/asp.py`) matter more than the time limit:
`ASP-repair`, `ASP-fidelity` and `ASP-wfc` are the first WP3a runs (branch and bound; plain
core-guided search for `wfc`). **`ASP-repair-cg`** is the repair objective under core-guided search with
disjoint cores and stratification; **`ASP-wfc-pf`** and `ASP-budget` use clingo's `many` portfolio
with model-guided restarts. The strongest setting per objective is the fair baseline.

Each solver run: 60 s wall clock on the 2-core workspace (CP-SAT 8 portfolio workers,
clingo 2 threads), every improving solution logged so 1/10/30 s values come from the
same run. Seeds: 10 at 16² and 32², 5 at 64² (WFC drafts take 13 s each at 64²).

## Results at 60 s (`logs/solver_summary.log`)

PARLEY here places enemies by bids, its method in the paper since 28 Dec; its rows and ASP-budget (which is
given PARLEY's change count) were re-run for that. The rows with random enemies are in
`results/solver_first_runs*.jsonl`.

**This replaces the first WP3a conclusion** that "both solvers fall apart from 32x32 up" and that
strict WFC with connectivity finds nothing at 16x16. Both came from the clingo search
setting, not from the problem.

Strongest variant per objective, next to PARLEY (means over 10 / 10 / 5 drafts; the full table,
including the weaker settings and CP-SAT, is in the log):

| Size | Method | Solution | Fidelity | Changes | Floor share | Diversity | Time |
|---|---|---|---|---|---|---|---|
| 16² | **PARLEY τ=0** | 100% | 0.914 | 33.1 | 0.38 | 0.504 | 8 ms |
| 16² | ASP-repair-cg | 100% | 0.777 | **30.3** | 0.44 | 0.530 | first plan 0.1 s |
| 16² | ASP-budget | 80% | 0.871 | 32.9 | 0.38 | 0.510 | up to 60 s |
| 16² | ASP-wfc-pf | 100% | **1.000** | 98.5 | 0.42 | 0.532 | first plan 0.1–1.1 s |
| 32² | **PARLEY τ=0** | 100% | **0.951** | 119.8 | 0.37 | 0.477 | 42 ms |
| 32² | ASP-repair-cg | 100% | 0.860 | **115.2** | 0.43 | 0.480 | all within 1 s |
| 32² | ASP-budget, ASP-wfc-pf | 0% | – | – | – | – | – |
| 64² | **PARLEY τ=0** | 100% | **0.965** | **471.8** | 0.35 | 0.457 | 0.4 s |
| 64² | ASP-repair-cg | 100% | 0.900 | 566.2 | 0.40 | 0.493 | all within 10 s |
| 64² | ASP-budget, ASP-wfc-pf | 0% | – | – | – | – | – |

(The unchanged draft's floor share is about 0.33 at every size. CP-SAT stays far behind ASP at every size.)

### What it says

1. **Validity is not the difference.** Every level any solver returned was valid.
2. **A well-configured ASP solver is a real competitor for minimal repair, at every size.** It
   changes about as many cells as PARLEY (fewer on 7 of 10 drafts at 16², 5 of 10 at 32², 2 of 5 at 64²),
   within 1–10 s, and its levels are not degenerate.
3. **PARLEY keeps the local style better than minimal repair.** Its fidelity is higher than ASP-repair-cg's
   on every draft (25 of 25). Asked for the best fidelity at PARLEY's own change budget, ASP solves 8 of 10
   drafts at 16² (0.871 vs 0.912 on those; PARLEY is higher on 5 of the 8, ASP on 3; not significant) and none at 32² or 64² in 60 s.
4. **Exact strict WFC with connectivity works at 16² and stops there.** ASP-wfc-pf reaches perfect
   fidelity on all ten 16² drafts by changing ~3x as many cells as PARLEY; nothing at 32² or 64² in 60 s.
5. **What PARLEY can claim** is the combination: validity by proof, few changes and a first valid level
   in 8 ms to 0.5 s. (Corrected in WP3b: "a balance no other method matched" holds only among the
   *solver* variants above 16²; a genetic algorithm on the same drafts beats it, see below.) It cannot claim that
   solvers fail, nor the fewest changes, nor the highest fidelity.
6. Fidelity alone misleads: the branch-and-bound ASP runs score 0.94–0.98 at 32²+ by filling the
   level with wall (floor share 0.02–0.15). Keep the floor-share and diversity columns.

Paired tests (Wilcoxon, Holm): with the added variants there are 30 tests, so 10 pairs can
reach at best p = 0.059 and 5 pairs p = 0.81. **No comparison is significant at 0.05 now**; WP4 needs
at least 12 solver seeds per size, or a smaller pre-registered set of tests.

## Longer budget: 10 minutes on 4 cores (`logs/solver_summary_long.log`)

The "starved solver" check: 10x the time and twice the threads (20x the core time) on the
first 3 drafts at 32² and 2 at 64². Same drafts in both columns; "–" = no level found.

| Size | Method | 60 s: solved, fidelity, changes | 10 min: solved, fidelity, changes |
|---|---|---|---|
| 32² | **PARLEY τ=0 (39 ms)** | 3/3, 0.954, 128 | same |
| 32² | ASP-repair-cg | 3/3, 0.862, 125 | 3/3, 0.855, 125 |
| 32² | ASP-budget | 0/3 | 1/3, 0.843, 120 |
| 32² | ASP-wfc-pf | 0/3 | **3/3, 1.000, 391** (first level after 161–206 s; floor share 0.15–0.28) |
| 32² | ASP-repair (default search) | 3/3, 0.947, 302 | 3/3, 0.874, 205 |
| 32² | CPSAT-repair | 3/3, 0.031, 702 | 3/3, 0.294, 551 |
| 64² | **PARLEY τ=0 (0.4 s)** | 2/2, 0.967, 506 | same |
| 64² | ASP-repair-cg | 2/2, 0.896, 549 | 2/2, 0.895, 558 |
| 64² | ASP-wfc-pf | 0/2 | 0/2 |
| 64² | CPSAT-repair | 0/2 | 1/2, 0.049, 2700 |

- **More time does not change the comparison with the best repair setting.** (At PARLEY's own, now smaller,
  change budget ASP solves 1 of 3 drafts at 32² in 10 minutes.) ASP-repair-cg finds its
  last improvement within 4 s and is then stuck; single drafts move both ways between the two
  budgets (e.g. 110 → 151 and 148 → 118 changes) because threads and search order differ.
- **More time does matter for strict WFC at 32²**: exact, fully pattern-consistent, connected levels
  appear after about 3 minutes, at 3.1x PARLEY's changes and with less floor. Still nothing at 64².
- The default-search and CP-SAT runs keep improving but stay behind PARLEY on changes.
- Only 3 and 2 drafts, one solver seed each: descriptive, no test is meaningful here.

## Factory floor: optimality gap on handling cost (`logs/factory_gap_summary.log`)

`pcg/factory_cpsat.py` keeps a PARLEY plan's walls and docks, lifts the machines off and places them
again at **proven minimum** handling cost under the same validity rules (method in the module
docstring). Floors: WP2's grid (WFC and noise drafts, 20×36 and 28×48, k = 4, 6, 8, first 15 seeds),
τ = 0, 360 plans. `check_factory_exact.py`: 64/64 small floors match exhaustive search.
Limit 45 s per floor, 2 workers.

| Stage D | Drafts | k | PARLEY | Optimum | Mean gap | Optimum proven |
|---|---|---|---|---|---|---|
| on | wfc | 4 | 62.8 | 55.0 | 15% | 100% |
| on | wfc | 6 | 69.2 | 55.1 | 27% | 100% |
| on | wfc | 8 | 74.6 | 54.9–57.9 | ≤ 38% | 83% |
| on | noise | 4 | 59.8 | 49.7 | 21% | 100% |
| on | noise | 6 | 66.7 | 49.3 | 36% | 100% |
| on | noise | 8 | 75.8 | 49.5–57.1 | ≤ 54% | 60% |
| off | wfc | 4 | 65.5 | 55.5 | 19% | 100% |
| off | wfc | 6 | 72.0 | 55.6 | 31% | 100% |
| off | wfc | 8 | 79.3 | 55.6–66.9 | ≤ 44% | 57% |
| off | noise | 4 | 66.2 | 51.7–52.5 | ≤ 28% | 90% |
| off | noise | 6 | 82.5 | 52.7–63.1 | ≤ 58% | 57% |
| off | noise | 8 | 99.7 | 52.9–89.7 | ≤ 90% | 10% |

Gaps with "≤" use the proven lower bound where the solver ran out of time, so they are upper limits.

- **PARLEY is a fast heuristic, not a near-optimal one**: with the full pipeline its route is 28%–32% longer than the optimum on average (median at most 28%), within 10% on 12% of floors and optimal on 3%.
- The gap grows with k and is larger on noisy drafts. Stage D narrows it.
- The optimum is almost always the plain dock-to-dock distance (97% of proven floors with Stage D on):
  all machines fit along the shortest route. PARLEY's excess is detours around
  machines placed earlier, which its one-leg-ahead bid does not see.
- The exact solver is not slow here: a median of 2.9 s per floor against 0.1 s for PARLEY. The paper should not
  argue that exact placement is out of reach at this size; it does fail to finish
  on some k = 8 floors.
- Pilot, not kept: adding the distance to the shipping dock to every machine's bid did not
  help (39 floors, Stage D off; lower cost on 19, higher on 18). A re-auction round does; see below.
- Not comparable with the WP2 "55% shorter than random" figure: there the random layouts
  also draw their docks at random.

## Pilot decisions (not in the final run, kept in code comments)

- CP-SAT with the draft as a hint and `repair_hint` crashed (OR-Tools 9.15 check failure) at 32²; dropped.
- A tighter "pattern-assignment" encoding for CP-SAT was worse than table constraints at 16² and 32²: its LP relaxation still lets every window be valid fractionally and the model is ~8x larger. Table encoding is the default.
- clingo (branch and bound) with the draft as a domain heuristic found **no** solution in 20 s; without it, first models came in <0.1 s at 16². The final runs use no heuristic.
- CP-SAT warm-started from PARLEY's own level (16², 10 s) raised fidelity 0.849 → 0.929 at the same changes: a complete solver can polish PARLEY's output (hybrid, for WP3b).

## Factory re-auction round (branch `journal/wp2-factory-reauction`; `logs/reauction_summary.log`)

`FactoryPARLEY(reauction=True)`, **on by default since 28 Dec** (Akmal's decision for the paper). The gap table
above was measured without it; the paper's gap is the "on" column below. Theory: Proposition 10. WP2 tables: re-run. After Stage C the machines take
turns: a machine lifts itself off and re-bids for every feasible site, bidding minus the length of the
**whole route**. It moves only if the route gets strictly shorter. So every intermediate plan is
valid, the integer cost falls with each move and the round ends. τ does not act in it; the gap was
measured at τ = 0 only. With it off, all 360 earlier plans are reproduced exactly.

| | n | Mean gap, off | Mean gap, on | Within 10% of optimum, off → on |
|---|---|---|---|---|
| Machine auctions alone (Stage D off, same floor) | 180 | 34–45% | **8–17%** | 11% → 48% |
| Full pipeline (each on its own final floor) | 180 | 28–32% | **16–20%** | 12% → 37% |

- Full pipeline by k = 4 / 6 / 8: 18% → 7%, 32% → 21–22%, 35–46% → 21–31%. All plans valid, no fallback.
- The route is shorter on 137 floors, equal on 34 and longer on 9: Stage D then repairs a different
  floor, so the full pipeline has no "never longer" guarantee. Before Stage D it is never longer (160 / 20 / 0).
- The gap shrinks less after Stage D because Stage D also opens shorter aisles that lower the optimum.
  Running the round after Stage D instead is untested.
- Cost: median 0.10 → 0.43 s per plan (36 plans, idle machine; at most 2.5 s). The exact solver's median is about 3 s.
- What is left are local optima that need two machines to move together.

```bash
python journal/wp3/run_factory_gap.py --reauction --out factory_gap_reauction_runs.jsonl   # ~15 min
python journal/wp3/compare_reauction.py    # ~2 min; expect 360/360 identical when off, 180/180 valid
```

## WP3b: the remaining baselines (`logs/wp3b_summary.log`)

Same WFC drafts as WP3a (seeds 0-29 at 16² and 32², 0-9 at 64²). Every repair method is given
the enemy count PARLEY placed, because enemies break learned windows and a method free to drop
them would score a higher fidelity for that reason alone.

| Method | What it is | Code |
|---|---|---|
| MGM, DSA | Classic DCOP: one agent per cell, one flat negotiation over a shared utility (valid windows, minus 5 per extra region, missing or surplus entity). DSA p = 0.02, tuned on held-out drafts | `pcg/dcop.py` |
| EA-repair | Genetic algorithm started from the draft, same utility, 60 s | `pcg/strong_baselines.py` |
| EA-budget | The same with at most as many changes as PARLEY made on that draft | " |
| Keep-largest | Keep the largest open region, wall off the rest | " |
| cWFC-retry | Constrained WFC restarted until valid, 60 s (not run at 64²) | " |
| EWFC, EWFC-best, EWFC+ | Evolutionary WFC as published; keeping its best level; and given PARLEY's example, count repair and a connectivity term (16² only: 1,000 WFC runs per level) | " |
| PCGRL | Narrow PCGRL started from the draft, PPO, 10M steps, 3 training seeds, trained at 16² only | `pcg/pcgrl.py`, `train_pcgrl.py` |
| Gemma 4 26B, Qwen3.5 4B | Local LLM given the rules, the example and the draft. "-1" is its first answer; "-agent" gets a validator's report and answers again, up to 20 answers or 300 s (1,200 s at 32²). Each answer is a list of cell changes; reasoning off, temperature 0.7 (30 drafts at 16², 10 at 32²) | `llm/run_llm.py`, `llm/llm_io.py` |
| Hybrid | PARLEY's level polished by CP-SAT for 60 s (10, 10 and 5 drafts) | `run_wp3b.py` |
| Hetero-* | PARLEY with unlike agents: ability, preference or role | `pcg/hetero.py` |
| PARLEY-random | PARLEY with `enemy_auction=False`: enemies on random cells, the rule before 28 Dec | `pcg/parley.py` |

![Fidelity against cells changed](figures/wp3b_tradeoff.png)

### Results (means; time is the median)

| Size | Method | n | Valid | Fidelity | Changes | Floor | Fitness | Diversity | Time |
|---|---|---|---|---|---|---|---|---|---|
| 16² | PARLEY tau=0 | 30 | 100% | 0.914 | 33.2 | 0.38 | 0.921 | 0.502 | 7 ms |
| 16² | PARLEY tau=2 | 30 | 100% | 0.877 | 41.2 | 0.38 | 0.906 | 0.505 | 9 ms |
| 16² | PARLEY-random tau=0 | 30 | 100% | 0.863 | 40.7 | 0.38 | 0.922 | 0.504 | 7 ms |
| 16² | PARLEY-random tau=2 | 30 | 100% | 0.866 | 42.8 | 0.38 | 0.904 | 0.508 | 8 ms |
| 16² | Hybrid | 10 | 100% | 0.981 | 39.3 | 0.38 | 0.912 | 0.498 | 60.1 s |
| 16² | Keep-largest | 30 | 100% | 0.865 | 57.9 | 0.11 | 0.906 | 0.191 | 0 ms |
| 16² | MGM | 30 | 17% | 0.937 | 11.7 | 0.35 | 0.820 | 0.487 | 3 ms |
| 16² | DSA | 30 | 100% | 0.904 | 64.2 | 0.46 | 0.892 | 0.541 | 40 ms |
| 16² | EA-budget | 30 | 97% | 0.978 | 33.0 | 0.38 | 0.906 | 0.505 | 60.0 s |
| 16² | EA-repair | 30 | 100% | 0.997 | 85.0 | 0.43 | 0.907 | 0.521 | 60.0 s |
| 16² | PCGRL | 90 | 19% | 0.914 | 49.0 | 0.44 | 0.602 | 0.518 | 410 ms |
| 16² | Gemma 4 26B-1 | 30 | 0% | 0.909 | 13.4 | 0.36 | 0.533 | 0.481 | 20.5 s |
| 16² | Gemma 4 26B-agent | 30 | 90% | 0.682 | 67.0 | 0.55 | 0.868 | 0.540 | 102.1 s |
| 16² | Qwen3.5 4B-1 | 30 | 0% | 0.882 | 19.2 | 0.40 | 0.577 | 0.509 | 10.8 s |
| 16² | Qwen3.5 4B-agent | 30 | 60% | 0.561 | 89.6 | 0.63 | 0.803 | 0.510 | 60.3 s |
| 16² | Hetero-ability | 30 | 100% | 0.897 | 25.9 | 0.38 | 0.916 | 0.503 | 5 ms |
| 16² | Hetero-preference | 30 | 100% | 0.914 | 34.0 | 0.39 | 0.917 | 0.509 | 7 ms |
| 16² | Hetero-role | 30 | 100% | 0.912 | 33.5 | 0.38 | 0.918 | 0.501 | 6 ms |
| 16² | cWFC-retry | 30 | 0% | 0.968 | – | 0.34 | 0.738 | 0.470 | 60.1 s |
| 16² | EWFC | 30 | 0% | 0.225 | – | 0.68 | 0.563 | 0.753 | 40.1 s |
| 16² | EWFC-best | 30 | 10% | 0.350 | – | 0.64 | 0.682 | 0.691 | 40.1 s |
| 16² | EWFC+ | 30 | 100% | 0.672 | – | 0.59 | 0.914 | 0.572 | 38.6 s |
| 32² | PARLEY tau=0 | 30 | 100% | 0.949 | 116.4 | 0.36 | 0.884 | 0.478 | 40 ms |
| 32² | PARLEY tau=2 | 30 | 100% | 0.927 | 140.5 | 0.37 | 0.881 | 0.483 | 45 ms |
| 32² | PARLEY-random tau=0 | 30 | 100% | 0.918 | 134.1 | 0.36 | 0.884 | 0.479 | 39 ms |
| 32² | PARLEY-random tau=2 | 30 | 100% | 0.917 | 144.2 | 0.37 | 0.881 | 0.484 | 43 ms |
| 32² | Hybrid | 10 | 100% | 0.964 | 126.7 | 0.37 | 0.871 | 0.476 | 60.3 s |
| 32² | Keep-largest | 30 | 100% | 0.935 | 283.2 | 0.05 | 0.906 | 0.095 | 0 ms |
| 32² | MGM | 30 | 0% | 0.957 | 46.1 | 0.34 | 0.763 | 0.462 | 100 ms |
| 32² | DSA | 30 | 100% | 0.942 | 271.9 | 0.45 | 0.883 | 0.515 | 580 ms |
| 32² | EA-budget | 30 | 100% | 0.978 | 116.1 | 0.35 | 0.888 | 0.470 | 60.0 s |
| 32² | EA-repair | 30 | 100% | 0.996 | 321.5 | 0.41 | 0.878 | 0.501 | 60.0 s |
| 32² | PCGRL | 90 | 26% | 0.939 | 220.4 | 0.45 | 0.681 | 0.506 | 1.7 s |
| 32² | Gemma 4 26B-1 | 10 | 0% | 0.916 | 37.9 | 0.35 | 0.620 | 0.490 | 63.9 s |
| 32² | Gemma 4 26B-agent | 10 | 60% | 0.647 | 313.6 | 0.59 | 0.809 | 0.521 | 724.7 s |
| 32² | Qwen3.5 4B-1 | 10 | 0% | 0.820 | 137.8 | 0.45 | 0.636 | 0.506 | 44.5 s |
| 32² | Qwen3.5 4B-agent | 10 | 50% | 0.289 | 537.7 | 0.84 | 0.782 | 0.290 | 330.7 s |
| 32² | Hetero-ability | 30 | 100% | 0.937 | 94.5 | 0.37 | 0.887 | 0.482 | 32 ms |
| 32² | Hetero-preference | 30 | 100% | 0.947 | 116.5 | 0.37 | 0.886 | 0.482 | 39 ms |
| 32² | Hetero-role | 30 | 100% | 0.948 | 117.3 | 0.36 | 0.887 | 0.478 | 36 ms |
| 32² | cWFC-retry | 30 | 0% | 0.962 | – | 0.33 | 0.704 | 0.453 | 60.8 s |
| 64² | PARLEY tau=0 | 10 | 100% | 0.965 | 455.5 | 0.35 | 0.863 | 0.457 | 421 ms |
| 64² | PARLEY tau=2 | 10 | 100% | 0.960 | 507.4 | 0.35 | 0.856 | 0.463 | 427 ms |
| 64² | PARLEY-random tau=0 | 10 | 100% | 0.958 | 478.4 | 0.35 | 0.863 | 0.458 | 411 ms |
| 64² | PARLEY-random tau=2 | 10 | 100% | 0.958 | 514.2 | 0.35 | 0.856 | 0.463 | 413 ms |
| 64² | Hybrid | 5 | 100% | 0.965 | 476.4 | 0.35 | 0.858 | 0.456 | 61.3 s |
| 64² | Keep-largest | 10 | 100% | 0.983 | 1262.8 | 0.02 | 0.896 | 0.032 | 0 ms |
| 64² | MGM | 10 | 0% | 0.967 | 204.9 | 0.33 | 0.816 | 0.445 | 6.7 s |
| 64² | DSA | 10 | 100% | 0.973 | 1170.0 | 0.44 | 0.859 | 0.501 | 12.2 s |
| 64² | EA-budget | 10 | 90% | 0.977 | 454.8 | 0.34 | 0.870 | 0.452 | 60.0 s |
| 64² | EA-repair | 10 | 100% | 0.990 | 1097.2 | 0.39 | 0.864 | 0.480 | 60.0 s |
| 64² | PCGRL | 30 | 10% | 0.946 | 1130.0 | 0.47 | 0.686 | 0.482 | 8.9 s |
| 64² | Hetero-ability | 10 | 100% | 0.952 | 370.2 | 0.36 | 0.863 | 0.465 | 330 ms |
| 64² | Hetero-preference | 10 | 100% | 0.966 | 454.3 | 0.35 | 0.863 | 0.461 | 375 ms |
| 64² | Hetero-role | 10 | 100% | 0.965 | 459.7 | 0.35 | 0.864 | 0.460 | 413 ms |

### Search over time: share of drafts with a valid level, mean fidelity of those

| Size | Method | 0.1 s | 1 s | 10 s | 60 s | First valid level (median) |
|---|---|---|---|---|---|---|
| 16² | EA-budget | 43%, 0.891 | 93%, 0.949 | 97%, 0.969 | 97%, 0.978 | 107 ms |
| 16² | EA-repair | 77%, 0.898 | 100%, 0.969 | 100%, 0.990 | 100%, 0.997 | 67 ms |
| 32² | EA-budget | 0% | 73%, 0.944 | 97%, 0.967 | 100%, 0.978 | 773 ms |
| 32² | EA-repair | 0% | 100%, 0.956 | 100%, 0.986 | 100%, 0.996 | 595 ms |
| 64² | EA-budget | 0% | 0% | 60%, 0.962 | 90%, 0.976 | 7.5 s |
| 64² | EA-repair | 0% | 0% | 90%, 0.974 | 100%, 0.990 | 5.3 s |

Paired tests: `logs/wp3b_summary.log`.

### What this shows

1. **PARLEY does not have the best balance of changes and fidelity.** With the same draft, enemy
   count and number of changes, the genetic algorithm reaches 0.978 / 0.978 / 0.977 against PARLEY's
   0.914 / 0.949 / 0.965 (16² / 32² / 64²), higher on all 70 drafts and with a valid
   level on 68 (its level was invalid on one draft at 16² and one at 64²). The paper must not claim that no
   method matches PARLEY's balance.
2. **What PARLEY keeps is the guarantee and the speed.** Its valid level comes in 7 ms / 40 ms / 0.42 s;
   the genetic algorithm's first valid level in 0.11 s / 0.77 s / 7.5 s (medians), 15 to 19 times later.
   At PARLEY's change count it also still had no valid level after 60 s on 2 of 70 drafts (one at 16², one at 64²).
3. **Enemy bids are what brought PARLEY closer.** With enemies on random cells ("PARLEY-random") most
   broken windows touch an enemy (21.8 of 30.9 at 16²). Letting cells bid for enemies by the windows they
   keep raises fidelity from 0.863 / 0.918 / 0.958 with fewer changes and the same time. In the first runs,
   against PARLEY-random's larger change count, the genetic algorithm was valid on all 70 drafts
   (`results/wp3b_first_runs.jsonl`).
4. **The protocol matters, not just having agents.** MGM is valid on 17% of drafts at 16² and none above:
   opening a corridor takes several cells moving together. DSA was valid on all 70 drafts, but with 1.9 to 2.6
   times PARLEY's changes, 6 to 29 times its time and no guarantee. Its fidelity is below PARLEY's at
   16² (0.904, not significant) and 32² (0.942, p = 0.03) and above it at 64² (0.973, 10 drafts).
5. **Unlike agents buy nothing here.** Ability-limited agents change fewer cells but lose fidelity (0.897 / 0.937 / 0.952);
   preferences and roles are within 0.003 of PARLEY. Every level stays valid.
6. **Generators.** Constrained WFC with restarts never gave a valid level in 60 s. Published Evolutionary WFC
   gives none; the strengthened version is always valid at 16² but at fidelity 0.672 in about 39 s.
7. **PCGRL** at this budget gives a valid level on 19% / 26% / 10% of runs. Read it as "10M steps on a CPU is not
   enough", not as a limit of the method.
8. **Hybrid**: the exact polish lifts 16² to 0.981 and 32² to 0.964 but does nothing at 64² in 60 s. For the same time the
   genetic algorithm is about level at 16² with fewer changes, and better at 32² and 64², but without the guarantee.
9. Keep-largest leaves 2 to 11% floor: read its fidelity with the floor share.
10. **Local LLMs can repair some levels with a validator in the loop, but slowly and out of style.** No first answer
    was valid. With feedback at 16², Gemma 4 26B met every rule on 24 of 30 drafts (7 answers, 97 s, medians) and
    Qwen3.5 4B on 15 of 30 (14 answers, 56 s), against 30 of 30 in 7 ms for PARLEY. On the drafts they repaired,
    fidelity is 0.689 and 0.535 against PARLEY's 0.916 and 0.910 (lower on every draft), at 2.0 and 2.9 times
    the changes, because they open the level up (floor share 0.55 and 0.67; the draft's is about 0.33, PARLEY's 0.38).
    **At 32²** each model met every rule on 3 of 10 drafts, after 222 to 573 s (Gemma) and 216 to 437 s (Qwen), against
    10 of 10 in 40 ms for PARLEY. Over all ten drafts fidelity is 0.647 and 0.289 against PARLEY's 0.951, lower on every
    draft, and Qwen changes over half of all cells: closer to a redraw than a repair. All 14 failures used their 20 answers.
    The table's validity is higher (90% and 60% at 16², 60% and 50% at 32²) because its predicate does not ask for the
    exact enemy count.

### Limitations

- LLMs: two models, one setting each, chosen on 8 held-out drafts (`llm/llm_pilot*.jsonl`). Both ended 3 of 8 valid, so both were
  run in full. Reasoning on (only "high" is offered) used all 12,000 tokens without an answer. Their times come from
  another machine (below) and are not comparable in detail. The time limit is checked between answers.
- LLMs at 32²: these rows are a re-run with an 8,192-token cap and 1,200 s per draft (`llm/llm_runs_32.jsonl`; no answer cut off).
  The first run (4,072 tokens, 300 s) gave 0 of 10 for both models, with 126 of 178 answers cut off and lost, because the
  schema allows longer answers than that cap. State both limits in the paper. At 16² the first limits stand: no answer was cut off.
- 3 of 10 each does not show that the two models are equally good.
- 64² has 10 drafts, so with this many tests nothing there is significant after Holm.
- Search methods got 60 s on 1 core; the workspace was shared between runs, so timings are approximate.
- PCGRL was trained at 16² and applied to larger grids; no hyperparameter search was made.

### LLM setup, for the methods section

Magnitude 0.3.55 on Windows 11, Ryzen 7 7800X3D, 32 GB RAM, RTX 5070 Ti 16 GB (driver 610.88), 256K context.

| Model | Quantisation | Weights file | In VRAM |
|---|---|---|---|
| gemma4:26b | Q4_K_M | 16,947,541,728 bytes, sha256 `dfd98d2734212d0c128e128e5d88edac764aaa4f4af2f4c196941f2354aab8da` | 13.4 GB; 4.7 GB in RAM |
| qwen3.5:4b | Q8_0 | 4,482,403,136 bytes, sha256 `50ce062dbe80b319b83b6abe505ef551632f48fa242c826abe8c4c994b14cc07` | all |

```bash
python journal/wp3/llm/run_llm.py --model MODEL_ID --mode edit --label gemma-edit --extra '{"reasoning_effort": "none"}'   # about 2 h; label qwen-edit for Qwen
python journal/wp3/llm/run_llm.py --model MODEL_ID --mode edit --label gemma-edit-32 --extra '{"reasoning_effort": "none"}' \
    --sizes 32 --max-tokens 8192 --limit 1200 --out journal/wp3/llm/llm_runs_32.jsonl      # 1 to 2 h per model
python journal/wp3/llm/llm_io.py      # scores 16² from llm_runs.jsonl and 32² from llm_runs_32.jsonl into results/wp3b_runs.jsonl; expect 160 rows
```

## Limitations / next (WP3a)

- The long run used 4 cores, not 16+, and 3 and 2 drafts.
- WP4: at least 12 solver seeds per size for ASP-repair-cg, ASP-wfc-pf and ASP-budget; CP-SAT and the
  branch-and-bound ASP rows can move to the supplement.
- Factory: optimum unproven on 17 of 180 full-pipeline floors.
- Lock-and-key has no solver baseline yet.

## Reproduce and validate

```bash
pip install ortools==9.15.6755 clingo==5.8.3
python journal/wp3/run_solver_baseline.py --sizes 16 --seeds 2 --limit 5 --out smoke.jsonl   # 1 min smoke test
python journal/wp3/run_solver_baseline.py          # ~3.3 h; resumable; expect PARLEY 100% valid, every solver solution valid
python journal/wp3/run_solver_baseline.py --limit 600 --threads 4 --out solver_runs_long.jsonl \
    --sizes 32 --seeds 3 --methods ASP-repair-cg ASP-wfc-pf ASP-repair ASP-budget CPSAT-repair   # 2.5 h
python journal/wp3/run_solver_baseline.py --limit 600 --threads 4 --out solver_runs_long.jsonl \
    --sizes 64 --seeds64 2 --methods ASP-repair-cg ASP-wfc-pf CPSAT-repair                       # 1 h
python journal/wp3/check_factory_exact.py; echo "exit=$?"   # 20 s; expect 64/64, exit=0
python journal/wp3/run_factory_gap.py              # ~45 min on 4 cores; resumable; expect every exact plan valid
python journal/wp3/analyze_factory_gap.py          # tables + figures/factory_gap.png
python journal/wp3/analyze_solver_baseline.py --long
python journal/wp3/analyze_solver_baseline.py      # tables + figures/solver_anytime.png
```
```bash
pip install ".[solvers,baselines]"
python journal/wp3/run_wp3b.py --sizes 16 --seeds 2 --limit 5 --out smoke.jsonl   # smoke test
python journal/wp3/train_pcgrl.py --steps 10000000 --seed 0     # and 1, 2; ~50 min each
python journal/wp3/run_wp3b.py --workers 3                      # ~3 h; resumable (the paper runs used --seeds 10 --seeds64 5 for Hybrid)
python journal/wp3/analyze_wp3b.py                              # tables; exit 1 if a guaranteed method is invalid
python journal/wp3/plot_wp3b.py                                 # figures/wp3b_tradeoff.png
python journal/wp3/check_wp3b.py; echo "exit=$?"                # about 1 min; expect all passed, exit=0
```
Solver timings depend on hardware, so the solver rows will differ in detail on another machine.
