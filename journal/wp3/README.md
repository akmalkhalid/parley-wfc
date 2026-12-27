# WP3a: complete-solver baselines (CP-SAT and ASP)

The plan calls this the critical baseline: can an off-the-shelf complete solver,
given the **same constraints**, do what PARLEY does?

## What was added

| File | What it is |
|---|---|
| `pcg/cpsat.py` | Dungeon level as one CP-SAT model (OR-Tools 9.15): one-hot tiles; exactly one player, key and door; a fixed enemy count; single passable region by single-commodity flow from the player; 2x2 pattern windows by table constraints. Objectives `repair`, `fidelity`, `wfc` (below). Optional warm start from a complete level, with a feasible flow derived from it (`hint_grid`). |
| `pcg/asp.py` | The same problem in clingo 5.8 ASP, the classic complete-solver approach to PCG (Smith & Mateas 2011). Reachability is a recursive rule. Same three objectives. |
| `journal/wp3/run_solver_baseline.py` | The experiment (resumable, one JSON line per run). |
| `journal/wp3/analyze_solver_baseline.py` | Tables, paired tests and `figures/solver_anytime.png`. |

**Same problem for everyone.** Each solver gets the WFC draft PARLEY repairs (same seed),
the number of enemies PARLEY placed on it, and PARLEY's global constraints. Fidelity is
the share of 2x2 windows that are learned patterns, the metric Stages A and D climb.

| Variant | Objective (lexicographic) |
|---|---|
| `repair` | fewest cells whose passability differs from the draft, then most valid windows |
| `fidelity` | most valid windows, then fewest changes |
| `wfc` | every window a learned pattern (hard, as in WFC), then fewest changes; 16x16 only |

Each solver run: 60 s wall clock on the 2-core workspace (CP-SAT 8 portfolio workers,
clingo 2 threads), every improving solution logged so 1/10/30 s values come from the
same run. Seeds: 10 at 16² and 32², 5 at 64² (WFC drafts take 13 s each at 64²).

## Pilot decisions (not in the final run, kept in code comments)

- CP-SAT with the draft as a hint and `repair_hint` crashed (OR-Tools 9.15 check failure) at 32²; dropped.
- A tighter "pattern-assignment" encoding for CP-SAT was worse than table constraints at 16² and 32²: its LP relaxation still lets every window be valid fractionally and the model is ~8x larger. Table encoding is the default.
- clingo with the draft as a domain heuristic found **no** solution in 20 s; without it, first models came in <0.1 s at 16². The final runs use no heuristic.
- CP-SAT warm-started from PARLEY's own level (16², 10 s) raised fidelity 0.849 → 0.929 at the same changes: a complete solver can polish PARLEY's output (hybrid, for WP3b).

## Results (`logs/solver_summary.log`)

| Size | Method | Solution in 60 s | Valid | Fidelity | Changes to draft | Floor share | Diversity | Time |
|---|---|---|---|---|---|---|---|---|
| 16² | **PARLEY τ=0** | 100% | 100% | 0.863 | 39.9 | 0.39 | 0.505 | **8 ms** |
| 16² | ASP-repair | 100% | 100% | 0.845 | 36.3 | 0.39 | 0.508 | 60 s |
| 16² | ASP-fidelity | 100% | 100% | **1.000** | 104.7 | 0.38 | 0.508 | 60 s |
| 16² | CPSAT-repair | 100% | 100% | 0.617 | 83.7 | 0.64 | 0.528 | 60 s |
| 16² | CPSAT-fidelity | 100% | 100% | 0.513 | 135.8 | 0.69 | 0.512 | 60 s |
| 16² | ASP-wfc / CPSAT-wfc | **0%** | – | – | – | – | – | 60 s |
| 32² | **PARLEY τ=0** | 100% | 100% | 0.916 | **135.4** | 0.37 | **0.478** | 37 ms |
| 32² | ASP-repair | 100% | 100% | 0.937 | 328.6 | **0.07** | 0.133 | 60 s |
| 32² | ASP-fidelity | 100% | 100% | 0.961 | 405.6 | 0.15 | 0.263 | 60 s |
| 32² | CPSAT-repair | 100% | 100% | 0.039 | 679.7 | 1.00 | 0.062 | 60 s |
| 32² | CPSAT-fidelity | 100% | 100% | 0.052 | 679.9 | 0.99 | 0.070 | 60 s |
| 64² | **PARLEY τ=0** | 100% | 100% | 0.958 | **491.8** | 0.35 | **0.457** | 0.5 s |
| 64² | ASP-repair | 100% | 100% | 0.982 | 1329.4 | **0.02** | 0.047 | 61 s |
| 64² | ASP-fidelity | 100% | 100% | 0.984 | 1383.0 | 0.04 | 0.073 | 60 s |
| 64² | CPSAT-repair / fidelity | **0%** | – | – | – | – | – | 62 s |

(The draft's floor share is about 0.37 at every size.)

### What it says

1. **Validity is not the difference.** Every solution any solver returned was valid,
   as PARLEY's always are. The difference is cost and what the solution looks like.
2. **At 16² a complete solver is competitive, at ~7,500x the time.** ASP-repair matches
   PARLEY on changes (36 vs 40) and fidelity (0.85 vs 0.86); no significant difference.
   ASP-fidelity reaches perfect fidelity by rewriting ~105 cells.
3. **From 32² up the solvers degenerate.** Within 60 s neither solver gets near the
   minimal repair: ASP's incumbents keep fidelity high by **turning almost the whole
   level into wall** (floor share 0.07 at 32², 0.02 at 64²; all-wall windows are learned
   patterns), and CP-SAT's by turning it into open floor (0.99–1.00) with fidelity ~0.04;
   CP-SAT finds nothing at 64². Changes are 2.4–5x PARLEY's; diversity collapses from
   ~0.47 to 0.05–0.26. PARLEY keeps the draft's character (floor share 0.35–0.39) in
   under a second.
4. **Hard patterns plus connectivity (constrained WFC solved exactly) found no solution in
   60 s at 16² with either solver** (we cannot tell infeasible from too hard; neither
   solver proved infeasibility). This is the case for a soft, negotiated local objective.
5. The fidelity numbers alone would mislead: the floor-share and diversity columns are
   needed in the paper to show that the solvers' higher fidelity at 32²+ is degenerate.

Paired tests (PARLEY τ=0 vs each solver, Wilcoxon, Holm over 20 tests): PARLEY needs
fewer changes than every solver on **every** draft at 32² and 64². With 10 (5) pairs
the smallest attainable Holm-adjusted p is 0.039 (0.44), so the 64² tests cannot
reach significance; WP4 should raise the solver seeds.

## Limitations / next

- 60 s on 2 cores. A longer budget (e.g. 10 min, 16+ cores) is worth one supplementary
  run so a reviewer cannot say the solvers were starved; the anytime curves already show
  ASP's changes have flattened by 30 s at 32² and 64².
- Only the dungeon domain. Next: the same treatment for the factory floor, where a MIP/
  CP-SAT placement gives an optimality gap on handling cost, and lock-and-key.
- Hybrid (PARLEY warm start + CP-SAT polish) as a WP3b variant.

## Reproduce and validate

```bash
pip install ortools==9.15.6755 clingo==5.8.3
python journal/wp3/run_solver_baseline.py --sizes 16 --seeds 2 --limit 5 --out smoke.jsonl   # 1 min smoke test
python journal/wp3/run_solver_baseline.py          # ~2.2 h; resumable; expect PARLEY 100% valid, every solver solution valid
python journal/wp3/analyze_solver_baseline.py      # tables + figures/solver_anytime.png
```
Solver timings depend on hardware, so the solver rows will differ in detail on another machine.
