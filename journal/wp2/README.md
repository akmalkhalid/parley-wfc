# WP2: Stage D and new domains (lock-and-key, Sokoban)

## What was added

| File | What it is |
|---|---|
| `pcg/repair.py` | **Stage D**, validity-preserving pattern repair. Runs the Stage A negotiation again *after* Stage C. A set of moves is kept only if the level still passes the domain's validity predicate; failing sets are split in half (group testing), and a single move that fails on its own is blocked. Entity cells never move. |
| `pcg/parley.py` | `generate(..., polish=True)` runs Stage D by default; `is_valid()` (strong validity); `_repair_movers()` shared by Stages A and D; `alias` lets a domain score its own tiles as the example's tiles. All WP1b results were identical after the refactor, before Stage D was switched on. |
| `pcg/lockkey.py` | **Domain 1: ordered lock-and-key.** `LockKeyPARLEY(example, q)` with q = 1..3 key-door pairs and a goal; `is_valid(grid, q)`; `solution_length(grid, q)`. |
| `pcg/render.py` | Colours for keys 2-3, doors 2-3 and the goal (each key shares a hue family with its door). |
| `experiments/run_ablation.py` | New variant "- Stage D". |
| `journal/wp2/run_lockkey.py` | Lock-and-key experiment (below). |
| `journal/wp2/make_gallery.py` | `figures/lockkey_gallery.png`. |
| `pcg/sokoban.py` | **Domain 2: Sokoban.** `SokobanPARLEY(m)` with m = 1..3 boxes; `SOKOBAN_EXAMPLE` (original 10x10 input); `is_valid(grid, certificate)`; `replay()`; exact push-optimal `solve()` (verification only). |
| `journal/wp2/run_sokoban.py`, `compare_sokoban.py`, `make_sokoban_gallery.py` | Sokoban experiment (final or first version), first-vs-final comparison, and `figures/sokoban_gallery.png` (median-difficulty levels). |
| `journal/wp1/theory.tex` | Prop. 4 (Stage D), Definition 3 and Prop. 6 (ordered lock-and-key), Definition 4 and Prop. 7 (solvable Sokoban); 9 pages. |
| `journal/wp1/verify_theory.py` | 17 checks (adds Stage D, lock-and-key and Sokoban). |

## The lock-and-key domain

Validity (Definition 3): one player, keys K1..Kq, doors D1..Dq and a goal; a
single passable region; and for every j, Kj is reachable with Dj..Dq closed
while the next item (K(j+1) or the goal) is *not*. Every door is a real lock.

Construction (Stage C for this domain): negotiate a deep player and a goal
anchor f at least 2q+1 steps away, then q distance thresholds along the
shortest path to f, chosen for balanced zone sizes. The door Dj sits on the
path at distance bj; every other cell at that distance which touches the
region beyond Dj becomes wall. Cells leading only into side pockets stay
open, so the pockets join the zone before the door. Keys and goal are
auctioned inside their reachability classes. Proposition 6 proves validity for
every tau when H + W − 2 ≥ 2q + 1.

## Results (`run_lockkey.py`, 30 seeds per cell, 1,440 levels)

**Validity: 100% in every cell** (q = 1, 2, 3; WFC and 50% noise drafts; 16²
and 32²; tau 0 and 2; Stage D on and off). The shallow-support guard was never
needed, and at most 0.9% of the support was pruned.

| Drafts | Size | q | Route length τ=0 / τ=2 | Fidelity without → with Stage D (τ=0) | Diversity | Time (ms) |
|---|---|---|---|---|---|---|
| WFC | 16² | 1 | 62 / 39 | 0.786 → 0.851 | 0.506 | 8 |
| WFC | 16² | 2 | 75 / 48 | 0.769 → 0.836 | 0.515 | 9 |
| WFC | 16² | 3 | 82 / 54 | 0.753 → 0.825 | 0.520 | 11 |
| WFC | 32² | 1 | 146 / 94 | 0.865 → 0.915 | 0.481 | 39 |
| WFC | 32² | 2 | 189 / 106 | 0.861 → 0.912 | 0.482 | 46 |
| WFC | 32² | 3 | 210 / 122 | 0.855 → 0.906 | 0.484 | 58 |
| Noise | 16² | 1 | 69 / 42 | 0.720 → 0.804 | 0.562 | 11 |
| Noise | 16² | 3 | 94 / 58 | 0.687 → 0.768 | 0.572 | 15 |
| Noise | 32² | 1 | 144 / 97 | 0.834 → 0.895 | 0.523 | 73 |
| Noise | 32² | 3 | 211 / 133 | 0.824 → 0.884 | 0.526 | 87 |

All 48 cells are in `results/lockkey.json`; every run is in
`results/lockkey_runs.jsonl`.

What it shows:
- **Stage D always helps fidelity** (+0.05 to +0.09) and never costs validity.
- **Here temperature controls the route, not diversity.** At tau = 0 the
  auctions pick the deepest cells, so routes are about 1.5 to 1.7 times
  longer than at tau = 2. Diversity barely moves. Temperature is a difficulty
  knob in this domain.
- **The construction is cheap on WFC drafts**, which are long winding
  corridors, so each distance layer is only a cell or two wide.

## Known weakness

At tau > 0 two thresholds can land only 2 steps apart, leaving a zone of a
few cells (the gallery's bottom-right panel: door 2, key 3 and door 3 in one
corridor). Validity is unaffected, but it is poor design. To fix in WP3/WP4:
a minimum zone size or route-length share in the threshold auction, measured
on the same runs.

## Domain 2: Sokoban (`pcg/sokoban.py`)

Validity (Definition 4): one player, m boxes and m goals, one passable
region, not already solved, and solvable.

Construction, by negotiated reverse play: every box starts on a goal, and box
agents negotiate a sequence of *pulls* (reverse pushes). The reversed pull
sequence is a push solution, the **certificate** (Proposition 7). Stage D
uses "the certificate still solves the level" as its validity predicate,
which is cheap and sufficient; an exact solver is used only to verify.

The negotiation was tuned for difficulty (15 Dec) without touching the
guarantee:
- **Goal auction by pull reach.** Every goal must admit a pull, and goals bid
  by how far a lone box can be pulled from them, among cells with reach ≥ 4
  when any exist. Goals no longer land in cramped pockets, where boxes
  never left their goal or the player got trapped after one pull.
- **Pull bids by pull distance**, the number of pulls a lone box needs from
  its goal, rather than walking distance, plus a one-step lookahead on how
  many legal pulls remain, so agents avoid dead ends.
- **Best-prefix selection.** Every prefix of a legal pull sequence is a legal
  reverse play, so agents keep the prefix whose boxes are hardest to return
  (cheapest box-to-goal assignment by pull distance, a lower bound on pushes).
- Budget raised from 8 to 16 pulls per box.
The first version stays available as `SokobanPARLEY.FIRST_VERSION`.

Never offered, in both versions: the pull that would undo the previous one,
and any pull that would put every box back on a goal.

### Results (`run_sokoban.py`, 30 seeds per cell, 1,440 levels)

**Validity: 100% in every cell** (m = 1, 2, 3; WFC and 50% noise drafts; 10²
and 14²; tau 0 and 2; Stage D on and off). The exact solver checked every
Stage-D level (720) and confirmed **all solvable and none already solved**.

| Drafts | Size | m | Optimal pushes τ=0 / τ=2 | Trivial (≤ 2 pushes) τ=0 / τ=2 | Fidelity without → with Stage D (τ=0) | Diversity | Time (ms) |
|---|---|---|---|---|---|---|---|
| WFC | 10² | 1 | 8.8 / 4.9 | 3% / 23% | 0.930 → 0.946 | 0.524 | 16 |
| WFC | 10² | 2 | 14.4 / 7.5 | 3% / 17% | 0.891 → 0.919 | 0.539 | 31 |
| WFC | 10² | 3 | 16.2 / 8.6 | 7% / 23% | 0.865 → 0.903 | 0.553 | 29 |
| WFC | 14² | 1 | 8.4 / 6.8 | 10% / 13% | 0.965 → 0.974 | 0.516 | 33 |
| WFC | 14² | 2 | 16.5 / 11.1 | 7% / 10% | 0.945 → 0.961 | 0.524 | 51 |
| WFC | 14² | 3 | 19.6 / 12.9 | 13% / 7% | 0.928 → 0.950 | 0.532 | 59 |
| Noise | 10² | 1 | 5.9 / 4.4 | 17% / 27% | 0.915 → 0.939 | 0.521 | 9 |
| Noise | 10² | 2 | 9.0 / 5.4 | 10% / 23% | 0.867 → 0.917 | 0.538 | 10 |
| Noise | 10² | 3 | 9.2 / 4.9 | 17% / 23% | 0.834 → 0.895 | 0.552 | 12 |
| Noise | 14² | 1 | 8.3 / 4.1 | 13% / 23% | 0.957 → 0.971 | 0.512 | 20 |
| Noise | 14² | 2 | 11.5 / 6.3 | 17% / 23% | 0.936 → 0.962 | 0.520 | 26 |
| Noise | 14² | 3 | 13.0 / 6.9 | 20% / 23% | 0.914 → 0.951 | 0.528 | 34 |

Times exclude the exact solver.

### First vs final negotiation (`compare_sokoban.py`)

Paired on the same drafts and seeds, Stage D on. "Solver states" is the
median number of states the exact solver reached, a measure of how much
search the puzzle demands. One-sided Wilcoxon test (final > first),
Holm-corrected over the 24 cells.

| Drafts | Size | m | τ | Optimal pushes first → final | Trivial first → final | Solver states (median) first → final | p (Holm) |
|---|---|---|---|---|---|---|---|
| Noise | 10² | 1 | 0 | 3.0 → **5.9** | 53% → 17% | 5 → 14 | 1.9e-03 |
| Noise | 10² | 1 | 2 | 2.6 → **4.4** | 63% → 27% | 4 → 8 | 2.0e-02 |
| Noise | 10² | 2 | 0 | 3.9 → **9.0** | 43% → 10% | 10 → 208 | 6.3e-04 |
| Noise | 10² | 2 | 2 | 3.8 → **5.4** | 40% → 23% | 8 → 30 | 1.3e-01 |
| Noise | 10² | 3 | 0 | 5.3 → **9.2** | 37% → 17% | 44 → 626 | 2.0e-02 |
| Noise | 10² | 3 | 2 | 3.8 → **4.9** | 40% → 23% | 8 → 40 | 1.8e-01 |
| Noise | 14² | 1 | 0 | 2.7 → **8.3** | 63% → 13% | 4 → 26 | 4.3e-04 |
| Noise | 14² | 1 | 2 | 3.2 → **4.1** | 43% → 23% | 4 → 14 | 1.3e-01 |
| Noise | 14² | 2 | 0 | 3.7 → **11.5** | 50% → 17% | 8 → 348 | 4.3e-04 |
| Noise | 14² | 2 | 2 | 4.4 → **6.3** | 30% → 23% | 14 → 84 | 1.1e-01 |
| Noise | 14² | 3 | 0 | 4.2 → **13.0** | 47% → 20% | 8 → 3549 | 4.3e-04 |
| Noise | 14² | 3 | 2 | 4.0 → **6.9** | 23% → 23% | 27 → 223 | 4.9e-02 |
| WFC | 10² | 1 | 0 | 3.8 → **8.8** | 37% → 3% | 6 → 23 | 9.2e-05 |
| WFC | 10² | 1 | 2 | 4.1 → **4.9** | 33% → 23% | 10 → 12 | 1.8e-01 |
| WFC | 10² | 2 | 0 | 6.3 → **14.4** | 23% → 3% | 34 → 517 | 4.3e-04 |
| WFC | 10² | 2 | 2 | 5.3 → **7.5** | 33% → 17% | 44 → 139 | 1.1e-01 |
| WFC | 10² | 3 | 0 | 8.9 → **16.2** | 17% → 7% | 108 → 4367 | 1.1e-02 |
| WFC | 10² | 3 | 2 | 6.7 → **8.6** | 23% → 23% | 246 → 654 | 1.5e-01 |
| WFC | 14² | 1 | 0 | 3.6 → **8.4** | 47% → 10% | 6 → 22 | 6.3e-04 |
| WFC | 14² | 1 | 2 | 3.9 → **6.8** | 30% → 13% | 8 → 19 | 1.4e-02 |
| WFC | 14² | 2 | 0 | 6.2 → **16.5** | 30% → 7% | 48 → 852 | 8.1e-05 |
| WFC | 14² | 2 | 2 | 5.1 → **11.1** | 23% → 10% | 16 → 518 | 4.3e-04 |
| WFC | 14² | 3 | 0 | 7.4 → **19.6** | 20% → 13% | 138 → 11002 | 4.3e-04 |
| WFC | 14² | 3 | 2 | 6.4 → **12.9** | 17% → 7% | 136 → 2186 | 1.1e-03 |

mean ratio final/first optimal pushes: 2.00 (range 1.19-3.13); cells significant at Holm 0.05: 17/24
mean trivial share: 36% -> 16%

- **Optimal pushes double on average** (×1.19 to ×3.13), and trivial
  puzzles fall from 36% to 16% of all levels.
- **Solver effort rises far more**, e.g. 138 → 11,002 median states for
  three boxes on 14² WFC drafts.
- All 7 non-significant cells are at tau = 2: **temperature again acts as
  an easier/harder knob.** At tau = 0 the auctions take the hardest option
  each time; at tau = 2 they also explore easier ones. This matches the
  lock-and-key finding (tau shortens routes there).
- Cost: 9-71 ms per level, against 4-14 ms before.

### Remaining limitation

Trivial puzzles are rarer but not gone: 3-27% per cell, highest for one box
at tau = 2, and on noisy drafts, whose maze-like passages leave little room to
pull. Difficulty is a soft objective (only validity is guaranteed), so the
paper should report the distribution, not just the mean.

## Stage D on the dungeon domain

| Size | Fidelity without → with | Fitness without → with | Extra time |
|---|---|---|---|
| 16² | 0.792 → 0.866 | 0.905 → 0.904 | +4 ms |
| 32² | 0.866 → 0.916 | 0.879 → 0.882 | +10 ms |
| 64² | 0.914 → 0.957 | 0.852 → 0.854 | +68 ms |

The full dungeon re-run with Stage D on is in `journal/wp2/zelda/`.

## Reproduce and validate

```bash
python journal/wp2/run_lockkey.py --seeds 30          # ~80 s; expect 100% valid in every row
python journal/wp2/make_gallery.py
python journal/wp2/run_sokoban.py --seeds 30 --workers 2   # ~12 min; expect 100% valid and solvable
python journal/wp2/run_sokoban.py --seeds 30 --workers 2 --variant first --no-ablation   # ~3 min
python journal/wp2/compare_sokoban.py
python journal/wp2/make_sokoban_gallery.py
python journal/wp1/verify_theory.py; echo "exit=$?"   # expect 17/17, exit=0 (~20 min)
```
