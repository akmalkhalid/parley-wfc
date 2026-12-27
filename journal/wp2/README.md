# WP2: Stage D and new domains (lock-and-key, Sokoban, platformer, factory floor)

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
| `pcg/platformer.py` | **Domain 3: side-view platformer.** `PlatformerPARLEY()`; `PLATFORMER_EXAMPLE` (original 10x28, non-periodic); movement model (`standing`, `jump_ok`, `reachable`); `is_valid(grid)` (full reachability search); `replay()` (certificate). |
| `pcg/parley.py` | `PARLEY(example, periodic=True)`: `periodic=False` learns 2x2 patterns without wrap-around (side views). Default unchanged. |
| `journal/wp2/run_platformer.py`, `make_platformer_gallery.py` | Platformer experiment and `figures/platformer_gallery.png`. |
| `journal/wp1/theory.tex` | Prop. 4 (Stage D), Definition 3 and Prop. 6 (ordered lock-and-key), Definition 4 and Prop. 7 (solvable Sokoban), Definition 5 and Prop. 8 (traversable platformer), Definition 6 and Prop. 9 (valid factory layout). |
| `pcg/factory.py` | **Domain 4: production-floor layout.** `FactoryPARLEY(k)` with k machines; `FACTORY_EXAMPLE` (original 12x16 floor); `is_valid(grid, k)`; `handling_cost(grid, k)`; `min_size(k)`; canonical row-layout fallback. |
| `journal/wp2/run_factory.py`, `compare_factory.py`, `make_factory_gallery.py` | Factory experiment, paired comparison with random-valid layouts, and `figures/factory_gallery.png`. |
| `journal/wp1/verify_theory.py` | 21 checks (adds Stage D, lock-and-key, Sokoban, platformer and factory). |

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

## Domain 3: side-view platformer (`pcg/platformer.py`)

Gravity points down, so connected air says nothing about whether the goal
can be reached. Movement model (stated in the paper): a *standing cell* is a
non-solid cell above a solid one; from it the player can **walk** to an
adjacent standing cell, **fall** off a ledge to the first standing cell
below, or **jump** to a standing cell up to 4 columns away and at most 2
rows higher, if the jump's arc (up, across at the apex, down) is clear.

Validity (Definition 5): one start and one goal on standing cells; the goal
reachable from the start; every coin reachable from the start and with the
goal reachable from it.

Construction (Proposition 8): Stage B is skipped, since air connectivity is
the wrong notion under gravity. Column agents negotiate a **golden path**
from a start in the first two columns to a goal in the last. Each step is
auctioned among every move the model allows, with a bid that prefers moves
needing the fewest tile changes (ties broken by progress), and the chosen
move is carved: arc cleared, headroom above the landing, solid below it. A
move only changes columns to its right (cells in its own column are already
clear headroom), so it never breaks an earlier move. Coins are auctioned
among path cells. The move list is the certificate for Stage D; validity is
checked independently by a full reachability search.

### Results (`run_platformer.py`, 30 seeds per cell, 480 levels)

**Validity: 100% in every cell** under the independent reachability search
(12x32 and 16x48; WFC and 50% noise drafts; tau 0 and 2; Stage D on and
off), and every certificate holds.

| Drafts | Size | τ | Moves | Jumps | Tiles carved | Standing cells reachable | Fidelity without → with Stage D | Diversity | Time (ms) |
|---|---|---|---|---|---|---|---|---|---|
| WFC | 12x32 | 0 | 9.9 | 9.1 | 0.9% | 85.5% | 0.977 → 0.992 | 0.386 | 3 |
| WFC | 12x32 | 2 | 12.7 | 10.5 | 5.5% | 77.2% | 0.955 → 0.986 | 0.350 | 4 |
| WFC | 16x48 | 0 | 15.5 | 14.0 | 0.9% | 75.0% | 0.983 → 0.995 | 0.361 | 4 |
| WFC | 16x48 | 2 | 18.5 | 15.8 | 4.2% | 66.0% | 0.972 → 0.991 | 0.338 | 6 |
| Noise | 12x32 | 0 | 12.0 | 10.0 | 2.1% | 56.5% | 0.952 → 0.984 | 0.465 | 3 |
| Noise | 12x32 | 2 | 13.3 | 10.8 | 7.2% | 56.2% | 0.944 → 0.983 | 0.438 | 4 |
| Noise | 16x48 | 0 | 18.7 | 15.6 | 1.5% | 52.5% | 0.968 → 0.989 | 0.457 | 5 |
| Noise | 16x48 | 2 | 19.6 | 16.3 | 5.1% | 45.8% | 0.962 → 0.989 | 0.438 | 6 |

- **The agents reuse the draft.** At tau = 0 they carve under 1% of the cells
  on WFC drafts (2% on noise), and most standing cells stay reachable, so
  the level keeps room to explore off the golden path.
- **Temperature again trades economy for exploration:** at tau = 2 the path
  takes more, shorter moves and carves 4-7 times as many tiles.
- **Stage D** adds +0.01-0.04 fidelity; levels take 2-6 ms.

### Known limitations

- Jumps always span the maximum 4 columns (the progress tie-break favours
  them), so the longest jump is 4 in every cell. A bid term for jump variety
  would fix this.
- At tau > 0 some landings rest on a single carved block, which is valid but
  looks less natural than reusing a ledge.
- Coins sit on the golden path only; off-path coins would need the full
  reachability check as Stage D's predicate.

## Domain 4: industrial production-floor layout (`pcg/factory.py`)

A floor plan for a production line with k machines processed in a fixed order.
The WFC draft supplies the building: walls, pillars and aisles learned from a
12×16 example floor (34 patterns, periodic). PARLEY then has to place a
receiving dock, a shipping dock and k machines (sizes cycle through 2×2, 2×3,
3×3), each with one access point, so that the plan is usable and material
travels a short way.

**Validity (Definition 6, Proposition 9).** A plan is valid when every machine
body sits on former aisle cells without overlap, each machine has its access
point on an adjacent aisle cell, and both docks and all k access points lie in
one connected aisle region. **Handling cost** is the length of the material
route: receiving dock → M0 → … → M(k-1) → shipping dock, by shortest aisle
path between access points.

**How the stages map.**

| Stage | Factory role |
|---|---|
| A | pattern repair of the building draft (unchanged) |
| B | aisle connectivity by region merging (unchanged) |
| C | dock auction, then one machine-site auction per machine in process order. A site is feasible only if placing it keeps every dock and earlier access point connected. Bid = −(aisle distance from the previous station); the last machine also pays its distance to the shipping dock. τ acts only through the contest rule. |
| D | pattern polish under the factory validity predicate (machines and docks frozen) |

If no feasible site exists, a canonical row layout is laid on a cleared floor;
`min_size(k)` gives the smallest floor for which that layout is always valid,
which is what makes Proposition 9 unconditional. In the runs below the fallback
was **never used**.

### Results (`run_factory.py`, 30 seeds per cell, 2,160 plans)

Grid: WFC drafts and 30%-obstacle noise drafts × 20×36 and 28×48 × k ∈ {4, 6, 8}
× τ ∈ {0, 2, 1000} × Stage D on/off. τ = 1000 makes the contest rule uniform
over feasible sites, so it is the **random-but-valid** reference.

- **Validity 100% in all 72 cells; fallback 0%.**
- Planning time: 28–235 ms per plan (grows with floor area and k).
- Machines cover 2.2–9.9% of the floor.

Handling cost, Stage D on, paired against the random-valid plan on the same
draft and seed (`compare_factory.py`, one-sided Wilcoxon, Holm over 24 tests):

| Drafts | Size | k | τ = 0 | τ = 2 | random valid | saving τ=0 | saving τ=2 |
|---|---|---|---|---|---|---|---|
| WFC | 20×36 | 4 | 55.0 | 86.9 | 99.0 | 44% | 12% (n.s.) |
| WFC | 20×36 | 8 | 66.0 | 159.1 | 183.3 | 64% | 13% |
| WFC | 28×48 | 4 | 72.4 | 126.0 | 146.0 | 50% | 14% |
| WFC | 28×48 | 8 | 84.1 | 214.8 | 259.6 | 68% | 17% |
| Noise | 20×36 | 4 | 51.9 | 78.6 | 91.6 | 43% | 14% (n.s.) |
| Noise | 28×48 | 8 | 85.5 | 179.9 | 225.6 | 62% | 20% |

(Full 24-row table in `logs/factory_comparison.log`.)

- At τ = 0 PARLEY's route is **43–68% shorter** (mean 55%) than a random
  valid layout, lower in 97–100% of seeds; the gap widens with k and floor size.
- At τ = 2 the saving is 12–20% (mean 16%); **22/24 comparisons are
  significant** after Holm, the two exceptions being k = 4 on the small floor.
- τ is therefore the same knob as in the game domains: it trades the objective
  (here cost; there, difficulty or route length) for variety, without touching
  validity.
- Stage D lowers cost in every cell (by 3–24%) and raises pattern fidelity,
  most on noisy drafts (0.94–0.98 → 0.99–1.00; WFC drafts 0.97–0.99 → 0.99–1.00),
  because the repaired building opens shorter aisles between frozen stations.

Figure: `figures/factory_gallery.png` (one WFC and one noise draft at
τ = 0, 2 and 1000, k = 6, with the material route drawn).

### Known limitations

- Greedy, myopic site auctions: each machine bids only on the leg from the
  previous station (plus the exit leg for the last one). A two-step lookahead,
  as used for Sokoban, or a final swap-improvement stage would tighten cost.
- Single-access, fixed-orientation machines and a pure route-length cost; no
  flow volumes, clearance zones or safety aisles. These are the obvious
  extensions toward a facility-layout benchmark (e.g. QAP-style flow matrices).
- WP3 should compare the τ = 0 cost against an exact or MIP placement on the
  same floor to report an optimality gap, not only the gap to random.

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
python journal/wp2/run_platformer.py --seeds 30 --workers 2   # ~1 min; expect 100% valid
python journal/wp2/make_platformer_gallery.py
python journal/wp2/run_factory.py --seeds 30 --workers 2   # ~10 min; expect 100% valid, 0% fallback
python journal/wp2/compare_factory.py
python journal/wp2/make_factory_gallery.py
python journal/wp1/verify_theory.py; echo "exit=$?"   # expect 21/21, exit=0 (~30 min)
```
