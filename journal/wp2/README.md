# WP2 (part 1): Stage D and the ordered lock-and-key domain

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
| `journal/wp1/theory.tex` | Prop. 4 (Stage D), Definition 3 and Prop. 6 (ordered lock-and-key); 8 pages. |
| `journal/wp1/verify_theory.py` | 14 checks (adds Stage D and lock-and-key). |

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
python journal/wp1/verify_theory.py; echo "exit=$?"   # expect 14/14, exit=0
```
