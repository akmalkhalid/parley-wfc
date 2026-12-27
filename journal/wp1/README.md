# WP1: formal model and guarantees

| File | What it is |
|---|---|
| `theory.tex` / `theory.pdf` | Draft theory section (11 pages): formal model, the contest rule, monotone merging, sound auctions, the validity theorem, necessity of Stage B, monotone local repair, complexity, the enforceable constraint class, and gated placement for lock-and-key |
| `verify_theory.py` | 23 empirical checks, one or more per result; exits non-zero on failure |
| `verify_theory.log`, `results/verify_theory.json` | Output of the full run (23/23 pass, ~30 min) |

## Results in one line each

- **Theorem 1.** PARLEY's output is playable for every input, every tau, every seed, with or without Stage A.
- **Lemma 1.** Temperature changes which feasible candidate wins, never whether it is feasible.
- **Lemma 2.** Every corridor merge removes at least one region; at most k0 − 1 ≤ ⌈n/2⌉ − 1 merges.
- **Proposition 2.** Without Stage B, a level fails exactly when the player's region has fewer than 3 cells.
- **Theorem 2.** Running time O(R_A·n + k0·n): near-linear on WFC drafts, quadratic on a checkerboard.
- **Proposition 3.** Stage A (since WP1b) is a monotone anytime repair that ends at a local optimum.
- **Proposition 4.** A gated (true lock-and-key) placement always exists if the door is put on a non-cut cell. Not implemented yet; it is the basis for the WP2 lock-and-key domain.

## Code change made in this work package

`pcg/parley.py`, `_phase_connect`: the merge bound was a fixed 400, which
broke validity on inputs with more than 401 regions (a 64² checkerboard ended
with 1,617 regions). It is now `n = H*W`, which Lemma 2 shows is never reached.
All WP0 results are unchanged (checked: main, ablation, quality-diversity,
maze and robustness JSON identical; WFC drafts need at most 130 merges, so
scalability is unaffected).

## Decisions (taken 13 Dec; implemented in WP1b, see `journal/wp1b/`)

1. **Stage A tie-breaking (now Proposition 3).** Tied neighbours both commit, so Stage A
   can oscillate. Identity tie-breaking would make it monotone, but would
   change every reported number. **Decided:** random-priority tie-breaking over
   the Moore neighbourhood, with a pattern-based objective.
2. **Concession clamp (now Remark 2).** `min(0.85, 0.3*tau)` saturates at tau ≈ 2.83,
   which explains the diversity plateau. **Decided:** tau acts only through
   the contest rule; the concession link and tau-dependent enemy count are
   removed.

## Validate

```bash
python journal/wp1/verify_theory.py; echo "exit=$?"           # expect 23/23 checks passed, exit=0
python journal/wp1/verify_theory.py --quick                    # ~1 min version
cd journal/wp1 && latexmk -pdf theory.tex                      # builds theory.pdf, 0 overfull boxes
python journal/wp0/build_baseline_record.py                    # WP0 still 13/13 after the cap fix
```

## Follow-up (13 Dec, evening): Stage A rules and the temperature range

_These two scripts study the **released** Stage A rule. To reproduce their
numbers exactly, run them at commit 53c4c7a; later commits change Stages B/C
(enemy count) and `tau_range.py`'s "clamped" column calls the new code._

Scripts: `phase_a_rules.py` (6 decision rules for Stage A, WFC and noisy
drafts), `tau_range.py` (tau sweep with the clamp, without it, and with
Stage A off). Logs and JSON are in this folder and `results/`.

1. **Stage A is close to vacuous in the dungeon domain.** It learns tile-level
   adjacency from the 8x8 example, and that example lets walls and floors
   touch in every direction. Imperfect agreement occurs only next to enemy
   tiles, so Stage A changes about 21 cells per level and raises its own
   utility by +0.004 at most. No rule (current, ID priority, random priority,
   majority vote, DSA, central overseer) changes fitness or validity, and no
   rule ever lowered the shared utility on these drafts.
2. **Stage A lowers diversity.** With Stage A off, diversity at tau = 0 is
   0.513 instead of 0.418, at the same fitness (0.920). Most of the
   "quality-diversity knob" in the conference paper comes from concessions
   switching Stage A off as tau rises; Stages B and C alone move diversity
   only from 0.513 to 0.527.
3. **Removing the clamp gives no infinite values.** With p = 0.3*tau
   unclamped, every agent concedes once tau > 3.33, Stage A commits nothing,
   and results equal "Stage A off". The softmax rule tends to uniform choice
   over the feasible set as tau grows (finite at tau = 100).
