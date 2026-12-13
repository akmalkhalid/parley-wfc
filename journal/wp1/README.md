# WP1: formal model and guarantees

| File | What it is |
|---|---|
| `theory.tex` / `theory.pdf` | Draft theory section (6 pages): formal model, 1 lemma on the contest rule, monotone merging, sound auctions, the validity theorem, necessity of Stage B, complexity, the enforceable constraint class, and gated placement for lock-and-key |
| `verify_theory.py` | 7 empirical checks, one per result; exits non-zero on failure |
| `verify_theory.log`, `results/verify_theory.json` | Output of the full run (7/7 pass, ~3.5 min) |

## Results in one line each

- **Theorem 1.** PARLEY's output is playable for every input, every tau, every seed, with or without Stage A.
- **Lemma 1.** Temperature changes which feasible candidate wins, never whether it is feasible.
- **Lemma 2.** Every corridor merge removes at least one region; at most k0 − 1 ≤ ⌈n/2⌉ − 1 merges.
- **Proposition 2.** Without Stage B, a level fails exactly when the player's region has fewer than 3 cells.
- **Theorem 2.** Running time O(R_A·n + k0·n): near-linear on WFC drafts, quadratic on a checkerboard.
- **Proposition 3.** A gated (true lock-and-key) placement always exists if the door is put on a non-cut cell. Not implemented yet; it is the basis for the WP2 lock-and-key domain.

## Code change made in this work package

`pcg/parley.py`, `_phase_connect`: the merge bound was a fixed 400, which
broke validity on inputs with more than 401 regions (a 64² checkerboard ended
with 1,617 regions). It is now `n = H*W`, which Lemma 2 shows is never reached.
All WP0 results are unchanged (checked: main, ablation, quality-diversity,
maze and robustness JSON identical; WFC drafts need at most 130 merges, so
scalability is unaffected).

## Decisions for you (not changed in code)

1. **Stage A tie-breaking (Remark 2).** Tied neighbours both commit, so Stage A
   can oscillate. Identity tie-breaking would make it monotone, but would
   change every reported number. Decide before the full re-run in WP4.
2. **Concession clamp (Remark 3).** `min(0.85, 0.3*tau)` saturates at tau ≈ 2.83,
   which explains the diversity plateau. Either remove the clamp or report
   tau in [0, 3] and state the saturation.

## Validate

```bash
python journal/wp1/verify_theory.py; echo "exit=$?"           # expect 7/7 checks passed, exit=0
python journal/wp1/verify_theory.py --quick                    # ~1 min version
cd journal/wp1 && latexmk -pdf theory.tex                      # builds theory.pdf, 0 overfull boxes
python journal/wp0/build_baseline_record.py                    # WP0 still 13/13 after the cap fix
```
