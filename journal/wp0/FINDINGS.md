# WP0 findings: what the re-run changes for the journal

_13 Dec 2026. Source: `BASELINE_RECORD.md` (generated) and `results/*.json` in this folder._

## Holds exactly

- **Validity by construction.** PARLEY is 100% playable in every setting re-run:
  the main comparison, the second input example, every temperature (0 to 4),
  every size (16² to 64²) and the maze control. Removing Phase B breaks it (53%),
  so connectivity negotiation is what carries the guarantee.
- **Dominance on fitness.** PARLEY 0.901 ± 0.021 beats all four baselines,
  Holm-corrected p = 5.8 × 10⁻¹¹, A12 ≥ 0.98.
- **Quality–diversity knob.** As tau rises from 0 to 4, diversity goes 0.418 → 0.491,
  concessions 0 → 68, fitness stays 0.90–0.92, playability stays 100%.
- **Phase roles.** B carries playability, C carries quality (0.920 vs 0.898,
  p = 1.3 × 10⁻⁵), A has no measurable effect (0.920 vs 0.920, p = 0.52).

## Differs from the conference paper

Every fitness value moves, so **the journal must regenerate all tables from this
repository and quote none of the conference numbers.**

| Finding | Conference | Re-run | Consequence |
|---|---|---|---|
| Evolutionary WFC fitness | 0.714 (above vanilla WFC) | **0.563 (below vanilla WFC 0.639)**, 0% playable | A search baseline that loses to its own unguided generator will read as a straw man. WP3b must strengthen it: larger budget, settings matched to Rajesh et al., or a tuning sweep, reported openly. |
| Random search fitness | 0.671 | 0.521 | Same issue, smaller concern (random is a floor). |
| Search time per level | EA 61.4 s, random 56.7 s | EA 24.7 s, random 19.5 s | Use measured times. The released `run_scalability.py` still hard-codes 61.4 s; the record replaces it with the measured value. |
| Constrained WFC playable | 17% | 3% | The 'counts are not reachability' argument gets stronger, not weaker. |
| WFC generation at 64² | 2.1 s | **13.4 s** | PARLEY's repair stays sub-second (306 ms), but **end-to-end time is dominated by the WFC draft**. The journal must report repair time and end-to-end time separately and say plainly that "sub-second" refers to the negotiation layer. A faster WFC (e.g. compiled propagation) would fix the end-to-end figure. |
| Speed-up vs EA | 8,065× → 3,610× from 16² to 64² (shrinking with size) | 4,316× → 14,427× (growing with size) | The trend reverses because WFC itself scales worse here. Describe the speed-up as a ratio of measured costs, never as a fixed headline. |
| Maze fitness | 0.577 / 0.573 | 0.634 / 0.630 | Conclusion ('no harm') unchanged. |
| Diversity saturates | 0.50 → 0.51 at tau 3 → 4 | 0.487 → 0.491; rounds and concessions identical at tau 3 and 4 | Negotiation hits a ceiling above tau ≈ 3. Worth stating, and worth checking in WP1 whether the theory predicts it. |

## Gaps in the released scripts (fix before WP4)

1. `run_main.py`, `run_ablation.py` and `run_robustness.py` save only means; the
   per-seed values needed for Holm tests and plots are discarded. WP4 runners
   must store every run (as `run_search_baselines.py` now does).
2. `run_main.py` records no timing; the record measures it separately.
3. `run_scalability.py` projects search cost from a constant (`--ea16 61.4`).
4. `results/*.json` is git-ignored; the record copies results into
   `journal/wp0/results/` so the numbers of record are versioned.
