# WP1b: redesigned Stage A and a clean temperature

Implements the three changes agreed on 13 Dec 2026, then re-runs every
experiment.

## What changed in `pcg/parley.py`

1. **Stage A objective: learned 2x2 patterns.** Each agent scores itself by how
   many of the (up to four) 2x2 windows covering it are patterns of the input
   example, the same 31 patterns the WFC model learns, plus a small tile prior.
   The old objective used single-tile adjacency, which for the dungeon example
   allows every wall/floor pairing.
2. **Random-priority tie-breaking over the Moore neighbourhood.** Cells that
   share a window (the 8 surrounding cells) compete; an agent commits only if
   its (gain, random priority) beats every one of them. No two neighbours
   move together, so the shared objective strictly rises every round
   (Proposition 3 in `journal/wp1/theory.tex`).
3. **Temperature only in the contest rule.** The concession probability
   `min(0.85, 0.3*tau)` and the tau-dependent enemy-count range are removed.
   tau now acts only through the softmax/argmax selection of Stages B and C.

The telemetry key `concessions` now counts agents with a positive gain that
yielded to a neighbour (printed as "Yield" by `run_quality_diversity.py`).

## Results (30 seeds, all from `results/` in this folder)

| Measure | WP0 (released rule) | WP1b (new rule) |
|---|---|---|
| Main: PARLEY playable / fitness (tau = 2) | 100% / 0.901 ± 0.021 | 100% / 0.905 ± 0.021 |
| vs all four baselines (Holm p, A12) | 5.8e-11, ≥ 0.98 | 5.8e-11, ≥ 0.98 |
| Ablation without Stage A (fitness) | 0.920 vs 0.920 | 0.920 vs 0.920 (p = 0.47) |
| Ablation without Stage B (playable) | 53% | 60% |
| Ablation without Stage C bidding (fitness) | 0.898 | 0.900 |
| Diversity at tau = 0 / tau = 4 | 0.418 / 0.491 | 0.510 / 0.516 |
| Fitness at tau = 0 / tau = 4 | 0.920 / 0.902 | 0.920 / 0.903 |
| Second input example (fitness) | 0.902 | 0.897 |
| Maze control (fitness) | 0.630 | 0.634 |
| Repair time 16² → 64² | 6 → 306 ms | 4 → 317 ms |
| Validity everywhere (all tau, sizes, inputs) | 100% | 100% |

From `stage_a_value.py`:

| | WFC drafts | Noise 30% floor | Noise 50% | Noise 70% |
|---|---|---|---|---|
| Share of learned 2x2 windows in the draft | 1.00 | 0.93 | 0.81 | 0.61 |
| ... in the final level, Stage A on | 0.79 | 0.78 | 0.73 | 0.74 |
| ... in the final level, Stage A off | — | 0.73 | 0.64 | 0.49 |
| Fitness, Stage A on / off | 0.905 / 0.905 | 0.903 / 0.893 | 0.893 / 0.890 | 0.898 / 0.871 |

## What this means for the paper

- **Diversity is no longer suppressed.** PARLEY's levels (0.510) are more
  diverse than the WFC drafts they repair (0.472), at every tau.
- **Temperature is a weak knob in this domain.** It moves diversity only from
  0.510 to 0.516, while fitness drops from 0.920 to about 0.905. The
  conference claim of a quality-diversity knob does not survive in this
  domain; whether tau matters in the new domains is an empirical question for
  WP2-WP4.
- **Stage A matters when the draft is not WFC output.** On WFC drafts there is
  nothing to repair (WFC already satisfies the pattern constraints). On noisy
  drafts it restores pattern fidelity and fitness. This supports positioning
  PARLEY as a validity layer for *any* draft generator, with Stage A
  restoring the example's style.
- **Validity has a measurable style cost.** On WFC drafts, the corridors and
  entities that guarantee playability leave 21% of 2x2 windows outside the
  learned patterns (fidelity 0.79). That trade-off should be reported, and it
  suggests a follow-up: let Stage A run again after Stage B, restricted to
  moves that keep the support connected.

## Reproduce and validate

```bash
for x in main ablation quality_diversity maze robustness scalability; do
  python experiments/run_$x.py --seeds 30          # scalability ~10 min
done
python journal/wp0/build_baseline_record.py --out journal/wp1b   # expect 13/13
python journal/wp1b/stage_a_value.py --seeds 30
python journal/wp1/verify_theory.py                              # expect 14/14 since WP2 (11/11 at WP1b)
```
