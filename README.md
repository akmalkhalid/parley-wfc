# PARLEY: Agentic Wave Function Collapse through Homogeneous Agent Negotiation

Reference implementation for the paper **"PARLEY: Agentic Wave Function
Collapse through Homogeneous Agent Negotiation"** (AGENTICS 2026).

PARLEY — *Procedural generation by Agent Repair and Local Emergent Yielding* —
is a homogeneous, non-learning multi-agent negotiation layer that repairs a
[Wave Function Collapse](https://github.com/mxgmn/WaveFunctionCollapse) (WFC)
output into a **globally valid** game level. WFC learns local tile adjacencies
from a single example but cannot enforce global constraints (exactly one player,
key, and door, all mutually reachable in one connected region). PARLEY casts
generation as a *distributed constraint optimisation problem* solved by a swarm
of identical cell-agents that **negotiate** at two scales:

| Phase | Scale | Mechanism |
|------|-------|-----------|
| **A — local repair** | cell agents | maximum-gain-message (MGM) concession repairs local incoherence |
| **B — connectivity** | region coalitions | coalitions negotiate corridors until one traversable region remains |
| **C — resource** | agents in the region | auctions place the unique player / key / door; losers concede |

A single **temperature** `tau` turns every contest from an argmax
(`tau=0`, deterministic) into a scale-invariant softmax over z-scored bids
(`tau>0`, stochastic), giving a **quality–diversity knob at constant validity**.

<p align="center">
  <img src="figures/walkthrough.png" width="90%"><br>
  <em>PARLEY repairs an invalid WFC output into a playable dungeon, phase by phase.</em>
</p>

## Key results (reproduced by this code)

Zelda dungeon domain, 30 seeds, 16×16 (run `python experiments/run_main.py --full`):

| Method | Playable | Exactly-one | Reachable | Single-region | Fitness |
|---|---|---|---|---|---|
| Random search | 0% | 0% | 0% | low | ~0.5 |
| Vanilla WFC | **0%** | 0% | 0% | 0% | ~0.65 |
| Evolutionary WFC | ~10% | ~10% | ~10% | low | ~0.6 |
| Constrained WFC | low | **100%** | low | 0% | ~0.73 |
| **PARLEY (ours)** | **100%** | **100%** | **100%** | **100%** | **~0.90** |

* **Ablation** — Phase B (connectivity) is essential for playability; Phase C
  (bidding) drives fitness; Phase A (local repair) is neutral on the metrics.
* **Quality–diversity** — as `tau` rises, pairwise diversity increases while
  playability stays at 100% and fitness stays flat; concessions rise in
  lock-step (the diversity comes from *more negotiation*).
* **Scalability** — PARLEY holds 100% playability and stays sub-second from
  16² to 64² cells; search cost scales to minutes per level.
* **Maze control** — where connectivity emerges locally, WFC already succeeds
  and PARLEY matches it (no harm).

> **Note on reproduction.** This repository is a clean, self-contained reference
> implementation of the method as described in the paper. It reproduces the
> paper's findings; small numerical differences from the published tables
> reflect an independent re-implementation of the designed input examples and
> the fitness function. The central guarantee — PARLEY is playable by
> construction — holds exactly (100% over all seeds and temperatures).

## Install

```bash
git clone <your-repo-url> parley-wfc
cd parley-wfc
pip install -r requirements.txt        # numpy, scipy, matplotlib
# optional: pip install -e .            # makes `import pcg` available anywhere
```

## Quickstart

```python
import numpy as np
from pcg import tiles, wfc, parley, zelda

inp   = tiles.ZELDA_CANONICAL
model = wfc.WFCModel(inp, N=2, periodic_input=True, symmetry=1)
agent = parley.PARLEY(inp)

wfc_out, _ = model.generate(16, 16, np.random.default_rng(0))   # invalid
level,   _ = agent.generate(16, 16, np.random.default_rng(0),
                            init_grid=wfc_out, temp=2.0)         # playable

print(zelda.evaluate(level)["playable"])   # True (guaranteed)
```

## Reproduce the experiments

```bash
python experiments/run_main.py --seeds 30            # Table 1 (fast methods)
python experiments/run_main.py --seeds 30 --full     # + Evolutionary/Random (slow)
python experiments/run_ablation.py --seeds 30        # Table 2
python experiments/run_quality_diversity.py --seeds 30   # Table 3 / QD sweep
python experiments/run_scalability.py --seeds 30     # Table 4
python experiments/run_maze.py --seeds 30            # Table 5 (control)
python experiments/run_robustness.py --seeds 30      # Table 6 (second example)
python experiments/make_figures.py                   # qualitative figures
```
Results are written to `results/*.json`; figures to `figures/`. The search
baselines (`--full`) perform ~1000 WFC generations per level and take roughly a
minute per level, matching the paper.

## Repository layout

```
pcg/
  tiles.py       tile ids and the designed input examples
  wfc.py         overlapping Wave Function Collapse model
  parley.py      PARLEY: the three negotiation phases + temperature
  baselines.py   constrained WFC, evolutionary WFC, random search
  zelda.py       Zelda + maze evaluation (constraints and fitness)
  diversity.py   pairwise diversity, uniqueness, expressive range
  render.py      tile grid -> RGB
experiments/     runnable scripts for every table/figure
```

## Citation

```bibtex
@inproceedings{khalid2026parley,
  title     = {PARLEY: Agentic Wave Function Collapse through Homogeneous Agent Negotiation},
  author    = {Khalid, Mohd Nor Akmal},
  booktitle = {Proceedings of AGENTICS 2026},
  year      = {2026}
}
```

## License

MIT — see [LICENSE](LICENSE).
