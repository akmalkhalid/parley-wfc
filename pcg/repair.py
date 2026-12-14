"""Validity-preserving pattern repair (Stage D).

Stage A repairs the draft *before* Stages B and C, so it cannot fix the
windows that corridors and entities break afterwards. Stage D runs the same
maximum-gain negotiation over learned 2x2 patterns *after* Stage C, with one
extra rule: a set of moves is kept only if the level still satisfies the
domain's validity predicate. Entity cells never move.

Accepting moves uses group testing. All movers of a round are applied at once
and the predicate is checked once; if it fails, the movers are split in half
and each half is tried in turn, so k harmful moves among m cost
O(k log m) predicate checks instead of m.

Why this cannot break anything (journal/wp1/theory.tex, Proposition 5):
movers are pairwise non-neighbours, so any subset of them raises the shared
pattern objective by the sum of its gains; and every accepted subset passed
the validity predicate, so the level is valid after every round. A move that
fails on its own is blocked for the rest of the pass, so each round either
raises the objective or blocks a cell, and the pass ends.
"""
import numpy as np


def _apply(grid, cells, tiles):
    old = grid[cells[:, 0], cells[:, 1]].copy()
    grid[cells[:, 0], cells[:, 1]] = tiles
    return old


def _accept(grid, cells, tiles, is_valid, stats, blocked):
    """Keep a subset of the moves that leaves `grid` valid (group testing)."""
    if len(cells) == 0:
        return 0
    old = _apply(grid, cells, tiles)
    stats["checks"] += 1
    if is_valid(grid):
        return len(cells)
    _apply(grid, cells, old)                     # undo
    if len(cells) == 1:
        stats["rejected"] += 1
        blocked[cells[0, 0], cells[0, 1]] = True   # never propose this move again
        return 0
    h = len(cells) // 2
    return (_accept(grid, cells[:h], tiles[:h], is_valid, stats, blocked)
            + _accept(grid, cells[h:], tiles[h:], is_valid, stats, blocked))


def polish(agent, grid, rng, is_valid, max_rounds=40):
    """Run Stage D in place. `agent` is a PARLEY instance (pattern tables and
    tie-breaking rule); `is_valid(grid) -> bool` is the domain predicate, which
    must hold on entry. Returns telemetry."""
    assert is_valid(grid), "Stage D must start from a valid level"
    stats = {"rounds": 0, "commits": 0, "rejected": 0, "checks": 0}
    blocked = np.zeros(grid.shape, dtype=bool)
    for rnd in range(1, max_rounds + 1):
        movers, best_t = agent._repair_movers(grid, rng, blocked)
        if not movers.any():
            break
        cells = np.argwhere(movers)
        tiles = best_t[movers]
        order = rng.permutation(len(cells))       # no positional bias in splits
        stats["commits"] += _accept(grid, cells[order], tiles[order], is_valid, stats, blocked)
        stats["rounds"] = rnd
    return stats
