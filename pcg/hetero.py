"""Heterogeneous-agent variants of PARLEY, for the homogeneity ablation.

Same stages, same contest rule and the same validity guards; only the agents
differ. Each cell draws a type at random (seeded) before the negotiation.

ability     half the agents can only build walls, half can only carve floor
preference  a third each lean towards walls, towards floor, or neither: their
            private bids in Stages A and D add ``bias`` windows to the leaning
role        each agent may bid for one role only (player, key or door)

Validity survives by the same argument as for PARLEY: Stage B is unchanged,
an empty support falls back to all agents, and Stage D checks every change.
The shared objective is no longer monotone under ``preference``, because an
agent may move against it; the 40-round limit then ends the stage.
"""
import numpy as np

from . import parley, tiles as T
from .parley import _softmax_choice


class HeteroPARLEY(parley.PARLEY):
    def __init__(self, example, kind, bias=0.5, **kw):
        super().__init__(example, **kw)
        assert kind in ("ability", "preference", "role")
        self.kind, self.bias = kind, bias

    def generate(self, H, W, rng, *a, **kw):
        n = 2 if self.kind == "ability" else 3
        self.types = np.random.default_rng(int(rng.integers(2 ** 31))).integers(0, n, (H, W))
        return super().generate(H, W, rng, *a, **kw)

    def _repair_movers(self, grid, rng, blocked=None):
        if self.kind == "role":
            return super()._repair_movers(grid, rng, blocked)
        H, W = grid.shape
        scores, cur = self._window_scores(grid)
        n_win = np.zeros((H, W))
        for dr in (0, 1):
            for dc in (0, 1):
                n_win[dr:dr + H - 1, dc:dc + W - 1] += 1
        lean = {self.wall: 0.0, self.floor: 0.0}
        if self.kind == "preference":
            lean = {self.wall: self.bias * (self.types == 0), self.floor: self.bias * (self.types == 1)}
        prior = self.prior_weight * self.freq
        u_cur = cur + prior[grid] + sum((grid == t) * v for t, v in lean.items())
        gain, best_t = np.zeros((H, W)), grid.copy()
        for t, sc in zip(self.struct_tiles, scores):
            g = sc + prior[t] + lean[int(t)] - u_cur
            can = (grid != t) & (g > gain + 1e-9)
            if self.kind == "ability":
                can &= self.types == (0 if t == self.wall else 1)
            gain, best_t = np.where(can, g, gain), np.where(can, t, best_t)
        active = np.isin(grid, self.struct_tiles) & (cur < n_win) & (gain > 1e-9)
        if blocked is not None:
            active &= ~blocked
        key = np.where(active, gain + 1e-6 * rng.random((H, W)), -np.inf)
        self._last_active = int(active.sum())
        return active & (key > self._moore_max(key)), best_t

    def _phase_resources(self, grid, rng, n_enemies=None, mode="bid", temp=0.0):
        if self.kind != "role":
            return super()._phase_resources(grid, rng, n_enemies, mode, temp)
        mask = self._passable(grid)
        grid[mask] = T.Z_FLOOR
        pts = np.argwhere(mask)
        role = self.types[pts[:, 0], pts[:, 1]]
        taken = np.zeros(len(pts), bool)

        def auction(bids, j):
            free = ~taken
            own = free & (role == j)
            i = _softmax_choice(np.where(own if own.any() else free, bids, -1e9), rng, temp)
            taken[i] = True
            return i

        def dist(i):
            return self._bfs_field(mask, tuple(pts[i]))[pts[:, 0], pts[:, 1]].astype(float)

        p = auction(np.linalg.norm(pts - pts.mean(axis=0), axis=1), 0)
        dp = dist(p)
        d = auction(dp, 2)
        k = auction(-np.abs(dp - dist(d)), 1)
        for i, t in ((p, T.Z_PLAYER), (k, T.Z_KEY), (d, T.Z_DOOR)):
            grid[tuple(pts[i])] = t
        rest = np.flatnonzero(~taken)
        if n_enemies is None:
            n_enemies = max(1, int(0.12 * len(rest)))
        n_enemies = min(n_enemies, len(rest), T.ZELDA_MAX_ENEMIES)
        if self.enemy_auction:                  # enemies are nobody's role: all free cells bid
            self._enemy_auction(grid, rng, n_enemies, temp)
        else:
            for i in rng.choice(rest, n_enemies, replace=False):
                grid[tuple(pts[i])] = T.Z_ENEMY
