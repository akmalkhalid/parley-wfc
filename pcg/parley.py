"""PARLEY: Procedural generation by Agent Repair and Local Emergent Yielding.

A homogeneous, non-learning multi-agent negotiation layer that repairs a WFC
output into a globally valid level. Every grid cell is an identical agent.
Global structure emerges from negotiation at two scales:

  Phase A -- local repair negotiation (maximum-gain-message rule): neighbouring
             cell agents repair local incoherence; only the strictly dominant
             agent commits, neighbours concede.
  Phase B -- connectivity negotiation (coalition formation): region coalitions
             negotiate connective corridors until one traversable region remains.
  Phase C -- resource negotiation (auctions): agents bid to host the unique
             player/key/door; losers concede; enemies fill a bounded share.

A single temperature tau turns each contest from an argmax (tau=0, deterministic)
into a scale-invariant softmax over z-scored bids (tau>0, stochastic), giving a
quality-diversity knob at constant validity.
"""
import time
from collections import deque
import numpy as np
from . import tiles as T

_DIRS = [(-1, 0), (0, 1), (1, 0), (0, -1)]


def _softmax_choice(scores, rng, temp):
    """Sample an index via a scale-invariant softmax over z-scored `scores`.
    Entries <= -1e8 are treated as masked. temp<=0 -> argmax (deterministic)."""
    s = np.asarray(scores, dtype=float)
    valid = s > -1e8
    if valid.sum() == 0 or temp <= 1e-9:
        return int(np.argmax(s))
    mu = s[valid].mean()
    sd = s[valid].std()
    z = np.where(valid, (s - mu) / (sd if sd > 1e-9 else 1.0), -1e9)
    z = z - z.max()
    p = np.exp(z / temp)
    p = np.where(valid, p, 0.0)
    tot = p.sum()
    if not np.isfinite(tot) or tot <= 0:
        return int(np.argmax(s))
    return int(rng.choice(len(s), p=p / tot))


class PARLEY:
    def __init__(self, example):
        example = np.asarray(example)
        self.example = example
        self.num_tiles = int(example.max()) + 1
        # domain detection
        self.place_entities = bool(np.isin(example, T.ZELDA_UNIQUE).any())
        if self.place_entities:
            self.wall, self.floor = T.Z_SOLID, T.Z_FLOOR
            self.passable_set = set(T.ZELDA_PASSABLE)
            self.struct_tiles = np.array([T.Z_SOLID, T.Z_FLOOR])
        else:
            self.wall, self.floor = T.M_WALL, T.M_FLOOR
            self.passable_set = set(T.MAZE_PASSABLE)
            self.struct_tiles = np.array([T.M_WALL, T.M_FLOOR])

        # tile frequencies
        counts = np.bincount(example.ravel(), minlength=self.num_tiles).astype(float)
        self.freq = counts / counts.sum()

        # learn tile-level adjacency (periodic) : allowed[d][a, b]
        H, W = example.shape
        self.allowed = [np.zeros((self.num_tiles, self.num_tiles), dtype=bool)
                        for _ in _DIRS]
        for r in range(H):
            for c in range(W):
                a = example[r, c]
                for di, (dr, dc) in enumerate(_DIRS):
                    b = example[(r + dr) % H, (c + dc) % W]
                    self.allowed[di][a, b] = True

    # ---- helpers -----------------------------------------------------------
    def _passable(self, grid):
        mask = np.zeros(grid.shape, dtype=bool)
        for t in self.passable_set:
            mask |= (grid == t)
        return mask

    def _neighbor_agreement(self, grid, r, c, t):
        H, W = grid.shape
        score = 0.0
        for di, (dr, dc) in enumerate(_DIRS):
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W:
                score += 1.0 if self.allowed[di][t, grid[nr, nc]] else 0.0
            else:
                score += 0.5
        return score / 4.0

    def _regions(self, mask):
        H, W = mask.shape
        lab = -np.ones((H, W), dtype=int)
        comps = []
        cur = 0
        for r in range(H):
            for c in range(W):
                if mask[r, c] and lab[r, c] < 0:
                    q = deque([(r, c)])
                    lab[r, c] = cur
                    comp = []
                    while q:
                        cr, cc = q.popleft()
                        comp.append((cr, cc))
                        for dr, dc in _DIRS:
                            nr, nc = cr + dr, cc + dc
                            if 0 <= nr < H and 0 <= nc < W and mask[nr, nc] and lab[nr, nc] < 0:
                                lab[nr, nc] = cur
                                q.append((nr, nc))
                    comps.append(comp)
                    cur += 1
        return lab, comps

    def _bfs_field(self, mask, start):
        H, W = mask.shape
        d = -np.ones((H, W), dtype=int)
        d[start] = 0
        q = deque([start])
        while q:
            r, c = q.popleft()
            for dr, dc in _DIRS:
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < W and mask[nr, nc] and d[nr, nc] < 0:
                    d[nr, nc] = d[r, c] + 1
                    q.append((nr, nc))
        return d

    def _carve_path(self, grid, src, target):
        """Shortest grid path (through walls) from any src cell to the target
        set; return the list of wall cells to open."""
        H, W = grid.shape
        target = set(target)
        src = list(src)
        prev = {}
        q = deque()
        seen = set()
        for cell in src:
            q.append(cell)
            seen.add(cell)
        hit = None
        while q:
            cur = q.popleft()
            if cur in target:
                hit = cur
                break
            r, c = cur
            for dr, dc in _DIRS:
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < W and (nr, nc) not in seen:
                    seen.add((nr, nc))
                    prev[(nr, nc)] = cur
                    q.append((nr, nc))
        path = []
        if hit is not None:
            cur = hit
            while cur in prev:
                path.append(cur)
                cur = prev[cur]
        return path

    # ---- Phase A : local repair negotiation (MGM) --------------------------
    def _phase_local(self, grid, rng, max_rounds=40, repair_thresh=1.0, temp=0.0):
        H, W = grid.shape
        cand = self.struct_tiles
        rounds = tot_commit = tot_defer = 0
        for rounds in range(1, max_rounds + 1):
            gains = np.full((H, W), -1.0)
            best_t = grid.copy()
            for r in range(H):
                for c in range(W):
                    cur = grid[r, c]
                    if cur not in cand:
                        continue
                    cur_u = self._neighbor_agreement(grid, r, c, cur)
                    if cur_u >= repair_thresh - 1e-9:
                        continue
                    cur_u += 0.05 * self.freq[cur]
                    best_g, bt = 0.0, cur
                    for t in cand:
                        if t == cur:
                            continue
                        u = self._neighbor_agreement(grid, r, c, t) + 0.05 * self.freq[t]
                        if u - cur_u > best_g + 1e-9:
                            best_g, bt = u - cur_u, t
                    gains[r, c] = best_g
                    best_t[r, c] = bt
            committed = deferred = 0
            new = grid.copy()
            for r in range(H):
                for c in range(W):
                    g = gains[r, c]
                    if g <= 1e-9:
                        continue
                    dominant = True
                    for dr, dc in _DIRS:
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < H and 0 <= nc < W and gains[nr, nc] > g + 1e-9:
                            dominant = False
                            break
                    p_concede = 0.0 if temp <= 1e-9 else min(0.85, temp * 0.3)
                    if dominant and rng.random() >= p_concede:
                        new[r, c] = best_t[r, c]
                        committed += 1
                    elif dominant:
                        deferred += 1
            grid[:] = new
            tot_commit += committed
            tot_defer += deferred
            if committed == 0:
                break
        return rounds, tot_commit, tot_defer

    # ---- Phase B : connectivity negotiation --------------------------------
    def _phase_connect(self, grid, rng, max_merges=None, temp=0.0):
        # Every merge joins at least one region to the largest, so the region
        # count falls by >= 1 per merge and at most H*W merges are ever needed
        # (Lemma 2 in journal/wp1/theory.tex). The bound used to be a fixed 400,
        # which broke validity on inputs with more than 401 initial regions.
        if max_merges is None:
            max_merges = grid.size
        merges = 0
        for _ in range(max_merges):
            mask = self._passable(grid)
            if mask.sum() == 0:
                H, W = grid.shape
                grid[H // 2, W // 2] = self.floor
                continue
            lab, comps = self._regions(mask)
            if len(comps) <= 1:
                break
            comps.sort(key=len, reverse=True)
            target = set(comps[0])
            others = comps[1:]
            if temp <= 1e-9 or len(others) == 1:
                src = others[0]
            else:
                sizes = np.array([len(c) for c in others], dtype=float)
                src = others[_softmax_choice(sizes, rng, temp)]
            path = self._carve_path(grid, src, target)
            for (r, c) in path:
                if grid[r, c] == self.wall:
                    grid[r, c] = self.floor
            merges += 1
        return merges

    # ---- Phase C : resource-bidding negotiation ----------------------------
    def _phase_resources(self, grid, rng, n_enemies=None, mode="bid", temp=0.0):
        floor_cells = list(map(tuple, np.argwhere(self._passable(grid))))
        if len(floor_cells) < 3:
            return
        for t in T.ZELDA_UNIQUE + (T.Z_ENEMY,):
            grid[grid == t] = T.Z_FLOOR
        mask = self._passable(grid)
        pts = np.array(list(map(tuple, np.argwhere(mask))))

        if mode == "random":
            sel = rng.choice(len(pts), size=3, replace=False)
            player, key, door = (tuple(pts[sel[0]]), tuple(pts[sel[1]]), tuple(pts[sel[2]]))
        else:
            centroid = pts.mean(axis=0)
            d_cent = np.linalg.norm(pts - centroid, axis=1)
            p_idx = _softmax_choice(d_cent, rng, temp)
            player = tuple(pts[p_idx])
            df_player = self._bfs_field(mask, player)
            valid = np.array([df_player[tuple(p)] for p in pts], dtype=float)
            valid[valid < 0] = -1e9
            valid[p_idx] = -1e9                       # door != player
            d_idx = _softmax_choice(valid, rng, temp)
            door = tuple(pts[d_idx])
            df_door = self._bfs_field(mask, door)
            mid = np.array([
                -abs(df_player[tuple(p)] - df_door[tuple(p)])
                if df_player[tuple(p)] >= 0 and df_door[tuple(p)] >= 0 else -1e9
                for p in pts], dtype=float)
            mid[p_idx] = -1e9                          # key != player
            mid[d_idx] = -1e9                          # key != door
            key = tuple(pts[_softmax_choice(mid, rng, temp)])

        grid[player] = T.Z_PLAYER
        grid[key] = T.Z_KEY
        grid[door] = T.Z_DOOR

        remaining = [tuple(p) for p in pts if tuple(p) not in (player, key, door)]
        if n_enemies is None:
            if temp > 1e-9:
                hi = min(T.ZELDA_MAX_ENEMIES, max(2, int(0.25 * len(remaining))))
                lo = max(1, min(int(0.03 * len(remaining)), hi - 1))
                n_enemies = int(rng.integers(lo, hi + 1))
            else:
                n_enemies = max(1, int(0.12 * len(remaining)))
        n_enemies = min(n_enemies, len(remaining), T.ZELDA_MAX_ENEMIES)
        if n_enemies > 0 and remaining:
            idx = rng.choice(len(remaining), size=n_enemies, replace=False)
            for i in idx:
                grid[remaining[i]] = T.Z_ENEMY

    def _struct_prior(self):
        p = np.array([self.freq[t] for t in self.struct_tiles], dtype=float)
        if p.sum() == 0:
            p = np.ones_like(p)
        return p / p.sum()

    # ---- driver ------------------------------------------------------------
    def generate(self, H, W, rng, init_grid=None, n_enemies=None,
                 do_local=True, do_connect=True, resource_mode="bid", temp=0.0):
        """Generate a level. `temp` (>=0) sets negotiation temperature; the
        do_local / do_connect / resource_mode flags enable phase ablations."""
        t0 = time.perf_counter()
        if init_grid is None:
            flat = rng.choice(len(self.struct_tiles), size=H * W, p=self._struct_prior())
            grid = self.struct_tiles[flat].reshape(H, W).astype(np.int64)
        else:
            grid = init_grid.copy().astype(np.int64)
            if self.place_entities:
                for t in T.ZELDA_UNIQUE:
                    grid[grid == t] = T.Z_FLOOR
        r_local = n_commit = n_defer = 0
        if do_local:
            r_local, n_commit, n_defer = self._phase_local(grid, rng, temp=temp)
        if self._passable(grid).sum() < 3:
            grid[grid == self.wall] = self.floor
        r_conn = self._phase_connect(grid, rng, temp=temp) if do_connect else 0
        if self.place_entities and resource_mode != "none":
            self._phase_resources(grid, rng, n_enemies=n_enemies,
                                  mode=resource_mode, temp=temp)
        tel = {"local_rounds": r_local, "merges": r_conn,
               "commits": n_commit, "concessions": n_defer,
               "time": time.perf_counter() - t0}
        return grid, tel
