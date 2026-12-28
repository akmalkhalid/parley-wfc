"""PARLEY: Procedural generation by Agent Repair and Local Emergent Yielding.

A homogeneous, non-learning multi-agent negotiation layer that repairs a WFC
output into a globally valid level. Every grid cell is an identical agent.
Global structure emerges from negotiation at two scales:

  Phase A -- local repair negotiation (maximum-gain-message rule): each agent
             scores itself by how many of the 2x2 windows covering it are
             patterns learned by WFC; an agent commits its best tile only if
             its gain beats every agent sharing a window with it (ties broken
             by a fresh random priority), so the shared objective never falls.
  Phase B -- connectivity negotiation (coalition formation): region coalitions
             negotiate connective corridors until one traversable region remains.
  Phase C -- resource negotiation (auctions): agents bid to host the unique
             player/key/door; losers concede; enemies fill a bounded share.

A single temperature tau turns each contest of Phases B and C from an argmax
(tau=0, deterministic) into a scale-invariant softmax over z-scored bids
(tau>0, stochastic). tau enters nowhere else, so validity holds for every tau
(journal/wp1/theory.tex, Lemma 1 and Theorem 1).
"""
import time
from collections import deque
import numpy as np
from scipy import ndimage
from . import repair, tiles as T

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
    def __init__(self, example, periodic=True, enemy_auction=True):
        """`periodic`: learn 2x2 patterns as if the example wraps around (as the
        WFC model used for the dungeon and Sokoban domains); False for examples
        with a fixed up and down, such as a side-view platformer.
        `enemy_auction`: place dungeon enemies by pattern-aware bids (default);
        False draws their cells at random, as up to WP3b."""
        self.enemy_auction = enemy_auction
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

        # 2x2 patterns of the example (periodic, no symmetry: as the WFC model
        # used throughout), encoded as integers for fast lookup
        H, W = example.shape
        K = self.num_tiles
        self._win_w = np.array([K ** 3, K ** 2, K, 1], dtype=np.int64)   # TL, TR, BL, BR
        self.valid_win = np.zeros(K ** 4, dtype=bool)
        for r in range(H if periodic else H - 1):
            for c in range(W if periodic else W - 1):
                code = (example[r, c] * K ** 3 + example[r, (c + 1) % W] * K ** 2
                        + example[(r + 1) % H, c] * K + example[(r + 1) % H, (c + 1) % W])
                self.valid_win[code] = True
        self.prior_weight = 0.2
        # optional map from a domain's tile ids to the example's tile ids, used
        # only when scoring windows (e.g. lock-and-key: KEY2 -> KEY, GOAL -> DOOR)
        self.alias = None

        # tile-level adjacency (periodic) : allowed[d][a, b]; kept for reference
        # and for the first released Phase A rule (see journal/wp1)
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

    # ---- Phase A : local repair negotiation (MGM over 2x2 patterns) ---------
    def _window_scores(self, grid):
        """For every cell and every structural tile t: the number of in-grid 2x2
        windows covering the cell that are learned patterns when the cell holds
        t (all other cells fixed). Returns (scores[t_idx], current_score)."""
        H, W = grid.shape
        g = self.alias[grid] if self.alias is not None else grid.astype(np.int64)
        code = (g[:-1, :-1] * self._win_w[0] + g[:-1, 1:] * self._win_w[1]
                + g[1:, :-1] * self._win_w[2] + g[1:, 1:] * self._win_w[3])
        corners = [(0, 0, 0), (0, 1, 1), (1, 0, 2), (1, 1, 3)]   # (dr, dc, weight idx)
        cur = np.zeros((H, W))
        for dr, dc, k in corners:
            cur[dr:dr + H - 1, dc:dc + W - 1] += self.valid_win[code]
        scores = []
        for t in self.struct_tiles:
            s = np.zeros((H, W))
            for dr, dc, k in corners:
                cell = g[dr:dr + H - 1, dc:dc + W - 1]
                alt = code + (t - cell) * self._win_w[k]
                s[dr:dr + H - 1, dc:dc + W - 1] += self.valid_win[alt]
            scores.append(s)
        return scores, cur

    def _moore_max(self, a):
        """Elementwise max over the 8 surrounding cells (outside = -inf)."""
        H, W = a.shape
        p = np.full((H + 2, W + 2), -np.inf)
        p[1:-1, 1:-1] = a
        out = np.full((H, W), -np.inf)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr or dc:
                    out = np.maximum(out, p[1 + dr:1 + dr + H, 1 + dc:1 + dc + W])
        return out

    def _repair_movers(self, grid, rng, blocked=None):
        """One round of the maximum-gain negotiation over learned 2x2 patterns.
        Returns (movers, best_tile). An agent is active if it holds a
        structural tile, lies in an unlearned window, has a positive gain and
        is not blocked; it moves iff its (gain, random priority) beats every
        Moore neighbour's, so no two movers share a window."""
        H, W = grid.shape
        scores, cur = self._window_scores(grid)
        n_win = np.zeros((H, W))
        for dr in (0, 1):
            for dc in (0, 1):
                n_win[dr:dr + H - 1, dc:dc + W - 1] += 1
        prior = self.prior_weight * self.freq
        pid = self.alias[grid] if self.alias is not None else grid
        u_cur = cur + prior[pid]
        best_gain = np.zeros((H, W))
        best_t = grid.copy()
        for t, sc in zip(self.struct_tiles, scores):
            gain = sc + prior[t] - u_cur
            better = (gain > best_gain + 1e-9) & (grid != t)
            best_gain = np.where(better, gain, best_gain)
            best_t = np.where(better, t, best_t)
        active = np.isin(grid, self.struct_tiles) & (cur < n_win) & (best_gain > 1e-9)
        if blocked is not None:
            active &= ~blocked
        prio = rng.random((H, W))
        # random priority only breaks (near-)ties; any strict order keeps
        # neighbours from moving together, which is all monotonicity needs
        key = np.where(active, best_gain + 1e-6 * prio, -np.inf)
        movers = active & (key > self._moore_max(key))
        self._last_active = int(active.sum())
        return movers, best_t

    def _phase_local(self, grid, rng, max_rounds=40):
        """Maximum-gain-message repair (Stage A). Agents sharing a 2x2 window
        are neighbours (Moore neighbourhood); no two neighbours move together,
        so the shared objective strictly increases in every round with a
        commit. Returns (rounds, commits, yields)."""
        rounds = tot_commit = tot_yield = 0
        for rounds in range(1, max_rounds + 1):
            movers, best_t = self._repair_movers(grid, rng)
            n_move = int(movers.sum())
            if n_move == 0:
                break
            # yields: active agents that lost to a neighbour this round
            grid[movers] = best_t[movers]
            tot_commit += n_move
            tot_yield += self._last_active - n_move
        return rounds, tot_commit, tot_yield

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
    def _enemy_auction(self, grid, rng, n, temp):
        """Place n enemies one by one. Every free floor cell bids the change in
        valid 2x2 windows if it hosted the enemy; ties fall at random."""
        H, W = grid.shape
        for _ in range(n):
            g = self.alias[grid] if self.alias is not None else grid     # as Stage D scores tiles
            code = (g[:-1, :-1] * self._win_w[0] + g[:-1, 1:] * self._win_w[1]
                    + g[1:, :-1] * self._win_w[2] + g[1:, 1:] * self._win_w[3])
            now, gain = self.valid_win[code].astype(float), np.zeros((H, W))
            for k, (dr, dc) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
                alt = code + (T.Z_ENEMY - g[dr:dr + H - 1, dc:dc + W - 1]) * self._win_w[k]
                gain[dr:dr + H - 1, dc:dc + W - 1] += self.valid_win[alt] - now
            free = np.argwhere(grid == T.Z_FLOOR)
            free = free[rng.permutation(len(free))]
            grid[tuple(free[_softmax_choice(gain[free[:, 0], free[:, 1]], rng, temp)])] = T.Z_ENEMY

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
            # independent of tau: tau acts only through the contest rule
            n_enemies = max(1, int(0.12 * len(remaining)))
        n_enemies = min(n_enemies, len(remaining), T.ZELDA_MAX_ENEMIES)
        if self.enemy_auction and mode == "bid":
            self._enemy_auction(grid, rng, n_enemies, temp)
        elif n_enemies > 0 and remaining:
            idx = rng.choice(len(remaining), size=n_enemies, replace=False)
            for i in idx:
                grid[remaining[i]] = T.Z_ENEMY

    def _struct_prior(self):
        p = np.array([self.freq[t] for t in self.struct_tiles], dtype=float)
        if p.sum() == 0:
            p = np.ones_like(p)
        return p / p.sum()

    def fidelity(self, grid):
        """Share of 2x2 windows that are learned patterns."""
        g = np.asarray(grid).astype(np.int64)
        code = (g[:-1, :-1] * self._win_w[0] + g[:-1, 1:] * self._win_w[1]
                + g[1:, :-1] * self._win_w[2] + g[1:, 1:] * self._win_w[3])
        return float(self.valid_win[code].mean())

    # ---- validity predicate used by Stage D ------------------------------------
    def is_valid(self, grid):
        """Strong validity (theory Definition 2): one passable region and, when
        the domain has entities, exactly one of each unique entity."""
        _, k = ndimage.label(self._passable(grid))
        if k != 1:
            return False
        if self.place_entities:
            return all(int((grid == t).sum()) == 1 for t in T.ZELDA_UNIQUE)
        return True

    # ---- driver ------------------------------------------------------------
    def generate(self, H, W, rng, init_grid=None, n_enemies=None,
                 do_local=True, do_connect=True, resource_mode="bid", temp=0.0,
                 polish=True):
        """Generate a level. `temp` (>=0) sets negotiation temperature; the
        do_local / do_connect / resource_mode flags enable phase ablations;
        `polish` runs Stage D (validity-preserving pattern repair) at the end."""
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
            r_local, n_commit, n_defer = self._phase_local(grid, rng)
        if self._passable(grid).sum() < 3:
            grid[grid == self.wall] = self.floor
        r_conn = self._phase_connect(grid, rng, temp=temp) if do_connect else 0
        if self.place_entities and resource_mode != "none":
            self._phase_resources(grid, rng, n_enemies=n_enemies,
                                  mode=resource_mode, temp=temp)
        pol = {"rounds": 0, "commits": 0, "rejected": 0, "checks": 0}
        if polish and self.is_valid(grid):
            pol = repair.polish(self, grid, rng, self.is_valid)
        # "concessions": agents with a positive gain that yielded to a neighbour
        tel = {"local_rounds": r_local, "merges": r_conn,
               "commits": n_commit, "concessions": n_defer,
               "polish_rounds": pol["rounds"], "polish_commits": pol["commits"],
               "polish_rejected": pol["rejected"], "polish_checks": pol["checks"],
               "time": time.perf_counter() - t0}
        return grid, tel
