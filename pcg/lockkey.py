"""Lock-and-key dungeons with q ordered key-door pairs (WP2, domain 1).

A level holds one player, keys K1..Kq, doors D1..Dq and one goal. Door Dj opens
only with key Kj, so the player must collect K1, pass D1, collect K2, pass D2,
..., pass Dq and reach the goal. Validity (`is_valid`) requires, for every j:

  * Kj is reachable from the player while doors Dj..Dq are closed, and
  * the next item (K(j+1), or the goal for j = q) is NOT reachable while
    Dj..Dq are closed, so Dj is a real lock that cannot be bypassed,

plus exactly one of each entity and a single passable region.

How PARLEY builds it (Stage C for this domain, theory Proposition 6): after
Stage B has made the support one region, agents negotiate

  1. the player, among cells whose distance-to-farthest is at least 2q+1;
  2. a goal anchor f at least 2q+1 steps from the player, and the shortest
     path P from the player to f;
  3. thresholds 2 <= b1 < ... < bq <= dist(f) - 1, at least 2 apart, which
     cut the support into q+1 distance bands of balanced size;
  4. door Dj = P[bj]; every other cell at distance exactly bj that touches
     the region beyond Dj becomes wall, so any route into that region must
     cross Dj (distance changes by at most one per step); layer cells leading
     only into side pockets stay open;
  5. Kj reachable with Dj..Dq closed but not with D(j-1)..Dq closed; the goal
     reachable only through Dq.

Every contest uses the same temperature rule as the dungeon domain, and each
feasible set is non-empty by construction, so validity holds for every tau.
"""
from collections import deque

import numpy as np
from scipy import ndimage

from . import tiles as T
from .parley import PARLEY, _softmax_choice

LK_KEY2, LK_DOOR2, LK_KEY3, LK_DOOR3, LK_GOAL = 6, 7, 8, 9, 10
KEYS = (T.Z_KEY, LK_KEY2, LK_KEY3)
DOORS = (T.Z_DOOR, LK_DOOR2, LK_DOOR3)
MAX_PAIRS = len(KEYS)
ENTITY_TILES = (T.Z_PLAYER,) + KEYS + DOORS + (LK_GOAL,)
# for 2x2-pattern scoring, new tiles count as the example's key / door tiles
ALIAS = np.array([0, 1, 2, 3, 4, 5, T.Z_KEY, T.Z_DOOR, T.Z_KEY, T.Z_DOOR, T.Z_DOOR],
                 dtype=np.int64)


def bfs(mask, start):
    """4-neighbour BFS distances (-1 = unreachable) and parents."""
    H, W = mask.shape
    dist = np.full((H, W), -1, dtype=np.int64)
    par = {}
    dist[start] = 0
    dq = deque([start])
    while dq:
        r, c = dq.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and mask[nr, nc] and dist[nr, nc] < 0:
                dist[nr, nc] = dist[r, c] + 1
                par[(nr, nc)] = (r, c)
                dq.append((nr, nc))
    return dist, par


def passable(grid):
    return grid != T.Z_SOLID


def find(grid, tile):
    p = np.argwhere(grid == tile)
    return tuple(p[0]) if len(p) == 1 else None


def is_valid(grid, q):
    """Ordered lock-and-key validity (see module docstring)."""
    for t in (T.Z_PLAYER, LK_GOAL) + KEYS[:q] + DOORS[:q]:
        if int((grid == t).sum()) != 1:
            return False
    mask = passable(grid)
    _, k = ndimage.label(mask)
    if k != 1:
        return False
    pl = find(grid, T.Z_PLAYER)
    for j in range(q):
        closed = mask.copy()
        for d in DOORS[j:q]:
            closed[grid == d] = False
        lab, _ = ndimage.label(closed)
        key = find(grid, KEYS[j])
        nxt = find(grid, KEYS[j + 1]) if j + 1 < q else find(grid, LK_GOAL)
        if lab[pl] == 0 or lab[key] != lab[pl] or lab[nxt] == lab[pl]:
            return False
    return True


def solution_length(grid, q):
    """Steps of the intended route: player -> K1 -> D1 -> K2 -> ... -> Dq -> goal,
    each leg walked with the doors that are still locked closed."""
    mask = passable(grid)
    cur = find(grid, T.Z_PLAYER)
    total = 0
    for j in range(q):
        for target, open_upto in ((find(grid, KEYS[j]), j), (find(grid, DOORS[j]), j + 1)):
            m = mask.copy()
            for d in DOORS[open_upto:q]:
                m[grid == d] = False
            m[target] = True
            dist, _ = bfs(m, cur)
            if dist[target] < 0:
                return -1
            total += int(dist[target])
            cur = target
    dist, _ = bfs(mask, cur)
    g = find(grid, LK_GOAL)
    return total + int(dist[g]) if dist[g] >= 0 else -1


class LockKeyPARLEY(PARLEY):
    """PARLEY with the lock-and-key resource stage. Stages A, B and D are
    inherited unchanged; only the entity negotiation and validity differ."""

    def __init__(self, example, q=2, **kw):
        if not 1 <= q <= MAX_PAIRS:
            raise ValueError(f"q must be in 1..{MAX_PAIRS}")
        super().__init__(example, **kw)
        self.q = q
        self.alias = ALIAS
        self.last = {}

    def is_valid(self, grid):
        return is_valid(grid, self.q)

    def _phase_resources(self, grid, rng, n_enemies=None, mode="bid", temp=0.0):
        q = self.q
        H, W = grid.shape
        for t in ENTITY_TILES + (T.Z_ENEMY,):
            grid[grid == t] = T.Z_FLOOR
        need = 2 * q + 1
        mask = passable(grid)
        start = tuple(np.argwhere(mask)[0])
        d0, _ = bfs(mask, start)
        u = tuple(np.unravel_index(np.argmax(d0), d0.shape))
        du, _ = bfs(mask, u)
        guard = False
        if du.max() < need:
            # too shallow for q gates: open every wall (theory Prop. 6 guard;
            # needs H + W - 2 >= 2q + 1)
            grid[grid == T.Z_SOLID] = T.Z_FLOOR
            mask = passable(grid)
            guard = True
            d0, _ = bfs(mask, (0, 0))
            u = tuple(np.unravel_index(np.argmax(d0), d0.shape))
            du, _ = bfs(mask, u)
        cells = np.argwhere(mask)
        n_sup = len(cells)

        # 1. player: any cell at distance >= 2q+1 from u (its eccentricity is
        #    then >= 2q+1); bid = distance from u (deep start)
        bids = np.array([du[r, c] if du[r, c] >= need else -1e9 for r, c in cells], float)
        player = tuple(cells[_softmax_choice(bids, rng, temp)])
        dp, par = bfs(mask, player)

        # 2. goal anchor f with dist >= 2q+1; bid = distance (deep goal)
        bids = np.array([dp[r, c] if dp[r, c] >= need else -1e9 for r, c in cells], float)
        f = tuple(cells[_softmax_choice(bids, rng, temp)])
        D = int(dp[f])
        path = [f]
        while path[-1] != player:
            path.append(par[path[-1]])
        path = path[::-1]                                   # path[k] has dp == k

        # 3. thresholds: sequential auctions over feasible distances, bid =
        #    closeness of the band's cumulative size to j/(q+1) of the support
        hist = np.bincount(dp[mask], minlength=D + 1)
        cum = np.cumsum(hist)                               # cum[b-1] = #cells with dp < b
        b_prev, bs = 0, []
        for j in range(1, q + 1):
            lo, hi = b_prev + 2, D - 1 - 2 * (q - j)
            cand = np.arange(lo, hi + 1)
            target = j * n_sup / (q + 1)
            bids = -np.abs(cum[cand - 1] - target)
            b = int(cand[_softmax_choice(bids, rng, temp)])
            bs.append(b)
            b_prev = b

        # 4. doors on the path. A threshold-layer cell becomes wall only if it
        #    touches the part of the level beyond its door (the door's side
        #    component once the layer is removed); layer cells that lead only
        #    into side pockets stay open, and those pockets join the zone before
        #    the door. Then drop whatever is no longer reachable.
        doors = [path[b] for b in bs]
        for b, d in zip(bs, doors):
            cur = passable(grid)
            lab, _ = ndimage.label(cur & (dp != b))
            side = lab[path[b + 1]]
            for r, c in np.argwhere(cur & (dp == b)):
                if (r, c) == d:
                    continue
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < H and 0 <= nc < W and cur[nr, nc] and lab[nr, nc] == side:
                        grid[r, c] = T.Z_SOLID
                        break
        mask = passable(grid)
        reach, _ = bfs(mask, player)
        grid[mask & (reach < 0)] = T.Z_SOLID
        mask = passable(grid)
        pruned = n_sup - int(mask.sum())

        # reach[j]: cells reachable from the player with doors j..q-1 closed
        reach = []
        for j in range(q):
            closed = mask.copy()
            for d in doors[j:]:
                closed[d] = False
            reach.append(bfs(closed, player)[0] >= 0)

        # 5. keys: K_j reachable with D_j..D_q closed but, for j > 1, not with
        #    D_(j-1)..D_q closed (so D_(j-1) really guards it); bid = depth
        taken = {player} | set(doors)
        cand = [tuple(x) for x in np.argwhere(mask)]
        keys = []
        for j in range(q):
            bids = np.array([dp[c] if (reach[j][c] and (j == 0 or not reach[j - 1][c])
                                       and c not in taken) else -1e9 for c in cand], float)
            k = cand[_softmax_choice(bids, rng, temp)]
            keys.append(k)
            taken.add(k)

        # 6. goal: reachable only through D_q; bid = depth
        bids = np.array([dp[c] if (not reach[q - 1][c] and c not in taken) else -1e9
                         for c in cand], float)
        goal = cand[_softmax_choice(bids, rng, temp)]
        taken.add(goal)

        grid[player] = T.Z_PLAYER
        for j in range(q):
            grid[keys[j]] = KEYS[j]
            grid[doors[j]] = DOORS[j]
        grid[goal] = LK_GOAL

        # 7. enemies: fixed function of the support size, placed by pattern-aware bids
        free = [c for c in cand if c not in taken]
        if n_enemies is None:
            n_enemies = max(1, int(0.12 * (len(cand) - len(taken))))
        n_enemies = min(n_enemies, T.ZELDA_MAX_ENEMIES, len(free))
        if self.enemy_auction:
            self._enemy_auction(grid, rng, n_enemies, temp)
        elif n_enemies > 0:
            for i in rng.choice(len(free), size=n_enemies, replace=False):
                grid[free[i]] = T.Z_ENEMY
        self.last = {"guard": guard, "depth": D, "thresholds": bs, "pruned": pruned,
                     "support_before": n_sup}
