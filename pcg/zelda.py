"""Evaluation of Zelda dungeon layouts.

Implements the global-constraint checks (exactly-one unique entities, mutual
reachability, single connected region) and the PCG-Benchmark-style Zelda
fitness used throughout the paper:

    fitness = 0.7 * R_entity + 0.3 * R_play

R_entity rewards having the required entity types present with counts near
their targets (one player, key, door; up to 25 enemies). R_play is non-zero
only when exactly one player, key, and door exist and are mutually reachable,
and additionally rewards a combined path length near half the traversable area.
"""
from collections import deque
import numpy as np
from . import tiles as T

_DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]


def passable_mask(grid):
    mask = np.zeros(grid.shape, dtype=bool)
    for t in T.ZELDA_PASSABLE:
        mask |= (grid == t)
    return mask


def _regions(mask):
    """4-connected components of the passable mask. Returns list of components,
    each a list of (r, c) cells."""
    H, W = mask.shape
    seen = np.zeros_like(mask)
    comps = []
    for r in range(H):
        for c in range(W):
            if mask[r, c] and not seen[r, c]:
                q = deque([(r, c)])
                seen[r, c] = True
                comp = []
                while q:
                    cr, cc = q.popleft()
                    comp.append((cr, cc))
                    for dr, dc in _DIRS:
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < H and 0 <= nc < W and mask[nr, nc] and not seen[nr, nc]:
                            seen[nr, nc] = True
                            q.append((nr, nc))
                comps.append(comp)
    return comps


def _bfs_dist(mask, start):
    """Shortest-path distance field (in cells) from `start` over the mask.
    Unreachable cells are -1."""
    H, W = mask.shape
    dist = -np.ones((H, W), dtype=int)
    if not mask[start]:
        return dist
    dist[start] = 0
    q = deque([start])
    while q:
        r, c = q.popleft()
        for dr, dc in _DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and mask[nr, nc] and dist[nr, nc] < 0:
                dist[nr, nc] = dist[r, c] + 1
                q.append((nr, nc))
    return dist


def _first(grid, tile):
    pos = np.argwhere(grid == tile)
    return tuple(pos[0]) if len(pos) else None


def evaluate(grid):
    grid = np.asarray(grid)
    n_player = int((grid == T.Z_PLAYER).sum())
    n_key = int((grid == T.Z_KEY).sum())
    n_door = int((grid == T.Z_DOOR).sum())
    n_enemy = int((grid == T.Z_ENEMY).sum())

    mask = passable_mask(grid)
    comps = _regions(mask)
    num_regions = len(comps)
    single_region = (num_regions == 1)

    exactly_one = (n_player == 1 and n_key == 1 and n_door == 1)

    reachable = False
    path_len = -1
    reach_frac = 0.0
    if exactly_one:
        p = _first(grid, T.Z_PLAYER)
        k = _first(grid, T.Z_KEY)
        d = _first(grid, T.Z_DOOR)
        dp = _bfs_dist(mask, p)
        rk = dp[k] >= 0
        rd = dp[d] >= 0
        reach_frac = (int(rk) + int(rd)) / 2.0
        reachable = rk and rd
        if reachable:
            dk = _bfs_dist(mask, k)
            path_len = int(dp[k] + dk[d])

    playable = bool(exactly_one and reachable)

    # ---- fitness ----
    def entity_score(count):
        # presence-based, with a small penalty for surplus copies
        if count == 0:
            return 0.0
        return max(0.0, 1.0 - 0.015 * (count - 1))

    enemy_score = 1.0 if 1 <= n_enemy <= T.ZELDA_MAX_ENEMIES else (0.5 if n_enemy == 0 else 0.8)
    r_entity = np.mean([entity_score(n_player), entity_score(n_key),
                        entity_score(n_door), enemy_score])

    r_play = 0.0
    if exactly_one:
        if reachable:
            area = int(mask.sum())
            target = max(1, area // 2)
            path_bonus = max(0.0, 1.0 - abs(path_len - target) / target)
            r_play = 0.45 + 0.35 * path_bonus
        else:
            r_play = 0.4 * reach_frac  # partial credit for partial reachability

    fitness = float(0.7 * r_entity + 0.3 * r_play)

    return {
        "n_player": n_player, "n_key": n_key, "n_door": n_door, "n_enemy": n_enemy,
        "exactly_one": exactly_one,
        "num_regions": num_regions,
        "single_region": single_region,
        "reachable_key_door": reachable,
        "playable": playable,
        "path_len": path_len,
        "fitness": fitness,
    }


# ---- Maze evaluation (control domain) -------------------------------------
def maze_passable(grid):
    return grid == T.M_FLOOR


def evaluate_maze(grid):
    grid = np.asarray(grid)
    mask = maze_passable(grid)
    comps = _regions(mask)
    num_regions = len(comps)
    single_region = (num_regions == 1)
    area = int(mask.sum())
    # connectivity: fraction of passable cells in the largest region
    largest = max((len(c) for c in comps), default=0)
    connectivity = (largest / area) if area else 0.0
    # longest shortest-path within the largest region (a simple "navigability")
    path_bonus = 0.0
    if comps:
        big = max(comps, key=len)
        start = big[0]
        d = _bfs_dist(mask, start)
        far = max((d[r, c] for (r, c) in big), default=0)
        path_bonus = min(1.0, far / max(1, area // 2))
    valid = single_region and area >= 2
    fitness = float(0.5 * connectivity + 0.5 * path_bonus)
    return {
        "num_regions": num_regions,
        "single_region": single_region,
        "connectivity": connectivity,
        "valid": bool(valid),
        "fitness": fitness,
    }
