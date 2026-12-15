"""Sokoban with a solvability certificate (WP2, domain 2).

A level holds one player, m boxes and m goals. It is valid if it is solvable:
some sequence of walks and pushes puts every box on a goal. The puzzle must
also be non-trivial: at least one box starts off its goals.

How PARLEY builds it (Stage C for this domain, theory Proposition 7): after
Stage B has made the support one region,

  1. a first goal is auctioned among cells that admit a pull (two free cells
     in a straight line next to it), together with that pull's direction;
     the other m-1 goals are auctioned among the remaining free cells;
  2. every box starts on a goal and the player beside the first goal;
  3. box agents negotiate a sequence of *pulls* (reverse pushes). A pull of a
     box at b in direction d needs the player able to walk to b+d and the cell
     b+2d free; afterwards the box is at b+d and the player at b+2d. The bid is
     how far the pull moves the box away from goals, plus a bonus for boxes
     still on a goal; the pull that would undo the previous one is not
     offered, and neither is any pull that would put every box back on a
     goal. The first pull is fixed by step 1, so at least one box always
     leaves its goal and the puzzle never starts solved.

Reversing the pull sequence gives a sequence of legal pushes that solves the
level: a pull and the push that undoes it need the same free cells, and
walking is symmetric. That sequence is stored as `certificate`. Stage D uses
"the certificate still solves the level" as its validity predicate, which is
cheap to check. The exact solver `solve()` is used only to verify.
"""
from collections import deque

import numpy as np
from scipy import ndimage

from .parley import PARLEY, _softmax_choice

S_WALL, S_FLOOR, S_PLAYER, S_BOX, S_GOAL, S_BOX_GOAL, S_PLAYER_GOAL = range(7)
ENTITY_TILES = (S_PLAYER, S_BOX, S_GOAL, S_BOX_GOAL, S_PLAYER_GOAL)
# 2x2-pattern scoring: box-on-goal counts as a box, player-on-goal as a player
ALIAS = np.array([0, 1, 2, 3, 4, 3, 2], dtype=np.int64)
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))

# Designed 10x10 example (original): rooms, a few internal walls, 2 boxes,
# 2 goals and the player.
_ROWS = ("##########",
         "#..#.....#",
         "#..$..#..#",
         "#.....#..#",
         "##.##....#",
         "#....#.$.#",
         "#.@..#...#",
         "#..###.###",
         "#...G...G#",
         "##########")
SOKOBAN_EXAMPLE = np.array([[{"#": 0, ".": 1, "@": 2, "$": 3, "G": 4}[ch] for ch in row]
                            for row in _ROWS], dtype=np.int64)


# ---- state <-> grid ----------------------------------------------------------
def decode(grid):
    """(passable mask, boxes, goals, player) from a grid."""
    boxes = {tuple(p) for p in np.argwhere((grid == S_BOX) | (grid == S_BOX_GOAL))}
    goals = {tuple(p) for p in np.argwhere((grid == S_GOAL) | (grid == S_BOX_GOAL)
                                           | (grid == S_PLAYER_GOAL))}
    pl = np.argwhere((grid == S_PLAYER) | (grid == S_PLAYER_GOAL))
    player = tuple(pl[0]) if len(pl) == 1 else None
    return grid != S_WALL, boxes, goals, player


def encode(mask, boxes, goals, player):
    grid = np.where(mask, S_FLOOR, S_WALL).astype(np.int64)
    for g in goals:
        grid[g] = S_GOAL
    for b in boxes:
        grid[b] = S_BOX_GOAL if b in goals else S_BOX
    grid[player] = S_PLAYER_GOAL if player in goals else S_PLAYER
    return grid


def _free(mask, boxes, c):
    H, W = mask.shape
    return 0 <= c[0] < H and 0 <= c[1] < W and mask[c] and c not in boxes


def reachable(mask, boxes, start):
    """Cells the player can walk to without pushing."""
    seen = {start}
    dq = deque([start])
    while dq:
        r, c = dq.popleft()
        for dr, dc in DIRS:
            n = (r + dr, c + dc)
            if n not in seen and _free(mask, boxes, n):
                seen.add(n)
                dq.append(n)
    return seen


# ---- certificate replay (the Stage D predicate) -------------------------------
def replay(grid, certificate):
    """True iff the push sequence solves the level from its current state."""
    mask, boxes, goals, player = decode(grid)
    if player is None:
        return False
    boxes = set(boxes)
    for (x, (dr, dc)) in certificate:
        if x not in boxes:
            return False
        behind = (x[0] - dr, x[1] - dc)
        ahead = (x[0] + dr, x[1] + dc)
        if not _free(mask, boxes, ahead) or behind not in reachable(mask, boxes, player):
            return False
        boxes.remove(x)
        boxes.add(ahead)
        player = x
    return boxes == goals


def is_valid(grid, certificate=None):
    """Counts, one region, non-trivial, and (if given) the certificate solves it."""
    mask, boxes, goals, player = decode(grid)
    m = len(goals)
    if player is None or m == 0 or len(boxes) != m:
        return False
    if int(((grid == S_PLAYER) | (grid == S_PLAYER_GOAL)).sum()) != 1:
        return False
    if boxes == goals:
        return False                                   # already solved: trivial
    _, k = ndimage.label(mask)
    if k != 1:
        return False
    return True if certificate is None else replay(grid, certificate)


# ---- exact solver (verification only) ----------------------------------------
def solve(grid, max_states=300_000):
    """Breadth-first search over push states. Returns the minimum number of
    pushes, -1 if unsolvable, or None if the state cap is hit."""
    mask, boxes, goals, player = decode(grid)
    if player is None:
        return -1
    goals = frozenset(goals)

    def key(bx, pl):
        return bx, min(reachable(mask, bx, pl))

    start = frozenset(boxes)
    seen = {key(start, player)}
    dq = deque([(start, player, 0)])
    while dq:
        bx, pl, d = dq.popleft()
        if bx == goals:
            return d
        reach = reachable(mask, bx, pl)
        for x in bx:
            for dr, dc in DIRS:
                behind, ahead = (x[0] - dr, x[1] - dc), (x[0] + dr, x[1] + dc)
                if behind in reach and _free(mask, bx, ahead):
                    nb = (bx - {x}) | {ahead}
                    k = key(nb, x)
                    if k not in seen:
                        if len(seen) >= max_states:
                            return None
                        seen.add(k)
                        dq.append((nb, x, d + 1))
    return -1


def certificate_moves(grid, certificate):
    """Walking steps + pushes needed to follow the certificate."""
    mask, boxes, goals, player = decode(grid)
    boxes = set(boxes)
    steps = 0
    for (x, (dr, dc)) in certificate:
        behind = (x[0] - dr, x[1] - dc)
        # BFS distance to `behind`
        dist = {player: 0}
        dq = deque([player])
        while dq:
            c = dq.popleft()
            if c == behind:
                break
            for ddr, ddc in DIRS:
                n = (c[0] + ddr, c[1] + ddc)
                if n not in dist and _free(mask, boxes, n):
                    dist[n] = dist[c] + 1
                    dq.append(n)
        steps += dist[behind] + 1
        boxes.remove(x)
        boxes.add((x[0] + dr, x[1] + dc))
        player = x
    return steps


# ---- PARLEY for Sokoban --------------------------------------------------------
class SokobanPARLEY(PARLEY):
    """Stages A, B and D inherited; Stage C is negotiated reverse play."""

    def __init__(self, example=SOKOBAN_EXAMPLE, m=2, pulls_per_box=8, **kw):
        super().__init__(example, **kw)
        self.m = m
        self.pulls_per_box = pulls_per_box
        self.alias = ALIAS
        self.certificate = []
        self.last = {}

    def is_valid(self, grid):
        return is_valid(grid, self.certificate)

    def _box_dist(self, mask, goal):
        d = np.full(mask.shape, -1, dtype=np.int64)
        d[goal] = 0
        dq = deque([goal])
        while dq:
            r, c = dq.popleft()
            for dr, dc in DIRS:
                n = (r + dr, c + dc)
                if 0 <= n[0] < mask.shape[0] and 0 <= n[1] < mask.shape[1] and mask[n] and d[n] < 0:
                    d[n] = d[r, c] + 1
                    dq.append(n)
        return d

    def _phase_resources(self, grid, rng, n_enemies=None, mode="bid", temp=0.0):
        m = self.m
        H, W = grid.shape
        for t in ENTITY_TILES:
            grid[grid == t] = S_FLOOR
        mask = grid != S_WALL

        def pull_dirs(c, boxes=frozenset()):
            return [d for d in DIRS
                    if _free(mask, boxes, (c[0] + d[0], c[1] + d[1]))
                    and _free(mask, boxes, (c[0] + 2 * d[0], c[1] + 2 * d[1]))]

        cells = [tuple(c) for c in np.argwhere(mask)]
        guard = False
        if not any(pull_dirs(c) for c in cells) or len(cells) < m + 2:
            grid[grid == S_WALL] = S_FLOOR             # theory Prop. 7 guard
            mask = grid != S_WALL
            cells = [tuple(c) for c in np.argwhere(mask)]
            guard = True

        # 1. first goal + its pull direction; bid = number of free neighbours
        #    (open spots make better puzzles)
        opts = [(c, d) for c in cells for d in pull_dirs(c)]
        bids = np.array([sum(_free(mask, (), (c[0] + a, c[1] + b)) for a, b in DIRS)
                         for c, _ in opts], float)
        g0, d0 = opts[_softmax_choice(bids, rng, temp)]
        goals = [g0]
        reserved = {(g0[0] + d0[0], g0[1] + d0[1]), (g0[0] + 2 * d0[0], g0[1] + 2 * d0[1])}
        #    other goals: free cells away from the first pull's cells; bid =
        #    distance to the nearest goal so far (spread the goals out)
        for _ in range(m - 1):
            cand = [c for c in cells if c not in goals and c not in reserved]
            bids = np.array([min(abs(c[0] - g[0]) + abs(c[1] - g[1]) for g in goals)
                             for c in cand], float)
            goals.append(cand[_softmax_choice(bids, rng, temp)])

        # 2-3. reverse play
        boxes = set(goals)
        goal_set = set(goals)
        dist_to = {g: self._box_dist(mask, g) for g in goals}
        owner = {g: g for g in goals}                  # box position -> its goal
        player = (g0[0] + d0[0], g0[1] + d0[1])
        pulls = []

        def do_pull(b, d):
            nonlocal player
            nb = (b[0] + d[0], b[1] + d[1])
            boxes.remove(b)
            boxes.add(nb)
            owner[nb] = owner.pop(b)
            player = (b[0] + 2 * d[0], b[1] + 2 * d[1])
            pulls.append((b, d))

        do_pull(g0, d0)                                 # the fixed first pull
        for _ in range(self.pulls_per_box * m - 1):
            reach = reachable(mask, boxes, player)
            # the pull that would undo the previous one is not offered (it would
            # only drag the box back towards its goal)
            pb, pd = pulls[-1]
            undo = ((pb[0] + pd[0], pb[1] + pd[1]), (-pd[0], -pd[1]))
            opts = []
            for b in boxes:
                for d in DIRS:
                    c1 = (b[0] + d[0], b[1] + d[1])
                    c2 = (b[0] + 2 * d[0], b[1] + 2 * d[1])
                    if c1 in reach and _free(mask, boxes, c2) and (b, d) != undo:
                        # never return every box to a goal: the puzzle would be
                        # solved before it starts (keeps non-triviality invariant)
                        if (boxes - {b}) | {c1} == goal_set:
                            continue
                        opts.append((b, d))
            if not opts:
                break
            bids = []
            for b, d in opts:
                dg = dist_to[owner[b]]
                c1 = (b[0] + d[0], b[1] + d[1])
                bids.append(float(dg[c1] - dg[b]) + (2.0 if b in goals else 0.0))
            bids = np.array(bids)
            if bids.max() <= 0 and all(b not in goals for b in boxes) and temp <= 1e-9:
                break                                   # nothing left to gain
            b, d = opts[_softmax_choice(bids, rng, temp)]
            do_pull(b, d)

        # certificate: the pulls reversed, as forward pushes (box cell, direction)
        self.certificate = [((b[0] + d[0], b[1] + d[1]), (-d[0], -d[1]))
                            for b, d in reversed(pulls)]
        grid[:] = encode(mask, boxes, set(goals), player)
        self.last = {"guard": guard, "pulls": len(pulls),
                     "boxes_off_goal": sum(b not in goals for b in boxes)}
