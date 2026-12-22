"""Side-view platformer with a traversal certificate (WP2, domain 3).

Tiles: 0 solid, 1 air, 2 start, 3 goal, 4 coin (entity tiles count as air).
Gravity points down (row index grows downwards).

Movement model (used for validity and stated in the paper). A *standing cell*
is a non-solid cell with a solid cell directly below it (the bottom row has
nothing below and is never standing). From a standing cell (r, c) the player
can:
  walk  to (r, c +/- 1) if it is a standing cell;
  fall  into (r, c +/- 1) if it is air but not standing, then drop straight
        down that column to the first standing cell (falling off the bottom
        is death);
  jump  to a standing cell (r', c') with 1 <= |c' - c| <= G and at most
        J - 1 rows higher (r' >= r - J + 1), if every cell of its arc is
        non-solid. The arc has apex row a = min(r, r') - 1 (>= 0): column c
        from row r - 1 up to a, row a from column c to c', then column c'
        from a down to r' - 1.
J = 3 and G = 4 by default: a jump climbs at most 2 rows and spans at most
4 columns.

Validity: exactly one start and one goal on standing cells; the goal is
reachable from the start; every coin is on a standing cell that is
reachable from the start and from which the goal is reachable.

How PARLEY builds it (Stage C for this domain, theory Proposition 8): column
agents negotiate a *golden path* of moves from a start near the left edge to
a goal near the right edge. Each move goes from column c to some c' in
c+1..c+G and is auctioned among the feasible moves; the bid prefers moves
the draft already supports (fewest tiles to change). The chosen move is
carved: its arc is cleared, the landing cell gets air above it (headroom)
and solid below it. A move only changes columns > c, so it never breaks an
earlier move. Coins are auctioned among the path's cells. The move list is
the certificate; Stage D keeps a change only if the certificate still holds.
"""
from collections import deque

import numpy as np

from .parley import PARLEY, _softmax_choice

P_SOLID, P_AIR, P_START, P_GOAL, P_COIN = range(5)
ENTITY_TILES = (P_START, P_GOAL, P_COIN)
J, G = 3, 4

# Designed 10x28 side-view example (original): ground with pits, floating
# platforms, coins, start and goal.
_ROWS = ("............................",
         "............................",
         ".............44.............",
         "............####......4.....",
         ".....4..............####....",
         "....###.......##............",
         "..2.....##..........4...3...",
         "##########...####..#########",
         "##########...####..#########",
         "############################")
PLATFORMER_EXAMPLE = np.array([[{".": 1, "#": 0, "2": 2, "3": 3, "4": 4}[ch] for ch in row]
                               for row in _ROWS], dtype=np.int64)


# ---- movement model -------------------------------------------------------------
def standing(grid, r, c):
    H, W = grid.shape
    return 0 <= c < W and 0 <= r < H - 1 and grid[r, c] != P_SOLID and grid[r + 1, c] == P_SOLID


def arc_cells(r, c, r2, c2):
    """Cells a jump from (r, c) to (r2, c2) must find non-solid."""
    a = min(r, r2) - 1
    cells = [(rr, c) for rr in range(a, r)]                      # up from the start
    step = 1 if c2 > c else -1
    cells += [(a, cc) for cc in range(c + step, c2 + step, step)]  # across at the apex
    cells += [(rr, c2) for rr in range(a + 1, r2)]               # down to the landing
    return cells


def jump_ok(grid, r, c, r2, c2):
    H, W = grid.shape
    if not (1 <= abs(c2 - c) <= G) or r2 < r - J + 1 or min(r, r2) - 1 < 0:
        return False
    if not standing(grid, r2, c2):
        return False
    return all(grid[x] != P_SOLID for x in arc_cells(r, c, r2, c2))


def fall_target(grid, r, c):
    """Standing cell reached by falling from (r, c), or None (pit / solid)."""
    H, _ = grid.shape
    if grid[r, c] == P_SOLID:
        return None
    rr = r
    while rr < H - 1 and grid[rr + 1, c] != P_SOLID:
        rr += 1
    return (rr, c) if rr < H - 1 else None


def moves_from(grid, r, c):
    H, W = grid.shape
    out = set()
    for dc in (-1, 1):
        c2 = c + dc
        if not 0 <= c2 < W:
            continue
        if standing(grid, r, c2):
            out.add((r, c2))                                       # walk
        elif grid[r, c2] != P_SOLID:
            t = fall_target(grid, r, c2)                           # fall
            if t is not None:
                out.add(t)
    for c2 in range(max(0, c - G), min(W, c + G + 1)):
        if c2 == c:
            continue
        for r2 in range(max(1, r - J + 1), H - 1):
            if jump_ok(grid, r, c, r2, c2):
                out.add((r2, c2))                                  # jump
    return out


def reachable(grid, start):
    seen = {start}
    dq = deque([start])
    while dq:
        x = dq.popleft()
        for y in moves_from(grid, *x):
            if y not in seen:
                seen.add(y)
                dq.append(y)
    return seen


def find(grid, tile):
    p = np.argwhere(grid == tile)
    return [tuple(int(v) for v in x) for x in p]


def is_valid(grid):
    """Full validity under the movement model (independent of any certificate)."""
    s, g = find(grid, P_START), find(grid, P_GOAL)
    if len(s) != 1 or len(g) != 1:
        return False
    s, g = s[0], g[0]
    if not standing(grid, *s) or not standing(grid, *g):
        return False
    fwd = reachable(grid, s)
    if g not in fwd:
        return False
    for coin in find(grid, P_COIN):
        if coin not in fwd or not standing(grid, *coin) or g not in reachable(grid, coin):
            return False
    return True


def move_ok(grid, move):
    (r, c), (r2, c2), kind = move
    if not standing(grid, r, c):
        return False
    if kind == "walk":
        return r2 == r and abs(c2 - c) == 1 and standing(grid, r2, c2)
    if kind == "fall":
        return (abs(c2 - c) == 1 and grid[r, c2] != P_SOLID and not standing(grid, r, c2)
                and fall_target(grid, r, c2) == (r2, c2))
    return jump_ok(grid, r, c, r2, c2)


def replay(grid, certificate):
    """True iff every move of the certificate is still feasible."""
    return all(move_ok(grid, m) for m in certificate)


# ---- PARLEY for platformers -------------------------------------------------------
class PlatformerPARLEY(PARLEY):
    """Stages A and D inherited; no Stage B (air connectivity says nothing under
    gravity); Stage C negotiates and carves the golden path."""

    def __init__(self, example=PLATFORMER_EXAMPLE, n_coins=None, **kw):
        super().__init__(example, periodic=False, **kw)
        self.n_coins = n_coins
        self.certificate = []
        self.last = {}

    def is_valid(self, grid):
        s, g = find(grid, P_START), find(grid, P_GOAL)
        return (len(s) == 1 and len(g) == 1 and replay(grid, self.certificate)
                and all(c in self._path_cells for c in find(grid, P_COIN)))

    def generate(self, H, W, rng, init_grid=None, do_connect=False, **kw):
        if H < J + 3 or W < 2:
            raise ValueError(f"need H >= {J + 3} and W >= 2")
        return super().generate(H, W, rng, init_grid=init_grid, do_connect=do_connect, **kw)

    # cost of realising a move = tiles that would change
    @staticmethod
    def _carve_plan(grid, r, c, r2, c2, kind):
        H, _ = grid.shape
        air, solid = set(), set()
        if kind == "jump":
            air.update(arc_cells(r, c, r2, c2))
        elif kind == "fall":
            air.update((rr, c2) for rr in range(r, r2 + 1))
        air.add((r2, c2))
        for rr in range(max(0, r2 - J), r2):                      # headroom above the landing
            air.add((rr, c2))
        solid.add((r2 + 1, c2))
        air -= solid
        cost = sum(grid[x] == P_SOLID for x in air) + sum(grid[x] != P_SOLID for x in solid)
        return air, solid, int(cost)

    def _phase_resources(self, grid, rng, n_enemies=None, mode="bid", temp=0.0):
        H, W = grid.shape
        for t in ENTITY_TILES:
            grid[grid == t] = P_AIR
        rows = range(1, H - 1)

        # start: column 0 or 1, any row 1..H-2; bid = minus the tiles to change
        opts, bids = [], []
        for c in range(min(2, W)):
            for r in rows:
                air = {(rr, c) for rr in range(max(0, r - J), r + 1)}
                cost = sum(grid[x] == P_SOLID for x in air) + int(grid[r + 1, c] != P_SOLID)
                opts.append((r, c))
                bids.append(-cost)
        r, c = opts[_softmax_choice(np.array(bids, float), rng, temp)]
        for rr in range(max(0, r - J), r + 1):
            grid[rr, c] = P_AIR
        grid[r + 1, c] = P_SOLID
        start, path, cert = (r, c), [(r, c)], []
        changed = 0

        # golden path: auctions over feasible moves until the last column
        while c < W - 1:
            opts, bids, plans = [], [], []
            for c2 in range(c + 1, min(W, c + G + 1)):
                for r2 in rows:
                    if c2 == c + 1 and r2 == r:
                        kinds = ["walk"]
                    elif c2 == c + 1 and r2 > r:
                        kinds = ["fall"]
                    else:
                        kinds = ["jump"]
                    for kind in kinds:
                        if kind == "jump" and (r2 < r - J + 1 or min(r, r2) - 1 < 0):
                            continue
                        if kind == "fall" and r2 - r > 4:
                            continue                               # drops of at most 4 rows
                        if kind == "jump" and r2 - r > 4:
                            continue
                        air, solid, cost = self._carve_plan(grid, r, c, r2, c2, kind)
                        opts.append(((r, c), (r2, c2), kind))
                        plans.append((air, solid))
                        # fewer tiles to change is better; progress breaks ties
                        bids.append(-cost + 0.25 * (c2 - c))
            k = _softmax_choice(np.array(bids, float), rng, temp)
            air, solid = plans[k]
            for x in air:
                changed += int(grid[x] == P_SOLID)
                grid[x] = P_AIR
            for x in solid:
                changed += int(grid[x] != P_SOLID)
                grid[x] = P_SOLID
            move = opts[k]
            cert.append(move)
            (r, c) = move[1]
            path.append((r, c))
        goal = (r, c)

        # coins: auctioned among path cells (not start or goal); bid = height
        n_coins = self.n_coins if self.n_coins is not None else max(1, W // 8)
        cand = [p for p in path[1:-1]]
        coins = []
        for _ in range(min(n_coins, len(cand))):
            bids = np.array([-(p[0]) if p not in coins else -1e9 for p in cand], float)
            coins.append(cand[_softmax_choice(bids, rng, temp)])
        grid[start] = P_START
        grid[goal] = P_GOAL
        for x in coins:
            grid[x] = P_COIN
        self.certificate = cert
        self._path_cells = set(path)
        self.last = {"moves": len(cert), "jumps": sum(m[2] == "jump" for m in cert),
                     "falls": sum(m[2] == "fall" for m in cert), "carved": changed,
                     "path": path}
