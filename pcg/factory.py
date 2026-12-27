"""Industrial production-floor layout (WP2, domain 4).

A floor plan holds walls and pillars (0), aisle (1), one receiving dock (2,
the entrance) and one shipping dock (3, the exit), and k machines visited in a
fixed process order M0 -> M1 -> ... -> M(k-1). Machine j has a rectangular
footprint (tiles 10+j) of a given size, either orientation, and one access
point (tile 30+j), an aisle cell beside it where material is picked up and
dropped off. Docks and access points are passable; walls and machines are not.

Validity: each dock exactly once; every machine exactly once as a full
rectangle of its size; its access point exactly once and 4-adjacent to its
footprint; and the passable cells form a single connected aisle network. So
material can travel dock -> M0 -> ... -> M(k-1) -> dock, and every cell stays
reachable (egress).

Quality: material-handling cost, the total aisle distance of that route
(the classic facility-layout objective, flow x distance with unit flows).

How PARLEY builds it (Stage C for this domain, theory Proposition 9): after
Stage B has made the aisle network one region, the docks are auctioned (the
receiving dock towards the left, the shipping dock towards the right). Machine
agents then bid in process order for a site: a footprint on free aisle that
keeps the network connected, with an access point beside it. The bid is minus
the aisle distance from the previous station (and, for the last machine, also
to the shipping dock). If some machine finds no feasible site, the floor falls
back to a canonical row layout on an open floor, which is valid by
construction; how often that happens is reported.

Re-auction (theory Proposition 10; ``reauction=False`` gives the plans of the
first WP2 runs and the random-but-valid reference): after the last
machine is placed, machines take turns in process order. A machine lifts itself
off and re-bids for every feasible site; the bid is minus the length of the
whole route with the machine there. It moves only if the route gets strictly
shorter, so every intermediate plan is valid, the integer cost falls with each
move and the stage ends. tau does not act here.
"""
from collections import deque

import numpy as np
from scipy import ndimage

from .parley import PARLEY, _softmax_choice

F_WALL, F_AISLE, F_IN, F_OUT, F_MACHINE = range(5)
BODY0, ACCESS0 = 10, 30
MAX_MACHINES = 20
SIZES = ((2, 2), (2, 3), (3, 3))            # machine j has size SIZES[j % 3]

# Designed 12x16 example (original): outer walls, pillars and partitions,
# machines (generic tile 4), receiving dock E and shipping dock X.
_ROWS = ("################",
         "#E.....#......X#",
         "#.MM...#..MMM..#",
         "#.MM......MMM..#",
         "#.....##.......#",
         "#..............#",
         "#.MMM....MM....#",
         "#.MMM....MM..#.#",
         "#........MM..#.#",
         "##.##..........#",
         "#......MMM.....#",
         "################")
FACTORY_EXAMPLE = np.array([[{"#": 0, ".": 1, "E": 2, "X": 3, "M": 4}[ch] for ch in row]
                            for row in _ROWS], dtype=np.int64)
# 2x2-pattern scoring: machine bodies count as the example's machine tile,
# access points as aisle
ALIAS = np.array([0, 1, 2, 3, 4] + [1] * 5 + [4] * MAX_MACHINES + [1] * MAX_MACHINES,
                 dtype=np.int64)


def machine_size(j):
    return SIZES[j % len(SIZES)]


def passable(grid):
    return (grid == F_AISLE) | (grid == F_IN) | (grid == F_OUT) | (
        (grid >= ACCESS0) & (grid < ACCESS0 + MAX_MACHINES))


def _cells(grid, tile):
    return [tuple(int(v) for v in p) for p in np.argwhere(grid == tile)]


def is_valid(grid, k):
    """Validity of a k-machine floor plan (see module docstring)."""
    if len(_cells(grid, F_IN)) != 1 or len(_cells(grid, F_OUT)) != 1:
        return False
    for j in range(k):
        body = np.argwhere(grid == BODY0 + j)
        if len(body) == 0:
            return False
        r0, c0 = body.min(0)
        r1, c1 = body.max(0)
        h, w = r1 - r0 + 1, c1 - c0 + 1
        if sorted((h, w)) != sorted(machine_size(j)) or len(body) != h * w:
            return False
        acc = _cells(grid, ACCESS0 + j)
        if len(acc) != 1:
            return False
        ar, ac = acc[0]
        if not any(0 <= ar + dr < grid.shape[0] and 0 <= ac + dc < grid.shape[1]
                   and grid[ar + dr, ac + dc] == BODY0 + j
                   for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))):
            return False
    _, n = ndimage.label(passable(grid))
    return n == 1


def bfs_dist(mask, start):
    H, W = mask.shape
    d = np.full((H, W), -1, dtype=np.int64)
    d[start] = 0
    dq = deque([start])
    while dq:
        r, c = dq.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            n = (r + dr, c + dc)
            if 0 <= n[0] < H and 0 <= n[1] < W and mask[n] and d[n] < 0:
                d[n] = d[r, c] + 1
                dq.append(n)
    return d


def handling_cost(grid, k):
    """Aisle distance of the route receiving dock -> M0 -> ... -> M(k-1) -> shipping dock."""
    mask = passable(grid)
    stops = _cells(grid, F_IN) + [_cells(grid, ACCESS0 + j)[0] for j in range(k)] + _cells(grid, F_OUT)
    total = 0
    for a, b in zip(stops, stops[1:]):
        d = bfs_dist(mask, a)[b]
        if d < 0:
            return None
        total += int(d)
    return total


class FactoryPARLEY(PARLEY):
    """Stages A, B and D inherited; Stage C is the machine-placement negotiation."""

    def __init__(self, example=FACTORY_EXAMPLE, k=6, reauction=True, **kw):
        if not 1 <= k <= MAX_MACHINES:
            raise ValueError(f"k must be in 1..{MAX_MACHINES}")
        super().__init__(example, **kw)
        self.k = k
        self.reauction = reauction
        self.alias = ALIAS
        self.last = {}

    def is_valid(self, grid):
        return is_valid(grid, self.k)

    def min_size(self):
        """Grid size that guarantees the canonical layout fits (Proposition 9)."""
        widths = [max(machine_size(j)) for j in range(self.k)]
        return max(min(machine_size(j)) for j in range(self.k)) + 2, sum(w + 1 for w in widths) + 1

    def generate(self, H, W, rng, init_grid=None, **kw):
        hmin, wmin = self.min_size()
        if H < hmin or W < wmin:
            raise ValueError(f"k = {self.k} needs H >= {hmin} and W >= {wmin}")
        return super().generate(H, W, rng, init_grid=init_grid, **kw)

    # ---- canonical fallback: one row of machines on an open floor -------------
    def _canonical(self, grid):
        H, W = grid.shape
        grid[:] = F_AISLE
        left = 1
        for j in range(self.k):
            h, w = sorted(machine_size(j))                 # lying flat: h <= w
            grid[1:1 + h, left:left + w] = BODY0 + j
            grid[1 + h, left] = ACCESS0 + j
            left += w + 1
        grid[H - 1, 0] = F_IN
        grid[H - 1, W - 1] = F_OUT

    # ---- re-auction ------------------------------------------------------------
    def _sites(self, grid, j):
        """Free footprints for machine j with their free ring cells."""
        H, W = grid.shape
        free = grid == F_AISLE
        cum = np.pad(free.astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        for h, w in sorted({machine_size(j), machine_size(j)[::-1]}):
            for r in range(H - h + 1):
                for c in range(W - w + 1):
                    if cum[r + h, c + w] - cum[r, c + w] - cum[r + h, c] + cum[r, c] != h * w:
                        continue
                    ring = [(r - 1, x) for x in range(c, c + w)] + [(r + h, x) for x in range(c, c + w)] \
                        + [(x, c - 1) for x in range(r, r + h)] + [(x, c + w) for x in range(r, r + h)]
                    for a in ring:
                        if 0 <= a[0] < H and 0 <= a[1] < W and free[a]:
                            yield r, c, h, w, a

    def _reauction(self, grid, trace=None):
        """Machines re-bid in turn until none can shorten the route. Returns
        (moves, rounds); `trace`, if a list, receives a copy of the plan after every move."""
        k = self.k
        cost = handling_cost(grid, k)
        moves = rounds = idle = j = 0
        while idle < k:
            rounds += j == 0
            lifted = grid.copy()
            lifted[(grid == BODY0 + j) | (grid == ACCESS0 + j)] = F_AISLE
            stops = _cells(grid, F_IN) + [_cells(grid, ACCESS0 + i)[0] for i in range(k)] \
                + _cells(grid, F_OUT)
            mask = passable(lifted)
            d_prev, d_next = bfs_dist(mask, stops[j]), bfs_dist(mask, stops[j + 2])
            rest = sum(int(bfs_dist(mask, stops[i])[stops[i + 1]])
                       for i in range(k + 1) if i not in (j, j + 1))
            # Without machine j's own footprint no leg can be longer than with it, so
            # this is a lower bound on the route: sites are priced exactly in this
            # order until the bound reaches the best route found.
            bids = sorted((rest + int(d_prev[s[4]] + d_next[s[4]]), s) for s in self._sites(lifted, j))
            best = None
            for low, (r, c, h, w, a) in bids:
                if low >= cost:
                    break
                trial = lifted.copy()
                trial[r:r + h, c:c + w] = BODY0 + j
                trial[a] = ACCESS0 + j
                if ndimage.label(passable(trial))[1] != 1:
                    continue
                new = handling_cost(trial, k)
                if new < cost:
                    best, cost = trial, new
            if best is None:
                idle += 1
            else:
                grid[:] = best
                if trace is not None:
                    trace.append(best)
                moves, idle = moves + 1, 1       # the mover itself has nothing better now
            j = (j + 1) % k
        return moves, rounds

    def _phase_resources(self, grid, rng, n_enemies=None, mode="bid", temp=0.0):
        H, W = grid.shape
        k = self.k
        grid[(grid != F_WALL) & (grid != F_AISLE)] = F_AISLE   # clear docks, machines, accesses
        mask = grid == F_AISLE
        cells = [tuple(int(v) for v in p) for p in np.argwhere(mask)]

        # docks: receiving towards the left edge, shipping towards the right
        bids = np.array([-c for _, c in cells], float)
        dock_in = cells[_softmax_choice(bids, rng, temp)]
        bids = np.array([c if (r, c) != dock_in else -1e9 for r, c in cells], float)
        dock_out = cells[_softmax_choice(bids, rng, temp)]
        grid[dock_in], grid[dock_out] = F_IN, F_OUT

        prev = dock_in
        fallback = False
        for j in range(k):
            free = (grid == F_AISLE).astype(np.int64)
            cum = np.pad(free, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
            dist_prev = bfs_dist(passable(grid), prev)
            dist_out = bfs_dist(passable(grid), dock_out) if j == k - 1 else None
            opts, bids = [], []
            for h, w in {machine_size(j), machine_size(j)[::-1]}:
                for r in range(H - h + 1):
                    for c in range(W - w + 1):
                        if cum[r + h, c + w] - cum[r, c + w] - cum[r + h, c] + cum[r, c] != h * w:
                            continue                       # footprint not all free aisle
                        trial = passable(grid)
                        trial[r:r + h, c:c + w] = False
                        lab, n = ndimage.label(trial)
                        if n != 1:
                            continue                       # would split the aisle network
                        # access points: free aisle cells around the footprint
                        ring = [(r - 1, cc) for cc in range(c, c + w)] + \
                               [(r + h, cc) for cc in range(c, c + w)] + \
                               [(rr, c - 1) for rr in range(r, r + h)] + \
                               [(rr, c + w) for rr in range(r, r + h)]
                        for a in ring:
                            if 0 <= a[0] < H and 0 <= a[1] < W and grid[a] == F_AISLE \
                                    and dist_prev[a] >= 0:
                                bid = -float(dist_prev[a])
                                if dist_out is not None:
                                    bid -= float(dist_out[a])
                                opts.append((r, c, h, w, a))
                                bids.append(bid)
            if not opts:
                fallback = True
                break
            r, c, h, w, a = opts[_softmax_choice(np.array(bids), rng, temp)]
            grid[r:r + h, c:c + w] = BODY0 + j
            grid[a] = ACCESS0 + j
            prev = a
        if fallback:
            self._canonical(grid)
        self.last = {"fallback": fallback}
        if self.reauction:
            self.last["moves"], self.last["reauction_rounds"] = self._reauction(grid)
