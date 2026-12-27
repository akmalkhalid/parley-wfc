"""WP3a: exact machine placement on the factory floor (OR-Tools CP-SAT).

Problem. Walls and the two docks are given (PARLEY's own floor and docks), and
the machines M0..M(k-1), their orientations and their access points are free.
The constraints are those of pcg/factory.is_valid (full rectangles on free
aisle, one adjacent access point each, all passable cells one connected
network) and the objective is pcg/factory.handling_cost: the aisle distance
receiving dock -> M0 -> ... -> M(k-1) -> shipping dock, where machines block
the aisle. The result is the reference for an optimality gap.

Method. Three facts make this solvable to proven optimality:

* Relaxation. Dropping "machines block the aisle" leaves a stage-by-stage
  shortest path over access points (dynamic programming). Its value is a lower
  bound, and its forward/backward potentials say which cells can lie on leg l
  of any route of length <= C.
* Parity. The grid is bipartite, so every closed-up route between the same two
  docks has the same parity: possible costs go up in steps of 2.
* Targets. For C = bound, bound + 2, ... CP-SAT decides whether a
  layout of cost <= C exists, using only the cells the potentials allow. Every
  target below the first feasible one was proven infeasible, so the first
  feasible C is the optimum.

Connectivity of cells off the route is added lazily: if a solution cuts off a
pocket S by covering the cells Q around it, the cut
    sum(cover[q] for q in Q) <= |Q| - 1 + cover[s]      (each s in S)
is added and the target is solved again. The cut is valid for every layout:
with all of Q covered, a passable s could not reach the receiving dock.
"""
import heapq
import time

import numpy as np
from ortools.sat.python import cp_model
from scipy import ndimage

from . import factory as FA

_N4 = ((-1, 0), (1, 0), (0, -1), (0, 1))
INF = 10 ** 9


def _spread(free, init):
    """Cheapest value reaching each free cell from `init` {cell: value}, unit steps."""
    H, W = free.shape
    d = np.full((H, W), INF, dtype=np.int64)
    heap = []
    for u, v in init.items():
        if v < d[u]:
            d[u] = v
            heap.append((int(v), u))
    heapq.heapify(heap)
    while heap:
        v, (r, c) = heapq.heappop(heap)
        if v > d[r, c]:
            continue
        for dr, dc in _N4:
            n = (r + dr, c + dc)
            if 0 <= n[0] < H and 0 <= n[1] < W and free[n] and v + 1 < d[n]:
                d[n] = v + 1
                heapq.heappush(heap, (v + 1, n))
    return d


def _placements(free, docks, k):
    """Per machine: footprints (r, c, h, w) on free non-dock cells, each with its
    candidate access cells."""
    H, W = free.shape
    usable = free.copy()
    for u in docks:
        usable[u] = False
    cum = np.pad(usable.astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    by_size = {}
    for size in {FA.machine_size(j) for j in range(k)}:
        out = []
        for h, w in sorted({size, size[::-1]}):
            for r in range(H - h + 1):
                for c in range(W - w + 1):
                    if cum[r + h, c + w] - cum[r, c + w] - cum[r + h, c] + cum[r, c] != h * w:
                        continue
                    ring = [(r - 1, x) for x in range(c, c + w)] + [(r + h, x) for x in range(c, c + w)] \
                        + [(x, c - 1) for x in range(r, r + h)] + [(x, c + w) for x in range(r, r + h)]
                    acc = [a for a in ring if 0 <= a[0] < H and 0 <= a[1] < W and usable[a]]
                    if acc:
                        out.append(((r, c, h, w), acc))
        by_size[size] = out
    return [by_size[FA.machine_size(j)] for j in range(k)]


def _potentials(free, dock_in, dock_out, sites, k):
    """fwd[l][u]: relaxed cost dock_in -> M0 .. M(l-1) -> u; bwd[l][u]: u -> M(l) .. -> dock_out."""
    cand = [{a for _, acc in sites[j] for a in acc} for j in range(k)]
    fwd = [_spread(free, {dock_in: 0})]
    for j in range(k):
        fwd.append(_spread(free, {a: fwd[-1][a] for a in cand[j] if fwd[-1][a] < INF}))
    bwd = [None] * (k + 1)
    bwd[k] = _spread(free, {dock_out: 0})
    for j in range(k - 1, -1, -1):
        bwd[j] = _spread(free, {a: bwd[j + 1][a] for a in cand[j] if bwd[j + 1][a] < INF})
    return fwd, bwd


def _decide(free, dock_in, dock_out, sites, fwd, bwd, k, C, cuts, time_limit, seed, workers,
            start=None):
    """Is there a layout (connectivity only through `cuts`) of cost <= C?
    Returns (status, plan) with plan = [(footprint, access)] per machine.
    With `start` = (plan, route cells per leg), a plan of cost <= C, the cost is
    minimised from there instead."""
    m = cp_model.CpModel()
    cells = [tuple(int(v) for v in u) for u in np.argwhere(free)]
    cover_terms = {u: [] for u in cells}
    adjacent = [{} for _ in range(k)]
    X, A = [], []
    for j in range(k):
        # access j is on leg j and leg j+1, so its relaxed route is fwd[j] + bwd[j+1]
        xs = {}
        for (r, c, h, w), acc in sites[j]:
            acc = [a for a in acc if fwd[j][a] + bwd[j + 1][a] <= C]
            if not acc:
                continue
            x = m.NewBoolVar("")
            xs[r, c, h, w] = x
            for rr in range(r, r + h):
                for cc in range(c, c + w):
                    cover_terms[rr, cc].append(x)
            for a in acc:
                adjacent[j].setdefault(a, []).append(x)
        if not xs:
            return "infeasible", None
        m.AddExactlyOne(xs.values())
        X.append(xs)
        avars = {a: m.NewBoolVar("") for a in adjacent[j]}
        m.AddExactlyOne(avars.values())
        for a, v in avars.items():
            m.Add(sum(adjacent[j][a]) >= v)
        A.append(avars)
    cover = {}
    for u in cells:
        cover[u] = sum(cover_terms[u]) if cover_terms[u] else 0
        at = [A[j][u] for j in range(k) if u in A[j]]
        if cover_terms[u] or len(at) > 1:
            m.AddAtMostOne(cover_terms[u] + at)       # no overlap; access points distinct and uncovered
    # one unit of flow per leg, on the cells the potentials allow
    arcs_all = []
    arc_of = {}
    for l in range(k + 1):
        ok = {u for u in cells if fwd[l][u] + bwd[l][u] <= C}
        inn, out = {u: [] for u in ok}, {u: [] for u in ok}
        for (r, c) in ok:
            for dr, dc in _N4:
                v = (r + dr, c + dc)
                if v in ok:
                    f = m.NewBoolVar("")
                    out[r, c].append(f)
                    inn[v].append(f)
                    arcs_all.append(f)
                    arc_of[l, (r, c), v] = f
        for u in ok:
            s = (int(u == dock_in) if l == 0 else A[l - 1].get(u, 0))
            t = (int(u == dock_out) if l == k else A[l].get(u, 0))
            m.Add(sum(inn[u]) + s == sum(out[u]) + t)
            if cover_terms[u] and inn[u]:
                m.AddAtMostOne(inn[u] + cover_terms[u])
    m.Add(sum(arcs_all) <= C)
    for Q, s in cuts:
        m.Add(sum(cover[q] for q in Q) <= len(Q) - 1 + cover[s])
    if start is not None:
        plan, routes = start
        m.Minimize(sum(arcs_all))
        for j in range(k):
            for p, x in X[j].items():
                m.AddHint(x, int(p == plan[j][0]))
            for a, v in A[j].items():
                m.AddHint(v, int(a == plan[j][1]))
        used = {(l, u, v) for l, path in enumerate(routes) for u, v in zip(path, path[1:])}
        for key, f in arc_of.items():
            m.AddHint(f, int(key in used))
    sol = cp_model.CpSolver()
    sol.parameters.max_time_in_seconds = max(0.1, float(time_limit))
    sol.parameters.num_search_workers = int(workers)
    sol.parameters.random_seed = int(seed)
    st = sol.Solve(m)
    if st == cp_model.INFEASIBLE:
        return "infeasible", None
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return "unknown", None
    return "feasible", [(next(p for p, x in X[j].items() if sol.Value(x)),
                         next(a for a, v in A[j].items() if sol.Value(v))) for j in range(k)]


def _build(free, dock_in, dock_out, plan):
    g = np.where(free, FA.F_AISLE, FA.F_WALL).astype(np.int64)
    g[dock_in], g[dock_out] = FA.F_IN, FA.F_OUT
    for j, ((r, c, h, w), a) in enumerate(plan):
        g[r:r + h, c:c + w] = FA.BODY0 + j
        g[a] = FA.ACCESS0 + j
    return g


def _read(grid, k):
    """Inverse of _build: the plan of a valid grid and its shortest route per leg."""
    plan = []
    for j in range(k):
        body = np.argwhere(grid == FA.BODY0 + j)
        (r, c), (r1, c1) = body.min(0), body.max(0)
        plan.append(((int(r), int(c), int(r1 - r + 1), int(c1 - c + 1)),
                     FA._cells(grid, FA.ACCESS0 + j)[0]))
    stops = FA._cells(grid, FA.F_IN) + [a for _, a in plan] + FA._cells(grid, FA.F_OUT)
    pas, routes = FA.passable(grid), []
    for a, b in zip(stops, stops[1:]):
        d = FA.bfs_dist(pas, b)
        path = [a]
        while path[-1] != b:
            r, c = path[-1]
            path.append(next(n for n in ((r + dr, c + dc) for dr, dc in _N4)
                             if 0 <= n[0] < d.shape[0] and 0 <= n[1] < d.shape[1]
                             and d[n] == d[r, c] - 1))
        routes.append(path)
    return plan, routes


def _pocket_cuts(grid, dock_in):
    """Cuts for every passable region not containing the receiving dock."""
    pas = FA.passable(grid)
    lab, n = ndimage.label(pas)
    body = (grid >= FA.BODY0) & (grid < FA.ACCESS0)
    cuts = []
    for i in range(1, n + 1):
        if i == lab[dock_in]:
            continue
        S = lab == i
        Q = [tuple(int(v) for v in q) for q in np.argwhere(ndimage.binary_dilation(S) & body)]
        cuts += [(Q, tuple(int(v) for v in s)) for s in np.argwhere(S)]
    return cuts


def solve_placement(grid, k, time_limit=45.0, target_limit=15.0, seed=0, workers=4):
    """Optimal k-machine placement on the floor of a valid plan `grid` (its walls
    and docks are kept, its machines are removed).

    Returns (best grid, stats). The optimum lies in [stats["lower"],
    stats["cost"]]; stats["status"] is "optimal" when the two meet, else
    "bracket". A target undecided after `target_limit` seconds stops the lower
    bound there; the rest of the time goes to improving the starting plan."""
    t0 = time.perf_counter()
    grid = np.asarray(grid)
    if not FA.is_valid(grid, k):
        raise ValueError("grid must be a valid factory plan")
    free = grid != FA.F_WALL
    dock_in, dock_out = FA._cells(grid, FA.F_IN)[0], FA._cells(grid, FA.F_OUT)[0]
    ub = FA.handling_cost(grid, k)
    sites = _placements(free, (dock_in, dock_out), k)
    fwd, bwd = _potentials(free, dock_in, dock_out, sites, k)
    relaxed = int(fwd[k][dock_out])
    cuts, best, cost, solves = [], grid.copy(), ub, 0
    lower, improving = relaxed, False             # proven bound; second phase on?
    t1 = t0
    while lower < cost:
        now = time.perf_counter()
        left = time_limit - (now - t0)
        if not improving:
            left = min(left, target_limit - (now - t1))
        if left <= 0:
            if improving or time_limit - (now - t0) <= 0:
                break
            improving = True
            continue
        st, plan = _decide(free, dock_in, dock_out, sites, fwd, bwd, k, cost if improving else lower,
                           cuts, left, seed, workers, start=_read(best, k) if improving else None)
        solves += 1
        if st == "infeasible":
            lower, t1 = lower + 2, time.perf_counter()
        elif st == "unknown":
            if improving:
                break
            improving = True
        else:
            g = _build(free, dock_in, dock_out, plan)
            new = _pocket_cuts(g, dock_in)
            cuts += new
            if not new:
                c = FA.handling_cost(g, k)
                if c < cost:
                    best, cost = g, c
                if improving:
                    break
    lower = min(lower, cost)
    return best, {"status": "optimal" if lower == cost else "bracket", "cost": cost, "lower": lower,
                  "relaxed": relaxed, "start_cost": ub, "solves": solves, "cuts": len(cuts),
                  "time": time.perf_counter() - t0}
