"""WP3a: complete-solver baseline (Google OR-Tools CP-SAT).

The same level is posed as one constraint program with the *same* global
constraints PARLEY guarantees, so the comparison isolates the method, not the
problem:

* one tile per cell from the example's tile set;
* exactly one player, key and door; exactly ``n_enemies`` enemies
  (in the experiment: the number PARLEY placed on the same draft);
* every passable cell in one 4-connected region (single-commodity flow
  rooted at the player, so the key and door are reachable as well);
* 2x2 pattern fidelity: window i is *valid* if its four tiles form a pattern
  learned from the example (the same set and the same metric PARLEY's
  Stages A and D use).

Two objectives:

``mode="fidelity"``  maximise the number of valid windows; ties broken by the
                     fewest cells whose passability differs from the draft
                     (lexicographic weights). This is the exact optimum of the
                     local objective PARLEY's negotiation climbs, so its value
                     is an upper bound for PARLEY's fidelity.
``mode="repair"``    fewest passability changes first, most valid windows
                     second (the classic "repair the draft" formulation).
``mode="wfc"``       every window must be a learned pattern (hard, as in WFC)
                     on top of the global constraints; minimise the distance to
                     the draft. This is "constrained WFC solved exactly"; it may
                     be infeasible or time out.

The draft is passed to the solver as a hint, so CP-SAT starts from the same
point PARLEY does.
"""
import time

import numpy as np
from ortools.sat.python import cp_model

from . import tiles as T

_STATUS = {cp_model.OPTIMAL: "optimal", cp_model.FEASIBLE: "feasible",
           cp_model.INFEASIBLE: "infeasible", cp_model.UNKNOWN: "unknown",
           cp_model.MODEL_INVALID: "invalid"}


def _patterns(agent):
    """Learned 2x2 patterns as (TL, TR, BL, BR) tuples."""
    K = agent.num_tiles
    out = []
    for code in np.flatnonzero(agent.valid_win):
        out.append((code // K ** 3, (code // K ** 2) % K, (code // K) % K, code % K))
    return [tuple(int(x) for x in p) for p in out]


class _Trace(cp_model.CpSolverSolutionCallback):
    """Records (seconds since the model build started, valid windows,
    passability changes) at every improving solution, for anytime curves."""

    def __init__(self, win, t0, out, pas=None, dpass=None):
        super().__init__()
        self.win, self.t0, self.out, self.pas, self.dpass = win, t0, out, pas, dpass

    def on_solution_callback(self):
        n = int(sum(self.Value(w) for w in self.win))
        ch = None
        if self.pas is not None:
            ch = int(sum(self.Value(v) != int(self.dpass[k]) for k, v in self.pas.items()))
        self.out.append((time.perf_counter() - self.t0, n, ch))


def _flow_hint(grid, passable_tiles):
    """A complete, feasible flow for a valid grid: BFS tree from the player,
    each tree edge carrying the size of the subtree below it."""
    H, W = grid.shape
    pas = np.isin(grid, passable_tiles)
    root = tuple(np.argwhere(grid == T.Z_PLAYER)[0])
    parent, order, seen = {root: None}, [root], {root}
    i = 0
    while i < len(order):
        r, c = order[i]; i += 1
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            v = (r + dr, c + dc)
            if 0 <= v[0] < H and 0 <= v[1] < W and pas[v] and v not in seen:
                seen.add(v); parent[v] = (r, c); order.append(v)
    size = {u: 1 for u in order}
    flow = {}
    for u in reversed(order[1:]):
        size[parent[u]] += size[u]
        flow[parent[u], u] = size[u]
    return flow, len(order)


def solve_dungeon(agent, draft, n_enemies, mode="fidelity", time_limit=10.0,
                  seed=0, workers=8, hint_grid=None, encoding="table",
                  trace=None):
    """Solve one dungeon level. Returns (grid or None, stats dict).

    ``hint_grid``: a complete valid level (e.g. PARLEY's output) to warm-start
    from, with a feasible flow derived from it; otherwise the draft's
    structure is a partial hint and CP-SAT repairs it."""
    t0 = time.perf_counter()
    draft = np.asarray(draft)
    H, W = draft.shape
    N = H * W
    K = agent.num_tiles
    passable_tiles = sorted(T.ZELDA_PASSABLE)
    m = cp_model.CpModel()

    b = {(r, c, t): m.NewBoolVar(f"b{r}_{c}_{t}")
         for r in range(H) for c in range(W) for t in range(K)}
    val = {}
    pas = {}
    for r in range(H):
        for c in range(W):
            m.AddExactlyOne(b[r, c, t] for t in range(K))
            val[r, c] = m.NewIntVar(0, K - 1, f"v{r}_{c}")
            m.Add(val[r, c] == sum(t * b[r, c, t] for t in range(K)))
            pas[r, c] = m.NewBoolVar(f"p{r}_{c}")
            m.Add(pas[r, c] == sum(b[r, c, t] for t in passable_tiles))

    # entity counts
    cells = [(r, c) for r in range(H) for c in range(W)]
    for t in T.ZELDA_UNIQUE:
        m.AddExactlyOne(b[r, c, t] for r, c in cells)
    m.Add(sum(b[r, c, T.Z_ENEMY] for r, c in cells) == int(n_enemies))

    # connectivity: a virtual source feeds the player's cell; every passable
    # cell consumes one unit; flow runs only between passable cells
    nbr = {}
    for r, c in cells:
        nbr[r, c] = [(r + dr, c + dc) for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                     if 0 <= r + dr < H and 0 <= c + dc < W]
    f = {}
    for u in cells:
        for v in nbr[u]:
            f[u, v] = m.NewIntVar(0, N, f"f{u}{v}")
            m.Add(f[u, v] == 0).OnlyEnforceIf(pas[u].Not())
            m.Add(f[u, v] == 0).OnlyEnforceIf(pas[v].Not())
    src = {}
    for u in cells:
        src[u] = m.NewIntVar(0, N, f"s{u}")
        m.Add(src[u] == 0).OnlyEnforceIf(b[u[0], u[1], T.Z_PLAYER].Not())
        m.Add(src[u] + sum(f[v, u] for v in nbr[u]) - sum(f[u, v] for v in nbr[u])
              == pas[u])

    # 2x2 pattern windows
    # encoding="table": one table constraint per window (default; best in our
    # pilot). encoding="pattern": y[i, p] says window i takes pattern p, and a
    # pattern can be taken only if each corner holds its tile. In the pilot
    # (16x16 and 32x32, 10 s and 30 s) this was worse: its LP relaxation still
    # lets every window be valid fractionally, and the model is ~8x larger.
    pats = _patterns(agent)
    win = []
    for r in range(H - 1):
        for c in range(W - 1):
            corners = [(r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1)]
            if encoding == "table":
                vs = [val[x] for x in corners]
                if mode == "wfc":
                    m.AddAllowedAssignments(vs, pats)
                    continue
                w = m.NewBoolVar(f"w{r}_{c}")
                m.AddAllowedAssignments(vs, pats).OnlyEnforceIf(w)
                win.append(w)
                continue
            y = [m.NewBoolVar(f"y{r}_{c}_{j}") for j in range(len(pats))]
            if mode == "wfc":
                m.AddExactlyOne(y)
            else:
                w = m.NewBoolVar(f"w{r}_{c}")
                m.Add(sum(y) == w)
                win.append(w)
            for k, cell in enumerate(corners):
                for t in range(K):
                    js = [j for j, p in enumerate(pats) if p[k] == t]
                    if js:
                        m.Add(sum(y[j] for j in js) <= b[cell[0], cell[1], t])

    # distance to the draft (passability changes)
    dpass = np.isin(draft, passable_tiles)
    changes = sum((1 - pas[r, c]) if dpass[r, c] else pas[r, c] for r, c in cells)
    if mode == "wfc":
        m.Minimize(changes)
    elif mode == "repair":
        m.Minimize((len(win) + 1) * changes - sum(win))
    else:
        m.Maximize((N + 1) * sum(win) - changes)

    if hint_grid is not None:
        hg = np.asarray(hint_grid)
        flow, _ = _flow_hint(hg, passable_tiles)
        for r, c in cells:
            for tt in range(K):
                m.AddHint(b[r, c, tt], int(hg[r, c] == tt))
            m.AddHint(val[r, c], int(hg[r, c]))
            m.AddHint(pas[r, c], int(hg[r, c] in passable_tiles))
            m.AddHint(src[r, c], int(hg[r, c] == T.Z_PLAYER) * int(np.isin(hg, passable_tiles).sum()))
        for (u, v), var in f.items():
            m.AddHint(var, flow.get((u, v), 0))
    else:
        # the draft's structure as a partial hint, repaired by the solver
        for r, c in cells:
            t = T.Z_FLOOR if dpass[r, c] else T.Z_SOLID
            for tt in range(K):
                m.AddHint(b[r, c, tt], int(tt == t))

    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = float(time_limit)
    s.parameters.num_search_workers = int(workers)
    s.parameters.random_seed = int(seed)
    if trace is not None and win:
        cb = _Trace(win, t0, trace, pas, dpass)
        st = s.Solve(m, cb)
    else:
        st = s.Solve(m)
    stats = {"status": _STATUS.get(st, str(st)), "time": time.perf_counter() - t0,
             "objective": s.ObjectiveValue() if st in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None,
             "bound": s.BestObjectiveBound() if st in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None,
             "n_vars": len(m.Proto().variables), "n_cons": len(m.Proto().constraints)}
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None, stats
    g = np.array([[s.Value(val[r, c]) for c in range(W)] for r in range(H)], dtype=np.int64)
    if mode != "wfc":
        stats["valid_windows"] = int(sum(s.Value(w) for w in win))
    if mode == "fidelity" and stats["bound"] is not None:
        # upper bound on valid windows from the objective bound
        stats["windows_bound"] = int((stats["bound"] + N) // (N + 1))
    stats["changes"] = int(np.sum(np.isin(g, passable_tiles) != dpass))
    return g, stats
