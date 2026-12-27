"""WP3a: answer-set-programming baseline (clingo), the classic complete-solver
approach to PCG (Smith & Mateas, 2011).

Same problem as pcg/cpsat.py: one tile per cell; exactly one player, key and
door and exactly ``n_enemies`` enemies; every passable cell reachable from the
player (a recursive reachability rule, which ASP expresses natively); and the
2x2 pattern objective. ``mode="fidelity"`` maximises valid windows (priority 2)
and then minimises passability changes to the draft (priority 1);
``mode="repair"`` minimises the changes first and maximises valid windows
second (the classic "repair the draft" formulation); ``mode="wfc"`` makes every window a learned pattern (hard) and minimises the
changes. The draft's structure is given as a domain heuristic (the ASP
counterpart of CP-SAT's hint).
"""
import time

import numpy as np
import clingo

from . import tiles as T
from .cpsat import _patterns

# "bb"         model-guided branch and bound (clingo's default)
# "usc"        plain core-guided search
# "usc-anytime" core-guided with disjoint-core preprocessing and stratification,
#              which also yields models early
# "bb-model"   branch and bound that restarts from the last model
STRATEGIES = {
    "bb": ["--opt-strategy=bb"],
    "usc": ["--opt-strategy=usc"],
    "usc-anytime": ["--opt-strategy=usc,oll,disjoint,stratify,succinct"],
    "bb-model": ["--opt-strategy=bb", "--configuration=many",
                 "--opt-heuristic=sign,model", "--restart-on-model"],
}

PROGRAM = r"""
cell(R,C) :- R = 0..h-1, C = 0..w-1.
tile(0..k-1).
1 { at(R,C,T) : tile(T) } 1 :- cell(R,C).
passable(R,C) :- at(R,C,T), pass(T).
:- uniq(T), not 1 { at(R,C,T) : cell(R,C) } 1.
:- not ne { at(R,C,5) : cell(R,C) } ne.
adj(R,C,R+1,C) :- cell(R,C), cell(R+1,C).
adj(R,C,R,C+1) :- cell(R,C), cell(R,C+1).
adj(R2,C2,R,C) :- adj(R,C,R2,C2).
reach(R,C) :- at(R,C,2).
reach(R2,C2) :- reach(R,C), adj(R,C,R2,C2), passable(R2,C2).
:- passable(R,C), not reach(R,C).
win(R,C) :- cell(R,C), R < h-1, C < w-1.
valid(R,C) :- win(R,C), pat(A,B,X,Y),
              at(R,C,A), at(R,C+1,B), at(R+1,C,X), at(R+1,C+1,Y).
changed(R,C) :- dpass(R,C), not passable(R,C).
changed(R,C) :- cell(R,C), not dpass(R,C), passable(R,C).
"""
HINT = r"""
#heuristic at(R,C,1) : dpass(R,C). [1,true]
#heuristic at(R,C,0) : cell(R,C), not dpass(R,C). [1,true]
"""
FID = r"""
#maximize { 1@2,R,C : valid(R,C) }.
#minimize { 1@1,R,C : changed(R,C) }.
"""
REPAIR = r"""
#minimize { 1@2,R,C : changed(R,C) }.
#maximize { 1@1,R,C : valid(R,C) }.
"""
WFC = r"""
:- win(R,C), not valid(R,C).
#minimize { 1@1,R,C : changed(R,C) }.
"""


def solve_dungeon(agent, draft, n_enemies, mode="fidelity", time_limit=10.0,
                  seed=0, threads=2, trace=None, hint=True, strategy=None,
                  max_changes=None):
    """``strategy``: clingo's optimisation options, one of STRATEGIES (default:
    "bb", or "usc" in mode "wfc", as in the first WP3a runs). ``max_changes``:
    hard limit on passability changes (to compare at an equal change budget)."""
    t0 = time.perf_counter()
    draft = np.asarray(draft)
    H, W = draft.shape
    K = agent.num_tiles
    dpass = np.isin(draft, T.ZELDA_PASSABLE)
    facts = [f"#const h={H}.", f"#const w={W}.", f"#const k={K}.", f"#const ne={int(n_enemies)}."]
    facts += [f"pass({t})." for t in T.ZELDA_PASSABLE]
    facts += [f"uniq({t})." for t in T.ZELDA_UNIQUE]
    facts += [f"pat({a},{b},{c},{d})." for a, b, c, d in _patterns(agent)]
    facts += [f"dpass({r},{c})." for r, c in np.argwhere(dpass)]
    if max_changes is not None:
        facts += [f":- #count {{ R,C : changed(R,C) }} > {int(max_changes)}."]
    ctl = clingo.Control([f"--seed={int(seed)}", f"-t{int(threads)}"]
                         + (["--heuristic=Domain"] if hint or strategy is None else [])
                         + STRATEGIES[strategy or ("usc" if mode == "wfc" else "bb")])
    ctl.add("base", [], PROGRAM + (HINT if hint else "") + {"wfc": WFC, "repair": REPAIR, "fidelity": FID}[mode] + "\n".join(facts))
    ctl.ground([("base", [])])
    t_ground = time.perf_counter() - t0
    best = {}

    def on_model(model):
        best["atoms"] = [s for s in model.symbols(atoms=True) if s.name == "at"]
        best["cost"] = list(model.cost)
        if trace is not None:
            trace.append((time.perf_counter() - t0, list(model.cost)))

    with ctl.solve(on_model=on_model, async_=True) as hnd:
        finished = hnd.wait(max(0.0, time_limit - t_ground))
        if not finished:
            hnd.cancel()
        res = hnd.get()
    if not best:
        status = "infeasible" if (finished and res.unsatisfiable) else "unknown"
    else:
        status = "optimal" if (finished and res.exhausted) else "feasible"
    stats = {"status": status, "time": time.perf_counter() - t0, "ground_time": t_ground}
    if not best:
        return None, stats
    g = np.zeros((H, W), dtype=np.int64)
    for s in best["atoms"]:
        r, c, t = (a.number for a in s.arguments)
        g[r, c] = t
    stats["cost"] = best["cost"]
    stats["changes"] = int(np.sum(np.isin(g, T.ZELDA_PASSABLE) != dpass))
    return g, stats
