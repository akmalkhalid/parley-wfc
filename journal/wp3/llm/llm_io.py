"""WP3b, local LLM baseline: write the drafts for run_llm.py and score its answers.

    python journal/wp3/llm/llm_io.py --export     # drafts.json (30 at 16x16, 10 at 32x32, 8 pilot drafts)
    python journal/wp3/llm/llm_io.py              # adds LLM-1 and LLM-agent rows to ../results/wp3b_runs.jsonl
Scoring uses the same measure() as every other method; the model's own validator is not trusted.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
from run_wp3b import AGENT, INP, RES, get_draft, measure  # noqa: E402
from run_llm import TILES  # noqa: E402
from pcg import tiles as T  # noqa: E402


def text(g):
    return ["".join(TILES[t] for t in row) for row in g]


def export():
    out = []
    test = [(S, s) for S, n in ((16, 30), (32, 10)) for s in range(n)]
    pilot = [(16, 9000 + i) for i in range(6)] + [(32, 9000), (32, 9001)]      # never scored; for choosing settings
    for S, s in test + pilot:
        d = get_draft(S, s)
        base = AGENT.generate(S, S, np.random.default_rng(1000 + s), init_grid=d, temp=0.0)[0]
        out.append({"size": S, "seed": s, "n_enemies": int((base == T.Z_ENEMY).sum()), "rows": text(d)})
    with open(os.path.join(HERE, "drafts.json"), "w") as fh:
        json.dump({"example": text(INP), "drafts": out}, fh, indent=1)
    print(len(out), "drafts written")


def score():
    path = os.path.join(RES, "wp3b_runs.jsonl")
    with open(path) as fh:
        keep = [x for x in fh if not json.loads(x)["method"].startswith("LLM")]
    n = 0
    with open(os.path.join(HERE, "llm_runs.jsonl")) as fh:
        for r in map(json.loads, fh):
            d = get_draft(r["size"], r["seed"])
            for name, rounds in (("LLM-1", r["rounds"][:1]), ("LLM-agent", r["rounds"])):
                row = {"method": name, "size": r["size"], "seed": r["seed"], "n_enemy_target": r["n_enemies"],
                       "trace": [], "model": r["model"], "answers": len(rounds),
                       "time": sum(x["time"] for x in rounds)}
                got = [x["rows"] for x in rounds if x["rows"]]
                # no usable answer leaves the draft as it was, and counts as an invalid level
                g = np.array([[TILES.index(c) for c in x] for x in got[-1]]) if got else d
                row.update(measure(AGENT, g, d))
                keep.append(json.dumps(row) + "\n")
                n += 1
    with open(path, "w") as fh:
        fh.writelines(keep)
    print(n, "rows scored")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true")
    export() if ap.parse_args().export else score()
