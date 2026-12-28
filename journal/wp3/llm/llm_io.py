"""WP3b, local LLM baseline: write the drafts for run_llm.py and score its answers.

    python journal/wp3/llm/llm_io.py --export     # drafts.json (30 at 16x16, 10 at 32x32, 8 pilot drafts)
    python journal/wp3/llm/llm_io.py              # adds two rows per model and draft to ../results/wp3b_runs.jsonl
"-1" is the model's first answer, "-agent" its last one after validator feedback.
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


# label of the full run: name in the tables
NAMES = {"gemma-edit": "Gemma 4 26B", "qwen-edit": "Qwen3.5 4B",
         "gemma-edit-32": "Gemma 4 26B", "qwen-edit-32": "Qwen3.5 4B"}


def runs():
    """16x16 from the first full run; 32x32 from the re-run, because the first run's length cap
    (4,072 tokens) cut off most 32x32 answers, which the schema allows to be longer."""
    for name, size in (("llm_runs.jsonl", 16), ("llm_runs_32.jsonl", 32)):
        with open(os.path.join(HERE, name)) as fh:
            yield from (r for r in map(json.loads, fh) if r["size"] == size)


def score():
    path = os.path.join(RES, "wp3b_runs.jsonl")
    with open(path) as fh:
        keep = [x for x in fh if "model" not in json.loads(x)]
    n = 0
    for r in runs():
        d = get_draft(r["size"], r["seed"])
        for name, rounds in (("1", r["rounds"][:1]), ("agent", r["rounds"])):
            row = {"method": f"{NAMES[r['label']]}-{name}", "size": r["size"], "seed": r["seed"], "n_enemy_target": r["n_enemies"],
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
