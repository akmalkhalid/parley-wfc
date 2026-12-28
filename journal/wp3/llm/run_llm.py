"""WP3b: a local language model repairs the WFC draft (runs on the machine with the model).

Standard library only. Talks to any OpenAI-compatible server; nothing leaves the machine
when that server is local (Magnitude: http://127.0.0.1:10100/inference/v1).

    python run_llm.py --model NAME --pilot                       # 8 held-out drafts
    python run_llm.py --model NAME                               # 30 drafts at 16x16, 10 at 32x32

Each draft gives two rows in llm_runs.jsonl from one conversation:
  MODEL-1      the first answer
  MODEL-agent  a validator reports what is wrong and the model answers again, until the
             level is valid, --rounds answers have been given or --limit seconds have passed
--mode grid: every answer is a whole level, and the model sees the conversation so far.
--mode edit: every answer is a list of cell changes, applied to the current level; the model
then sees the new level with row and column numbers.
The request seed is --seed + 1000 * draft + round, so a repeated question can get a new answer.
Resumable: finished drafts are skipped. drafts.json comes from llm_io.py --export.
"""
import argparse
import json
import os
import platform
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
TILES = "#.PKDE"           # wall, floor, player, key, door, enemy: tile ids 0-5

SYSTEM = """You repair dungeon levels for a tile-based game. A level is a grid of characters:
# wall, . floor, P player, K key, D door, E enemy. Everything except # can be walked on.

A repaired level must satisfy all of these rules:
1. All walkable cells form one connected region (moving up, down, left, right; not diagonally).
2. There is exactly one P, exactly one K and exactly one D.
3. There are exactly {ne} E.
Subject to the rules, change as few cells between wall and walkable as you can, and keep the style of
the example: every 2x2 block of cells should be a 2x2 block that occurs in the example
(the example wraps around at its edges).

Example of the style:
{example}

{form}"""
FORM = {
    "grid": 'Answer only with JSON: {{"rows": [{S} strings of exactly {S} characters each]}}',
    "edit": 'You change the level step by step. Rows and columns are numbered from 0. Answer only with JSON:\n'
            '{{"edits": [{{"row": r, "col": c, "tile": t}}, ...]}}, where t is the new character of that cell.\n'
            'To join two regions, turn every wall on a path between them into floor. To remove a surplus P, K, D or E, '
            'turn it into floor. You will see the result and can go on.'}


def regions(rows):
    seen, out = set(), []
    n = len(rows)
    for r in range(n):
        for c in range(n):
            if rows[r][c] == "#" or (r, c) in seen:
                continue
            stack, comp = [(r, c)], []
            seen.add((r, c))
            while stack:
                y, x = stack.pop()
                comp.append((y, x))
                for y2, x2 in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                    if 0 <= y2 < n and 0 <= x2 < n and rows[y2][x2] != "#" and (y2, x2) not in seen:
                        seen.add((y2, x2))
                        stack.append((y2, x2))
            out.append(sorted(comp))
    return sorted(out, key=len, reverse=True)


def numbered(rows):
    """The level with row and column numbers, one space between cells."""
    n = len(rows)
    return "\n".join(["     " + " ".join(f"{c:>2}" for c in range(n))]
                     + [f"{r:>3}  " + " ".join(f" {x}" for x in rows[r]) for r in range(n)])


def problems(rows, ne):
    """What the validator tells the model; empty when the level is valid."""
    out, reg = [], regions(rows)
    if len(reg) != 1:
        out.append(f"the walkable cells form {len(reg)} regions, not 1; the smaller ones contain (row, column), from 0: "
                   + "; ".join(str(c[0]) for c in reg[1:9]))
    count = Counter("".join(rows))
    for t, want in (("P", 1), ("K", 1), ("D", 1), ("E", ne)):
        if count[t] != want:
            out.append(f"there are {count[t]} {t}, not {want}")
    return out


def apply_edits(text, rows):
    """The level after the edits in an answer, or a message saying what is wrong with their form."""
    try:
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
        ed = json.loads(text[text.index("{"):text.rindex("}") + 1])["edits"]
        g = [list(x) for x in rows]
        for e in ed:
            r, c, t = e["row"], e["col"], e["tile"]
            if not (0 <= r < len(g) and 0 <= c < len(g)) or t not in TILES or len(t) != 1:
                return None, f"the edit {e} is outside the level or uses an unknown character"
            g[r][c] = t
    except (ValueError, KeyError, TypeError):
        return None, 'the answer is not JSON of the form {"edits": [{"row": r, "col": c, "tile": t}, ...]}'
    return ["".join(x) for x in g], None if ed else "there were no edits"


def parse(text, S):
    """The grid in an answer, or a message saying what is wrong with its form."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    rows = None
    for m in re.finditer(r"\{.*\}", text, flags=re.S):
        try:
            rows = json.loads(m[0]).get("rows")
        except (ValueError, AttributeError):
            pass
    if not isinstance(rows, list) or not all(isinstance(x, str) for x in rows):
        return None, 'the answer is not JSON of the form {"rows": [...]}'
    if len(rows) != S:
        return None, f"there are {len(rows)} rows, not {S}"
    for i, x in enumerate(rows):
        if len(x) != S:
            return None, f"row {i} has {len(x)} characters, not {S}"
        if set(x) - set(TILES):
            return None, f"row {i} has characters other than {TILES}"
    return rows, None


def call(a, messages, S, seed):
    body = {"model": a.model, "messages": messages, "temperature": a.temperature, "seed": seed,
            "max_tokens": a.max_tokens or 3 * S * S + 1000}
    body.update(json.loads(a.extra))
    if not a.free_text:
        cell = {"type": "integer", "minimum": 0, "maximum": S - 1}
        prop = {"rows": {"type": "array", "minItems": S, "maxItems": S,
                         "items": {"type": "string", "pattern": "^[#.PKDE]{%d}$" % S}}} if a.mode == "grid" else {
                "edits": {"type": "array", "minItems": 1, "maxItems": S * S // 4, "items": {
                    "type": "object", "required": ["row", "col", "tile"], "additionalProperties": False,
                    "properties": {"row": cell, "col": cell, "tile": {"type": "string", "enum": list(TILES)}}}}}
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "level", "strict": True, "schema": {
            "type": "object", "required": list(prop), "additionalProperties": False, "properties": prop}}}
    req = urllib.request.Request(a.url.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=a.timeout) as fh:
        ans = json.load(fh)
    ch = ans["choices"][0]
    return ch["message"].get("content") or "", ch.get("finish_reason"), ans.get("usage"), time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:10100/inference/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--sizes", type=int, nargs="+", default=[16, 32])
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--seeds32", type=int, default=10)
    ap.add_argument("--mode", choices=["grid", "edit"], default="edit")
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--limit", type=float, default=300, help="seconds per draft; no new answer is asked for after it")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--label", default="", help="name of this setting, part of the resume key")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--extra", default="{}", help="JSON merged into each request, e.g. to turn reasoning off")
    ap.add_argument("--pilot", action="store_true", help="only the 8 pilot drafts, written to llm_pilot.jsonl")
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--free-text", action="store_true", help="do not send a JSON schema")
    ap.add_argument("--out")
    a = ap.parse_args()
    a.out = a.out or os.path.join(HERE, "llm_pilot.jsonl" if a.pilot else "llm_runs.jsonl")
    with open(os.path.join(HERE, "drafts.json")) as fh:
        data = json.load(fh)
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as fh:
            done = {(r["model"], r["label"], r["size"], r["seed"]) for r in map(json.loads, fh)}
    if not a.no_warmup:                          # load the model before anything is timed
        call(a, [{"role": "user", "content": "Say hello."}], 4, 0)
    for d in data["drafts"]:
        S, s, ne = d["size"], d["seed"], d["n_enemies"]
        wanted = s >= 9000 if a.pilot else s < (a.seeds32 if S >= 32 else a.seeds)
        if S not in a.sizes or not wanted or (a.model, a.label, S, s) in done:
            continue
        msg = [{"role": "system", "content": SYSTEM.format(ne=ne, S=S, example="\n".join(data["example"]),
                                                             form=FORM[a.mode].format(S=S))}]
        edit, now = a.mode == "edit", d["rows"]
        ask = {"role": "user", "content": "Repair this level:\n" + (numbered(now) if edit else "\n".join(now))
               + "\nIt is not valid yet: " + ". ".join(problems(now, ne)) + "."}
        msg.append(ask)
        rounds, t0 = [], time.perf_counter()
        for k in range(a.rounds):
            try:
                text, fin, usage, sec = call(a, msg, S, a.seed + 1000 * s + k)
            except urllib.error.HTTPError as e:
                sys.exit(f"server answered {e.code}: {e.read()[:500]!r}")
            rows, bad = apply_edits(text, now) if edit else parse(text, S)
            now = rows or now
            why = ([bad] if bad else []) + (problems(now, ne) if edit or not bad else [])
            rounds.append({"time": sec, "rows": rows, "problems": why, "finish": fin, "usage": usage,
                           "raw": None if rows else text[:4000]})
            if (rows and not problems(rows, ne)) or time.perf_counter() - t0 > a.limit:
                break
            if edit:
                msg[1:] = [{"role": "user", "content": "This is the level after your changes so far:\n" + numbered(now)
                            + "\nIt is not valid yet: " + ". ".join(why) + ".\nAnswer with the next changes."}]
            else:
                msg += [{"role": "assistant", "content": text},
                        {"role": "user", "content": "The level is not valid yet: " + ". ".join(why)
                         + ".\nAnswer with the whole corrected level in the same JSON form."}]
        with open(a.out, "a") as fh:
            fh.write(json.dumps({"model": a.model, "label": a.label, "mode": a.mode, "size": S, "seed": s, "n_enemies": ne, "rounds": rounds,
                                 "temperature": a.temperature, "llm_seed": a.seed, "schema": not a.free_text, "extra": a.extra,
                                 "host": platform.platform()}) + "\n")
        def state(r):
            return "valid" if r["rows"] and not problems(r["rows"], ne) else "invalid"
        diff = sum((x == "#") != (y == "#") for p, q in zip(now, d["rows"]) for x, y in zip(p, q))
        print(f"{S:>3} {s:>4} first {state(rounds[0]):<8} after {len(rounds):>2} answers {state(rounds[-1]):<8} "
              f"changed {diff:>4}  left: {'; '.join(problems(now, ne))[:90] or 'nothing'}  "
              f"{sum(r['time'] for r in rounds):7.1f} s", flush=True)


if __name__ == "__main__":
    main()
