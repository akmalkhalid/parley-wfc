"""WP3b: a local language model repairs the WFC draft (runs on the machine with the model).

Standard library only. Talks to any OpenAI-compatible server; nothing leaves the machine
when that server is local (Magnitude: http://127.0.0.1:10100/inference/v1).

    python run_llm.py --model NAME --pilot                       # 4 held-out drafts
    python run_llm.py --model NAME                               # 30 drafts at 16x16, 10 at 32x32

Each draft gives two rows in llm_runs.jsonl from one conversation:
  LLM-1      the first answer
  LLM-agent  a validator reports what is wrong and the model answers again, until the
             level is valid or --rounds answers have been given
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

Answer only with JSON: {{"rows": [{S} strings of exactly {S} characters each]}}"""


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


def call(a, messages, S):
    body = {"model": a.model, "messages": messages, "temperature": a.temperature, "seed": a.seed,
            "max_tokens": a.max_tokens or 3 * S * S + 400}
    body.update(json.loads(a.extra))
    if not a.free_text:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "level", "strict": True, "schema": {
            "type": "object", "required": ["rows"], "additionalProperties": False, "properties": {"rows": {
                "type": "array", "minItems": S, "maxItems": S,
                "items": {"type": "string", "pattern": "^[#.PKDE]{%d}$" % S}}}}}}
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
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--extra", default="{}", help="JSON merged into each request, e.g. to turn reasoning off")
    ap.add_argument("--pilot", action="store_true", help="only the 4 pilot drafts, written to llm_pilot.jsonl")
    ap.add_argument("--free-text", action="store_true", help="do not send a JSON schema")
    ap.add_argument("--out")
    a = ap.parse_args()
    a.out = a.out or os.path.join(HERE, "llm_pilot.jsonl" if a.pilot else "llm_runs.jsonl")
    with open(os.path.join(HERE, "drafts.json")) as fh:
        data = json.load(fh)
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as fh:
            done = {(r["model"], r["size"], r["seed"]) for r in map(json.loads, fh)}
    for d in data["drafts"]:
        S, s, ne = d["size"], d["seed"], d["n_enemies"]
        wanted = s >= 9000 if a.pilot else s < (a.seeds32 if S >= 32 else a.seeds)
        if S not in a.sizes or not wanted or (a.model, S, s) in done:
            continue
        msg = [{"role": "system", "content": SYSTEM.format(ne=ne, S=S, example="\n".join(data["example"]))},
               {"role": "user", "content": "Repair this level:\n" + "\n".join(d["rows"])}]
        rounds, last = [], None
        for k in range(a.rounds):
            try:
                text, fin, usage, sec = call(a, msg, S)
            except urllib.error.HTTPError as e:
                sys.exit(f"server answered {e.code}: {e.read()[:500]!r}")
            rows, bad = parse(text, S)
            why = [bad] if bad else problems(rows, ne)
            last = rows or last
            rounds.append({"time": sec, "rows": rows, "problems": why, "finish": fin, "usage": usage,
                           "raw": None if rows else text[:4000]})
            if not why:
                break
            msg = msg[:2] + [{"role": "assistant", "content": text},
                             {"role": "user", "content": "The level is not valid yet: " + ". ".join(why)
                              + ".\nAnswer with the whole corrected level in the same JSON form."}]
        with open(a.out, "a") as fh:
            fh.write(json.dumps({"model": a.model, "size": S, "seed": s, "n_enemies": ne, "rounds": rounds,
                                 "temperature": a.temperature, "llm_seed": a.seed, "schema": not a.free_text, "extra": a.extra,
                                 "host": platform.platform()}) + "\n")
        print(f"{S:>3} {s:>3} first {'valid' if not rounds[0]['problems'] else 'invalid':<8} "
              f"after {len(rounds)} answers {'valid' if not rounds[-1]['problems'] else 'invalid':<8} "
              f"{sum(r['time'] for r in rounds):7.1f} s", flush=True)


if __name__ == "__main__":
    main()
