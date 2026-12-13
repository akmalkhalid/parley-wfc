# WP0: baseline of record

Re-runs every experiment of the AGENTICS 2026 paper from this repository, so
the journal version draws all its numbers from one codebase.

| File | What it is |
|---|---|
| `FINDINGS.md` | What holds, what differs from the conference paper, and what that changes |
| `BASELINE_RECORD.md` | All six tables, generated from the JSON (do not edit by hand) |
| `results/` | Versioned copies of every result file, plus `search_baselines.json` (per-run) and `baseline_record.json` (summary, Holm stats, checks) |
| `logs/` | Console output of each run, with wall time |
| `run_search_baselines.py` | Evolutionary WFC and random search, same seeds as `run_main.py --full`, run in parallel, per-run times kept |
| `build_baseline_record.py` | Assembles the record, runs 13 validity/consistency checks, exits non-zero on any failure |

## Reproduce (about 25 minutes on 2 cores)

```bash
pip install -r requirements.txt
for x in main ablation quality_diversity maze robustness scalability; do
  python experiments/run_$x.py --seeds 30
done
python journal/wp0/run_search_baselines.py --seeds 30 --workers 2   # ~13 min
python journal/wp0/build_baseline_record.py                         # checks + tables
```

Run `run_scalability.py` on an otherwise idle machine: its timings are the
ones reported.

## Validate

```bash
python journal/wp0/build_baseline_record.py; echo "exit=$?"    # expect 13/13 checks passed, exit=0
git diff --word-diff journal/wp0/BASELINE_RECORD.md             # expect only "Time per level" cells to change
```

The fast methods are deterministic given their seeds, so their numbers
reproduce exactly; wall times and the projected search costs vary with the
machine.
