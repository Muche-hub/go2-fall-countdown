# tools/ — labels and checks

| File | What it does |
|---|---|
| `labels.py` | the survival labels: for every step, 30 boxes of 0.1 s (1 = falls in this box, 0 = watched, no fall, -1 = unknown), and the chance-of-fall-within-k formula |
| `build_labels.py` | writes the label table for every recorded episode (`data/<set>_labels/`) |
| `check_sample.py` | checks a recorded sample before collecting everything: fall rates per group and terrain, time from cause to fall, push profiles, healthy falls (must be 0), example labels |
| `analyze_old_data.py` | read-only summary of the earlier project's data; used to design the new dataset |
| `collect_paper.py` | copies the result summaries from `results/` into `paper/numbers/` |
