# paper/

Everything the paper uses, in one place: **figures**, **LaTeX tables** and the **result numbers**.

| Folder | What is in it |
|---|---|
| `figures/v2/` | current figures (fig1v2, fig8–fig18) and `table_main_v2.tex` |
| `../archive/paper_figures_v1/` | first figure set (fig1–fig7, figS1) and `table_main.tex`, moved out of `paper/` so only the current set (v2) is here |
| `numbers/isaac/` | locked-test statistics (AUROC, C-index, bootstrap CIs, tests), sensor ablation and leave-one-out (`extras_test.json`), sensor noise (`noise_sweep_test.json`, `mismatch_test.json`), interpretability, CSV tables of all Isaac runs |
| `numbers/mujoco/` | MuJoCo zero-shot results, bootstrap statistics, fall types, warning time, CPU speed, threshold re-tuning, importance over time |
| `numbers/studies/` | 33 vs 64 sensor signals (`wide_summary`), training on both simulators (`both_summary`) |
| `numbers/reflex/` | alarm-triggered reflex test |

How it is filled: the experiment scripts write to `results/` (a local working folder, not in git) and to
`paper/figures/`. After an experiment, `python3 tools/collect_paper.py` copies the summaries into `paper/numbers/`.

Which figure shows what:

| Figure | Content |
|---|---|
| fig15 | method overview |
| fig16 | anatomy of one prediction (one MuJoCo fall, step by step) |
| fig17 | tipping vs sinking falls, Isaac vs MuJoCo |
| fig18 | sim-to-sim summary: AUROC, C-index, IMMINENT alarm by cause |
| fig13 | which sensors the model uses, and when (occlusion heat maps) |
| fig14 | warning-time distribution |
| fig1v2 | falls warned vs warning time |
| fig8 | train/test sensor-noise mismatch |
| fig9 | sensor-set ablation |
| fig10 | unseen causes and terrains (leave-one-out) |
| fig11 | realistic sensor corruption |
| fig12 | sensor importance by cause |
