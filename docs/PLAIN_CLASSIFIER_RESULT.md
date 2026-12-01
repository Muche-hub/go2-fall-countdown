# Survival head vs plain yes/no classifier (post hoc)

**Status:** post hoc. Plan: `prereg/PREREG_plain_classifier.md` (written before the run). Simulation only.

## Question
Does the survival head (hazard per 0.1 s box, chance = 1 - product of (1 - hazard)) predict better than a plain yes/no classifier with one output per horizon?

## Method
Same LSTM, same data, same settings as the main model (copied from the reference run), 5 seeds. Plain classifier: output k = chance of a fall within the first k boxes, trained with yes/no log-loss, unknown rows masked. "Plain + running max" = same outputs made monotone afterwards. Locked test set (2816 episodes), every 5th step. Intervals: bootstrap over episodes (200 resamples), paired for differences.

## Result (mean over 5 seeds; difference = survival minus plain)
| Measure | Survival | Plain | Difference [95 % interval] |
|---|---|---|---|
| AUROC 0.5 s | 0.9868 | 0.9858 | +0.0010 [+0.0002, +0.0017] |
| AUROC 1 s | 0.9552 | 0.9532 | +0.0020 [+0.0009, +0.0033] |
| AUROC 2 s | 0.9004 | 0.8930 | +0.0074 [+0.0048, +0.0097] |
| AUROC 3 s | 0.8612 | 0.8467 | +0.0146 [+0.0109, +0.0182] |
| AP 0.5 s | 0.7072 | 0.6801 | +0.0270 [+0.0206, +0.0352] |
| AP 1 s | 0.6202 | 0.6137 | +0.0065 [+0.0003, +0.0135] |
| AP 2 s | 0.5531 | 0.5509 | +0.0023 [-0.0022, +0.0076] |
| AP 3 s | 0.5373 | 0.5310 | +0.0063 [+0.0017, +0.0113] |
| C-index | 0.7905 | 0.7595 | (seed SD 0.004 / 0.009) |

Brier and ECE (1 s and 3 s) and integrated Brier are tied to the 3rd decimal.
Plain classifier outputs are not monotone in 49.9 % of rows (mean drop 0.0008, largest drop 0.082). With a running max they are monotone and accuracy is unchanged (AUROC 1 s 0.9533).

## Reading
- The survival head ranks risk slightly better at every horizon. The gap is small up to 1 s and largest at 3 s (+0.015 AUROC).
- Calibration is the same.
- Monotone outputs are not a real advantage of the survival head, because a running max gives them to the plain classifier at no cost.
- A plain classifier with one output per horizon is trained once, so "needs retraining per horizon" does not apply to it.

## Limits
Post hoc. Test set already used. Settings were chosen for the survival head and reused. 5 seeds, one architecture. Many comparisons, no correction. "p = 0.000" means under 1 in 200 resamples. Simulation only.

Full numbers: `paper/numbers/studies/plain_classifier.txt` and `.json`.
