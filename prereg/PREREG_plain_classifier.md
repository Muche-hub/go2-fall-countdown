# Plan: survival head vs a plain yes/no classifier (post hoc, exploratory)

Written on 1 December 2026, before any run. Code: `train/plain_classifier.py`. Test: `tests/test_plain_classifier.py`.

## Status
Post hoc and exploratory. The survival head was chosen long before this question was asked, and the locked test set was already used for other results. This study does not change any earlier result. It checks whether the choice of the survival head was needed.

## Question
Our predictor has 30 outputs, one per 0.1 s box. Each output is the danger of falling inside that box. The chance of falling within k boxes is `1 - (1-d_1)...(1-d_k)`. This is a discrete-time survival model.

The simple alternative is a plain yes/no classifier: output k is read directly as the chance of falling *within the first k boxes*, and is trained on yes/no labels for that question.

Does the survival head give better predictions than the plain classifier? Rakan asked this on 30 November 2026. No such run existed.

## The two models
- Same network (LSTM, 2 layers, 64 hidden units, dropout 0.3, 30 outputs), same data, same 2 s input window, same train/validation split, same optimizer, early stopping on validation loss, sensor noise x1 in training, and the same seeds 0 to 4. All settings are copied from the `config.json` of the main-table LSTM run with the same seed. The starting weights are identical.
- Survival head: the main-table LSTM runs (`tune/h64_d03_wd1e-3_n1`, `seeds/lstm_s1` to `s4`). Nothing is re-trained.
- Plain classifier: new runs in `results/plain/lstm_s0` to `lstm_s4`. The only change is the loss: log-loss on "falls within the first k boxes" (yes / no / unknown), for every k. Rows with an unknown answer are left out, with the same rule as `evaluate.horizon_rows`.
- `train.py` is not edited. `plain_classifier.py` swaps its loss function and calls its `main()`. The final scoring step of `train.py` is switched off for these runs, because it would read the outputs as danger rates.
- The output bias starts at the average danger rate, as in the main runs. For the plain classifier this is only a starting value.

## Scoring
Locked test set, every 5th step (same rows as `stats.py`), same steps for both models. For the plain classifier the outputs are the chances directly (no cumulative product).
- AUROC and AP at 0.5, 1, 2 and 3 s (95 % bootstrap interval over test episodes, mean over the 5 seeds in every resample, paired difference on the same resamples, as in `stats.py`).
- Brier score and expected calibration error at 1 s and 3 s, integrated Brier score over 0.1 to 3 s, C-index. Mean and SD over seeds, no interval.
- Monotonicity: the chance of falling within k boxes must never go down as k grows. Report the share of rows where it does, and the mean and largest drop. The survival head cannot break this by construction.
- A third row, "plain + running max", makes the plain classifier monotone after the fact (running maximum over k). It shows whether the simple fix closes the gap.

Not done here: the alarm rule (caution and imminent levels) is not re-tuned for the plain classifier.

## What we expect (written before the run)
- AUROC and AP: close for the two models, within about 0.01.
- The plain classifier is not monotone in some rows. The survival head is monotone in all rows.
- Calibration: similar, possibly a little worse for the plain classifier at the longer horizons.
- We do not expect the survival head to win clearly on AUROC. If the plain classifier is as good or better, we say so. The survival head would then be justified by one network for all lead times and by monotone chances, not by accuracy.

## How we read the result
- A difference counts as real if the 95 % interval of the paired difference excludes 0, and as important if it is at least 0.01 AUROC.
- One run set (5 seeds), one test set, simulation only. Intervals cover seeds and which test robots were drawn, not other simulators or the real robot.
- Seeds 0 to 4 are the same seeds as the main table. The plain runs use validation data for early stopping, like the main runs. The test set is used only for the final scoring.

## Commands
```
python3 tests/test_plain_classifier.py
for s in 0 1 2 3 4; do python3 train/plain_classifier.py train --seed $s; done
python3 train/plain_classifier.py score
```
Output: `results/plain_classifier.txt` and `.json`, to be copied to `paper/numbers/studies/`.

---
## Note added after the run (1 Dec 2026)
The "Commands" section above says `python3 train/...`. That is wrong for training.
The first attempt ran on the CPU (590 s per epoch, GPU idle). It was stopped and deleted.
All reported runs used `~/isaaclab/IsaacLab/isaaclab.sh -p train/plain_classifier.py ...` on the GPU.
Nothing else in the plan was changed after seeing results.
