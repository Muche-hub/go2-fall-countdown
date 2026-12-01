# Matched false-alarm comparison (post hoc, exploratory)

Plan: `prereg/PREREG_matched_alarm.md`. Code: `train/matched_alarm.py`.
Numbers: `paper/numbers/studies/matched_alarm.txt` and `.json`.

## Question
In the main table each model used its own alarm threshold, so the share of
healthy robots that got an alarm differed a lot (LogReg 17 %, TCN and MLP
about 4 %). Which model warns best when all of them get the same
false-alarm budget?

## Method
- Same five models and the same caution alarm rule as the main table.
- Scores are computed every 20 ms with a 5-step hold (the main-table rule).
- Threshold = lowest value on VALIDATION data with healthy-alarm rate at or
  below the target (2 %, 5 %, 10 %).
- Scored once on the locked test set. Mean over 5 seeds.
- Check: at its own threshold every model reproduces the main-table
  healthy-alarm rate (LSTM 9.98, TCN 4.34, MLP 4.50, LogReg 17.29,
  tilt 9.66 %).

## Result: falls warned at least 1 s early
Each cell: healthy robots alarmed % -> falls warned >= 1 s early %.

| Model | 2 % budget | 5 % budget | 10 % budget |
|---|---|---|---|
| LSTM | 3.0 -> 57.7 | 6.2 -> 62.7 | 11.2 -> 66.6 |
| TCN | 2.8 -> 62.5 | 6.4 -> 66.3 | 10.9 -> 68.3 |
| MLP | 2.4 -> 54.6 | 5.1 -> 58.0 | 9.7 -> 60.8 |
| LogReg | 1.9 -> 46.4 | 3.6 -> 48.3 | 10.7 -> 53.6 |
| Tilt rule | 0.6 -> 31.4 | 3.6 -> 39.5 | 5.8 -> 43.5 |

## Reading
1. At equal false-alarm rates LSTM and TCN warn about 10 to 20 points more
   often than the tilt rule and LogReg.
2. LSTM and TCN are about equal. TCN warns slightly more but also alarms
   more faulty robots that never fall. Differences are 1 to 2 SD over 5 seeds.
   Do not claim that LSTM beats TCN on the alarm.
3. LogReg looked decent in the main table only because it alarmed 17 % of
   healthy robots.

## Limits
- Post hoc and exploratory. The test set was already used for other results;
  thresholds were set on validation only.
- Real healthy-alarm rates on test differ a little from the targets.
- The tilt rule did not reach the 5 % and 10 % budgets on test.
- SD is over 5 training seeds (tilt rule has no seeds).
- Simulation only.
