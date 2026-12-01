# Plan: baselines compared at one matched false-alarm rate (written 1 Dec 2026, BEFORE the script was run)

**Question.** In the main table every model uses its own CAUTION threshold (max F1 on validation), so the models raise
different numbers of false alarms (healthy runs alarmed: TCN 4.3 %, LSTM 10.0 %, logistic regression 17.3 %). Which
model warns most falls, and how early, when all of them are allowed the same false-alarm rate?

**Status: post hoc.** A new analysis on the locked test set, added after the test numbers were known. No model is
retrained and no choice is made on the test set. Everything here is exploratory; there are no p-values.

**Models.** The five groups of the main table, five seeds each (`SETS["main"]` in `train/stats.py`): LSTM (lstm33),
logistic regression, MLP, TCN, tilt rule. Same runs, same weights, same inputs as the main table.

**Alarm.** The CAUTION level only (chance of a fall within 3 s), with the unchanged rule: on after 5 steps (0.1 s)
above the threshold, off below 0.7 x threshold (`evaluate.hysteresis_alarm`), scored at every 20 ms step as in the main
table. The script prints each model's own-threshold result next to the main table as a check; it must reproduce it.

**Matching rule (validation only).** Targets: **2 %, 5 % and 10 %** of healthy validation runs with any CAUTION alarm.
For every model and seed, the threshold is the lowest value on the grid 0.05 to 0.95 (step 0.01) whose validation
healthy-alarm rate is at or below the target. If none reaches the target, 0.95 is used and this is reported.
The same threshold is then applied unchanged to the locked test set.

**Reported on the locked test set** (mean and SD over the five seeds, per model and target): healthy runs alarmed (it
will not equal the target exactly), falls warned, falls warned at least 1 s ahead, median warning time, faulty
survivors alarmed, false alarms per healthy hour.

**Expectation (not a promise).** LSTM and TCN stay close. The MLP and the tilt rule warn fewer falls at the strictest
target. If a simpler model matches the LSTM at equal false-alarm rate, the paper says so.

**Limits.** Three targets, one threshold rule; healthy runs are the only cost constrained (faulty survivors are
reported, not constrained); simulation only; validation and test rates differ for each seed.

## Amendment (1 Dec 2026, after a first attempt, before the final run)
A first attempt scored the cached test predictions at every 0.1 s (one row = the 5-step hold). Its own-threshold check did
NOT reproduce the main table (healthy runs alarmed, mine vs main: LSTM 15.0 vs 10.0, TCN 9.9 vs 4.3, MLP 11.1 vs 4.5,
logistic regression 22.2 vs 17.3, tilt rule 50.4 vs 9.7), because a single noisy sample can raise an alarm at that
resolution, which hurts noisy models most. That attempt is discarded and not used. Changed: scoring at every 20 ms with a
hold of 5 steps, exactly as the main table. Unchanged: models, seeds, targets (2, 5, 10 %), matching rule, reported
numbers. Preliminary direction of the discarded attempt (not a result): LSTM and TCN close, MLP behind, tilt rule and
logistic regression far behind in warning time.
