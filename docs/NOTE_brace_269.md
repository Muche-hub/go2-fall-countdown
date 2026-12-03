# Bracing at CAUTION: 269 falls, not 279

In the reflex test, BRACE at CAUTION is scored on 269 falls and every other reflex on 279
(`paper/numbers/reflex/reflex_lstm21_summary.txt`, line 10). The scoring pairs each fall only with a saved row for that
reflex (`mujoco/reflex_test.py`, line 100).

Muche's explanation (2 Dec 2026): a reflex row is only saved if the run passes the recorder's validity rule. For all 10
fallers without a BRACE @ caution row, the first CAUTION came at 2.8-4.7 s, before or right at the fault start
(4-6 s), so the braced robot most likely fell before the fault began and the run was skipped. The saved rows have no
fault-start column, so this is likely, not proven run by run. The per-run records it rests on
(`results/reflex/reflex_lstm21_rows.csv`) are in the repository since 3 Dec: `scripts/checks/recount_reflex.py` lists
the ten falls, with their first CAUTION at 2.84 to 4.70 s.

Where the rule is: `mujoco/record_mujoco.py`, line 221, skips a run whose record is shorter than 150 steps (3 s) or
whose fault starts in the last 25 steps (0.5 s) of the record, which ends 51 steps after a fall (line 215);
`mujoco/reflex_test.py`, line 304, saves a row only for a run that was not skipped.

Counting the 10 as not prevented, bracing at CAUTION prevented 62 of 279 falls (22.2 %) instead of 62 of 269 (23.0 %).
