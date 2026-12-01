# Effort

Two kinds of numbers are kept apart on purpose. Machine time was measured from the training folders. Human time is an estimate and was not logged.

## Measured: policy training (GPU wall-clock hours)
Method: for each run folder in `unitree_go2_final`, the time from the first file to the last file. This is accurate to a few minutes per run. Runs that were stopped early are included.

| Group | Runs | Hours |
|---|---|---|
| Walking-policy training, 24-28 Oct | 7 | 66.8 |
| Walking-policy training, 12 Nov | 3 | 10.7 |
| Safe policies, versions 1-3 (27-28 Nov) | 4 (one more was stopped at once) | 8.3 |
| Safe policies, version 4 (28-29 Nov) | 8 | 14.0 |
| **Total** | **22** | **about 99.9** |

The walking policy used for the data in this project is `2026-10-25_10-00-28` (checkpoint `model_15998`). That one run took 5.0 hours. The other runs are the search around it and the safe-policy versions. The time spent before checkpoint 10999 was not separately measured.

All runs were trained by the authors on one laptop GPU.

## Measured: data and predictor runs
- Isaac Sim episodes: 16,128 for training and validation, 2,816 for the locked test set.
- MuJoCo episodes: 2,880 in the main set, and about 5,500 test episodes for the policy-switch results.
- 163 predictor training runs took about 6.7 GPU hours in total.
- The 5 plain-classifier runs took about 2 minutes each, on the GPU.
- Evaluations, the matched false-alarm job and video rendering were not timed, so they are not counted here.

## Estimated: human time (not logged)
- Muche: about 80 hours (own estimate).
- Rakan: about 40 hours (his own estimate, covers both repositories).
- These cover reading, coding, debugging, running and checking experiments, and writing. They were not measured, and they are not added to the GPU hours above.

## Limits
Folder times are not exact. A run that was paused, or a folder touched later, can be off by a few minutes. Simulation only. No real-robot time is included.
