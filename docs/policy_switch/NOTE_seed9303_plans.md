# Note: two written plans named seed 9303 (added 1 Dec 2026)

- `isaac/safe_policy/PREREG_study2_safe_policy_v4.md` (Study 2: v4 safe policy and hold test, final seed 9303) was
  **never run**. It was replaced, before seed 9303 was used, by `prereg/PREREG_final_9303.md` (29 Nov 2026), which
  tests the latched design ("Ours, never walks again") with the v3 safe policy.
- Seed 9303 was run once, under PREREG_final_9303.md only.
- The v4 safe policy was not used in any final test; v3 (`policy_safe_final_model17750.npz`) is the safe policy.
- Fall rule (both simulators): roll or pitch > 46 deg, or trunk on the ground; on stairs tiles only the tilt counts
  (`isaac/record_countdown.py` line 249, `mujoco/record_mujoco.py`).

# Note: scenario_study.py hash (added 1 Dec 2026)

`sha256sum -c results/PREREG_scenarios.sha256` fails for `mujoco/scenario_study.py`. Reason, from the file times:
- 29 Nov 20:19 the scenario plan froze scenario_study.py (sha256 33fae84b...).
- 29 Nov 22:15 the calibration (seed 9404, perfect-warning runs only) finished with that frozen version.
- 29 Nov 22:24:12 the script was edited: it added the SLOW-WALK-3 condition and its two secondary tests (both
  listed in the plan), and grid options (--faults, --levels, --terrains, --tag) whose defaults keep the grid unchanged.
  The primary test (RETURN-3 = "Ours" vs stop + brace) and all other conditions are unchanged.
- 29 Nov 22:24:21 the new version was hashed in PREREG_night.sha256 (sha256 c855d61b..., also in the map, map2 and
  cautious hash files).
- The seed 9304 test ran after that (rows file finished 30 Nov 02:20) with the new, re-frozen version.
The plan says SLOW-WALK-3 was added "before the calibration results (22:00)"; the code for it was written 9 minutes
after the calibration finished. The calibration contains no SLOW-WALK-3 runs and only chooses the cells.

# Note: model files
`mujoco/predictors/lstm21.npz` is identical to `models/lstm21.npz` (sha256 164fbb15...). The walking policy
`mujoco/policy_15998.npz` and the safe policy `mujoco/policy_safe_final_model17750.npz` are force-added (*.npz is ignored).
