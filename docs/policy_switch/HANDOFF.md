> **Updated 1 Dec after review: see REVIEW_RESPONSE.md (tables and figure labels revised).**

# Handoff: Go2 fall prediction → policy switch study (work done 29 Nov – 1 Dec 2026)

Written for the Claude session that merges this work into the paper draft. Everything here is simulation (MuJoCo);
the predictor (LSTM `lstm21`) and both policies were trained in Isaac and are used unchanged.
Paper: IEEE conference format, due **Friday 4 Dec 2026**. The user will cut the former reflex section from the draft
and keep only no system / our design / references.

---

## 1. The design ("ours")

| Event | Action |
|---|---|
| **Caution alarm** (predicted chance of a fall within 3 s above threshold) | blend to the **safe policy** (`policy_safe_final_model17750.npz`, v3); walking command zeroed → robot **stands still** |
| **Imminent alarm** (chance within 1 s above threshold) | blend in a fixed **crouch pose** (hips ±0.15, thighs +0.40, calves −0.55 rad from default) |
| Alarm off for **3 s** (`off_hold=150` steps of 20 ms) | blend back to the walking policy over **2 s** (`ramp_out=100`) → "RETURN-3" |

- Names for the paper: **"Ours"** = RETURN-3 (walks again). **"Ours, never walks again"** = same but latched (`off_hold=10^8`); in code `CR_NAMES["crouch"]` = "v3 SAFE LATCH + CROUCH @ imminent". "Perfect warning 1 s before" = `ORS` (safe policy switched on 1.0 s before the no-system fall time, held). "Best case" = safe policy switched on at the **fault onset**, held (`BEST`).
- Reflex machinery is unchanged from `reflex_test_safe.py` (MIN_ON 50, RAMP_IN 5 steps, re-arms when the alarm rises again). New classes subclass it (`Reflex2` → `Reflex3` → `Cautious` / `Confirm`).
- Safe policy note: in MuJoCo it barely moves (≈0.01–0.03 m/s) whatever the speed cap, so "slow" = "stand".

## 2. Studies run this session (all paired: same robot/terrain/fault/noise per episode; determinism check IDENTICAL each time)

| Study | Script | Seed / n | What | Headline |
|---|---|---|---|---|
| **Main test (final, pre-declared)** | `reflex_test_study2.py --variants final --ep_s 40 --final` | 9303 / 300 | mixed recipe faults that never go away, 6 terrains | ours-never-walks-again prevents **46.4% [38.3,54.7]** of 138 falls; caused 6.8%; net +53 (p=3e-10); vs stop+brace 48 vs 5 (p=7e-10) |
| Scenario calibration | `scenario_study.py --variants scen_calib` | 9404 / 320 | single faults × 3 strengths × 4 terrains, oracle only | only **motor delay** cells qualified (5 cells) |
| **Scenario test (pre-declared)** | `scenario_study.py --variants scen_test --final` | 9304 / 400 (360 + 40 healthy) | temporary 4-s delay bursts in the 5 cells | ours: falls 340→**32**, prevented **91%**, success **90%** [87,93] (terrain-corrected), tip-overs 177→3, healthy 0 falls; primary vs stop+brace 111 vs 12, p=3e-21 |
| Warning lead (exploratory) | `extra_runs.py --variants leads` | 9407 / 200 | perfect warning 0.5/1/2/3 s | 33/42/49/47%; ours 55% (51% full-length) |
| Weak pushes calib (expl.) | `scenario_study.py … --tag pushlow` | 9406 / 140 | push 0.15–0.35 | no cell qualified |
| Switch delay (expl.) | `extra_runs.py --variants latency` | 9408 / 200 | +0/100/200/500 ms | 52/51/46/43% |
| Map v1 (expl.) | `map_study.py` | 9409 / 1140 | 5 faults × 3 strengths × 3 durations × 6 terrains | P region: best 92%, ours 75% prevented; pushes ≥1 s unpreventable by stopping |
| Cautious return (expl.) | `cautious_study.py --variant map / final` | re-runs of 9409 / 9303 | slow test walk after release; give up after 3 alarms in a row | 10-s faults 69→77/100 prevented; lasting faults 25.4% vs latch 46.4% (does **not** solve them) |
| **Map v2 + crouch fix (expl.)** | `map2_study.py` | 9411 / 1290 | push 70–280 N × 0.2/0.5/1 s; load 6–22 kg, delay 55–130 ms, weak motor 30–0 % × 2/5/10 s; 6 terrains | falls 573→**397 (−31%)**, tip-overs 348→**145 (−58%)**; healthy 0 falls; crouch fix rejected by pre-declared rule |

Seeds used/seen: 9301, 9302, 9303, 9304, 9306 (unused), 9401–9412. Don't reuse them for new confirmatory tests.

## 3. Key numbers for the paper (already in `tables_ours.tex`)

- **Main test** (300 robots, 138 falls): ours-never-walks-again 46.4% prevented, tip-overs 82→26, speed lost 0.097 m/s (robots' speed 0.29); ours (walks again) 20.3% [14.4,27.8], caused 8.6%, p=0.04 vs none; perfect warning 40.6%. Alarm lead: 110/138 falls warned ≥1 s, 20 at 0.5–1 s, 4 at 0.2–0.5 s, 4 <0.2 s.
- **Motor-delay scenarios**: see row above. Success under the three speed references: own 83% / median 77% / factor 90% (primary holds under all: p ≤ 2e-18).
- **Map v2 by region** (per-terrain boxes): preventable 89 boxes: falls 279→88, tip-overs 159→19, walked on 238/357, best case 92%; not preventable 67 boxes: 257→227, tip-overs 163→110 (crouch softens ~1/3); robot copes 150 boxes: 37→82 (mostly soft sit-downs after short pushes), tip-overs 26→16.
  Preventable boxes per terrain: delay 7–9 (no red: simulator max delay 130 ms), load 2–5, weak motor 0–4, push 1–2.
- **Fall type**: with the crouch, tip-overs turn into sit-downs (main test: tilt 46→22, contact 28→52 among falls in both runs). The fall rule counts trunk contact as a fall, except on stairs (tilt only) → crouch numbers are conservative.
- **Impact proxy**: peak |acc| of falls in both runs, median −2.4 g (main) / −3.0 g (scenarios); downward speed unchanged.
- **Harm/benefit (main test, never-walks-again)**: 64 prevented, 11 caused, 7 made >2 s earlier; spread over all terrains; weakest on flat (6 vs 4).
- **Terrain** (main test, oracle-preventable share vs real walking speed): uphill 0.18 m/s 63%, stairs up 48%, rough 57%, flat 0.29 m/s 23%, stairs down 33%, downhill 0.43 m/s 17% — faster walking → less preventable; fault strength/mix did not explain it (likely explanation, not tested).

## 4. Method decisions that must be stated in the paper

1. **Pre-declared**: final main test (`PREREG_final_9303.md`), scenario study (`PREREG_scenarios.md`, incl. SLOW-WALK-3 added before calibration results), map v1, cautious return, map v2 + crouch-fix rule. All other runs are exploratory.
2. **Success measure changed after seeing data**: the pre-declared reference (robot's own speed 2–5 s before the fault) failed robots *without* the system on stairs down (4/131) and downhill (45/90). Recommended: same episode without the system if it did not fall, else own speed × terrain speed factor (from map v1 non-fallers: flat 0.98, rough 1.00, uphill 1.45, downhill 0.80, stairs up 1.29, stairs down 0.47). Report all three (`rescore_success.py`).
3. **"Preventable"** = preventable by THIS safe policy (stand still). Main test used a 1-s-before perfect warning (not a ceiling: the real alarm often rings earlier, and ours reached 114% of it); the maps used the switch at fault onset.
4. **Crouch fix** (crouch only if imminent lasts 0.2 s): fewer sit-downs in robot-copes boxes (82→59) but tip-overs in not-preventable boxes 110→158 (+44% > 10% allowed) → current design kept.
5. Slippery ground is in map v1 only (robot copes almost everywhere, even friction 0.01); map v2 leaves it out.
6. "Left the tile" robots (26 m tile) have unknown outcome in 40-s runs; tables report prevented incl. and excl. them (e.g. 46.4% vs 43.5% full length).

## 5. Limitations / open problems (honest list)

- Simulation only; no real-robot test. The switch must happen within ~100 ms (latency study).
- **Short vs lasting faults**: while standing, the predictor cannot see the fault, so the robot cannot know when it is safe to walk again (ours 20% vs latched 46% on lasting faults; cautious return only 25%). Future work: fault diagnosis while standing.
- Crouch is a fixed hand-made pose; it reacts to brief imminent alarms after short pushes (unnecessary sit-downs). Future: trigger using tilt rate.
- Short strong pushes: an instant switch saves most (best case), but the alarm comes ~0.15–0.2 s after the push → too late. Long pushes need stepping, not stopping.
- About 4 robots per map box (patterns, not exact rates); exploratory runs single-seed.
- Impact numbers are 50-Hz simulation proxies.

## 6. Files

**In this bundle**
- `code/mujoco/`: all new scripts (see list below); `code/tests/`: unit tests (71 tests pass, together with the older test_reflex_safe.py on the laptop; run with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_*.py`; the repo's fastapi tests are unrelated and fail to import).
- `prereg/`: all pre-declarations.
- `paper/compact/`: **use these**: `tables_ours.tex` (3 tables), `figs/fig_system`, `fig_ours_results` (4 panels), `fig_ours_timing` (3 panels), optional `fig_terrain_speed`; `make_paper_figs2.py`/`3.py` regenerate them (numbers are embedded with their source run).
- `paper/full/`: the longer set incl. former reflexes (`tables.tex`, 9 figures) — reference only.

**On the user's laptop (`~/go2_fall_countdown/`) — not in this bundle**
- Rows files: `results/reflex/reflexstudy2_lstm21_seed9303_final_40s_rows.csv`, `scenario_lstm21_seed9304_scen_test_30s_rows.csv`, `map_lstm21_seed9409_n1140_30s_rows.csv`, `map2_lstm21_seed9411_n1290_rows.csv`, `cautious_map_seed9409_rows.csv`, `cautious_final_seed9303_rows.csv`, leads/latency rows.
- **The preventability map figure (green/red/grey boxes)**: `results/figures/map2_design.png/.pdf` (main paper map, current design), `map2_fix.*`, per-terrain `map2_design_<terrain>.*`; first map: `map_simple*`, `map_pooled`, `map_full`. These are generated from the rows files by `map2_study.py --summary_only` / `make_map_figure3.py`.
- Videos (side by side, alarm graph): `demo/design/*.mp4` (`design_video.py`).
- Logs: `~/night/*.txt`.

**Scripts (new this session; none of the older scripts were modified except `reflex_test_study2.py` earlier in this session)**
`scenario_study.py`, `record_mujoco_scen.py` (recorder copy with a default-off scenario hook; identical episodes when SCEN is empty), `extra_runs.py` (leads/latency variants via monkeypatch), `map_study.py`, `map2_study.py`, `cautious_study.py`, `rescore_success.py`, `make_map_figure.py` / `2` / `3`, `design_video.py`, `analyze_terrain_prev.py`, run scripts `night_runs.sh`, `map_run.sh`, `map2_run.sh`, `cautious_run.sh`.
SHA-256 of the frozen versions match the laptop (e.g. `map2_study.py 8f3c67a2…`, `reflex_test_study2.py c4cbc518…`, `reflex_test_safe.py 3cc18711…`); hash files are in `results/PREREG_*.sha256` on the laptop.

## 7. What to check / possible fixes before submission

- Make sure the paper's method section defines the design exactly as in §1 and uses the names "Ours" / "Ours, never walks again".
- Decide whether to keep the single stop-and-brace comparison line in Table I's footnote (recommended: reviewers ask "better than what?").
- Map figure caption must say "falls" includes soft sit-downs and "hard" = tip-overs; explain the robot-copes cost.
- Cosmetic: some printed reading guides say "20-s end" in 40-s runs; Wilson CI prints "-0" for zero counts. Not in the paper tables.
- If space allows: one filmstrip still from `demo/design/scenario_ep0001_flat_delay.mp4`.
