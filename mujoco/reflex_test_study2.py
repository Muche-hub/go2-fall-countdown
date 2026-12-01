"""reflex_test_study2.py - STUDY 2: cause-matched safe policy (v4) vs the first safe policy (v3), plus cheap switch variants.
(MuJoCo, paired episodes)

NEW FILE.  reflex_test_safe.py (Study 1) and everything else stay unchanged: this script imports it and re-uses its
simulation, alarm, switch state machine, determinism check and summary tables.  It adds:
  * a safe policy PER CONDITION (v3 and v4 side by side in the same paired episodes),
  * three new switch variants that need no training:
        SLOW @ caution          safe policy at 0.2 m/s from the caution alarm, never stands still
        ALWAYS-SAFE             the safe policy runs the whole episode, no alarm, normal command  (do we need a switch at all?)
        ALWAYS-SLOW             the safe policy the whole episode with the command capped at 0.2 m/s (speed cost of "just be careful")
        TERRAIN-AWARE           on stairs use the hand-made COMBO, elsewhere SAFE-COMBO
  * the fault settings of every episode in the rows file (push force, friction, weak joint, delay, payload, base friction),
    and the physical-feasibility classes of PREREG_study2_safe_policy_v4.md section 5, computed from the settings only,
  * the Study 2 tests, the per-cause / per-terrain / per-class tables and the warning-lead-time table.

    python3 mujoco/reflex_test_study2.py --n 150 --rec_seed 9402                      (DEV, v3 only until policy_safe_v4.npz exists)
    python3 mujoco/reflex_test_study2.py --n 600 --rec_seed 9303 --final              (FINAL, once; refuses to overwrite)
    python3 mujoco/reflex_test_study2.py --rec_seed 9402 --summary_only               (tables again from the saved rows)

SEEDS  9301, 9302 (Study 0/1 final), 9401 (Study 1 dev) are refused.  Dev: 9402.  Final: 9303, needs --final, refuses to
overwrite an existing rows file (--force overrides, but then the run is no longer "once").

PRIMARY (Study 2, fixed in PREREG_study2_safe_policy_v4.md):
  A  v4 SAFE-COMBO vs v3 SAFE-COMBO, among the falls without a reflex (McNemar exact)
  B  v4 SAFE-COMBO vs no reflex, all episodes (falls prevented vs falls caused, McNemar exact)
  everything else is exploratory.
"""
import argparse
import csv
import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import reflex_test_safe as R  # noqa: E402

ROOT = os.path.dirname(HERE)
SEEN = {9301, 9302, 9401}
FINAL_SEED = 9303
COMBO_CH = {"slow": "caution", "safe": "imminent"}
HAND_CH = {"stop": "caution", "brace": "imminent"}
P3 = "v3 SAFE-COMBO slow@caution+stand@imminent"
P4 = "v4 SAFE-COMBO slow@caution+stand@imminent"
G = 9.81
FAULT_COLS = ["push_peak_N", "push_dur_s", "slip_mu", "weak_joint", "weak_scale", "delay_ms", "payload_kg", "mu0", "kg0"]


# ======================================================================= pure logic (no MuJoCo needed)
class Reflex2(R.Reflex):
    """Reflex + two extras:  level 'always' = the channel is on from the first step and never released;
    kind 'pol' = swap to the safe policy WITHOUT touching the walking command (chans {'safe': 'never', 'pol': 'always'})."""

    def __init__(self, sim, chans, lat, oracle_step, cthr):
        chans = dict(chans)
        self.pol_always = chans.pop("pol", None) == "always"
        super().__init__(sim, chans, lat, oracle_step, cthr)
        if self.pol_always:
            self.n_trig, self.trig_k = 1, 0

    def update(self, k, on, rose, c3):
        for c in self.ch.values():
            if c["level"] == "always":
                if not c["active"]:
                    c.update(active=True, pending=None, off_since=None)
                    self.n_trig += 1
                    self.trig_k = k if self.trig_k is None else self.trig_k
                c["since"] = k                                  # never reaches MIN_ON -> never released
        super().update(k, on, rose, c3)
        if self.pol_always:
            self.w_safe = 1.0
            self.n_active += 1


LATCH = 10 ** 8                                     # off_hold so long that the safe mode is never released
L_STAND = "v3 SAFE @ caution LATCH (never released)"          # safe policy, stand still from the caution alarm on
L_COMBO = "v3 SAFE-COMBO LATCH (never released)"              # safe policy, slow at caution, stand at imminent, latched
L_STOP = "STOP @ caution LATCH (walking policy, never released)"   # same as L_STAND but WITHOUT the safe policy
SLOW_CAPS = (0.2, 0.3, 0.4)


def slow_latch_name(v):
    return f"v3 SLOW LATCH {v:.1f} m/s (never stands, never released)"


def always_slow_name(v):
    return "v3 ALWAYS-SLOW (safe policy, 0.2 m/s cap)" if abs(v - 0.2) < 1e-9 else f"v3 ALWAYS-SLOW (safe policy, {v:.1f} m/s cap)"


RELEASE_S = (1, 5, 10, 20, 30, 60)                   # seconds the safe mode stays on after the alarm went off (1 s = Study 1)
ORS = "v3 ORACLE SAFE 1.0 s before"
ORT = "ORACLE STOP  1.0 s before"

# ---- impact reduction: lowering postures, blended in at the IMMINENT alarm on top of the latched safe mode ----------
# offsets from the standing pose, joint order = 4 hips, 4 thighs, 4 calves (as in go2_mj.DEFAULT).  "brace" is the
# first test's mild posture (unchanged); "crouch" and "deep" bend thighs and knees more = lower body, shorter drop.
POSE_OFFS = {
    "brace":  [0.15, -0.15, 0.15, -0.15] + [0.15] * 4 + [-0.25] * 4,
    "crouch": [0.15, -0.15, 0.15, -0.15] + [0.40] * 4 + [-0.55] * 4,
    "deep":   [0.15, -0.15, 0.15, -0.15] + [0.60] * 4 + [-0.80] * 4,
}
CR_NAMES = {"brace": "v3 SAFE LATCH + BRACE (mild) @ imminent",
            "crouch": "v3 SAFE LATCH + CROUCH @ imminent",
            "deep": "v3 SAFE LATCH + DEEP CROUCH @ imminent"}
OR_DEEP = "ORACLE DEEP CROUCH 1.0 s before (no safe policy)"
FAULTS = ["push", "slip", "weak_motor", "delay", "payload"]          # same order as record_mujoco.SINGLE
S_COLS = [f"s_{c}" for c in FAULTS]                                  # strength of each injected fault, 0 = mild ... 1 = strongest
BANDS = ((0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0001))


def rule_tag(rule, vmax):
    return f"SLOW {vmax:.1f} m/s" if rule == "slow" else "STAND"


def release_name(tag, n):
    return f"v3 {tag} LATCH" if n == "LATCH" else f"v3 {tag} release {n} s after alarm off"


def build_conds(have_v4, variant="main", rule="slow", vmax=0.2):
    if variant == "calib":
        # calibration: only the perfect-warning runs.  They show what the safe policy CAN recover from, per fault strength.
        return [dict(name=ORT, chans={"stop": "oracle"}, lead=50, lat=0),
                dict(name=ORS, chans={"safe": "oracle"}, lead=50, pol="v3", lat=0)]
    if variant == "final":
        # THE FINAL RUN (seed 9303, once).  Design fixed in PREREG_final_9303.md:  latch the safe mode at the caution
        # alarm, lower the body (medium crouch) at the imminent alarm.  Everything else is a comparison.
        C = [dict(name=R.REF_COMBO, chans=dict(HAND_CH)),
             dict(name="LIMIT risk speed governor", chans={"limit": "always"}),
             dict(name=P3, chans=dict(COMBO_CH), pol="v3"),
             dict(name=always_slow_name(0.2), chans={"slow": "always"}, pol="v3", vmax=0.2),
             dict(name=release_name(rule_tag("slow", 0.2), 20), chans={"slow": "caution"}, pol="v3",
                  off_hold=int(round(20 * 50)), vmax=0.2),
             dict(name=L_STAND, chans={"safe": "caution"}, pol="v3", off_hold=LATCH),
             dict(name=CR_NAMES["crouch"], chans={"safe": "caution", "brace": "imminent"}, pol="v3",
                  off_hold=LATCH, pose="crouch"),
             dict(name=ORS, chans={"safe": "oracle"}, lead=50, pol="v3")]
        for c in C:
            c.setdefault("lat", 0)
        return C
    if variant == "crouch":
        # triage by time: caution -> latched safe mode (try to PREVENT), imminent -> lower the body (REDUCE the impact).
        C = [dict(name=R.REF_COMBO, chans=dict(HAND_CH)),
             dict(name=L_STAND, chans={"safe": "caution"}, pol="v3", off_hold=LATCH)]
        C += [dict(name=CR_NAMES[k], chans={"safe": "caution", "brace": "imminent"}, pol="v3", off_hold=LATCH, pose=k)
              for k in ("brace", "crouch", "deep")]
        C += [dict(name=OR_DEEP, chans={"brace": "oracle"}, lead=50, pose="deep"),
              dict(name=ORS, chans={"safe": "oracle"}, lead=50, pol="v3")]
        for c in C:
            c.setdefault("lat", 0)
        return C
    if variant == "release":
        # when may the robot go back to normal walking?  base rule = safe policy from the CAUTION alarm, released N s
        # after the alarm went off (N = 1 is the Study 1 release time), or never (LATCH).
        tag = rule_tag(rule, vmax)
        ch = {"slow": "caution"} if rule == "slow" else {"safe": "caution"}
        C = [dict(name=R.REF_COMBO, chans=dict(HAND_CH)),
             dict(name=ORT, chans={"stop": "oracle"}, lead=50),
             dict(name=P3, chans=dict(COMBO_CH), pol="v3")]
        C += [dict(name=release_name(tag, n), chans=dict(ch), pol="v3", off_hold=int(round(n * 50)), vmax=vmax)
              for n in RELEASE_S]
        C += [dict(name=release_name(tag, "LATCH"), chans=dict(ch), pol="v3", off_hold=LATCH, vmax=vmax)]
        if rule == "slow":
            C += [dict(name=always_slow_name(vmax), chans={"slow": "always"}, pol="v3", vmax=vmax)]
        C += [dict(name=ORS, chans={"safe": "oracle"}, lead=50, pol="v3")]
        for c in C:
            c.setdefault("lat", 0)
        return C
    if variant in ("curve", "long"):
        # curve: how much speed does each safe-mode rule cost, for how many falls prevented?  (v3 only, no training)
        #   * the predictor-triggered latched rules at three speed caps, against "always slow" at the SAME caps
        #   * STOP LATCH = latched stand-still with the WALKING policy -> is the safe policy needed once we latch?
        # long: the latched rules again, in longer episodes (--ep_s 40): prevented, or only pushed past the 20-s end?
        C = [dict(name=R.REF_COMBO, chans=dict(HAND_CH)),
             dict(name="ORACLE STOP  1.0 s before", chans={"stop": "oracle"}, lead=50),
             dict(name=P3, chans=dict(COMBO_CH), pol="v3"),
             dict(name=L_STOP, chans={"stop": "caution"}, off_hold=LATCH),
             dict(name=L_STAND, chans={"safe": "caution"}, pol="v3", off_hold=LATCH),
             dict(name=L_COMBO, chans=dict(COMBO_CH), pol="v3", off_hold=LATCH)]
        caps = SLOW_CAPS if variant == "curve" else (0.2,)
        C += [dict(name=slow_latch_name(v), chans={"slow": "caution"}, pol="v3", off_hold=LATCH, vmax=v) for v in caps]
        C += [dict(name=always_slow_name(v), chans={"slow": "always"}, pol="v3", vmax=v) for v in caps]
        C += [dict(name="v3 ORACLE SAFE 1.0 s before", chans={"safe": "oracle"}, lead=50, pol="v3")]
        if variant == "curve":
            C.insert(1, dict(name="COMBO LATCH (walking policy, never released)", chans=dict(HAND_CH), off_hold=LATCH))
        for c in C:
            c.setdefault("lat", 0)
        return C
    if variant == "hold":      # does keeping the safe mode on longer help?  (the faults stay, the oracle never lets go)
        C = [dict(name=R.REF_COMBO, chans=dict(HAND_CH)),
             dict(name="ORACLE STOP  1.0 s before", chans={"stop": "oracle"}, lead=50),
             dict(name=P3, chans=dict(COMBO_CH), pol="v3"),
             dict(name="v3 SAFE-COMBO hold 5 s after alarm off", chans=dict(COMBO_CH), pol="v3", off_hold=250),
             dict(name="v3 SAFE-COMBO hold 10 s after alarm off", chans=dict(COMBO_CH), pol="v3", off_hold=500),
             dict(name="v3 SAFE-COMBO LATCH (never released)", chans=dict(COMBO_CH), pol="v3", off_hold=10 ** 8),
             dict(name="v3 SAFE @ caution LATCH (never released)", chans={"safe": "caution"}, pol="v3", off_hold=10 ** 8),
             dict(name="v3 ORACLE SAFE 1.0 s before", chans={"safe": "oracle"}, lead=50, pol="v3")]
        for c in C:
            c.setdefault("lat", 0)
        return C
    C = [dict(name=R.REF_STOP, chans={"stop": "caution"}),
         dict(name=R.REF_COMBO, chans=dict(HAND_CH)),
         dict(name="ORACLE STOP  1.0 s before", chans={"stop": "oracle"}, lead=50)]
    for tag in ("v3", "v4"):
        if tag == "v4" and not have_v4:
            continue
        C += [dict(name=f"{tag} SAFE-COMBO slow@caution+stand@imminent", chans=dict(COMBO_CH), pol=tag),
              dict(name=f"{tag} SLOW @ caution (never stands)", chans={"slow": "caution"}, pol=tag),
              dict(name=f"{tag} SAFE @ caution", chans={"safe": "caution"}, pol=tag),
              dict(name=f"{tag} ALWAYS-SAFE (normal command)", chans={"safe": "never", "pol": "always"}, pol=tag),
              dict(name=f"{tag} TERRAIN-AWARE (stairs: COMBO, else SAFE-COMBO)", chans=dict(COMBO_CH),
                   stairs_chans=dict(HAND_CH), pol=tag),
              dict(name=f"{tag} ORACLE SAFE 1.0 s before", chans={"safe": "oracle"}, lead=50, pol=tag)]
        if tag == "v3":
            C.append(dict(name="v3 ALWAYS-SLOW (safe policy, 0.2 m/s cap)", chans={"slow": "always"}, pol="v3"))
    for c in C:
        c.setdefault("lat", 0)
    return C


def primary_for(variant, have_v4):
    """the pre-declared primary condition of a run: the final design in the final run, else Study 2's v3/v4."""
    if variant == "final":
        return CR_NAMES["crouch"]
    return P4 if have_v4 else P3


def chans_for(cond, terrain):
    return cond["stairs_chans"] if "stairs_chans" in cond and terrain.startswith("stairs") else cond["chans"]


def feasibility(terrain, f, robot_kg):
    """class from the injected settings ONLY (never from the outcome).  f: dict with push_peak_N, push_dur_s, slip_mu,
    mu0, kg0, payload_kg (numbers or None).  Returns '' (feasible) or the reason it is beyond physical limits."""
    num = lambda k: (None if f.get(k) in (None, "", "nan") else float(f[k]))
    why = []
    peak, dur = num("push_peak_N"), num("push_dur_s")
    if peak is not None and dur is not None and dur >= 0.5:
        mu0 = num("mu0") or 1.0
        grip = mu0 * (robot_kg + (num("kg0") or 0.0) + (num("payload_kg") or 0.0)) * G
        if peak > grip:
            why.append("push beyond grip")
    mu = num("slip_mu")
    if mu is not None and terrain in ("slope_up", "slope_down") and mu < 0.25:
        why.append("ice on slope")
    return "+".join(why)


def lead_bin(lead):
    """lead = seconds between the first caution alarm and the fall (None = no alarm before the fall)."""
    if lead is None or lead < 0.2:
        return "none/<0.2 s"
    if lead < 0.5:
        return "0.2-0.5 s"
    if lead < 1.0:
        return "0.5-1 s"
    return ">=1 s"


def mcnemar_pair(by, a, b, none="none"):
    """among falls without a reflex: episodes saved only by a / only by b, exact p."""
    only_a = only_b = 0
    for e, d in by.items():
        if none in d and int(d[none]["fell"]) == 1 and a in d and b in d:
            fa, fb = int(d[a]["fell"]), int(d[b]["fell"])
            only_a += int(fa == 0 and fb == 1)
            only_b += int(fb == 0 and fa == 1)
    return only_a, only_b, R.mcnemar_exact(only_a, only_b)


# ======================================================================= simulation (needs MuJoCo)
POLS = {}
LAST = {}
DEF_OFF_HOLD = R.OFF_HOLD
DEF_SLOW_V = R.SLOW_V
CONDS2 = []


def impact_metrics(t, base_lin_vel, proj_grav, acc, fall_time, win_before=0.2):
    """IMPACT PROXIES of a fall, from the recorded IMU / velocity (50 Hz).  Both are simulation proxies, not contact forces:
      imp_down_mps  peak speed along gravity (= downward speed, m/s) from 0.2 s before the fall rule fired until the end
                    of the recorded second after it;
      imp_acc_g     peak |accelerometer| (specific force) in the same window, in g.  Standing still = 1.0 g.
    Returns {} when there was no fall."""
    if fall_time is None or not np.isfinite(float(fall_time)):
        return {}
    t = np.asarray(t, float)
    m = t >= float(fall_time) - win_before
    if not m.any():
        return {}
    down = np.sum(np.asarray(base_lin_vel, float) * np.asarray(proj_grav, float), axis=1)
    g_acc = np.linalg.norm(np.asarray(acc, float), axis=1) / G
    return {"imp_down_mps": float(np.max(down[m])), "imp_acc_g": float(np.max(g_acc[m]))}


def _wrap_run_episode():
    orig = R.rm.run_episode

    def wrapped(item):
        LAST["imp"] = {}
        kind, row = orig(item)
        if kind == "ok":
            try:
                z = np.load(os.path.join(R.rm.A.out, row["file"]), allow_pickle=True)
                p = json.loads(str(z["params_json"]))
                row = dict(row, mu0=p["mild"]["mu"], kg0=p["mild"]["kg"])
                st = p.get("strength_s") or []
                for j, c in enumerate(FAULTS):
                    row[f"s_{c}"] = round(float(st[j]), 4) if j < len(st) and st[j] is not None else ""
                ft = float(z["fall_time"])
                LAST["imp"] = impact_metrics(z["t"], z["base_lin_vel"], z["proj_grav"], z["acc"], ft)
            except Exception:                                            # noqa: BLE001
                pass
        LAST["row"] = row
        return kind, row
    R.rm.run_episode = wrapped


def job2(item):
    i, terrain, group = item
    meta = {"episode": i, "terrain": terrain, "group": "+".join(group) or "none", "n_causes": len(group)}
    R.SAFE = POLS["v3"]
    base = R.simulate(i, terrain, group)
    if base["kind"] != "ok":
        return []
    row = LAST.get("row", {})
    bimp = dict(LAST.get("imp", {}))
    faults = {k: row.get(k, "") for k in FAULT_COLS + S_COLS}
    sim = R.rm.get_sim(terrain)
    robot_kg = float(np.sum(sim.mass0))
    meta.update(faults)
    meta["feasible_class"] = feasibility(terrain, faults, robot_kg) or "feasible"
    rows = [dict(meta, cond="none", **base, **bimp)]
    for c in CONDS2:
        cc = dict(c, chans=chans_for(c, terrain))
        imp = bimp
        if c.get("pol"):
            R.SAFE = POLS[c["pol"]]
        R.OFF_HOLD = c.get("off_hold", DEF_OFF_HOLD)          # how long the reflex stays on after the alarm went off
        R.SLOW_V = c.get("vmax", DEF_SLOW_V)                  # speed cap of the 'slow' level for this condition
        R.A_BRACE = (np.asarray(POSE_OFFS[c.get("pose", "brace")]) / R.g.ACTION_SCALE)   # posture of the 'brace' level
        levels = list(cc["chans"].values())
        if "oracle" in levels:
            if not base["fell"]:
                continue
            ks = int(round(float(base["fall_time"]) / R.g.DT)) - c["lead"]
            if ks < R.PRED.win:
                continue
            r = R.simulate(i, terrain, group, cc, oracle_step=ks)
            imp = dict(LAST.get("imp", {}))
        elif "always" in levels:
            r = R.simulate(i, terrain, group, cc)
            imp = dict(LAST.get("imp", {}))
        elif all(base[f"first_{lv}"] is None for lv in levels):
            r = dict(base, n_trig=0, trig_t="", active_s=0.0)
        else:
            r = R.simulate(i, terrain, group, cc)
            imp = dict(LAST.get("imp", {}))
        if r["kind"] == "ok":
            rows.append(dict(meta, cond=c["name"], **r, **imp))
    return rows


# ======================================================================= tables
def _f(r, k):
    v = r.get(k, "")
    return float(v) if v not in ("", "nan", "None", None) else np.nan


def breakdown(rows, cols, title, keyfun, min_falls=1):
    """prevented % among the falls without a reflex, for every condition in `cols` and every group from keyfun(row)."""
    by = {}
    for r in rows:
        by.setdefault(r["episode"], {})[r["cond"]] = r
    cats = {}
    for e, d in by.items():
        if "none" not in d:
            continue
        for k in keyfun(d["none"]):
            cats.setdefault(k, []).append(d)
    out = [f"== {title} =="]
    head = f"{'group':30s} {'eps':>4s} {'falls':>5s}"
    for nm in cols:
        head += f" | {nm[:26]:26s}"
    out.append(head)
    for k in sorted(cats, key=lambda x: -len(cats[x])):
        ds = cats[k]
        falls = [d for d in ds if int(d["none"]["fell"]) == 1]
        if len(falls) < min_falls:
            continue
        line = f"{str(k)[:30]:30s} {len(ds):4d} {len(falls):5d}"
        for nm in cols:
            have = [d for d in falls if nm in d]
            kk = sum(1 for d in have if int(d[nm]["fell"]) == 0)
            lo, hi = R.wilson(kk, len(have)) if have else (np.nan, np.nan)
            line += f" | {kk:3d}/{len(have):<3d} {100 * kk / max(len(have), 1):4.0f}% [{lo:3.0f},{hi:3.0f}]"
        out.append(line)
    return "\n".join(out)


def curve_rows(rows):
    """one record per condition: falls prevented vs cost.  Cost is averaged over ALL robots that did not fall without a
    reflex (a robot whose reflex never started counts with 0), so 'switch on alarm' and 'always slow' are comparable.
    The Study 1 table averages over the triggered robots only - both are printed, they answer different questions."""
    by = {}
    for r in rows:
        by.setdefault(r["episode"], {})[r["cond"]] = r
    names = []
    for r in rows:
        if r["cond"] != "none" and r["cond"] not in names:
            names.append(r["cond"])
    ep_len = max((_f(d["none"], "length_s") for d in by.values() if "none" in d), default=np.nan)
    out = []
    for nm in names:
        F = [d for d in by.values() if "none" in d and nm in d and int(d["none"]["fell"]) == 1]
        S_ = [d for d in by.values() if "none" in d and nm in d and int(d["none"]["fell"]) == 0]
        prev = [int(d[nm]["fell"]) == 0 for d in F]
        short = lambda d: int(d[nm]["fell"]) == 0 and _f(d[nm], "length_s") < ep_len - 0.05      # walked off the tile
        left = sum(1 for d in F + S_ if short(d))
        prev_full = [int(d[nm]["fell"]) == 0 and not short(d) for d in F]
        rec = {"cond": nm, "falls": len(F), "prevented": int(sum(prev)),
               "prevented_%": 100.0 * np.mean(prev) if prev else np.nan,
               "prevented_full_%": 100.0 * np.mean(prev_full) if prev_full else np.nan,
               "unknown_left_%": 100.0 * (np.mean(prev) - np.mean(prev_full)) if prev else np.nan,
               "fine_robots": len(S_), "left_tile": left}
        if S_ and not nm.startswith(("ORACLE", "v3 ORACLE", "v4 ORACLE")):
            rec["caused_%"] = 100.0 * np.mean([int(d[nm]["fell"]) == 1 for d in S_])
            rec["started_%"] = 100.0 * np.mean([int(_f(d[nm], "n_trig") or 0) > 0 for d in S_])
            rec["speed_lost_all_mps"] = float(np.nanmean([_f(d["none"], "speed") - _f(d[nm], "speed") for d in S_]))
            rec["safe_on_all_s"] = float(np.nanmean([_f(d[nm], "active_s") for d in S_]))
            rec["speed_none_mps"] = float(np.nanmean([_f(d["none"], "speed") for d in S_]))
        out.append(rec)
    ceil = [x for x in out if x["cond"] in ("v3 ORACLE SAFE 1.0 s before", "v4 ORACLE SAFE 1.0 s before")]
    for x in out:
        x["share_of_ceiling_%"] = (100.0 * x["prevented_%"] / ceil[0]["prevented_%"]
                                   if ceil and ceil[0]["prevented_%"] > 0 else np.nan)
    return out, ep_len


def curve_table(rows, csv_path=None):
    recs, ep_len = curve_rows(rows)
    fmt = lambda v, s="{:6.1f}": (s.format(v) if isinstance(v, (int, float)) and not np.isnan(v) else f"{'-':>{len(s.format(0.0))}s}")
    L = [f"== FALLS PREVENTED vs COST  (episode length {ep_len:.0f} s; cost averaged over ALL robots that did not fall "
         f"without a reflex, untriggered robots count 0) ==",
         "  prevented = no fall before the end OR the robot walked off the tile (outcome unknown);  'full length' counts only "
         "robots that were still on the tile at the end.",
         f"  {'condition':58s} {'prevented':>10s} {'full length':>11s} {'% of ceiling':>12s} {'caused %':>8s} {'started %':>9s} "
         f"{'speed lost m/s':>14s} {'safe mode on s':>14s} {'left tile':>9s}"]
    for x in recs:
        L.append(f"  {x['cond'][:58]:58s} {fmt(x['prevented_%'], '{:9.1f}%')} {fmt(x['prevented_full_%'], '{:10.1f}%')} "
                 f"{fmt(x['share_of_ceiling_%'], '{:11.0f}%')} "
                 f"{fmt(x.get('caused_%', np.nan), '{:7.1f}%')} {fmt(x.get('started_%', np.nan), '{:8.1f}%')} "
                 f"{fmt(x.get('speed_lost_all_mps', np.nan), '{:14.3f}')} {fmt(x.get('safe_on_all_s', np.nan), '{:14.1f}')} "
                 f"{x['left_tile']:9d}")
    sp = [x["speed_none_mps"] for x in recs if "speed_none_mps" in x]
    L.append(f"  mean speed of these robots without a reflex: {sp[0]:.3f} m/s" if sp else "")
    L.append("  'left tile' = did not fall but walked off the 26 m terrain tile before the end (the episode stops there,"
             " so the fall outcome after that is unknown).  Should be 0 in 20-s runs.")
    if csv_path:
        keys = ["cond", "falls", "prevented", "prevented_%", "prevented_full_%", "share_of_ceiling_%", "fine_robots", "caused_%", "started_%",
                "speed_lost_all_mps", "safe_on_all_s", "speed_none_mps", "left_tile"]
        with open(csv_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(recs)
        L.append(f"  saved {csv_path}  (for the falls-vs-speed figure)")
    return "\n".join(L)


def pick_release(recs, frac=0.9, key="prevented_full_%"):
    """PRE-DECLARED rule: per rule tag, the SHORTEST release time whose falls prevented reach `frac` of the latch's.
    recs = records of curve_rows().  Returns {tag: (n_seconds or None, latch %, chosen %)}."""
    import re
    out = {}
    for x in recs:
        m = re.match(r"^v3 (.+) release (\d+) s after alarm off$", x["cond"])
        if m:
            out.setdefault(m.group(1), []).append((int(m.group(2)), x[key]))
    res = {}
    for tag, lst in out.items():
        latch = [x[key] for x in recs if x["cond"] == release_name(tag, "LATCH")]
        if not latch or not np.isfinite(latch[0]):
            continue
        ok = sorted(n for n, v in lst if np.isfinite(v) and v >= frac * latch[0])
        res[tag] = (ok[0] if ok else None, latch[0], dict(lst).get(ok[0]) if ok else None)
    return res


def _boot_ci(d, n=2000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    m = [float(np.median(rng.choice(d, len(d)))) for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def triage_table(rows, oracle=None, min_pairs=3):
    """THE AIM OF THE PAPER in one table.  Every fall without a reflex is sorted AFTER THE FACT by the perfect-warning run:
         PREVENTABLE   = the perfect warning + safe policy saved it      -> the switch is judged on PREVENTION here
         UNPREVENTABLE = the perfect warning + safe policy still fell    -> the design is judged on IMPACT / TIME GAINED here
       'preventable' means preventable by THIS safe policy.  The subsets are defined by an outcome, so the share of the
       preventable subset that the real alarm saves is a 'share of the ceiling', not an independent test."""
    oracle = oracle or ORS
    by = {}
    for r in rows:
        by.setdefault(r["episode"], {})[r["cond"]] = r
    sub = {"PREVENTABLE": [], "UNPREVENTABLE": []}
    for e, d in by.items():
        n = d.get("none")
        if not n or int(float(n["fell"])) != 1 or oracle not in d:
            continue
        sub["UNPREVENTABLE" if int(float(d[oracle]["fell"])) == 1 else "PREVENTABLE"].append(e)
    names = []
    for r in rows:
        if r["cond"] not in ("none", oracle) and r["cond"] not in names:
            names.append(r["cond"])
    L = ["== TRIAGE: falls the perfect warning could save (PREVENTABLE) and could not (UNPREVENTABLE), judged after the fact ==",
         f"  PREVENTABLE {len(sub['PREVENTABLE'])} falls,  UNPREVENTABLE {len(sub['UNPREVENTABLE'])} falls  "
         "(by THIS safe policy; the subsets come from the perfect-warning outcome, so read the first block as a share of the ceiling)",
         "",
         "  A. PREVENTABLE falls: how many does each rule prevent?",
         f"  {'condition':58s} {'prevented':>12s} {'95% CI':>14s}"]
    for nm in names:
        es = [e for e in sub["PREVENTABLE"] if nm in by[e]]
        k = sum(1 for e in es if int(float(by[e][nm]["fell"])) == 0)
        lo, hi = R.wilson(k, len(es))
        L.append(f"  {nm[:58]:58s} {k:>4d}/{len(es):<4d} {100 * k / max(len(es), 1):4.0f}%  [{lo:4.0f}, {hi:4.0f}]")
    L += ["", "  B. UNPREVENTABLE falls: does the rule at least prevent some, gain time, or soften the impact?",
          f"  {'condition':58s} {'prevented':>10s} {'delayed':>8s} {'gain s':>7s} {'n both':>6s} {'d acc g (median)':>18s}   95% CI"]
    for nm in names:
        es = [e for e in sub["UNPREVENTABLE"] if nm in by[e]]
        if not es:
            continue
        k = sum(1 for e in es if int(float(by[e][nm]["fell"])) == 0)
        gains, dacc = [], []
        for e in es:
            c, n = by[e][nm], by[e]["none"]
            if int(float(c["fell"])) == 1:
                gt = _f(c, "fall_time") - _f(n, "fall_time")
                if gt == gt:
                    gains.append(gt)
                a1, a0 = _f(c, "imp_acc_g"), _f(n, "imp_acc_g")
                if a1 == a1 and a0 == a0:
                    dacc.append(a1 - a0)
        late = sum(1 for g in gains if g >= 0.2)
        gm = f"{np.mean([g for g in gains if g >= 0.2]):6.1f}" if late else "     -"
        if len(dacc) >= min_pairs:
            lo, hi = _boot_ci(dacc)
            imp = f"{np.median(dacc):+8.2f}   [{lo:+.2f}, {hi:+.2f}]"
        else:
            imp = "     (too few pairs)"
        L.append(f"  {nm[:58]:58s} {k:>3d}/{len(es):<3d}{k and ' ' or ' '} {late:>5d}/{len(es):<3d}{gm:>7s} {len(dacc):>6d} {imp}")
    L += ["", "  delayed = still fell, at least 0.2 s later than without a reflex;  gain s = their mean delay.",
          "  d acc g = peak accelerometer change of the falls that happened in both runs (negative = softer); simulation proxy."]
    return "\n".join(L)


def impact_table(rows, min_pairs=5):
    """How hard do the falls that still happen hit?  Paired: the same episode fell without a reflex AND with the condition."""
    by = {}
    for r in rows:
        by.setdefault(r["episode"], {})[r["cond"]] = r
    names = []
    for r in rows:
        if r["cond"] != "none" and r["cond"] not in names:
            names.append(r["cond"])
    have = any(_f(r, "imp_down_mps") == _f(r, "imp_down_mps") for r in rows if r["cond"] == "none")
    if not have:
        return "== IMPACT of the falls that still happen ==\n  (no impact columns in this rows file: it was recorded before the impact measure existed)"
    L = ["== IMPACT of the falls that still happen (paired: fell without a reflex AND fell with the condition) ==",
         "  imp_down = peak downward speed (m/s), imp_acc = peak accelerometer (g), both from 0.2 s before the fall rule until 1 s after.",
         "  Simulation PROXIES at 50 Hz, not contact forces.  d = condition minus no reflex (negative = softer).  95% CI: bootstrap of the median.",
         f"  {'condition':58s} {'n':>4s} {'down none':>9s} {'down cond':>9s} {'d median':>9s} {'95% CI':>15s}   {'acc none':>8s} {'acc cond':>8s} {'d median':>9s} {'95% CI':>15s}"]
    for nm in names:
        P = [(d["none"], d[nm]) for d in by.values() if "none" in d and nm in d
             and int(d["none"]["fell"]) == 1 and int(d[nm]["fell"]) == 1]
        P = [(a, b) for a, b in P if _f(a, "imp_down_mps") == _f(a, "imp_down_mps") and _f(b, "imp_down_mps") == _f(b, "imp_down_mps")]
        if len(P) < min_pairs:
            continue
        cells = []
        for k in ("imp_down_mps", "imp_acc_g"):
            a = np.array([_f(x, k) for x, _ in P]); b = np.array([_f(y, k) for _, y in P])
            lo, hi = _boot_ci(b - a)
            cells.append(f" {np.median(a):9.2f} {np.median(b):9.2f} {np.median(b - a):+9.2f} [{lo:+6.2f},{hi:+6.2f}]")
        L.append(f"  {nm[:58]:58s} {len(P):4d}{cells[0]}  {cells[1]}")
    L.append("  Only episodes that fell in BOTH runs are compared, so a condition that prevents the mild falls and leaves the hard ones "
             "can look worse here.  Read it together with the 'prevented' table.")
    return "\n".join(L)


def _band_of(v):
    for lo, hi in BANDS:
        if lo <= v < hi:
            return (lo, hi)
    return None


def calib_tables(rows, thetas=(0.4, 0.5, 0.6), min_n=20):
    """CALIBRATION of the preventable range.  'Preventable by this safe policy' = a perfect warning (switch 1.0 s before the
    fall, safe policy held to the end) saves the robot.  Strength s = how far each fault is up its range (0 mild, 1 strongest);
    an episode's level is the MAX over its active faults.  Uses only the oracle runs and the injected settings."""
    by = {}
    for r in rows:
        by.setdefault(r["episode"], {})[r["cond"]] = r
    E = []
    for d in by.values():
        n = d.get("none")
        if n is None or int(n["fell"]) != 1 or ORS not in d:
            continue
        s = {c: _f(n, f"s_{c}") for c in FAULTS}
        act = {c: v for c, v in s.items() if v == v}
        if not act:
            continue                                              # fell without any fault: no strength to tabulate
        E.append(dict(s=act, mx=max(act.values()), ncause=len(act), single=(list(act)[0] if len(act) == 1 else None),
                      safe=int(d[ORS]["fell"]) == 0, stop=(int(d[ORT]["fell"]) == 0 if ORT in d else None)))
    pct = lambda k, n: (100.0 * k / n if n else float("nan"))
    cell = lambda xs, key: (lambda k, n: f"{k:3d}/{n:<3d} {pct(k, n):4.0f}% [{R.wilson(k, n)[0]:3.0f},{R.wilson(k, n)[1]:3.0f}]")(
        sum(1 for x in xs if x[key]), len(xs)) if xs else f"{'-':>20s}"
    L = ["== CALIBRATION: what can a perfect warning + this safe policy save?  (only episodes that fell without a reflex) ==",
         f"  {len(E)} falls with at least one injected fault.  SAFE = perfect warning + safe policy held;  STOP = perfect warning + stop, walking policy.",
         "", "  by the STRONGEST fault in the episode (s = 0 mild ... 1 strongest):",
         f"  {'band':14s} {'falls':>5s} | {'SAFE saved':20s} | {'STOP saved':20s}"]
    for lo, hi in BANDS:
        xs = [x for x in E if lo <= x["mx"] < hi]
        L.append(f"  s {lo:.2f}-{min(hi, 1.0):.2f}    {len(xs):5d} | {cell(xs, 'safe')} | {cell([x for x in xs if x['stop'] is not None], 'stop')}")
    L += ["", "  CUMULATIVE: all episodes whose strongest fault is at most b  (the boundary is chosen from this table):",
          f"  {'max s <=':14s} {'falls':>5s} | {'SAFE saved':20s} | {'STOP saved':20s}"]
    cum = {}
    for b in (0.25, 0.5, 0.75, 1.0001):
        xs = [x for x in E if x["mx"] < b]
        cum[b] = (sum(1 for x in xs if x["safe"]), len(xs))
        L.append(f"  {min(b, 1.0):<14.2f} {len(xs):5d} | {cell(xs, 'safe')} | {cell([x for x in xs if x['stop'] is not None], 'stop')}")
    L += ["", "  BOUNDARY RULE (write the threshold down BEFORE looking):  the largest b whose cumulative SAFE-saved share is at least theta"
              f" (and at least {min_n} falls):"]
    for th in thetas:
        ok = [b for b, (k, n) in cum.items() if n >= min_n and k / n >= th]
        L.append(f"    theta = {th:.0%}:  b = {min(max(ok), 1.0):.2f}" if ok else f"    theta = {th:.0%}:  no band reaches it")
    L += ["", "  per fault, SINGLE-cause episodes only (no mixing), by that fault's own strength:",
          f"  {'fault':12s} {'band':11s} {'falls':>5s} | {'SAFE saved':20s} | {'STOP saved':20s}"]
    for c in FAULTS:
        for lo, hi in BANDS:
            xs = [x for x in E if x["single"] == c and lo <= x["s"][c] < hi]
            if xs:
                L.append(f"  {c:12s} s {lo:.2f}-{min(hi, 1.0):.2f} {len(xs):5d} | {cell(xs, 'safe')} | {cell([x for x in xs if x['stop'] is not None], 'stop')}")
    L += ["", "  by number of causes:", f"  {'causes':12s} {'':11s} {'falls':>5s} | {'SAFE saved':20s} | {'STOP saved':20s}"]
    for n_ in (1, 2, 3, 5):
        xs = [x for x in E if x["ncause"] == n_]
        if xs:
            L.append(f"  {n_:<12d} {'':11s} {len(xs):5d} | {cell(xs, 'safe')} | {cell([x for x in xs if x['stop'] is not None], 'stop')}")
    L += ["", "  Note: 'preventable' here means preventable by THIS safe policy with a perfect warning, not by any policy.",
          "  Mixed episodes carry the 0.6 / 0.35 / 0.15 softening of the recipe, so their strengths are lower than single faults."]
    return "\n".join(L)


def key_pairs(by):
    """the exploratory comparisons that the latch result needs (only those whose conditions are in the file)."""
    have = lambda nm: any(nm in d for d in by.values())
    pairs = [(L_STAND, L_STOP, "is the SAFE POLICY needed once the mode is latched? (same rule, walking policy)"),
             (L_STAND, "v3 ORACLE SAFE 1.0 s before", "real alarm vs perfect warning, same policy, both latched"),
             (L_STAND, R.REF_COMBO, "best latched rule vs the best hand-made reflex"),
             (L_STAND, P3, "latched vs released (Study 1 rule)")]
    pairs += [(slow_latch_name(v), always_slow_name(v), f"alarm-triggered vs always slow, same {v:.1f} m/s cap")
              for v in SLOW_CAPS]
    pairs += [(CR_NAMES[k], L_STAND, f"does the {k} posture at imminent change PREVENTION? (same latch otherwise)")
              for k in ("brace", "crouch", "deep")]
    import re
    tags = sorted({m.group(1) for nm in {c for d in by.values() for c in d}
                   for m in [re.match(r"^v3 (.+) release (\d+) s after alarm off$", nm)] if m})
    for tag in tags:
        lat = release_name(tag, "LATCH")
        for n in RELEASE_S:
            pairs.append((release_name(tag, n), lat, f"release after {n} s vs never released"))
        pairs.append((lat, R.REF_COMBO, "latched vs the best hand-made reflex"))
    L = ["== KEY PAIRED TESTS (McNemar exact, among the falls without a reflex; exploratory on a dev seed) =="]
    for a, b, why in pairs:
        if have(a) and have(b):
            oa, ob, p = mcnemar_pair(by, a, b)
            L.append(f"  {a[:44]:44s} vs {b[:44]:44s} only first {oa:3d}  only second {ob:3d}  p = {p:.4g}   ({why})")
    return "\n".join(L)


def study2_tables(rows_path, outd, stem, have_v4, variant="main"):
    rows = list(csv.DictReader(open(rows_path)))
    if variant == "calib":
        txt = calib_tables(rows)
        print(txt)
        with open(os.path.join(outd, f"{stem}_calibration.txt"), "w") as fh:
            fh.write(txt + "\n")
        return
    by = {}
    for r in rows:
        by.setdefault(r["episode"], {})[r["cond"]] = r
    eps = sorted(by, key=int)
    prim = primary_for(variant, have_v4)
    L = ["", "=" * 100, "STUDY 2 TESTS", ""]
    if have_v4:
        a, b, p = mcnemar_pair(by, P4, P3)
        L.append(f"  PRIMARY A  {P4}  vs  {P3}   (among falls)  only v4 {a}  only v3 {b}  p = {p:.4f}")
    else:
        L.append("  (no v4 policy found: only v3 conditions were run)")
    pr = sum(1 for e in eps if prim in by[e] and "none" in by[e] and int(by[e]["none"]["fell"]) == 1 and int(by[e][prim]["fell"]) == 0)
    ca = sum(1 for e in eps if prim in by[e] and "none" in by[e] and int(by[e]["none"]["fell"]) == 0 and int(by[e][prim]["fell"]) == 1)
    if variant == "final" and any(prim in by[e] and R.REF_COMBO in by[e] for e in eps):
        oa, ob, pa = mcnemar_pair(by, prim, R.REF_COMBO)
        L.append(f"  PRIMARY A  {prim}  vs  {R.REF_COMBO}   (among falls)  only design {oa}  only COMBO {ob}  p = {pa:.4g}")
    L.append(f"  PRIMARY B  {prim}  vs no reflex (all episodes)  prevented {pr}  caused {ca}  net {pr - ca:+d}  p = {R.mcnemar_exact(pr, ca):.4g}")
    cols = [P3] + ([P4] if have_v4 else []) + [R.REF_COMBO,
                                               ("v4 " if have_v4 else "v3 ") + "ORACLE SAFE 1.0 s before", "ORACLE STOP  1.0 s before"]
    cols += [c["name"] for c in R.CONDS if ("hold" in c["name"] or "LATCH" in c["name"] or "release" in c["name"] or "ALWAYS-SLOW (safe policy, 0.2" in c["name"])
             and "0.3 m/s" not in c["name"] and "0.4 m/s" not in c["name"] and "COMBO LATCH (walking" not in c["name"]]
    cols = list(dict.fromkeys(c for c in cols if any(c in d for d in by.values())))
    L.append("")
    L.append(curve_table(rows, os.path.join(outd, f"{stem}_curve.csv")))
    L.append("")
    L.append(key_pairs(by))
    L.append("")
    recs_ = curve_rows(rows)[0]
    if pick_release(recs_):
        L.append("== PRE-DECLARED RELEASE RULE: shortest release time that keeps >= 90% of the latch's falls prevented ==")
        L.append("  Robots that walk off the tile after a release have an unknown outcome.  'full length' counts them as NOT prevented "
                 "(pessimistic for releases, a latched robot barely moves);  'incl. unknown' counts them as prevented (optimistic).")
        L.append("  The true answer lies between the two; if they disagree, run longer episodes or a bigger tile before choosing.")
        for key, lab in (("prevented_full_%", "full length   "), ("prevented_%", "incl. unknown ")):
            for tag, (n_, lat_, got_) in pick_release(recs_, key=key).items():
                L.append(f"  {lab} {tag:18s} latch {lat_:5.1f}%   ->   " + (f"release after {n_} s ({got_:.1f}%)" if n_ is not None else "no release time reaches 90% of the latch"))
        L.append("")
    L.append(triage_table(rows))
    L.append("")
    L.append(impact_table(rows))
    L.append("")
    L.append(breakdown(rows, cols, "each single cause (an episode with 2 causes counts in both)", lambda r: r["group"].split("+") if r["group"] != "none" else []))
    L.append("")
    L.append(breakdown(rows, cols, "number of causes", lambda r: [f"{r['n_causes']} cause(s)"]))
    L.append("")
    L.append(breakdown(rows, cols, "terrain", lambda r: [r["terrain"]]))
    L.append("")
    L.append(breakdown(rows, cols, "terrain groups (pre-declared: P = rough, slope_up, stairs_up;  H = flat, slope_down, stairs_down)",
                       lambda r: ["P rough/slope_up/stairs_up" if r["terrain"] in ("rough", "slope_up", "stairs_up")
                                  else "H flat/slope_down/stairs_down"]))
    L.append("")
    L.append(breakdown(rows, cols, "feasibility class (from the injected settings only, PREREG section 5)", lambda r: [r.get("feasible_class", "")]))
    L.append("")
    L.append(breakdown(rows, cols, "weak-motor strength bin (final scale)",
                       lambda r: ([] if r.get("weak_scale", "") == "" else
                                  ["weak <0.03" if _f(r, "weak_scale") < 0.03 else "weak 0.03-0.06" if _f(r, "weak_scale") < 0.06 else "weak 0.06-0.10"])))
    L.append("")
    L.append(breakdown(rows, cols, "payload bin [kg]",
                       lambda r: ([] if r.get("payload_kg", "") == "" else
                                  ["payload 8-10" if _f(r, "payload_kg") < 10 else "payload 10-12" if _f(r, "payload_kg") < 12 else "payload 12-14"])))
    L.append("")
    # warning lead time: how long before the fall did the real alarm come, and what does the switch achieve per bin
    L.append(breakdown(rows, cols, "warning lead time of the real CAUTION alarm (seconds before the fall without a reflex)",
                       lambda r: [lead_bin(_lead(r))]))
    L.append("")
    L.append("Exploratory tables: small groups, wide intervals.  [lo,hi] = 95 % Wilson interval.")
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(outd, f"{stem}_study2_tables.txt"), "w") as fh:
        fh.write(txt + "\n")


def _lead(r, dt=0.02):
    try:
        fc = r.get("first_caution", "")
        ft = r.get("fall_time", "")
        if fc in ("", "None", None) or ft in ("", "None", None):
            return None
        return float(ft) - float(fc) * dt
    except ValueError:
        return None


# ======================================================================= main
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--rec_seed", type=int, default=9402)
    ap.add_argument("--model", default="lstm21")
    ap.add_argument("--policy_v3", default=os.path.join(HERE, "policy_safe_final_model17750.npz"))
    ap.add_argument("--policy_v4", default=os.path.join(HERE, "policy_safe_v4.npz"))
    ap.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--summary_only", action="store_true")
    ap.add_argument("--variants", choices=["main", "hold", "curve", "long", "release", "calib", "crouch", "final"], default="main",
                    help="main = switch variants + v3/v4;  hold = does keeping the safe mode on longer help? (v3 only);  "
                         "curve = falls prevented vs speed cost (latched rules at 0.2/0.3/0.4 m/s vs always-slow, "
                         "STOP LATCH without the safe policy);  long = the latched rules again, use with --ep_s 40;  "
                         "release = release after 1/5/10/20/30/60 s or never (use --rule and --vmax, and --ep_s 60);  "
                         "calib = perfect-warning runs only, to set the preventable range (use a calibration seed, e.g. 9403)")
    ap.add_argument("--rule", choices=["slow", "stand"], default="slow",
                    help="release variant: safe policy at --vmax m/s (slow) or standing still (stand) from the caution alarm")
    ap.add_argument("--vmax", type=float, default=0.2, help="release variant: speed cap of the slow rule, m/s")
    ap.add_argument("--ep_s", type=float, default=20.0,
                    help="episode length in seconds (default 20 = the recorder's).  The first 20 s are identical to the "
                         "20-s run of the same seed; a longer run only adds time at the end.")
    ap.add_argument("--final", action="store_true", help="required for the final seed 9303 (run it ONCE)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing rows file (breaks 'run once')")
    return ap


def main(argv=None):
    global CONDS2
    a = build_parser().parse_args(argv)
    if a.rec_seed in SEEN:
        raise SystemExit(f"seed {a.rec_seed} was used in Study 1 (dev or final) and its results have been seen. "
                         f"Use dev 9402 or final {FINAL_SEED}.")
    if a.rec_seed == FINAL_SEED and not a.final and not a.summary_only:
        raise SystemExit(f"{FINAL_SEED} is the FINAL seed: run it once, after the policy file is frozen and hashed. "
                         f"Add --final to confirm.")
    outd = os.path.join(ROOT, "results", "reflex")
    os.makedirs(outd, exist_ok=True)
    stem = (f"reflexstudy2_{a.model}_seed{a.rec_seed}" + ("" if a.variants == "main" else f"_{a.variants}")
            + ((f"_{a.rule}" + (f"{a.vmax:.1f}" if a.rule == "slow" else "")) if a.variants == "release" else "")
            + ("" if abs(a.ep_s - 20.0) < 1e-9 else f"_{a.ep_s:.0f}s"))
    rows_path = os.path.join(outd, f"{stem}_rows.csv")
    have_v4 = os.path.exists(a.policy_v4) and a.variants == "main"
    if a.summary_only:
        have_v4 = any(P4 == r["cond"] for r in csv.DictReader(open(rows_path)))
        R.CONDS, R.PRIMARY = build_conds(have_v4, a.variants, a.rule, a.vmax), primary_for(a.variants, have_v4)
        if a.variants != "calib":
            R.summarize(rows_path, outd, stem, a.model, a.rec_seed)
        study2_tables(rows_path, outd, stem, have_v4, a.variants)
        return
    if os.path.exists(rows_path) and not a.force:
        raise SystemExit(f"{rows_path} already exists. Not overwriting (a final result must be run once). "
                         f"Use --summary_only to look at it, or --force.")
    CONDS2 = build_conds(have_v4, a.variants, a.rule, a.vmax)
    R.CONDS, R.PRIMARY = CONDS2, primary_for(a.variants, have_v4)
    R.Reflex = Reflex2
    a.safe_policy = a.policy_v3
    tmp = R.setup(a)
    if abs(a.ep_s - 20.0) > 1e-9:
        R.rm.T_STEPS = int(round(a.ep_s / R.g.DT))         # record_mujoco reads this global inside run_episode
        print(f"episode length {a.ep_s:.0f} s ({R.rm.T_STEPS} control steps) instead of 20 s")
    POLS["v3"] = R.SAFE
    if have_v4:
        POLS["v4"] = R.g.Policy(a.policy_v4)
        walk = R.g.Policy()
        if POLS["v4"].W[0].shape[1] != walk.W[0].shape[1] or POLS["v4"].W[-1].shape[0] != walk.W[-1].shape[0]:
            raise SystemExit("v4 policy shape does not match the walking policy")
    else:
        print(f"note: {a.policy_v4} not found -> v3 conditions only")
    _wrap_run_episode()
    plan = R.rm.make_plan(a.n, a.rec_seed, R.rm.A.healthy_frac)
    print(f"STUDY 2 reflex test: {a.n} fresh episodes (seed {a.rec_seed}), model {a.model}, {len(CONDS2)} conditions, "
          f"{a.workers} CPU workers, v3 {os.path.basename(a.policy_v3)}" + (f", v4 {os.path.basename(a.policy_v4)}" if have_v4 else ""))
    t0 = time.time()
    rows, done = [], 0
    with get_context("fork").Pool(a.workers) as pool:
        item = next(p for p in plan if p[2])
        same, detail = pool.apply(R.check, (item,))
        print(f"determinism check (episode {item[0]} run twice): {'IDENTICAL - paired test is valid' if same else 'DIFFERENT'}")
        if not same:
            print("  ", detail)
            sys.exit("stopping: the simulation is not repeatable")
        for res in pool.imap_unordered(job2, plan):
            rows += res
            done += 1
            if done % 25 == 0 or done == len(plan):
                el = time.time() - t0
                print(f"  {done}/{len(plan)} episodes   {el / 60:5.1f} min   (about {el / done * (len(plan) - done) / 60:4.0f} min left)", flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("episode", "cond", "terrain", "group", "n_causes"), k))
    with open(rows_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"saved {rows_path}  ({len(rows)} rows)\n")
    if a.variants != "calib":
        R.summarize(rows_path, outd, stem, a.model, a.rec_seed)
    study2_tables(rows_path, outd, stem, have_v4, a.variants)


if __name__ == "__main__":
    main()
