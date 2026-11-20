"""reflex_test.py - item 10: does an ALARM-TRIGGERED PROTECTIVE REFLEX actually prevent falls? (MuJoCo)

    python3 ~/go2_fall_countdown/mujoco/reflex_test.py                    (600 fresh episodes, about 30-60 min)
    python3 ~/go2_fall_countdown/mujoco/reflex_test.py --n 60             (quick check, a few minutes)
    python3 ~/go2_fall_countdown/mujoco/reflex_test.py --summary_only     (print the table again from the saved rows)

How it works (paired test = the fairest comparison):
  * FRESH episodes (new seed 9301, never recorded or used before), made by the recorder's own code
    (record_mujoco.run_episode: same causes, strengths, terrains, fall rule).  Old code is not changed.
  * Every episode is run several times with the SAME random numbers: once with no reflex (baseline), then once per
    reflex condition.  Until the reflex starts, the robot moves exactly the same; so any difference is the reflex.
  * The fall predictor (Isaac-trained, zero-shot, thresholds unchanged) runs LIVE on the robot's own sensors at
    every 20-ms step.  When its alarm switches on, the reflex starts at the next step (+ an optional extra delay).

Two reflexes:
  STOP   - walking command set to zero (robot stands still), policy stays in control.
           Works on ANY Go2 (normal high-level "stand still" command).
  BRACE  - policy output blended (in 0.1 s) into a wide, slightly crouched stance held by the motors.
           Needs low-level motor access on a real Go2.
  The reflex stays on while the alarm is on, and for at least 1 s; it is released 1 s after the alarm switched off.

ORACLE rows (upper bound): the reflex starts exactly 0.5 s or 1.0 s before the TRUE fall time of the baseline run and
stays on: "what if the warning were perfect?"  This separates "is the reflex good?" from "is the predictor good?".

Output: results/reflex/reflex_<model>_rows.csv (one row per episode x condition) and reflex_<model>_summary.txt / .json
"""
import os
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):    # one thread per worker is fastest
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from multiprocessing import get_context  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=600, help="number of fresh episodes")
ap.add_argument("--rec_seed", type=int, default=9301, help="new seed: never used for any recording")
ap.add_argument("--model", default="lstm21")
ap.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 2) - 2)))
ap.add_argument("--summary_only", action="store_true")
ap.add_argument("--add", action="store_true", help="run only conditions missing from the saved rows file and merge them in")
args = ap.parse_args()
OUTD = os.path.join(ROOT, "results", "reflex")
ROWS = os.path.join(OUTD, f"reflex_{args.model}_rows.csv")

CONDS = [dict(name="STOP  @ imminent", reflex="stop", trig="imminent", lat=0),
         dict(name="BRACE @ imminent", reflex="brace", trig="imminent", lat=0),
         dict(name="STOP  @ caution", reflex="stop", trig="caution", lat=0),
         dict(name="BRACE @ caution", reflex="brace", trig="caution", lat=0),
         dict(name="BRACE @ imminent +0.1 s delay", reflex="brace", trig="imminent", lat=5),
         dict(name="BRACE @ imminent +0.2 s delay", reflex="brace", trig="imminent", lat=10),
         dict(name="ORACLE STOP  1.0 s before", reflex="stop", trig="oracle", lead=50),
         dict(name="ORACLE BRACE 1.0 s before", reflex="brace", trig="oracle", lead=50),
         dict(name="ORACLE BRACE 0.5 s before", reflex="brace", trig="oracle", lead=25),
         # combined reflex: STOP as soon as CAUTION is on (safe, early); add BRACE only if IMMINENT also switches on
         dict(name="COMBO STOP@caution+BRACE@imminent", reflex="combo", trig="caution", lat=0),
         dict(name="COMBO ... +0.1 s delay", reflex="combo", trig="caution", lat=5)]
for c in CONDS:
    c.setdefault("lat", 0)
    if c["reflex"] == "combo":
        c["chans"] = {"stop": "caution", "brace": "imminent"}
    else:
        c["chans"] = {c["reflex"]: c["trig"]}
MIN_ON, OFF_HOLD, RAMP_IN, RAMP_OUT = 50, 50, 5, 15          # steps of 20 ms


# ======================================================================================= summary (no MuJoCo needed)
def summarize():
    sys.path.insert(0, HERE)
    import common_eval as ce
    rows = list(csv.DictReader(open(ROWS)))
    by = {}
    for r in rows:
        by.setdefault(r["episode"], {})[r["cond"]] = r
    f = lambda r, k: float(r[k]) if r.get(k, "") not in ("", "nan", "None") else np.nan
    lines = [f"PROTECTIVE REFLEX TEST  model {args.model}  ({len(by)} paired episodes, MuJoCo, fresh seed {args.rec_seed})", ""]
    base_all = [e["none"] for e in by.values() if "none" in e]
    nF = sum(int(b["fell"]) for b in base_all)
    lines.append(f"baseline (no reflex): {nF} falls / {len(base_all)} episodes "
                 f"(tipping {sum(b['reason'] == 'tilt' for b in base_all)}, sinking {sum(b['reason'] == 'contact' for b in base_all)}); "
                 f"healthy {sum(int(b['n_causes']) == 0 for b in base_all)}")
    lines += ["", "FALLS (episodes that fell without a reflex)",
              f"  {'condition':32s} {'falls':>5s} {'PREVENTED %':>12s} {'95 % CI':>13s} {'later %':>8s} {'gain s':>7s} "
              f"{'tipping prev.%':>14s} {'sinking prev.%':>14s} {'reflex not started %':>21s}"]
    out = {"model": args.model, "episodes": len(by), "conditions": {}}
    for c in CONDS:
        nm = c["name"]
        P = [(e["none"], e[nm]) for e in by.values() if nm in e and "none" in e and int(e["none"]["fell"]) == 1]
        if not P:
            continue
        n = len(P)
        prev = [int(r["fell"]) == 0 for b, r in P]
        later = [int(r["fell"]) == 1 and f(r, "fall_time") > f(b, "fall_time") + 0.2 for b, r in P]
        gain = [f(r, "fall_time") - f(b, "fall_time") for (b, r), l in zip(P, later) if l]
        nostart = [int(r["n_trig"]) == 0 for b, r in P]
        tp = [p for (b, r), p in zip(P, prev) if b["reason"] == "tilt"]
        sk = [p for (b, r), p in zip(P, prev) if b["reason"] == "contact"]
        lo, hi = ce.wilson(sum(prev), n)
        pct = lambda v: 100.0 * np.mean(v) if len(v) else np.nan
        rec = {"falls": n, "prevented_%": pct(prev), "ci95": [lo, hi], "later_%": pct(later),
               "mean_gain_s": float(np.mean(gain)) if gain else np.nan, "tipping_prevented_%": pct(tp),
               "sinking_prevented_%": pct(sk), "not_started_%": pct(nostart)}
        by_cause = {}
        for cause in ("push", "slip", "weak_motor", "delay", "payload"):
            v = [p for (b, r), p in zip(P, prev) if b["group"] == cause]
            if v:
                by_cause[cause] = [pct(v), len(v)]
        rec["prevented_by_single_cause_%"] = by_cause
        out["conditions"][nm] = rec
        lines.append(f"  {nm:32s} {n:5d} {rec['prevented_%']:11.1f}% [{lo:5.1f},{hi:5.1f}] {rec['later_%']:7.1f}% "
                     f"{rec['mean_gain_s']:7.2f} {rec['tipping_prevented_%']:13.1f}% {rec['sinking_prevented_%']:13.1f}% "
                     f"{rec['not_started_%']:20.1f}%")
    lines += ["", "FALLS PREVENTED BY SINGLE CAUSE (%, n)"]
    for nm, rec in out["conditions"].items():
        lines.append(f"  {nm:32s} " + "  ".join(f"{k} {v[0]:5.1f} ({v[1]})" for k, v in rec["prevented_by_single_cause_%"].items()))
    lines += ["", "COST: robots that did NOT fall without a reflex",
              f"  {'condition':32s} {'robots':>6s} {'reflex started %':>17s} {'healthy: started %':>19s} "
              f"{'CAUSED a fall %':>16s} {'speed lost m/s':>15s} {'reflex on, s':>12s}"]
    for c in CONDS:
        nm = c["name"]
        if c["trig"] == "oracle":
            continue
        P = [(e["none"], e[nm]) for e in by.values() if nm in e and "none" in e and int(e["none"]["fell"]) == 0]
        if not P:
            continue
        trig = [int(r["n_trig"]) > 0 for b, r in P]
        hl = [int(r["n_trig"]) > 0 for b, r in P if int(b["n_causes"]) == 0]
        caused = [int(r["fell"]) == 1 for b, r in P]
        lost = [f(b, "speed") - f(r, "speed") for (b, r), t in zip(P, trig) if t]
        on_s = [f(r, "active_s") for (b, r), t in zip(P, trig) if t]
        rec = out["conditions"][nm]
        rec.update({"survivors": len(P), "started_%": 100 * np.mean(trig), "healthy_started_%": 100 * np.mean(hl) if hl else np.nan,
                    "caused_fall_%": 100 * np.mean(caused), "speed_lost_mps": float(np.mean(lost)) if lost else 0.0,
                    "reflex_on_s": float(np.mean(on_s)) if on_s else 0.0})
        lines.append(f"  {nm:32s} {len(P):6d} {rec['started_%']:16.1f}% {rec['healthy_started_%']:18.1f}% "
                     f"{rec['caused_fall_%']:15.1f}% {rec['speed_lost_mps']:15.3f} {rec['reflex_on_s']:12.1f}")
    lines += ["", "Reading guide:",
              "  * PREVENTED = the robot did not fall at all (until the 20-s end) with the reflex.",
              "  * later % / gain s = it still fell, but at least 0.2 s later (time won on average).",
              "  * ORACLE rows = perfect warning 1.0 / 0.5 s ahead: the most this reflex could ever do.",
              "    predictor rows close to the ORACLE rows -> the predictor is good enough; the reflex is the limit.",
              "  * COST: a reflex that starts on a robot that would NOT have fallen = a false alarm with a price",
              "    (stopping, slower walking, or even causing a fall).",
              "  * STOP works on any Go2; BRACE needs low-level motor access."]
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(OUTD, f"reflex_{args.model}_summary.txt"), "w").write(txt + "\n")
    json.dump(out, open(os.path.join(OUTD, f"reflex_{args.model}_summary.json"), "w"), indent=1, default=float)
    print(f"\nsaved {OUTD}/reflex_{args.model}_summary.txt / .json")


if args.summary_only:
    summarize()
    sys.exit(0)

# ======================================================================================= simulation
TMP = tempfile.mkdtemp(prefix="go2reflex_")
_argv = sys.argv
sys.argv = [_argv[0], "--out", TMP, "--rec_seed", str(args.rec_seed), "--workers", "1"]
import record_mujoco as rm  # noqa: E402   (the recorder's own episode code, unchanged)
sys.argv = _argv
import go2_mj as g  # noqa: E402
from np_predictor import NumpyLSTM  # noqa: E402

PRED = NumpyLSTM(os.path.join(HERE, "predictors", f"{args.model}.npz"))
ADD = args.add
TODO = list(CONDS)
#                hips (outwards)            thighs (more bent)        calves (more bent)  -> wider, about 4 cm lower
BRACE = g.DEFAULT + np.array([0.15, -0.15, 0.15, -0.15, 0.15, 0.15, 0.15, 0.15, -0.25, -0.25, -0.25, -0.25])
A_BRACE = (BRACE - g.DEFAULT) / g.ACTION_SCALE


class Alarm:
    """the same rule as np_predictor.alarms(): on after `hold` steps >= thr, off below hyst * thr."""
    def __init__(self, thr):
        self.thr, self.on, self.run = thr, False, 0

    def update(self, v):
        self.run = self.run + 1 if v >= self.thr else 0
        if not self.on and self.run >= PRED.hold:
            self.on = True
        elif self.on and v < PRED.hyst * self.thr:
            self.on = False
        return self.on


def simulate(i, terrain, group, cond=None, oracle_step=None):
    """cond['chans'] = {'stop': level, 'brace': level}: each reflex part has its own trigger level
    (caution / imminent / oracle).  A single reflex = one channel, exactly as in the first version."""
    sim = rm.get_sim(terrain)
    pol = sim.policy
    buf, al = [], {"caution": Alarm(PRED.caution_thr), "imminent": Alarm(PRED.imminent_thr)}
    first = {"caution": None, "imminent": None}
    chans = cond["chans"] if cond else {}
    lat = cond["lat"] if cond else 0
    ch = {name: dict(level=lv, pending=(oracle_step if lv == "oracle" else None), active=False, since=None,
                     off_since=None, saved=None) for name, lv in chans.items()}
    R = dict(w=0.0, n_active=0, trig_k=None, n_trig=0)

    def policy(obs):
        a = pol(obs)
        return (1.0 - R["w"]) * a + R["w"] * A_BRACE if R["w"] > 0 else a

    orig = type(sim).step

    def step(push_body=None):
        k = sim.k
        s = sim.sensors()
        buf.append(np.concatenate([s["gyro"], s["acc"], s["proj_grav"], s["joint_pos"], s["joint_vel"]]))
        if len(buf) > PRED.win:
            buf.pop(0)
        on, rose = {}, {}
        if len(buf) == PRED.win:
            D = PRED.danger(np.asarray(buf)[:, PRED.cols][None])
            C = 1.0 - np.cumprod(1.0 - D, axis=1)
            for name, col in (("caution", -1), ("imminent", 9)):
                was = al[name].on
                on[name] = al[name].update(float(C[0, col]))
                rose[name] = on[name] and not was
                if on[name] and first[name] is None:
                    first[name] = k
        any_active = False
        for name, c in ch.items():
            if c["level"] != "oracle" and rose.get(c["level"]) and not c["active"] and c["pending"] is None:
                c["pending"] = k + 1 + lat                         # reflex acts from the NEXT control step
            if c["pending"] is not None and k >= c["pending"] and not c["active"]:
                c.update(active=True, since=k, pending=None, off_since=None)
                R["n_trig"] += 1
                R["trig_k"] = k if R["trig_k"] is None else R["trig_k"]
                if name == "stop":
                    c["saved"] = (sim.cmd_xy.copy(), sim.heading)
                    sim.cmd_xy = np.zeros(2)
                    sim.heading = sim.yaw()
            if c["active"]:
                if c["level"] != "oracle":                        # oracle reflex stays on to the end
                    if on.get(c["level"], False):
                        c["off_since"] = None
                    elif c["off_since"] is None:
                        c["off_since"] = k
                    if k - c["since"] >= MIN_ON and c["off_since"] is not None and k - c["off_since"] >= OFF_HOLD:
                        c["active"] = False
                        if name == "stop":
                            sim.cmd_xy, sim.heading = c["saved"]
            any_active = any_active or c["active"]
        if any_active:
            R["n_active"] += 1
        if "brace" in ch:
            R["w"] = min(1.0, R["w"] + 1.0 / RAMP_IN) if ch["brace"]["active"] else max(0.0, R["w"] - 1.0 / RAMP_OUT)
        return orig(sim, push_body)

    sim.step = step
    if "brace" in ch:
        sim.policy = policy
    try:
        kind, row = rm.run_episode((i, terrain, group))
    finally:
        del sim.step
        sim.policy = pol
    res = {"kind": kind, "first_caution": first["caution"], "first_imminent": first["imminent"],
           "n_trig": R["n_trig"], "trig_t": R["trig_k"] * g.DT if R["trig_k"] is not None else "",
           "active_s": R["n_active"] * g.DT}
    if kind != "ok":
        return res
    fpath = os.path.join(rm.A.out, row["file"])
    z = np.load(fpath, allow_pickle=True)
    pos = np.asarray(z["pos_xy"], float)
    os.remove(fpath)
    res.update(fell=int(row["fell"]), fall_time=row["fall_time"], reason=row["fall_reason"], length_s=row["length_s"],
               speed=float(np.linalg.norm(pos[-1] - pos[0]) / max(len(pos) * g.DT, 1e-6)))
    return res


def job(item):
    i, terrain, group = item
    meta = {"episode": i, "terrain": terrain, "group": "+".join(group) or "none", "n_causes": len(group)}
    base = simulate(i, terrain, group)
    if base["kind"] != "ok":
        return []
    rows = [] if ADD else [dict(meta, cond="none", **base)]
    for c in TODO:
        if c["trig"] == "oracle":
            if not base["fell"]:
                continue
            ks = int(round(float(base["fall_time"]) / g.DT)) - c["lead"]
            if ks < PRED.win:
                continue
            r = simulate(i, terrain, group, c, oracle_step=ks)
        elif all(base[f"first_{lv}"] is None for lv in c["chans"].values()):
            r = dict(base, n_trig=0, trig_t="", active_s=0.0)          # alarm never on -> identical to the baseline
        else:
            r = simulate(i, terrain, group, c)
        if r["kind"] == "ok":
            rows.append(dict(meta, cond=c["name"], **r))
    return rows


def check(item):
    """same episode twice -> must give identical results (otherwise the paired test is not valid)."""
    a, b = simulate(*item), simulate(*item)
    keys = ("fell", "fall_time", "length_s", "speed", "first_caution", "first_imminent")
    return all(a.get(k) == b.get(k) for k in keys), {k: (a.get(k), b.get(k)) for k in keys}


if __name__ == "__main__":
    os.makedirs(OUTD, exist_ok=True)
    old_rows = []
    if ADD:
        old_rows = list(csv.DictReader(open(ROWS)))
        have = {r["cond"] for r in old_rows}
        TODO[:] = [c for c in CONDS if c["name"] not in have]
        args.n = max(int(r["episode"]) for r in old_rows) + 1
        print(f"--add: {len(old_rows)} saved rows; new conditions: {[c['name'] for c in TODO] or 'none'}")
        if not TODO:
            summarize(); sys.exit(0)
    plan = rm.make_plan(args.n, args.rec_seed, rm.A.healthy_frac)
    print(f"reflex test: {args.n} fresh episodes (seed {args.rec_seed}), model {args.model}, {len(CONDS)} reflex conditions, "
          f"{args.workers} CPU workers")
    t0 = time.time()
    rows, done = [], 0
    with get_context("fork").Pool(args.workers) as pool:
        item = next(p for p in plan if p[2])                           # an episode with a cause
        same, detail = pool.apply(check, (item,))
        print(f"determinism check (episode {item[0]} run twice): {'IDENTICAL - paired test is valid' if same else 'DIFFERENT'}")
        if not same:
            print("  ", detail)
            sys.exit("stopping: the simulation is not repeatable, so a paired comparison would not be fair")
        for res in pool.imap_unordered(job, plan):
            rows += res
            done += 1
            if done % 25 == 0 or done == len(plan):
                el = time.time() - t0
                print(f"  {done}/{len(plan)} episodes   {el / 60:5.1f} min   (about {el / done * (len(plan) - done) / 60:4.0f} min left)", flush=True)
    rows = old_rows + rows
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("episode", "cond", "terrain", "group", "n_causes"), k))
    with open(ROWS, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    shutil.rmtree(TMP, ignore_errors=True)
    print(f"saved {ROWS}  ({len(rows)} rows)\n")
    summarize()
