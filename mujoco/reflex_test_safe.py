"""reflex_test_safe.py - does a LEARNED SAFE POLICY, switched on by the fall alarm, prevent more falls than the
hand-made reflexes?  (MuJoCo, paired episodes)

This is a NEW file.  reflex_test.py and everything else in the repo stay unchanged.

    python3 mujoco/reflex_test_safe.py --n 60  --rec_seed 9401      (quick DEV run: choose a checkpoint, a few minutes)
    python3 mujoco/reflex_test_safe.py --n 600 --rec_seed 9302      (FINAL run, once, fresh seed, 30-60 min)
    python3 mujoco/reflex_test_safe.py --rec_seed 9302 --summary_only   (print the tables again from the saved rows)

Needs  mujoco/policy_safe.npz  (made by export_safe_policy.py from the Isaac fine-tune, see isaac/safe_policy/README.md).

WHAT IS COMPARED  (every episode is run once without a reflex and once per condition, with the SAME random numbers,
so any difference is the reflex; until the reflex starts the robot moves exactly the same)

  reference rows, re-run on the new seed so the comparison is fair
    STOP  @ caution                       walking command -> 0, walking policy stays in control
    COMBO STOP@caution+BRACE@imminent     the best hand-made reflex of the first test
    ORACLE STOP  1.0 s before             perfect warning, hand-made stop
  new rows
    LIMIT risk speed governor             NO new policy: the walking command is scaled down smoothly as the
                                          3-s fall chance rises (1.0 at <= 0.5 x caution threshold, 0 at >= 2 x)
    SAFE @ imminent                       swap to the safe policy, command 0
    SAFE @ caution                        swap to the safe policy, command 0
    SAFE-COMBO slow@caution+stand@imminent  CAUTION: safe policy, walking command capped at 0.2 m/s
                                          IMMINENT: safe policy, command 0          <- PRIMARY condition
    ORACLE SAFE 1.0 s / 0.5 s before      perfect warning with the safe policy: what the policy itself can do

The swap blends the two policies' actions over 0.1 s (5 steps), hands back over 0.3 s (15 steps).  The reflex stays on
while the alarm is on and for at least 1 s, and is released 1 s after the alarm went off (same rule as reflex_test.py).

PRE-DECLARED (written before any safe-policy result exists)
  primary condition : SAFE-COMBO slow@caution+stand@imminent
  primary tests     : (A) among the falls without a reflex: primary vs COMBO, McNemar exact
                      (B) all episodes: primary vs no reflex, falls prevented vs falls caused, McNemar exact
  every other row   : exploratory, reported in full; with 6 exploratory comparisons use p < 0.05 / 6 = 0.008
  seeds             : 9301 was used by the first reflex test -> refused here (use --allow_seen_seed to override).
                      Choose the checkpoint on a DEV seed (e.g. 9401).  Run the FINAL seed (9302) once.

Output: results/reflex/reflexsafe_<model>_seed<seed>_rows.csv  and  ..._summary.txt / .json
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
from math import comb  # noqa: E402
from multiprocessing import get_context  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

SEEN_SEEDS = {9301}                 # used by reflex_test.py: its results have been seen
PRIMARY = "SAFE-COMBO slow@caution+stand@imminent"
REF_COMBO = "COMBO STOP@caution+BRACE@imminent"
REF_STOP = "STOP  @ caution"

CONDS = [
    dict(name=REF_STOP, chans={"stop": "caution"}),
    dict(name=REF_COMBO, chans={"stop": "caution", "brace": "imminent"}),
    dict(name="ORACLE STOP  1.0 s before", chans={"stop": "oracle"}, lead=50),
    dict(name="LIMIT risk speed governor", chans={"limit": "always"}),
    dict(name="SAFE @ imminent", chans={"safe": "imminent"}),
    dict(name="SAFE @ caution", chans={"safe": "caution"}),
    dict(name=PRIMARY, chans={"slow": "caution", "safe": "imminent"}),
    dict(name="ORACLE SAFE 1.0 s before", chans={"safe": "oracle"}, lead=50),
    dict(name="ORACLE SAFE 0.5 s before", chans={"safe": "oracle"}, lead=25),
]
for _c in CONDS:
    _c.setdefault("lat", 0)

MIN_ON, OFF_HOLD, RAMP_IN, RAMP_OUT = 50, 50, 5, 15           # control steps of 20 ms
SLOW_V = 0.2                                                  # m/s cap of the CAUTION level of the safe policy
GOV_LO, GOV_HI = 0.5, 2.0                                     # governor: full speed below 0.5 x thr, zero above 2 x thr

# filled in by setup() (needs MuJoCo); the tests put fakes here
args = None
rm = g = PRED = SAFE = A_BRACE = None


# ================================================================================ pure logic (no MuJoCo needed)
def governor_scale(c3, cthr):
    """speed factor from the 3-s fall chance c3: 1 up to GOV_LO*cthr, falling linearly to 0 at GOV_HI*cthr."""
    return float(np.clip((GOV_HI * cthr - c3) / ((GOV_HI - GOV_LO) * cthr), 0.0, 1.0))


def cap_speed(cmd, vmax):
    n = float(np.linalg.norm(cmd))
    return np.array(cmd, dtype=float) if n <= vmax else np.array(cmd, dtype=float) * (vmax / n)


def mcnemar_exact(b, c):
    """two-sided exact p for b : c discordant pairs (binomial test, p0 = 0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def wilson(k, n, z=1.96):
    """Wilson 95 % interval for k of n, in percent."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


class Alarm:
    """the same rule as np_predictor.alarms(): on after `hold` steps >= thr, off below hyst * thr."""
    def __init__(self, thr, hold, hyst):
        self.thr, self.hold, self.hyst, self.on, self.run = thr, hold, hyst, False, 0

    def update(self, v):
        self.run = self.run + 1 if v >= self.thr else 0
        if not self.on and self.run >= self.hold:
            self.on = True
        elif self.on and v < self.hyst * self.thr:
            self.on = False
        return self.on


class Reflex:
    """The switching state machine.  `sim` only needs: cmd_xy (2,), heading, yaw().

    chans = {kind: level}   kind  in stop / brace / safe / slow / limit
                            level in caution / imminent / oracle / always (limit only)
    update() is called once per control step BEFORE the simulator steps.  It changes the walking command and sets the
    blend weights w_safe (safe policy) and w_brace (hand-made crouch) that the policy wrapper uses.
    """
    def __init__(self, sim, chans, lat, oracle_step, cthr):
        self.sim, self.lat, self.cthr = sim, lat, cthr
        self.ch = {n: dict(level=lv, pending=(oracle_step if lv == "oracle" else None), active=False,
                           since=None, off_since=None) for n, lv in chans.items() if n != "limit"}
        self.gov = "limit" in chans
        self.w_safe = self.w_brace = 0.0
        self.n_trig, self.trig_k, self.n_active, self.gov_min = 0, None, 0, 1.0
        self.saved, self.mode = None, "none"

    def _on(self, name):
        return self.ch.get(name, {}).get("active", False)

    def update(self, k, on, rose, c3):
        any_active = False
        for name, c in self.ch.items():
            lv = c["level"]
            if lv != "oracle" and rose.get(lv) and not c["active"] and c["pending"] is None:
                c["pending"] = k + 1 + self.lat                       # reflex acts from the NEXT control step
            if c["pending"] is not None and k >= c["pending"] and not c["active"]:
                c.update(active=True, since=k, pending=None, off_since=None)
                self.n_trig += 1
                self.trig_k = k if self.trig_k is None else self.trig_k
            if c["active"] and lv != "oracle":                        # an oracle reflex stays on to the end
                if on.get(lv, False):
                    c["off_since"] = None
                elif c["off_since"] is None:
                    c["off_since"] = k
                if k - c["since"] >= MIN_ON and c["off_since"] is not None and k - c["off_since"] >= OFF_HOLD:
                    c["active"] = False
            any_active = any_active or c["active"]

        scale = 1.0
        if self.gov and c3 is not None:
            scale = governor_scale(c3, self.cthr)
            self.gov_min = min(self.gov_min, scale)
            if scale < 0.95:
                any_active = True
                if self.trig_k is None:
                    self.trig_k, self.n_trig = k, 1

        # ---- walking command: zero (stop / safe)  >  capped (slow)  >  scaled (governor)  >  untouched ----
        sim = self.sim
        mode = ("zero" if (self._on("stop") or self._on("safe")) else
                "slow" if self._on("slow") else "scale" if scale < 0.999 else "none")
        if mode != "none" and self.saved is None:
            self.saved = (np.array(sim.cmd_xy, dtype=float), sim.heading)
        if self.saved is not None:
            cmd0, head0 = self.saved
            if mode == "zero":
                if self.mode != "zero":
                    sim.heading = sim.yaw()                            # stand still, do not turn
                sim.cmd_xy = np.zeros(2)
            else:
                sim.heading = head0
                if mode == "slow":
                    sim.cmd_xy = cap_speed(cmd0, SLOW_V)
                elif mode == "scale":
                    sim.cmd_xy = cmd0 * scale
                else:
                    sim.cmd_xy = cmd0
                    self.saved = None
        self.mode = mode

        # ---- policy blend weights ----
        want_safe = self._on("safe") or self._on("slow")
        self.w_safe = min(1.0, self.w_safe + 1.0 / RAMP_IN) if want_safe else max(0.0, self.w_safe - 1.0 / RAMP_OUT)
        self.w_brace = (min(1.0, self.w_brace + 1.0 / RAMP_IN) if self._on("brace")
                        else max(0.0, self.w_brace - 1.0 / RAMP_OUT))
        if any_active:
            self.n_active += 1


# ================================================================================ simulation (needs MuJoCo)
def setup(a):
    """load the simulator, the fall predictor and the safe policy (called once, before the workers fork)."""
    global args, rm, g, PRED, SAFE, A_BRACE
    args = a
    tmp = tempfile.mkdtemp(prefix="go2reflexsafe_")
    argv = sys.argv
    sys.argv = [argv[0], "--out", tmp, "--rec_seed", str(a.rec_seed), "--workers", "1"]
    import record_mujoco as _rm                  # the recorder's own episode code, unchanged
    sys.argv = argv
    import go2_mj as _g
    from np_predictor import NumpyLSTM
    rm, g = _rm, _g
    PRED = NumpyLSTM(os.path.join(HERE, "predictors", f"{a.model}.npz"))
    if not os.path.exists(a.safe_policy):
        raise SystemExit(f"safe policy not found: {a.safe_policy}\n"
                         f"make it with  export_safe_policy.py  (see isaac/safe_policy/README.md)")
    SAFE = g.Policy(a.safe_policy)
    walk = g.Policy()
    n_in = SAFE.W[0].shape[1]
    if n_in != walk.W[0].shape[1] or SAFE.W[-1].shape[0] != walk.W[-1].shape[0]:
        raise SystemExit(f"safe policy shape {SAFE.W[0].shape[1]}->{SAFE.W[-1].shape[0]} does not match the walking "
                         f"policy {walk.W[0].shape[1]}->{walk.W[-1].shape[0]}")
    brace = g.DEFAULT + np.array([0.15, -0.15, 0.15, -0.15, 0.15, 0.15, 0.15, 0.15, -0.25, -0.25, -0.25, -0.25])
    A_BRACE = (brace - g.DEFAULT) / g.ACTION_SCALE
    return tmp


def simulate(i, terrain, group, cond=None, oracle_step=None):
    sim = rm.get_sim(terrain)
    pol = sim.policy
    buf = []
    al = {"caution": Alarm(PRED.caution_thr, PRED.hold, PRED.hyst), "imminent": Alarm(PRED.imminent_thr, PRED.hold, PRED.hyst)}
    first = {"caution": None, "imminent": None}
    ref = Reflex(sim, cond["chans"], cond["lat"], oracle_step, PRED.caution_thr) if cond else None

    def policy(obs):
        a = pol(obs)
        if ref.w_safe > 0:
            a = (1.0 - ref.w_safe) * a + ref.w_safe * SAFE(obs)
        if ref.w_brace > 0:
            a = (1.0 - ref.w_brace) * a + ref.w_brace * A_BRACE
        return a

    orig = type(sim).step

    def step(push_body=None):
        k = sim.k
        s = sim.sensors()
        buf.append(np.concatenate([s["gyro"], s["acc"], s["proj_grav"], s["joint_pos"], s["joint_vel"]]))
        if len(buf) > PRED.win:
            buf.pop(0)
        on, rose, c3 = {}, {}, None
        if len(buf) == PRED.win:
            D = PRED.danger(np.asarray(buf)[:, PRED.cols][None])
            C = 1.0 - np.cumprod(1.0 - D, axis=1)
            c3 = float(C[0, -1])
            for name, col in (("caution", -1), ("imminent", 9)):
                was = al[name].on
                on[name] = al[name].update(float(C[0, col]))
                rose[name] = on[name] and not was
                if on[name] and first[name] is None:
                    first[name] = k
        if ref is not None:
            ref.update(k, on, rose, c3)
        return orig(sim, push_body)

    sim.step = step
    if ref is not None and ("brace" in cond["chans"] or "safe" in cond["chans"] or "slow" in cond["chans"]):
        sim.policy = policy
    try:
        kind, row = rm.run_episode((i, terrain, group))
    finally:
        del sim.step
        sim.policy = pol
    res = {"kind": kind, "first_caution": first["caution"], "first_imminent": first["imminent"],
           "n_trig": ref.n_trig if ref else 0, "trig_t": ref.trig_k * g.DT if ref and ref.trig_k is not None else "",
           "active_s": ref.n_active * g.DT if ref else 0.0, "gov_min": ref.gov_min if ref else 1.0}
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
    rows = [dict(meta, cond="none", **base)]
    for c in CONDS:
        levels = list(c["chans"].values())
        if "oracle" in levels:
            if not base["fell"]:
                continue
            ks = int(round(float(base["fall_time"]) / g.DT)) - c["lead"]
            if ks < PRED.win:
                continue
            r = simulate(i, terrain, group, c, oracle_step=ks)
        elif "always" in levels:                                      # governor: acts below the alarm level
            r = simulate(i, terrain, group, c)
        elif all(base[f"first_{lv}"] is None for lv in levels):
            r = dict(base, n_trig=0, trig_t="", active_s=0.0)         # alarm never on -> identical to the baseline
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


# ================================================================================ tables (no MuJoCo needed)
def summarize(rows_path, outd, stem, model, seed):
    rows = list(csv.DictReader(open(rows_path)))
    by = {}
    for r in rows:
        by.setdefault(r["episode"], {})[r["cond"]] = r
    f = lambda r, k: float(r[k]) if r.get(k, "") not in ("", "nan", "None") else np.nan
    pct = lambda v: 100.0 * np.mean(v) if len(v) else np.nan
    base_all = [e["none"] for e in by.values() if "none" in e]
    nF = sum(int(b["fell"]) for b in base_all)
    L = [f"SAFE-POLICY REFLEX TEST  model {model}  ({len(by)} paired episodes, MuJoCo, fresh seed {seed})", "",
         f"baseline (no reflex): {nF} falls / {len(base_all)} episodes "
         f"(tipping {sum(b['reason'] == 'tilt' for b in base_all)}, sinking {sum(b['reason'] == 'contact' for b in base_all)}); "
         f"healthy {sum(int(b['n_causes']) == 0 for b in base_all)}", "",
         "FALLS (episodes that fell without a reflex)",
         f"  {'condition':40s} {'falls':>5s} {'PREVENTED %':>12s} {'95 % CI':>13s} {'later %':>8s} {'gain s':>7s} "
         f"{'tipping prev.%':>14s} {'sinking prev.%':>14s}"]
    out = {"model": model, "seed": seed, "episodes": len(by), "primary": PRIMARY, "conditions": {}}
    for c in CONDS:
        nm = c["name"]
        P = [(e["none"], e[nm]) for e in by.values() if nm in e and "none" in e and int(e["none"]["fell"]) == 1]
        if not P:
            continue
        n = len(P)
        prev = [int(r["fell"]) == 0 for b, r in P]
        later = [int(r["fell"]) == 1 and f(r, "fall_time") > f(b, "fall_time") + 0.2 for b, r in P]
        gain = [f(r, "fall_time") - f(b, "fall_time") for (b, r), l in zip(P, later) if l]
        tp = [p for (b, r), p in zip(P, prev) if b["reason"] == "tilt"]
        sk = [p for (b, r), p in zip(P, prev) if b["reason"] == "contact"]
        lo, hi = wilson(sum(prev), n)
        rec = {"falls": n, "prevented_%": pct(prev), "ci95": [lo, hi], "later_%": pct(later),
               "mean_gain_s": float(np.mean(gain)) if gain else np.nan,
               "tipping_prevented_%": pct(tp), "sinking_prevented_%": pct(sk)}
        out["conditions"][nm] = rec
        star = "  <- PRIMARY" if nm == PRIMARY else ""
        L.append(f"  {nm:40s} {n:5d} {rec['prevented_%']:11.1f}% [{lo:5.1f},{hi:5.1f}] {rec['later_%']:7.1f}% "
                 f"{rec['mean_gain_s']:7.2f} {rec['tipping_prevented_%']:13.1f}% {rec['sinking_prevented_%']:13.1f}%{star}")
    L += ["", "COST: robots that did NOT fall without a reflex",
          f"  {'condition':40s} {'robots':>6s} {'started %':>10s} {'healthy: started %':>19s} {'CAUSED a fall %':>16s} "
          f"{'speed lost m/s':>15s} {'reflex on, s':>12s}"]
    for c in CONDS:
        nm = c["name"]
        if "oracle" in c["chans"].values():
            continue
        P = [(e["none"], e[nm]) for e in by.values() if nm in e and "none" in e and int(e["none"]["fell"]) == 0]
        if not P:
            continue
        trig = [int(r["n_trig"]) > 0 for b, r in P]
        hl = [int(r["n_trig"]) > 0 for b, r in P if int(b["n_causes"]) == 0]
        caused = [int(r["fell"]) == 1 for b, r in P]
        lost = [f(b, "speed") - f(r, "speed") for (b, r), t in zip(P, trig) if t]
        on_s = [f(r, "active_s") for (b, r), t in zip(P, trig) if t]
        rec = out["conditions"].setdefault(nm, {})
        rec.update({"survivors": len(P), "started_%": pct(trig), "healthy_started_%": pct(hl),
                    "caused_fall_%": pct(caused), "speed_lost_mps": float(np.mean(lost)) if lost else 0.0,
                    "reflex_on_s": float(np.mean(on_s)) if on_s else 0.0})
        L.append(f"  {nm:40s} {len(P):6d} {rec['started_%']:9.1f}% {rec['healthy_started_%']:18.1f}% "
                 f"{rec['caused_fall_%']:15.1f}% {rec['speed_lost_mps']:15.3f} {rec['reflex_on_s']:12.1f}")

    # ---- paired exact tests -------------------------------------------------------------------------------
    eps = sorted(by, key=int)
    fell = lambda nm: {e: int(by[e][nm]["fell"]) for e in eps if nm in by[e]}
    none = fell("none")
    L += ["", "PAIRED TESTS (McNemar exact, two-sided).  PRIMARY = pre-declared; the rest is exploratory.",
          f"  {'condition':40s} {'vs':>6s} {'only it':>8s} {'only ref':>9s} {'p':>9s}"]
    tests = {}
    for c in CONDS:
        nm = c["name"]
        if nm in (REF_STOP, REF_COMBO) or "oracle" in c["chans"].values() or nm not in out["conditions"]:
            continue
        X = fell(nm)
        for refnm, label in ((REF_COMBO, "COMBO"), (REF_STOP, "STOP")):
            R = fell(refnm)
            fallers = [e for e in eps if none.get(e) == 1 and e in X and e in R]
            b = sum(1 for e in fallers if X[e] == 0 and R[e] == 1)
            cc = sum(1 for e in fallers if R[e] == 0 and X[e] == 1)
            p = mcnemar_exact(b, cc)
            tests[f"{nm} vs {label}"] = {"only_it": b, "only_ref": cc, "p": p}
            L.append(f"  {nm:40s} {label:>6s} {b:8d} {cc:9d} {p:9.4f}{'   <- PRIMARY test A' if nm == PRIMARY and label == 'COMBO' else ''}")
        allp = [e for e in eps if e in X and e in none]
        pr = sum(1 for e in allp if none[e] == 1 and X[e] == 0)
        ca = sum(1 for e in allp if none[e] == 0 and X[e] == 1)
        p = mcnemar_exact(pr, ca)
        tests[f"{nm} vs none"] = {"prevented": pr, "caused": ca, "net": pr - ca, "p": p}
        L.append(f"  {nm:40s} {'none':>6s} {pr:8d} {ca:9d} {p:9.4g}   net {pr - ca:+d}"
                 f"{'   <- PRIMARY test B' if nm == PRIMARY else ''}")
    out["tests"] = tests
    L += ["", "Reading guide:",
          "  * PREVENTED = no fall until the 20-s end.  later % / gain s = it still fell, at least 0.2 s later.",
          "  * only it / only ref = episodes (among the falls without a reflex) saved by one condition but not the other;",
          "    for 'none': falls prevented / falls caused over ALL episodes.",
          "  * ORACLE rows = perfect warning: SAFE oracle vs STOP oracle says whether the policy itself is better;",
          "    SAFE caution/imminent vs SAFE oracle says how much is lost to the (imperfect) alarm.",
          "  * tipping vs sinking: sinking falls (legs cannot hold the load) are expected to stay hard."]
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(outd, f"{stem}_summary.txt"), "w").write(txt + "\n")
    json.dump(out, open(os.path.join(outd, f"{stem}_summary.json"), "w"), indent=1, default=float)
    print(f"\nsaved {outd}/{stem}_summary.txt / .json")


# ================================================================================ main
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=600, help="number of fresh episodes")
    ap.add_argument("--rec_seed", type=int, default=9302, help="fresh seed (9301 was used by reflex_test.py)")
    ap.add_argument("--model", default="lstm21")
    ap.add_argument("--safe_policy", default=os.path.join(HERE, "policy_safe.npz"))
    ap.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--summary_only", action="store_true")
    ap.add_argument("--allow_seen_seed", action="store_true", help="allow seed 9301 (results already seen)")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.rec_seed in SEEN_SEEDS and not a.allow_seen_seed:
        raise SystemExit(f"seed {a.rec_seed} was already used and its results have been seen. Use a fresh seed "
                         f"(dev: 9401, final: 9302) or --allow_seen_seed.")
    outd = os.path.join(ROOT, "results", "reflex")
    os.makedirs(outd, exist_ok=True)
    stem = f"reflexsafe_{a.model}_seed{a.rec_seed}"
    rows_path = os.path.join(outd, f"{stem}_rows.csv")
    if a.summary_only:
        summarize(rows_path, outd, stem, a.model, a.rec_seed)
        return
    tmp = setup(a)
    plan = rm.make_plan(a.n, a.rec_seed, rm.A.healthy_frac)
    print(f"safe-policy reflex test: {a.n} fresh episodes (seed {a.rec_seed}), model {a.model}, {len(CONDS)} conditions, "
          f"{a.workers} CPU workers, safe policy {os.path.basename(a.safe_policy)}")
    t0 = time.time()
    rows, done = [], 0
    with get_context("fork").Pool(a.workers) as pool:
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
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("episode", "cond", "terrain", "group", "n_causes"), k))
    with open(rows_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"saved {rows_path}  ({len(rows)} rows)\n")
    summarize(rows_path, outd, stem, a.model, a.rec_seed)


if __name__ == "__main__":
    main()
