"""demo_final.py - the FINAL demo set: one self-explaining video per fault x terrain.

Every video shows the SAME episode twice (left: no system, right: our system) and carries a description panel, so nobody
needs a second video or a caption:
  * terrain (slope angle / step size / bump height), the fault with its REAL size (N, kg, ms, friction, motor %), the time
    window in which it was applied, live values of every fault channel, the alarm thresholds, and the sequence of actions
    our robot has taken so far (stand still -> walk again -> crouch).
  * the live chance curves (3 s and 1 s), alarm strip and action bar are the ones from design_video.py.

Which episode?  A FIXED rule, applied in episode order to the episodes that fell without the system (nothing is chosen by eye):
    tier 1  our robot shows ALL THREE actions in one run (stands still, walks again, crouches)
    tier 2  our robot stands still and walks again, and does not fall (a prevented fall)
    tier 3  our robot crouches and still falls (the softer fall)
  the best tier found among the first --scan candidates is used, and the card says which tier it is.  If a fault/terrain pair
  has no such episode it is skipped and listed (we never make one up).  Every video is re-checked against the rows file
  (WARNING if the fall result differs) and for visibility (share of frames in which terrain hides the robot is printed; the
  camera rises automatically when that happens).

    python3 mujoco/demo_final.py --source map2                       # push, payload, delay, weak motor x all terrains
    python3 mujoco/demo_final.py --source final                      # slip x all terrains (the 300-robot run has slip)
    python3 mujoco/demo_final.py --source map2 --faults push --terrains stairs_up --list     # only show what would be picked
Videos go to demo/final/ (separate from demo/design/), plus demo/final/INDEX.md.
"""
import argparse
import csv
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import design_video as V                                    # noqa: E402

OUT = os.path.join(V.ROOT, "demo", "final")
FAULTS = {"map2": ["push", "payload", "delay", "weak_motor"], "final": ["slip"]}
TERRAINS = ["flat", "rough", "slope_up", "slope_down", "stairs_up", "stairs_down"]
TERRAIN_TEXT = {"flat": "flat ground", "rough": "rough ground: random bumps 1-6 cm",
                "slope_up": "slope UP, 14 degrees (25 % grade)", "slope_down": "slope DOWN, 14 degrees (25 % grade)",
                "stairs_up": "stairs UP: steps 8 cm high, 31 cm deep", "stairs_down": "stairs DOWN: steps 8 cm high, 31 cm deep"}
FAULT_NAME = {"push": "Push", "payload": "Extra load on the back", "delay": "Motor delay", "weak_motor": "Weak leg motor",
              "slip": "Slippery floor"}
PHASE = {1: "stand still (safe policy)", 2: "crouch", 3: "walk again"}
TIER_TEXT = {1: "ours stands still, walks again AND crouches in this one run",
             2: "ours stands still, then walks again: the fall is prevented",
             3: "ours crouches, but the fall cannot be stopped"}
OUTCOME = {"none": "no fall (prevented)", "contact": "sat down after crouching (softer fall)",
           "tilt": "tipped over even after crouching"}


def outcome_of(row):
    """what happened to OUR robot, from the rows file (the checked truth)."""
    if not row:
        return ""
    if int(float(row["fell"])) == 0:
        return OUTCOME["none"]
    return OUTCOME.get(row.get("reason", ""), "fell")


# ------------------------------------------------------------------ pure logic (tested without MuJoCo)
def has_all_phases(act):
    """stand still (1), crouch (2) and walk again (3) all occur in the action series (any order)."""
    return {1, 2, 3} <= {int(a) for a in act}


def phases_in_order(act):
    """the actions taken, in order, repeats removed, plain walking (0) left out: e.g. [1, 3, 2]."""
    out = []
    for a in act:
        a = int(a)
        if a != 0 and (not out or out[-1] != a):
            out.append(a)
    return out


def tier_of(none_fell, ours_fell, act):
    """1 / 2 / 3 as in the module docstring, or 0 if the episode shows none of them."""
    if not none_fell:
        return 0
    if has_all_phases(act):
        return 1
    ph = set(int(a) for a in act)
    if not ours_fell and {1, 3} <= ph:
        return 2
    if ours_fell and 2 in ph:
        return 3
    return 0


def choose(scanned):
    """scanned = [(episode, none_fell, ours_fell, act)] in episode order -> (episode, tier) of the best tier, the FIRST
    episode in that tier; None if no episode qualifies."""
    best = None
    for e, nf, of, act in scanned:
        t = tier_of(bool(nf), bool(of), act)
        if t and (best is None or t < best[1]):
            best = (e, t)
    return best


def cause_info(fault, log, dt, scen=None, row=None):
    """the ONE cause of this episode with its SET size and time window (not live values).
    scen = the scenario entry {"s","onset","dur"} if the run has one (wider map); otherwise read from the log."""
    import map2_study as M2
    idx_of = {"push": lambda x: np.linalg.norm(x["push_w"]) > 1.0, "delay": lambda x: x["lag_ms"] > 20,
              "payload": lambda x: x["kg"] > 0.5, "slip": lambda x: x["mu"] < 0.5}
    idx = [i for i, x in enumerate(log) if idx_of[fault](x)] if fault in idx_of else []
    t0 = t1 = None
    if scen:
        t0 = float(scen["onset"])
        d = float(scen.get("dur", float("inf")))
        t1 = t0 + d if np.isfinite(d) and t0 + d < len(log) * dt - 0.05 else None
    elif idx:
        t0 = idx[0] * dt
        t1 = (idx[-1] + 1) * dt if idx[-1] < len(log) - 2 else None
    if fault == "push":
        size = f"{max((float(np.linalg.norm(x['push_w'])) for x in log), default=0.0):.0f} N"
        name = f"Push {size}"
    elif fault == "delay":
        name = f"Motor delay {max((x['lag_ms'] for x in log), default=0.0):.0f} ms"
    elif fault == "payload":
        name = f"Extra load {max((x['kg'] for x in log), default=0.0):.0f} kg on the back"
    elif fault == "slip":
        name = f"Slippery floor, friction {log[0]['mu']:.2f} -> {min(x['mu'] for x in log):.2f}"
    else:
        s_ = float((scen or {}).get("s", (row or {}).get("sc_s") or 0))
        name = f"Weak leg motor, {M2.real_size('weak_motor', s_)} of its strength"
    dur = f" for {t1 - t0:.1f} s" if (t0 is not None and t1 is not None) else ""
    win = (f"on from t = {t0:.1f} s to {t1:.1f} s" if t1 is not None else f"on from t = {t0:.1f} s to the end") \
        if t0 is not None else ""
    return {"name": name, "t0": t0, "t1": t1, "head": name + dur, "win": win}


def cause_status(c, t):
    """what the cause is doing at time t, always with its SET size."""
    if c["t0"] is None:
        return c["name"]
    if t < c["t0"]:
        return f"{c['head']}: starts at t = {c['t0']:.1f} s"
    if c["t1"] is None or t < c["t1"]:
        return f"{c['name']}: ON now"
    return f"{c['head']}: over (was on {c['t0']:.1f} - {c['t1']:.1f} s)"


class Band:
    """description panel under the videos: terrain + cause (left), cause status + what our robot did (right)."""

    def __init__(self, W, h, fonts, cause, terrain, ep_line, rule_line, act1, dt):
        self.W, self.h, self.f = W, h, fonts
        self.c, self.terrain, self.ep_line, self.rule_line = cause, terrain, ep_line, rule_line
        self.act, self.dt = act1, dt

    def foot(self, k):
        return f"t = {k * self.dt:5.1f} s     {cause_status(self.c, k * self.dt)}"

    def image(self, k, k0, k1):
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (self.W, self.h), (246, 247, 249))
        dr = ImageDraw.Draw(img)
        ink, mut, red = V.COLORS["ink"], V.COLORS["muted"], V.COLORS["fell"]
        big, mid, sm = self.f["mid"], self.f["small"], self.f["tiny"]
        x = 24
        dr.text((x, 10), "THE TEST", fill=mut, font=sm)
        dr.text((x, 32), f"Terrain: {TERRAIN_TEXT[self.terrain]}", fill=ink, font=big)
        dr.text((x, 66), f"Cause: {self.c['head']}", fill=red, font=big)
        dr.text((x, 100), self.c["win"], fill=ink, font=mid)
        dr.text((x, 130), self.ep_line, fill=mut, font=sm)
        dr.text((x, 152), self.rule_line, fill=mut, font=sm)
        X, Wr = V.PANEL_W + 24, V.PANEL_W - 48
        t = k * self.dt
        st = cause_status(self.c, t)
        on = self.c["t0"] is not None and t >= self.c["t0"] and (self.c["t1"] is None or t < self.c["t1"])
        dr.text((X, 10), "CAUSE NOW", fill=mut, font=sm)
        dr.text((X, 32), st, fill=red if on else ink, font=big)
        dr.text((X, 70), "caution alarm -> stand still;  imminent alarm -> crouch;  alarm over -> walk again",
                fill=mut, font=sm)
        dr.text((X, 100), "Our robot so far:", fill=mut, font=sm)
        seq = phases_in_order(self.act[: min(k1, len(self.act) - 1) + 1])
        chips = [(PHASE[p], {1: V.COLORS["caution"], 2: V.COLORS["imminent"], 3: V.COLORS["back"]}[p]) for p in seq]
        if not chips:
            dr.text((X, 126), "walking normally", fill=ink, font=mid)
        widths = [int(dr.textlength(tx, font=mid)) + 20 for tx, _ in chips]
        gap = 26
        first = 0                                              # drop the oldest chips if they do not fit
        while first < len(chips) and sum(widths[first:]) + gap * (len(chips) - first) + 30 > Wr:
            first += 1
        xx = X
        if first:
            dr.text((xx, 126), "...", fill=mut, font=mid)
            xx += 30
        for j in range(first, len(chips)):
            tx, col = chips[j]
            dr.rounded_rectangle([xx, 124, xx + widths[j], 156], radius=14, fill=col)
            dr.text((xx + 10, 127), tx, fill="white", font=mid)
            xx += widths[j]
            if j < len(chips) - 1:
                dr.text((xx + 7, 126), ">", fill=ink, font=mid)
                xx += gap
        dr.line([V.PANEL_W, 0, V.PANEL_W, self.h], fill=(209, 213, 219), width=3)
        return np.asarray(img)


def make_band_factory(terrain, ep_line, rule_line, fault, row, scen=None):
    def factory(r0, r1, log0, log1, st0, st1, thr):
        dt = 0.02
        ser = V.series(log1, st1, None, True)
        cause = cause_info(fault, log1, dt, scen, row)
        fonts = {"mid": V._font(26, True), "small": V._font(22), "tiny": V._font(18)}
        return Band(2 * V.PANEL_W, 180, fonts, cause, terrain, ep_line, rule_line, ser["act"], dt)
    return factory


# ------------------------------------------------------------------ the run
def scan_cache_path(source, faults):
    return os.path.join(OUT, f"scan_{source}_{'-'.join(faults)}.json")      # one file per run: parallel runs are safe


def scan_pair(R, S, SC, plan, conds, design, rows, fault, terrain, n_scan, cache):
    """simulate (our design only) the first n_scan episodes that fell without the system; record the action series."""
    none = {int(r["episode"]): r for r in rows if r["cond"] == "none"}
    cands = [e for e in sorted(none) if V._single_fault(none[e]) == fault and none[e]["terrain"] == terrain
             and int(float(none[e]["fell"])) == 1][:n_scan]
    out = []
    for e in cands:
        key = str(e)
        if key not in cache:
            res, log, st, _ = V.run_logged(R, S, SC, plan[e], conds[design])
            fall = int(round(float(res["fall_time"]) / R.g.DT)) if res.get("fell") else None
            act = V.series(log, st, fall, True)["act"]
            cache[key] = {"fell": int(res["fell"]), "act": [int(a) for a in act[::5]]}   # every 5th step is enough for phases
        c = cache[key]
        out.append((e, 1, c["fell"], c["act"]))
        if tier_of(True, bool(c["fell"]), c["act"]) == 1:                                # best tier found: stop scanning
            break
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", choices=["map2", "final"], default="map2")
    ap.add_argument("--faults", nargs="*", default=None)
    ap.add_argument("--terrains", nargs="*", default=None)
    ap.add_argument("--scan", type=int, default=25, help="candidates tried per fault x terrain")
    ap.add_argument("--list", action="store_true", help="only scan and print the picks, make no video")
    ap.add_argument("--force", action="store_true", help="make videos again even if they exist")
    ap.add_argument("--cam", type=float, nargs=2, default=[2.8, -24.0], metavar=("DIST", "ELEV"), help="camera distance, elevation")
    ap.add_argument("--fps", type=int, default=25)
    a = ap.parse_args(argv)
    sys.argv = [sys.argv[0]]
    R, S, SC, plan, conds, design = V.setup(a.source)
    rows_path = os.path.join(V.RES, V.SOURCES[a.source]["rows"])
    rows = list(csv.DictReader(open(rows_path)))
    rowmap = {(int(r["episode"]), r["cond"]): r for r in rows}
    os.makedirs(OUT, exist_ok=True)
    faults = a.faults or FAULTS[a.source]
    cp = scan_cache_path(a.source, faults)
    cache = json.load(open(cp)) if os.path.exists(cp) else {}
    # cache is only valid for the same design: store the name with it
    if cache.get("_design") != design:
        cache = {"_design": design}
    manifest, skipped = [], []
    for fault in faults:
        for terrain in (a.terrains or TERRAINS):
            scanned = scan_pair(R, S, SC, plan, conds, design, rows, fault, terrain, a.scan, cache)
            json.dump(cache, open(cp, "w"))
            pick = choose(scanned)
            if pick is None:
                skipped.append(f"{fault}/{terrain}: no episode with a stop+walk-again, or a crouch, among {len(scanned)} candidates")
                print("skip", skipped[-1], flush=True)
                continue
            e, tier = pick
            item = plan[e]
            name = f"{fault}_{terrain}_tier{tier}_ep{e:04d}"
            out = os.path.join(OUT, name + ".mp4")
            print(f"{fault:10s} {terrain:11s} -> episode {e}, tier {tier}: {TIER_TEXT[tier]}", flush=True)
            if a.list:
                continue
            row0 = rowmap.get((e, "none"), {})
            ep_line = (f"Episode {e} of {V.SOURCES[a.source]['n']} (seed {V.SOURCES[a.source]['seed']}); "
                       f"same robot, terrain, fault and sensor noise on both sides")
            rule_line = f"Picked by a fixed rule, not by eye: {TIER_TEXT[tier]}"
            V.CAPTION["text"] = "same robot, same terrain, same cause; only the switch differs"
            if os.path.exists(out) and os.path.getsize(out) > 0 and not a.force:
                print("   (video exists: kept; use --force to remake)", flush=True)
                vis = None
            else:
                r0, r1 = V.make_video(R, S, SC, item, conds[design], "final", out, a.fps, "real",
                                      band_factory=make_band_factory(terrain, ep_line, rule_line, fault, row0, R.rm.SCEN.get(item[0])),
                                      cam=tuple(a.cam))
                vis = dict(V.VIS)
                for who, r, cn in (("no system", r0, "none"), ("ours", r1, design)):
                    ref = rowmap.get((e, cn))
                    same = ref is None or int(float(ref["fell"])) == int(r["fell"])
                    print(f"   {who:9s} fell={r['fell']}  {r.get('reason', '')}" + ("" if same else "   WARNING: differs from the rows file"))
                if vis.get("hidden_pct") is not None:
                    flag = "" if vis["hidden_pct"] < 5 else "   CHECK: robot hidden in more than 5 % of frames"
                    print(f"   robot in clear view in {100 - vis['hidden_pct']:.0f} % of frames{flag}", flush=True)
                else:
                    print("   (visibility could not be checked)", flush=True)
            V.CAPTION["text"] = ""
            manifest.append(dict(file=name + ".mp4", fault=fault, terrain=terrain, episode=e, tier=tier, vis=vis,
                                 rule=TIER_TEXT[tier], outcome=outcome_of(rowmap.get((e, design)))))
    mp = os.path.join(OUT, f"manifest_{a.source}_{'-'.join(faults)}" + (f"_{'-'.join(a.terrains)}" if a.terrains else "") + ".json")
    if not a.list:
        json.dump(dict(items=manifest, skipped=skipped), open(mp, "w"), indent=1)
        write_index()
    print(f"done: {len(manifest)} videos, {len(skipped)} skipped -> {OUT}")
    for x in skipped:
        print("   skipped:", x)


def vis_from_logs():
    """{(fault, terrain): hidden_pct} from the 'robot in clear view' lines in demo/final/log_*.txt (for kept videos)."""
    import re
    out = {}
    for fn in os.listdir(OUT):
        if not (fn.startswith("log_") and fn.endswith(".txt")):
            continue
        cur = None
        for line in open(os.path.join(OUT, fn), errors="ignore"):
            m = re.match(r"^(\w+)\s+(\w+)\s+-> episode", line)
            if m:
                cur = (m.group(1), m.group(2))
            m = re.search(r"robot in clear view in (\d+) %", line)
            if m and cur:
                out[cur] = 100.0 - float(m.group(1))
    return out


def write_index():
    """one line per fault x terrain; if several runs made the same pair, the newest manifest wins."""
    best, skipped = {}, []
    logged = vis_from_logs()
    files = [fn for fn in os.listdir(OUT) if fn.startswith("manifest_") and fn.endswith(".json") and not fn.startswith("manifest_final")]
    for fn in sorted(files, key=lambda f: os.path.getmtime(os.path.join(OUT, f))):
        d = json.load(open(os.path.join(OUT, fn)))
        for it in d["items"]:
            old = best.get((it["fault"], it["terrain"]), {})
            if it.get("vis") is None and old.get("vis") is not None and old.get("file") == it["file"]:
                it = dict(it, vis=old["vis"])                         # a 'kept' video keeps its earlier check
            if it.get("vis") is None and (it["fault"], it["terrain"]) in logged:
                it = dict(it, vis={"hidden_pct": logged[(it["fault"], it["terrain"])]})
            best[(it["fault"], it["terrain"])] = it
        skipped += d["skipped"]
    order = {f: i for i, f in enumerate(FAULTS["map2"])}
    items = sorted(best.values(), key=lambda it: (order.get(it["fault"], 9), TERRAINS.index(it["terrain"])))
    L = ["# Final demo videos", "",
         "Each video: left = robot without our system, right = same robot with our system; description panel under the video.",
         "Episodes are picked by a fixed rule (tier 1 = stand still + walk again + crouch in one run; tier 2 = stand still + walk "
         "again, fall prevented; tier 3 = crouch, the fall cannot be stopped). The robot without our system falls in every video.", "",
         "| cause | terrain | tier | our robot | file | robot in clear view |", "|---|---|---|---|---|---|"]
    for it in items:
        v = it.get("vis") or {}
        vp = f"{100 - v['hidden_pct']:.0f} %" if v.get("hidden_pct") is not None else "-"
        L.append(f"| {FAULT_NAME[it['fault']]} | {it['terrain']} | {it['tier']} | {it.get('outcome', '')} | {it['file']} | {vp} |")
    n = {k: sum(1 for it in items if it.get("outcome") == v) for k, v in OUTCOME.items()}
    L += ["", f"Our robot: {n['none']} no fall, {n['contact']} sat down after crouching, {n['tilt']} tipped over even after "
          f"crouching (of {len(items)}). These are demo examples picked by the rule above, not a statistic."]
    if skipped:
        L += ["", "No example found (not made up):", ""] + [f"- {x}" for x in skipped]
    L += ["", "Slip: no video. In the 300-robot test, slip alone caused no fall (0 of 6 runs, one per terrain, also without "
          "our system); every slip fall there came with another cause at the same time, so a 'slip' demo would not be fair."]
    open(os.path.join(OUT, "INDEX.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
