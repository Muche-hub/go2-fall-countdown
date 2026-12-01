"""design_video.py - SIDE-BY-SIDE videos of the SAME episode:  left = no reflex (the robot falls),
right = our system (caution alarm -> safe policy, imminent alarm -> crouch, then back to walking).

The simulation is deterministic, so both halves start from exactly the same robot, terrain, fault and noise; the only
difference is the switch.  Episodes are chosen by a FIXED RULE from the rows file of a finished run (the first K
episodes, in episode order, that fell without a reflex and did not fall with the design), not by looking at them.

    # scenario study (motor-delay scenarios, needs the finished test run)
    python3 mujoco/design_video.py --source scenario --k 3
    # the big final run (all faults): prevented falls, and falls that still happened but landed after a crouch
    python3 mujoco/design_video.py --source final --k 2 --also_fell 1
    # one chosen episode
    python3 mujoco/design_video.py --source final --episodes 17

Videos go to demo/design/ (one mp4 per episode).  Needs ffmpeg (sudo apt install ffmpeg) and a working MuJoCo renderer
(the same one demo_video.py uses).  Re-uses demo_video.py's 3D drawing (push arrow, payload box, slippery feet, alarm ring).
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
RES = os.path.join(ROOT, "results", "reflex")

SOURCES = {
    "scenario": dict(rows="scenario_lstm21_seed9304_scen_test_30s_rows.csv", seed=9304, n=400, ep_s=30.0,
                     cells="scenario_lstm21_seed9404_scen_calib_30s_cells.json"),
    "final": dict(rows="reflexstudy2_lstm21_seed9303_final_40s_rows.csv", seed=9303, n=300, ep_s=40.0, cells=None),
    "map": dict(rows="map_lstm21_seed9409_n1140_30s_rows.csv", seed=9409, n=1140, ep_s=30.0, cells=None),
    "map2": dict(rows="map2_lstm21_seed9411_n1290_rows.csv", seed=9411, n=1290, ep_s=30.0, cells=None),
}
HOLD_S = 2.5                    # seconds the last picture stays on screen
CAPTION = {"text": ""}          # optional line in the footer (story videos: fault size and region)
PANEL_W, PANEL_H, HEAD, TL_H, FOOT = 960, 640, 110, 250, 50      # header, 3D view, alarm timeline, footer
COLORS = {"walk": (46, 139, 87), "caution": (224, 155, 45), "imminent": (209, 73, 91), "back": (59, 130, 246),
          "ink": (31, 35, 40), "muted": (107, 114, 128), "fell": (209, 73, 91), "ok": (46, 139, 87),
          "grid": (229, 231, 235), "fault": (232, 234, 238), "safe": (46, 139, 87)}
ACTION_OF = {"walk": 0, "caution": 1, "imminent": 2, "back": 3}
ACTION_TXT = {0: "walking", 1: "safe policy (stand)", 2: "crouch", 3: "back to walking"}
ACTION_COL = {0: (209, 213, 219), 1: COLORS["caution"], 2: COLORS["imminent"], 3: COLORS["back"]}


# ------------------------------------------------------------------ pure helpers (tested without MuJoCo)
def _single_fault(none_row):
    return none_row.get("sc_fault") or (none_row.get("group", "") if "+" not in none_row.get("group", "") else "")


def pick_episodes(rows, design, k=3, also_fell=0, terrain="", fault="", strength=None, dur=None):
    """fixed rule: first k episodes (episode order) that fell without a reflex and NOT with the design; then the first
    `also_fell` episodes that fell in both (to show the crouch before an unpreventable fall)."""
    by = {}
    for r in rows:
        by.setdefault(int(r["episode"]), {})[r["cond"]] = r
    prev, both = [], []
    for e in sorted(by):
        d = by[e]
        if "none" not in d or design not in d or int(float(d["none"]["fell"])) != 1:
            continue
        if terrain and d["none"].get("terrain") != terrain:
            continue
        if fault and _single_fault(d["none"]) != fault:
            continue
        if strength is not None and abs(float(d["none"].get("sc_s") or -9) - strength) > 1e-6:
            continue
        if dur is not None and abs(float(d["none"].get("sc_dur") or -9) - dur) > 1e-6:
            continue
        (prev if int(float(d[design]["fell"])) == 0 else both).append(e)
    return [(e, "prevented") for e in prev[:k]] + [(e, "still fell") for e in both[:also_fell]]


REGION_WORD = {"-": "ROBOT COPES: our system should stay out of the way",
               "P": "PREVENTABLE: our system should stop the fall",
               "U": "NOT PREVENTABLE BY STOPPING: our system should soften the fall"}


def pick_story(rows, design, best, fault, terrain=""):
    """fixed rule, one example per region for one fault (pooled over terrains, labels as in the map):
       '-' robot copes:  no fall without and with our system
       'P' preventable:  fell without, no fall with our system
       'U' not preventable: tipped over without, sat down (trunk contact) with our system
       In each region the first matching episode in episode order.  Returns [(episode, region, s, dur)].
       terrain given: only that terrain, and the box labels come from that terrain's boxes (about 4 robots each)."""
    by = {}
    for r in rows:
        by.setdefault(int(r["episode"]), {})[r["cond"]] = r
    boxes = {}
    for e, d in by.items():
        n = d.get("none")
        if n and n.get("sc_fault") == fault and (not terrain or n.get("terrain") == terrain):
            boxes.setdefault((round(float(n["sc_s"]), 4), float(n["sc_dur"])), []).append(e)
    label = {}
    for key, es in boxes.items():
        falls = [e for e in es if int(float(by[e]["none"]["fell"])) == 1]
        saved = sum(1 for e in falls if best in by[e] and int(float(by[e][best]["fell"])) == 0)
        n = len(es)
        label[key] = "-" if (len(falls) < 0.5 * n or not falls) else ("P" if saved >= 0.5 * len(falls) else "U")
    want = {"-": lambda n, o: int(float(n["fell"])) == 0 and int(float(o["fell"])) == 0,
            "P": lambda n, o: int(float(n["fell"])) == 1 and int(float(o["fell"])) == 0,
            "U": lambda n, o: (int(float(n["fell"])) == 1 and n.get("reason") == "tilt" and int(float(o["fell"])) == 1
                               and o.get("reason") == "contact")}
    out = []
    for reg in ("-", "P", "U"):
        for e in sorted(by):
            d = by[e]
            n = d.get("none")
            if not n or n.get("sc_fault") != fault or design not in d or (terrain and n.get("terrain") != terrain):
                continue
            key = (round(float(n["sc_s"]), 4), float(n["sc_dur"]))
            if label.get(key) == reg and want[reg](n, d[design]):
                out.append((e, reg, key[0], key[1]))
                break
    return out


def has_sequence(act):
    """True if the design's action series shows, in this order: safe policy (1), back to walking (3), crouch (2).
    This is the 'stops, walks again, then crouches' story in ONE episode."""
    want = [1, 3, 2]
    i = 0
    for a_ in act:
        if int(a_) == want[i]:
            i += 1
            if i == len(want):
                return True
    return False


def title_frame(lines, W, H):
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(img)
    y = H // 2 - 40 * len(lines)
    for i, (txt, size, col) in enumerate(lines):
        f = _font(size, bold=(i == 0))
        w = dr.textlength(txt, font=f)
        dr.text(((W - w) / 2, y), txt, fill=col, font=f)
        y += int(size * 1.6)
    return np.asarray(img)


def status_of(st, was_active):
    """text + colour key for the design half, from the reflex state of one control step."""
    if st["w_brace"] > 0.5:
        return "IMMINENT alarm: crouch to soften the fall", "imminent"
    if st["mode"] == "wslow":
        return "CAUTION alarm: slow down (0.15 m/s)", "caution"
    if st["w_safe"] > 0.5 or st["mode"] == "zero":
        return "CAUTION alarm: safe policy, stand still", "caution"
    if was_active:
        return "alarm over: back to normal walking", "back"
    return "walking normally", "walk"


def ring_of(st):
    return "imminent" if st["imminent"] else "caution" if st["caution"] else "safe"


def fault_on(info):
    return bool(np.linalg.norm(info["push_w"]) > 1.0 or info["lag_ms"] > 20 or info["mu"] < 0.5 or info["kg"] > 0.5)


def series(log, st, fall_k, design):
    """everything the timeline needs, per control step: chances, alarm level, what the system did, fault on/off."""
    n = len(log)
    st = (st + [st[-1]] * n)[:n] if st else [{"caution": False, "imminent": False, "mode": "none", "w_safe": 0.0,
                                              "w_brace": 0.0, "cau": np.nan, "imm": np.nan}] * n
    act, was = [], False
    for s_ in st:
        key = status_of(s_, was)[1] if design else "walk"
        was = was or (design and (s_["w_safe"] > 0.5 or s_["w_brace"] > 0.5 or s_["mode"] in ("zero", "wslow")))
        act.append(ACTION_OF[key])
    return {"cau": np.array([s_["cau"] for s_ in st], float), "imm": np.array([s_["imm"] for s_ in st], float),
            "alarm": np.array([2 if s_["imminent"] else 1 if s_["caution"] else 0 for s_ in st]),
            "act": np.array(act), "fault": np.array([fault_on(x) for x in log]), "fall": fall_k, "design": design}


def spans(mask):
    """[(start, end)) index runs where mask is true."""
    out, start = [], None
    for i, v in enumerate(list(mask) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i)); start = None
    return out


# ------------------------------------------------------------------ simulation (needs MuJoCo)
STATE = []
LASTD = {}


def setup(src, model="lstm21"):
    import reflex_test_safe as R
    import reflex_test_study2 as S
    import scenario_study as SC
    cfg = SOURCES[src]
    a = argparse.Namespace(model=model, rec_seed=cfg["seed"],
                           safe_policy=os.path.join(HERE, "policy_safe_final_model17750.npz"))
    if src in ("scenario", "map", "map2"):
        tmp0 = tempfile.mkdtemp(prefix="go2vid_")
        argv0 = sys.argv
        sys.argv = [argv0[0], "--out", tmp0, "--rec_seed", str(cfg["seed"]), "--workers", "1"]
        import record_mujoco_scen as rms
        sys.argv = argv0
        sys.modules["record_mujoco"] = rms
    R.setup(a)
    R.rm.T_STEPS = int(round(cfg["ep_s"] / R.g.DT))
    if src == "scenario":
        cells = [tuple(c) for c in json.load(open(os.path.join(RES, cfg["cells"])))]
        plan, scen = SC.scenario_plan(cfg["n"], cfg["seed"], cells)
        R.rm.SCEN.update(scen)
        conds = SC.build_scen_conds("scen_test")
        design = SC.P_RET3
    elif src == "map2":
        import map_study as M
        import map2_study as M2
        plan, scen = M.map_plan(cfg["n"], cfg["seed"], M2.cells2())
        R.rm.SCEN.update(scen)
        conds = M2.build_conds()
        design = M2.DESIGN
    elif src == "map":
        import map_study as M
        plan, scen = M.map_plan(cfg["n"], cfg["seed"], M.map_cells())
        R.rm.SCEN.update(scen)
        conds = M.build_map_conds()
        design = M.DESIGN
    else:
        plan = R.rm.make_plan(cfg["n"], cfg["seed"], R.rm.A.healthy_frac)
        conds = S.build_conds(False, "final")
        design = S.CR_NAMES["crouch"]

    danger0 = R.PRED.danger

    def danger(x):                                     # keep the predictor's output of this step for the timeline
        D = danger0(x)
        LASTD["D"] = D
        return D
    R.PRED.danger = danger

    class LogReflex(SC.Reflex3):
        def update(self, k, on, rose, c3):
            super().update(k, on, rose, c3)
            cau = imm = float("nan")
            if on and "D" in LASTD:                    # 'on' is empty until the predictor's window is full
                C = 1.0 - np.cumprod(1.0 - LASTD["D"], axis=1)
                cau, imm = float(C[0, -1]), float(C[0, 9])         # chance of a fall within 3 s / within 1 s
            STATE.append({"caution": bool(on.get("caution", False)), "imminent": bool(on.get("imminent", False)),
                          "mode": self.mode, "w_safe": float(self.w_safe), "w_brace": float(self.w_brace),
                          "cau": cau, "imm": imm})
    R.Reflex = LogReflex
    return R, S, SC, plan, {c["name"]: c for c in conds}, design


def run_logged(R, S, SC, item, cond):
    """simulate one episode with `cond` (None = no reflex, but alarms are still logged) and log every control step."""
    i, terrain, group = item
    R.OFF_HOLD = (cond or {}).get("off_hold", S.DEF_OFF_HOLD)
    R.RAMP_OUT = (cond or {}).get("ramp_out", SC.DEF_RAMP_OUT)
    R.SLOW_V = (cond or {}).get("vmax", S.DEF_SLOW_V)
    R.A_BRACE = np.asarray(S.POSE_OFFS[(cond or {}).get("pose", "brace")]) / R.g.ACTION_SCALE
    cc = dict(cond, chans=dict(cond["chans"])) if cond else {"chans": {}, "lat": 0}
    sim = R.rm.get_sim(terrain)
    cls = type(sim)
    orig = cls.step
    log = []

    def rec_step(self, push_body=None):
        b = self.base
        log.append({"qpos": self.d.qpos.copy(),
                    "push_w": self.R() @ (np.zeros(3) if push_body is None else np.asarray(push_body, float)),
                    "mu": float(self.m.geom_friction[0, 0]), "lag_ms": self.lag_phys * 5.0,
                    "kg": float(self.m.body_mass[b] - self.mass0[b])})
        return orig(self, push_body)

    STATE.clear()
    cls.step = rec_step
    try:
        res = R.simulate(i, terrain, group, cc)
    finally:
        cls.step = orig
    return res, log, list(STATE), sim


# ------------------------------------------------------------------ drawing
def _font(size, bold=False):
    from PIL import ImageFont
    for nm in (("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"),
               "/usr/share/fonts/truetype/dejavu/" + ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(nm, size)
        except OSError:
            pass
    return ImageFont.load_default()


def fault_text(info, fault_name):
    bits = []
    if np.linalg.norm(info["push_w"]) > 1.0:
        bits.append(f"PUSH {np.linalg.norm(info['push_w']):.0f} N")
    if info["lag_ms"] > 20:
        bits.append(f"MOTOR DELAY {info['lag_ms']:.0f} ms")
    if info["mu"] < 0.5:
        bits.append(f"SLIPPERY (friction {info['mu']:.2f})")
    if info["kg"] > 0.5:
        bits.append(f"PAYLOAD {info['kg']:.1f} kg")
    return "  ".join(bits) if bits else ("no fault right now" if fault_name else "healthy robot")


def draw_timeline(dr, x0, y0, ser, k, n_total, thr, fonts, dt=0.02):
    """chance of falling (3 s = caution, 1 s = imminent) with the two thresholds, the alarm level, what the system did,
    and when the fault was on; drawn up to the current step k."""
    L, R_, T_, B = x0 + 70, x0 + PANEL_W - 30, y0 + 66, y0 + TL_H - 30
    X = lambda i: L + (R_ - L) * i / max(n_total - 1, 1)
    Y = lambda v: B - (B - T_) * float(np.clip(v, 0, 1))
    # action bar (what the system does)
    ab = (y0 + 32, y0 + 54)
    dr.text((x0 + 8, ab[0] - 2), "action", fill=COLORS["muted"], font=fonts["tiny"])
    dr.rectangle([L, ab[0], R_, ab[1]], outline=COLORS["grid"])
    if ser["design"]:
        for code in (1, 2, 3, 0):
            for a, b in spans(ser["act"][:k + 1] == code):
                dr.rectangle([X(a), ab[0], X(b), ab[1]], fill=ACTION_COL[code])
        now = int(ser["act"][min(k, len(ser["act"]) - 1)])
        txt = "now: " + ACTION_TXT[now]
        xt = X(k) + 6 if X(k) + 6 + 8 * len(txt) < R_ else X(k) - 6 - 8 * len(txt)
        dr.text((xt, ab[0] + 2), txt, fill=COLORS["ink"], font=fonts["tiny"])
    else:
        dr.text((L + 6, ab[0] + 1), "none: the walking policy keeps going", fill=COLORS["muted"], font=fonts["tiny"])
    # chart background: fault period and alarm level
    for a, b in spans(ser["fault"][:k + 1]):
        dr.rectangle([X(a), T_, X(b), B], fill=COLORS["fault"])
    for lvl, col in ((1, (250, 236, 210)), (2, (246, 214, 219))):
        for a, b in spans(ser["alarm"][:k + 1] >= lvl):
            dr.rectangle([X(a), B - 8, X(b), B], fill=COLORS["caution"] if lvl == 1 else COLORS["imminent"])
    for v in (0.0, 0.5, 1.0):
        dr.line([L, Y(v), R_, Y(v)], fill=COLORS["grid"])
        dr.text((x0 + 22, Y(v) - 9), f"{v:.1f}", fill=COLORS["muted"], font=fonts["tiny"])
    for sec in range(0, int(n_total * dt) + 1, 5):
        dr.text((X(sec / dt) - 8, B + 6), f"{sec}s", fill=COLORS["muted"], font=fonts["tiny"])
    for v, col in ((thr[0], COLORS["caution"]), (thr[1], COLORS["imminent"])):          # dashed threshold lines
        for xa in range(int(L), int(R_), 14):
            dr.line([xa, Y(v), min(xa + 7, R_), Y(v)], fill=col, width=2)
    for key, col in (("cau", COLORS["caution"]), ("imm", COLORS["imminent"])):
        v = ser[key][:k + 1]
        pts = [(X(i), Y(v[i])) for i in range(len(v)) if v[i] == v[i]]
        if len(pts) > 1:
            dr.line(pts, fill=col, width=3)
    if ser["fall"] is not None and k >= ser["fall"]:
        xf = X(ser["fall"])
        dr.line([xf, T_, xf, B], fill=COLORS["fell"], width=3)
        dr.text((xf + 4, T_), "FALL", fill=COLORS["fell"], font=fonts["tiny"])
    dr.line([X(k), T_ - 4, X(k), B], fill=COLORS["ink"], width=1)
    xl, yl = L, y0 + 6                       # legend on top
    for kind, txt, col in (("line", "fall chance in 3 s", COLORS["caution"]), ("line", "in 1 s", COLORS["imminent"]),
                           ("dash", "alarm threshold", COLORS["muted"]), ("box", "fault on", (200, 204, 210)),
                           ("strip", "alarm ringing", COLORS["caution"])):
        if kind == "line":
            dr.line([xl, yl + 9, xl + 22, yl + 9], fill=col, width=3)
        elif kind == "dash":
            dr.line([xl, yl + 9, xl + 8, yl + 9], fill=col, width=2); dr.line([xl + 14, yl + 9, xl + 22, yl + 9], fill=col, width=2)
        elif kind == "box":
            dr.rectangle([xl, yl + 2, xl + 22, yl + 16], fill=col)
        else:
            dr.rectangle([xl, yl + 11, xl + 11, yl + 17], fill=COLORS["caution"]); dr.rectangle([xl + 11, yl + 11, xl + 22, yl + 17], fill=COLORS["imminent"])
        dr.text((xl + 28, yl), txt, fill=COLORS["muted"], font=fonts["tiny"])
        xl += 44 + 8 * len(txt)


def compose(left, right, L, Rt, t, fonts, ser=None, k=0, n_total=1, thr=(0.5, 0.5)):
    from PIL import Image, ImageDraw
    W, H = 2 * PANEL_W, PANEL_H + HEAD + TL_H + FOOT
    img = Image.new("RGB", (W, H), "white")
    img.paste(Image.fromarray(left), (0, HEAD))
    img.paste(Image.fromarray(right), (PANEL_W, HEAD))
    dr = ImageDraw.Draw(img)
    for x0, title, line, col, banner in ((0, "WITHOUT our system", L["line"], L["col"], L["banner"]),
                                         (PANEL_W, "WITH our system", Rt["line"], Rt["col"], Rt["banner"])):
        dr.text((x0 + 24, 14), title, fill=COLORS["ink"], font=fonts["big"])
        lvl, pc = (L if x0 == 0 else Rt)["pill"]                     # each side: the level of its own alarm
        dr.rounded_rectangle([x0 + PANEL_W - 250, 16, x0 + PANEL_W - 24, 56], radius=20, fill=pc)
        dr.text((x0 + PANEL_W - 236, 20), f"alarm: {lvl}", fill="white", font=fonts["mid"])
        dr.rectangle([x0 + 24, 64, x0 + 40, 80], fill=COLORS[col])
        dr.text((x0 + 50, 58), line, fill=COLORS[col], font=fonts["mid"])
        if banner:
            txt, c = banner
            dr.rectangle([x0 + PANEL_W // 2 - 220, HEAD + 24, x0 + PANEL_W // 2 + 220, HEAD + 92], fill=COLORS[c])
            dr.text((x0 + PANEL_W // 2 - 200, HEAD + 36), txt, fill="white", font=fonts["big"])
    if ser is not None:
        draw_timeline(dr, 0, HEAD + PANEL_H, ser[0], min(k, len(ser[0]["act"]) - 1), n_total, thr, fonts)
        draw_timeline(dr, PANEL_W, HEAD + PANEL_H, ser[1], min(k, len(ser[1]["act"]) - 1), n_total, thr, fonts)
    dr.line([PANEL_W, 0, PANEL_W, H], fill=(209, 213, 219), width=3)
    yf = HEAD + PANEL_H + TL_H + 12
    dr.text((24, yf), L["fault"] if L["fault"].startswith("t =") else f"t = {t:5.1f} s     {L['fault']}",
            fill=COLORS["muted"], font=fonts["mid"])
    dr.text((PANEL_W + 24, yf), CAPTION["text"] or "same robot, same terrain, same fault; only the switch differs",
            fill=COLORS["ink"] if CAPTION["text"] else COLORS["muted"], font=fonts["mid"] if CAPTION["text"] else fonts["small"])
    return np.asarray(img)


VIS = {}                        # filled by make_video: share of frames in which the robot was in clear view


def occluded(sc):
    """True if terrain (a stair edge, a slope crest) blocks the line from the camera to the robot's trunk in the frame just
    drawn; False if clear; None if it could not be checked.  Needs the sc.frame() call to have run (data is forwarded)."""
    try:
        import mujoco
        cam = sc.cam
        az, el = np.radians(cam.azimuth), np.radians(cam.elevation)
        fwd = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        pos = np.asarray(cam.lookat, float) - cam.distance * fwd
        vec = sc.d.xpos[sc.base] - pos
        dist = float(np.linalg.norm(vec))
        gid = np.zeros(1, dtype=np.int32)
        hit = mujoco.mj_ray(sc.m, sc.d, pos, vec / dist, None, 1, -1, gid)
        if hit < 0 or hit >= dist - 0.05:
            return False
        b = sc.m.geom_bodyid[gid[0]]
        return bool(sc.m.body_rootid[b] != sc.m.body_rootid[sc.base])
    except Exception:
        return None


def make_video(R, S, SC, item, design_cond, label, out, fps=25, look="real", band_factory=None, cam=None):
    import demo_video as DV
    DV.IMG_W, DV.IMG_H = PANEL_W, PANEL_H
    r0, log0, st0, sim = run_logged(R, S, SC, item, None)
    r1, log1, st1, _ = run_logged(R, S, SC, item, design_cond)
    sc0, sc1 = DV.Scene3D(sim, look), DV.Scene3D(sim, look)
    if cam:                                             # (distance, elevation) : a wider, higher view for stairs and slopes
        sc0.cam.distance = sc1.cam.distance = cam[0]
        sc0.cam.elevation = sc1.cam.elevation = cam[1]
    elev0 = sc0.cam.elevation
    vis_n = vis_bad = 0
    fonts = {"big": _font(34, True), "mid": _font(24), "small": _font(18), "tiny": _font(15)}
    fault = item[2][0] if item[2] else ""
    n = max(len(log0), len(log1))
    W, H = 2 * PANEL_W, PANEL_H + HEAD + TL_H + FOOT
    band = band_factory(r0, r1, log0, log1, st0, st1, (R.PRED.caution_thr, R.PRED.imminent_thr)) if band_factory else None
    if band:
        H += band.h
    ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                           "-preset", "veryfast", out], stdin=subprocess.PIPE)
    step = max(1, int(round(50 / fps)))
    fall0 = int(round(float(r0["fall_time"]) / R.g.DT)) if r0.get("fell") else None
    fall1 = int(round(float(r1["fall_time"]) / R.g.DT)) if r1.get("fell") else None
    ser = (series(log0, st0, fall0, False), series(log1, st1, fall1, True))
    thr = (R.PRED.caution_thr, R.PRED.imminent_thr)
    was = False
    for k in range(0, n, step):
        k0, k1 = min(k, len(log0) - 1), min(k, len(log1) - 1)
        s0, s1 = st0[min(k0, len(st0) - 1)], st1[min(k1, len(st1) - 1)]
        g0 = DV.ground_z(sim, *log0[k0]["qpos"][:2])
        g1 = DV.ground_z(sim, *log1[k1]["qpos"][:2])
        left = sc0.frame(log0[k0]["qpos"], log0[k0], ring_of(s0), None, 0.0, g0)
        right = sc1.frame(log1[k1]["qpos"], log1[k1], ring_of(s1), None, 0.0, g1)
        line1, col1 = status_of(s1, was)
        was = was or s1["w_safe"] > 0.5 or s1["w_brace"] > 0.5 or s1["mode"] in ("zero", "wslow")
        alarm0 = "IMMINENT alarm (nothing is done)" if s0["imminent"] else "CAUTION alarm (nothing is done)" if s0["caution"] else "walking normally"
        pill0 = (("IMMINENT", COLORS["imminent"]) if s0["imminent"] else ("CAUTION", COLORS["caution"]) if s0["caution"]
                 else ("SAFE", COLORS["safe"]))
        L = {"line": alarm0, "col": ring_of(s0).replace("safe", "walk"), "fault": (band.foot(k) if band is not None and hasattr(band, "foot") else fault_text(log1[k1], fault)), "pill": pill0,
             "banner": (f"FELL at {fall0 * R.g.DT:.1f} s", "fell") if fall0 is not None and k >= fall0 else None}
        pill1 = (("IMMINENT", COLORS["imminent"]) if s1["imminent"] else ("CAUTION", COLORS["caution"]) if s1["caution"]
                 else ("SAFE", COLORS["safe"]))
        Rt = {"line": line1, "col": col1, "pill": pill1,
              "banner": ((f"FELL at {fall1 * R.g.DT:.1f} s", "fell") if fall1 is not None and k >= fall1 else
                         ("NO FALL", "ok") if fall0 is not None and k >= fall0 and fall1 is None else None)}
        img = compose(left, right, L, Rt, k * R.g.DT, fonts, ser, k, n, thr)
        if band:
            img = np.vstack([img, band.image(k, k0, k1)])
        last = img.tobytes()
        ff.stdin.write(last)
        o0, o1 = occluded(sc0), occluded(sc1)           # camera rises when terrain hides the robot, settles back after
        if o0 is not None and o1 is not None:
            vis_n += 1
            if o0 or o1:
                vis_bad += 1
                sc0.cam.elevation = sc1.cam.elevation = max(sc0.cam.elevation - 4.0, -60.0)
            else:
                sc0.cam.elevation = sc1.cam.elevation = min(sc0.cam.elevation + 1.0, elev0)
    for _ in range(int(HOLD_S * fps)):                 # hold the last picture so a short episode (early fall) is readable
        ff.stdin.write(last)
    ff.stdin.close()
    ff.wait()
    VIS.clear()
    VIS.update(frames=vis_n, hidden=vis_bad, hidden_pct=(100.0 * vis_bad / vis_n if vis_n else None))
    return r0, r1


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", choices=list(SOURCES), default="scenario")
    ap.add_argument("--k", type=int, default=3, help="number of prevented-fall episodes (fixed rule)")
    ap.add_argument("--also_fell", type=int, default=0, help="plus this many that still fell (shows the crouch)")
    ap.add_argument("--episodes", type=int, nargs="*", default=None, help="these episodes instead of the rule")
    ap.add_argument("--terrain", default="", help="only episodes on this terrain, e.g. stairs_up, stairs_down")
    ap.add_argument("--fault", default="", help="only episodes with this single fault, e.g. push")
    ap.add_argument("--strength", type=float, default=None, help="map only: 0.35, 0.65 or 1.0")
    ap.add_argument("--dur", type=float, default=None, help="map only: fault duration in s (push 0.3 / 1 / 2)")
    ap.add_argument("--design", default="", help="condition name for the right half (default: the primary design)")
    ap.add_argument("--story", default="", help="map2 only: one fault (push, payload, delay, weak_motor): one example per region "
                                                 "(robot copes / preventable / not preventable) joined into one video with title cards")
    ap.add_argument("--sequence", action="store_true",
                    help="map2 only: find ONE episode per fault where our robot stops, walks again, then crouches "
                         "(first match in episode order among those that fell without the system)")
    ap.add_argument("--tour", action="store_true",
                    help="map2 only: run --story for every fault and every terrain (long; clips are reused)")
    ap.add_argument("--scan", type=int, default=80, help="--sequence: how many candidate episodes to try per fault")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--look", default="real", help="real (textured) or plain")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is missing:  sudo apt install ffmpeg")
    sys.argv = [sys.argv[0]]                      # demo_video.py parses its own (default) arguments on import
    R, S, SC, plan, conds, design = setup(a.source)
    design = a.design or design
    if design not in conds:
        raise SystemExit(f"unknown design {design!r}; choose one of: {list(conds)}")
    rows_path = os.path.join(RES, SOURCES[a.source]["rows"])
    if a.tour:
        return tour(a, R, S, SC, plan, conds, design, rows_path)
    if a.sequence:
        return sequence(a, R, S, SC, plan, conds, design, rows_path)
    if a.story:
        return story(a, R, S, SC, plan, conds, design, rows_path)
    if a.episodes:
        picks = [(e, "chosen") for e in a.episodes]
    else:
        if not os.path.exists(rows_path):
            raise SystemExit(f"{rows_path} not found: finish that run first")
        picks = pick_episodes(list(csv.DictReader(open(rows_path))), design, a.k, a.also_fell, a.terrain, a.fault, a.strength, a.dur)
        if not picks:
            raise SystemExit("no episode matches the rule")
    outd = os.path.join(ROOT, "demo", "design")
    os.makedirs(outd, exist_ok=True)
    rows = {}
    if os.path.exists(rows_path):
        for r in csv.DictReader(open(rows_path)):
            rows[(int(r["episode"]), r["cond"])] = r
    for e, why in picks:
        item = plan[e]
        out = os.path.join(outd, f"{a.source}_ep{e:04d}_{item[1]}_{'+'.join(item[2]) or 'healthy'}.mp4")
        print(f"episode {e} ({item[1]}, {'+'.join(item[2]) or 'healthy'}, {why}) -> {out}", flush=True)
        r0, r1 = make_video(R, S, SC, item, conds[design], why, out, a.fps, a.look)
        for tag, r, cn in (("no reflex", r0, "none"), ("design", r1, design)):
            ref = rows.get((e, cn))
            same = ref is None or (int(float(ref["fell"])) == int(r["fell"]))
            print(f"   {tag:9s} fell={r['fell']}  fall_time={r.get('fall_time', '')}" +
                  ("" if same else "   WARNING: differs from the rows file"))
    print(f"done: {outd}")


def story(a, R, S, SC, plan, conds, design, rows_path):
    import map2_study as M2
    if a.source != "map2":
        raise SystemExit("--story needs --source map2")
    rows = list(csv.DictReader(open(rows_path)))
    picks = pick_story(rows, design, M2.BEST, a.story, a.terrain)
    tag = a.story + (f"_{a.terrain}" if a.terrain else "")
    where = {"": "all terrains", "stairs_up": "stairs up", "stairs_down": "stairs down"}.get(a.terrain, a.terrain)
    if not picks:
        raise SystemExit("no example found")
    missing = [r for r in ("-", "P", "U") if r not in {p_[1] for p_ in picks}]
    if missing:
        print("note: no example for region(s) " + ", ".join(missing) + " for this fault (that outcome did not occur there); "
              "the video shows the others", flush=True)
    outd = os.path.join(ROOT, "demo", "design")
    os.makedirs(outd, exist_ok=True)
    W, H = 2 * PANEL_W, PANEL_H + HEAD + TL_H + FOOT
    name = {"push": "Push", "payload": "Extra load on the back", "delay": "Motor delay", "weak_motor": "Weak leg motor"}[a.story]
    parts = []
    intro = os.path.join(outd, f"story_{tag}_00_title.mp4")
    _card(intro, [(f"{name} on {where}: three sizes, three outcomes", 54, COLORS["ink"]),
                  ("same robot, same terrain; left without our system, right with it", 30, COLORS["muted"]),
                  ("examples chosen by a fixed rule from the wider map (seed 9411)", 26, COLORS["muted"])], W, H, a.fps)
    parts.append(intro)
    rowmap = {(int(r["episode"]), r["cond"]): r for r in rows}
    for idx, (e, reg, s, d) in enumerate(picks, 1):
        item = plan[e]
        size = f"{M2.real_size(a.story, s)} for {d:g} s"
        card = os.path.join(outd, f"story_{tag}_{idx}a_card.mp4")
        _card(card, [(size, 56, COLORS["ink"]), (REGION_WORD[reg], 34,
                      {"-": COLORS["muted"], "P": COLORS["ok"], "U": COLORS["fell"]}[reg]),
                     (f"terrain: {item[1]}", 28, COLORS["muted"])], W, H, a.fps)
        clip = os.path.join(outd, f"story_{tag}_{idx}b_ep{e:04d}.mp4")
        CAPTION["text"] = f"{name}: {size}  |  {REGION_WORD[reg].split(':')[0].lower()}"
        print(f"{reg}  episode {e} ({item[1]}, {size}) -> {clip}", flush=True)
        if os.path.exists(clip) and os.path.getsize(clip) > 0:
            print("   (clip already made: reused)", flush=True)
        else:
            r0, r1 = make_video(R, S, SC, item, conds[design], reg, clip, a.fps, a.look)
            for who, r, cn in (("no system", r0, "none"), ("ours", r1, design)):
                ref = rowmap.get((e, cn))
                same = ref is None or int(float(ref["fell"])) == int(r["fell"])
                print(f"   {who:9s} fell={r['fell']}  {r.get('reason', '')}" + ("" if same else "   WARNING: differs from the rows file"))
        parts += [card, clip]
    CAPTION["text"] = ""
    lst = os.path.join(outd, f"story_{tag}_list.txt")
    with open(lst, "w") as fh:
        fh.writelines(f"file '{p}'\n" for p in parts)
    out = os.path.join(outd, f"story_{tag}.mp4")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", out], check=True)
    print(f"done: {out}")


def tour(a, R, S, SC, plan, conds, design, rows_path):
    """every fault x every terrain: one story video each (grey / green / red examples that exist there)."""
    import copy
    rows = list(csv.DictReader(open(rows_path)))
    terrains = sorted({r["terrain"] for r in rows if r["cond"] == "none"})
    faults = sorted({r["sc_fault"] for r in rows if r["cond"] == "none" and r.get("sc_fault")})
    done, skipped = [], []
    for f in faults:
        for t in terrains:
            b = copy.copy(a)
            b.story, b.terrain, b.tour = f, t, False
            try:
                story(b, R, S, SC, plan, conds, design, rows_path)
                done.append(f"{f}/{t}")
            except SystemExit as e:
                skipped.append(f"{f}/{t}: {e}")
    print(f"tour finished: {len(done)} videos; skipped {len(skipped)}")
    for x in skipped:
        print("   skipped", x)


def sequence(a, R, S, SC, plan, conds, design, rows_path):
    """one episode per fault in which OUR robot shows stop -> walk again -> crouch while the robot without the
    system falls.  Fixed rule: candidates = episodes that fell without the system, in episode order; the first one
    (of the first --scan) whose action series contains stand(1) -> back(3) -> crouch(2)."""
    rows = list(csv.DictReader(open(rows_path)))
    none = {int(r["episode"]): r for r in rows if r["cond"] == "none"}
    faults = [a.fault] if a.fault else sorted({r["sc_fault"] for r in none.values() if r.get("sc_fault")})
    outd = os.path.join(ROOT, "demo", "design")
    os.makedirs(outd, exist_ok=True)
    rowmap = {(int(r["episode"]), r["cond"]): r for r in rows}
    for f in faults:
        cands = [e for e in sorted(none) if none[e].get("sc_fault") == f and int(float(none[e]["fell"])) == 1
                 and (not a.terrain or none[e]["terrain"] == a.terrain)][: a.scan]
        hit = None
        for e in cands:
            res, log, st, _ = run_logged(R, S, SC, plan[e], conds[design])
            fall = int(round(float(res["fall_time"]) / R.g.DT)) if res.get("fell") else None
            if has_sequence(series(log, st, fall, True)["act"]):
                hit = e
                break
        if hit is None:
            print(f"{f}: no episode with stop -> walk again -> crouch among the first {len(cands)} candidates")
            continue
        item = plan[hit]
        out = os.path.join(outd, f"sequence_{f}_ep{hit:04d}_{item[1]}.mp4")
        CAPTION["text"] = f"{f}: ours stops, walks again, then crouches  |  {item[1]}"
        print(f"{f}: episode {hit} ({item[1]}) -> {out}", flush=True)
        r0, r1 = make_video(R, S, SC, item, conds[design], "sequence", out, a.fps, a.look)
        CAPTION["text"] = ""
        for who, r, cn in (("no system", r0, "none"), ("ours", r1, design)):
            ref = rowmap.get((hit, cn))
            same = ref is None or int(float(ref["fell"])) == int(r["fell"])
            print(f"   {who:9s} fell={r['fell']}  {r.get('reason', '')}" + ("" if same else "   WARNING: differs from the rows file"))


def _card(path, lines, W, H, fps, seconds=3.0):
    frame = title_frame(lines, W, H).tobytes()
    ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                           "-preset", "veryfast", path], stdin=subprocess.PIPE)
    for _ in range(int(seconds * fps)):
        ff.stdin.write(frame)
    ff.stdin.close()
    ff.wait()


if __name__ == "__main__":
    main()
