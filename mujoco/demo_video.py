"""demo_video.py - demonstration video: the Go2 walking in MuJoCo with the fall predictor running live.

    python3 ~/go2_fall_countdown/mujoco/demo_video.py                                   (default playlist)
    python3 ~/go2_fall_countdown/mujoco/demo_video.py --pick push payload_sink --model lstm33
    python3 ~/go2_fall_countdown/mujoco/demo_video.py --episode 123                    (any MuJoCo test episode)

What is shown (every number comes from the recorded MuJoCo TEST episodes, rec_seed 7002):
  left   the robot (re-simulated with the recorder's own code, checked against the recording), with the
         hidden disturbances drawn in 3D: push = red arrow, payload = box on the back, weak motor = red glow
         on that joint, slip = blue patches under the feet; a ring under the robot shows the alarm level
  right  status card (SAFE / CAUTION / IMMINENT, countdown, chances), the risk curve "chance of falling
         within t", the timeline of the chance with the two-level alarm and the true events, and the
         ground-truth disturbances (hidden from the model)
The predictor is the trained LSTM (trained in Isaac Lab, zero-shot here), thresholds unchanged.
Episodes are chosen by a fixed rule (first episode in the file that matches), not by how well the model did.
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

ap = argparse.ArgumentParser()
ap.add_argument("--pick", nargs="*", default=["healthy", "healthy_stairs", "push", "slip", "weak_motor", "payload_sink", "mix"])
ap.add_argument("--look", default="real", help="real (textured ground, sky, sun) or plain (as in the simulator)")
ap.add_argument("--episode", type=int, nargs="*", default=None, help="MuJoCo test episode numbers (m<number>.npz)")
ap.add_argument("--model", default="lstm21", help="lstm21 (robot model, 21 inputs) or lstm33")
ap.add_argument("--out", default=os.path.join(ROOT, "demo", "fall_predictor_demo.mp4"))
ap.add_argument("--fps", type=int, default=25)
ap.add_argument("--no_slowmo", action="store_true", help="no 0.5x slow motion around the fall")
ap.add_argument("--max_s", type=float, default=14.0, help="show at most this many seconds per episode (ends at the fall)")
ap.add_argument("--jobs", type=int, default=3, help="scenarios rendered at the same time (one process each)")
ap.add_argument("--_part", default=None, help=argparse.SUPPRESS)
ap.add_argument("--_title", default="", help=argparse.SUPPRESS)
ap.add_argument("--_desc", default="", help=argparse.SUPPRESS)
ap.add_argument("--_ep", type=int, default=0, help=argparse.SUPPRESS)
ap.add_argument("--_k", type=int, default=0, help=argparse.SUPPRESS)
A = ap.parse_args()

DATA = os.path.join(ROOT, "data", "mujoco")
REC_SEED = 7002
W, H = 1920, 1080
IMG_W, IMG_H = 1100, 900
COL = {"safe": "#2e8b57", "caution": "#e09b2d", "imminent": "#d1495b", "warm": "#8a8f98", "ink": "#1f2328",
       "muted": "#6b7280", "grid": "#e5e7eb", "p1": "#d1495b", "p3": "#e09b2d"}
PRESETS = {
    "healthy":      ("Healthy walk",          "no disturbance - the predictor should stay quiet",
                     lambda r: r["group"] == "none" and r["terrain"] == "flat"),
    "healthy_stairs": ("Healthy walk up stairs", "no disturbance, 8 cm steps - the hardest terrain for false alarms",
                     lambda r: r["group"] == "none" and r["terrain"] == "stairs_up"),
    "push":         ("Hand push",             "a sustained shove on the trunk - a tipping fall",
                     lambda r: r["group"] == "push" and r["fell"] == "1" and r["fall_reason"] == "tilt"),
    "weak_motor":   ("Weak motor",            "one leg motor slowly loses its strength",
                     lambda r: r["group"] == "weak_motor" and r["fell"] == "1"),
    "delay":        ("Control delay",         "the motor commands arrive later and later",
                     lambda r: r["group"] == "delay" and r["fell"] == "1"),
    "slip":         ("Slippery ground",       "the friction under the feet drops",
                     lambda r: r["group"] == "slip" and r["fell"] == "1"),
    "payload_sink": ("Heavy payload",         "the legs give way and the body sinks (a fall type rare in training)",
                     lambda r: r["group"] == "payload" and r["fell"] == "1" and r["fall_reason"] == "contact"),
    "mix":          ("Three causes on stairs", "several problems start one after another",
                     lambda r: r["n_causes"] == "3" and r["fell"] == "1" and r["terrain"].startswith("stairs")),
    "survivor":     ("Fault, but no fall",    "a disturbance the robot recovers from",
                     lambda r: r["n_causes"] == "1" and r["fell"] == "0" and r["group"] in ("push", "delay")),
}
CAUSE_NAMES = {"push": "Push", "slip": "Slip", "weak_motor": "Weak motor", "delay": "Delay", "payload": "Payload"}


# ------------------------------------------------------------------ re-simulation with the recorder's own code
def resimulate(i, tmp):
    sys.argv = [sys.argv[0], "--out", tmp, "--rec_seed", str(REC_SEED), "--workers", "1"]
    import record_mujoco as rm
    terrain, group = rm.make_plan(i + 1, REC_SEED, rm.A.healthy_frac)[i][1:]
    sim = rm.get_sim(terrain)
    log = []
    orig = type(sim).step

    def step(push_body=None):
        b = sim.base
        log.append({"qpos": sim.d.qpos.copy(),
                    "push_w": sim.R() @ (np.zeros(3) if push_body is None else np.asarray(push_body, float)),
                    "mu": float(sim.m.geom_friction[0, 0]), "Y1": sim.Y1.copy(), "lag_ms": sim.lag_phys * 5.0,
                    "kg": float(sim.m.body_mass[b] - sim.mass0[b])})
        return orig(sim, push_body)

    sim.step = step
    kind, row = rm.run_episode((i, terrain, group))
    del sim.step
    if kind != "ok":
        raise SystemExit(f"episode {i} was skipped by the recorder")
    return sim, log, row


# ------------------------------------------------------------------ ground height under a point (for the ring)
def ground_z(sim, x, y):
    import go2_mj as g
    t = sim.terrain
    r = max(abs(x), abs(y))
    a0 = g.STAIR_PLATFORM / 2
    n = 0 if r < a0 else min(g.N_STEPS, int((r - a0) // g.STEP_W) + 1)
    if t == "stairs_up":
        return n * g.STEP_H
    if t == "stairs_down":
        return (g.N_STEPS - n) * g.STEP_H
    if t in ("rough", "slope_up", "slope_down"):
        m = sim.m
        hid = 0
        nr, nc = m.hfield_nrow[hid], m.hfield_ncol[hid]
        sx, sy, sz = m.hfield_size[hid][:3]
        import mujoco
        gid = [k for k in range(m.ngeom) if m.geom_type[k] == mujoco.mjtGeom.mjGEOM_HFIELD][0]
        col = int(np.clip(round((x + sx) / (2 * sx) * (nc - 1)), 0, nc - 1))
        rowi = int(np.clip(round((y + sy) / (2 * sy) * (nr - 1)), 0, nr - 1))
        adr = m.hfield_adr[hid]
        return float(m.geom_pos[gid][2] + m.hfield_data[adr + rowi * nc + col] * sz)
    return 0.0


# ------------------------------------------------------------------ 3D frame
class Scene3D:
    def __init__(self, sim, look="real"):
        import mujoco
        import go2_mj as g
        self.mj = mujoco
        # a separate model only for drawing (same robot, same terrain; textures/sky/sun only) - physics untouched
        self.m = g.build_model(g.SCENE, sim.terrain, 0, look=look)[0] if look == "real" else sim.m
        self.m.vis.global_.offwidth, self.m.vis.global_.offheight = IMG_W, IMG_H
        self.d = mujoco.MjData(self.m)
        self.r = mujoco.Renderer(self.m, IMG_H, IMG_W)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.distance, self.cam.elevation = 2.3, -17.0
        self.look, self.az = None, None
        self.base = sim.base
        self.feet = sim.feet

    def frame(self, qpos, info, status, weak_jid, weak_w, ground):
        mj = self.mj
        self.d.qpos[:] = qpos
        mj.mj_forward(self.m, self.d)
        p = self.d.xpos[self.base].copy()
        w, x, y, z = qpos[3:7]
        yaw = np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        if self.look is None:
            self.look, self.az = p.copy(), yaw + 130.0
        self.look += 0.12 * (p - self.look)
        target = yaw + 130.0
        self.az += 0.04 * (((target - self.az) + 180) % 360 - 180)
        self.cam.lookat[:] = self.look + np.array([0, 0, -0.05])
        self.cam.azimuth = self.az
        self.r.update_scene(self.d, camera=self.cam)
        sc = self.r.scene
        R = self.d.xmat[self.base].reshape(3, 3)

        def add(gtype, size, pos, mat, rgba):
            if sc.ngeom >= sc.maxgeom:
                return None
            gm = sc.geoms[sc.ngeom]
            mj.mjv_initGeom(gm, gtype, np.asarray(size, float), np.asarray(pos, float),
                            np.asarray(mat, float).reshape(9), np.asarray(rgba, np.float32))
            sc.ngeom += 1
            return gm

        T = mj.mjtGeom
        ring = {"safe": (0.18, 0.55, 0.34), "caution": (0.88, 0.61, 0.18), "imminent": (0.82, 0.29, 0.36),
                "warm": (0.54, 0.56, 0.6)}[status]
        add(T.mjGEOM_CYLINDER, [0.42, 0.004, 0], [p[0], p[1], ground + 0.006], np.eye(3), [*ring, 0.45])
        F = info["push_w"]
        if np.linalg.norm(F) > 1.0:
            u = F / np.linalg.norm(F)
            gm = add(T.mjGEOM_ARROW, [0, 0, 0], [0, 0, 0], np.eye(3), [0.85, 0.1, 0.1, 0.95])
            if gm is not None:
                mj.mjv_connector(gm, T.mjGEOM_ARROW, 0.035, p - u * (0.2 + 0.004 * np.linalg.norm(F)), p - u * 0.14)
        if info["kg"] > 0.5:
            k = info["kg"]
            s = 0.05 + 0.004 * k
            add(T.mjGEOM_BOX, [s * 1.3, s, s * 0.6], p + R @ np.array([0.0, 0.0, 0.10 + s * 0.6]), R, [0.45, 0.33, 0.22, 0.95])
        if weak_jid is not None and weak_w > 0.02:
            add(T.mjGEOM_SPHERE, [0.05, 0, 0], self.d.xanchor[weak_jid], np.eye(3), [0.95, 0.1, 0.1, 0.25 + 0.6 * weak_w])
        if info["mu"] < 0.5:
            a = float(np.clip(1.0 - info["mu"] / 0.5, 0.2, 1.0))
            for fb in self.feet:
                fp = self.d.xpos[fb]
                add(T.mjGEOM_CYLINDER, [0.08, 0.002, 0], [fp[0], fp[1], fp[2] - 0.018], np.eye(3), [0.2, 0.5, 0.95, 0.35 + 0.5 * a])
        return self.r.render()


# ------------------------------------------------------------------ dashboard
class Dashboard:
    def __init__(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import FancyBboxPatch
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": "#9ca3af",
                             "axes.labelcolor": COL["ink"], "xtick.color": COL["muted"], "ytick.color": COL["muted"]})
        self.plt = plt
        self.fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor="white")
        f = self.fig
        px = lambda x0, y0, w, h: [x0 / W, y0 / H, w / W, h / H]
        self.ax_img = f.add_axes(px(20, 60, IMG_W, IMG_H)); self.ax_img.axis("off")
        self.im = self.ax_img.imshow(np.zeros((IMG_H, IMG_W, 3), np.uint8), interpolation="none")
        self.title = f.text(20 / W, 1 - 38 / H, "", fontsize=24, weight="bold", color=COL["ink"], va="center")
        self.sub = f.text(20 / W, 1 - 82 / H, "", fontsize=15, color=COL["muted"], va="center")
        self.clock = f.text((20 + IMG_W - 10) / W, 1 - 150 / H, "", fontsize=20, color="white", ha="right", va="center",
                            weight="bold", bbox=dict(boxstyle="round,pad=0.35", fc="#111827", ec="none", alpha=0.75))
        self.slow = f.text((20 + 14) / W, 1 - 150 / H, "", fontsize=16, color="white", ha="left", va="center",
                           bbox=dict(boxstyle="round,pad=0.35", fc="#4b5563", ec="none", alpha=0.8))
        f.text(20 / W, 26 / H, "Predictor input: only onboard IMU + joint encoders, last 2 s.  Trained in Isaac Lab, "
               "tested zero-shot in MuJoCo; thresholds unchanged.  3D overlays and the bottom-right panel show the "
               "hidden truth, not seen by the model.", fontsize=11.5, color=COL["muted"], va="center")
        # status card
        x0 = 1160
        self.card_ax = f.add_axes(px(x0, 800, 740, 175)); self.card_ax.axis("off")
        self.card = FancyBboxPatch((0.005, 0.03), 0.99, 0.94, boxstyle="round,pad=0.0,rounding_size=0.06",
                                   transform=self.card_ax.transAxes, fc="#f3f4f6", ec="none")
        self.card_ax.add_patch(self.card)
        self.s_word = self.card_ax.text(0.04, 0.74, "", fontsize=34, weight="bold", va="center", color=COL["ink"])
        self.s_count = self.card_ax.text(0.04, 0.42, "", fontsize=19, va="center", color=COL["ink"])
        self.s_prob = self.card_ax.text(0.04, 0.16, "", fontsize=15, va="center", color=COL["muted"])
        self.s_truth = self.card_ax.text(0.97, 0.74, "", fontsize=13, va="center", ha="right", color=COL["muted"])
        # risk curve
        self.ax_r = f.add_axes(px(x0 + 70, 565, 650, 190))
        a = self.ax_r
        self.hx = np.arange(1, 31) * 0.1
        self.r_line, = a.plot(self.hx, np.zeros(30), color=COL["ink"], lw=2.5)
        self.r_fill = a.fill_between(self.hx, 0, 0, color=COL["caution"], alpha=0.25, lw=0)
        a.axhline(0.5, color="#9ca3af", ls=":", lw=1.2)
        a.text(0.12, 0.53, "50 %", color=COL["muted"], fontsize=11)
        self.thr_c, = a.plot([3.0], [0], marker="D", ms=10, color=COL["caution"], ls="none", label="caution threshold (3 s)")
        self.thr_i, = a.plot([1.0], [0], marker="D", ms=10, color=COL["imminent"], ls="none", label="imminent threshold (1 s)")
        self.cd_line = a.axvline(np.nan, color=COL["ink"], lw=1.2, ls="--")
        a.set_xlim(0, 3.05); a.set_ylim(0, 1.0); a.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        a.set_yticklabels(["0", "25%", "50%", "75%", "100%"])
        a.set_xlabel("time ahead  t  [s]"); a.set_title("Chance of falling within t  (predicted now)", fontsize=15,
                                                          loc="left", color=COL["ink"])
        a.grid(color=COL["grid"], lw=0.8); a.spines[["top", "right"]].set_visible(False)
        self.lab_c = a.annotate("caution\nthreshold", (3.0, 0), xytext=(-12, 0), textcoords="offset points",
                                ha="right", va="center", fontsize=10.5, color=COL["caution"])
        self.lab_i = a.annotate("imminent threshold", (1.0, 0), xytext=(10, -2), textcoords="offset points",
                                ha="left", va="center", fontsize=10.5, color=COL["imminent"])
        # timeline
        self.ax_t = f.add_axes(px(x0 + 70, 292, 650, 135))
        self.ax_band = f.add_axes(px(x0 + 70, 431, 650, 16)); self.ax_band.axis("off")
        a = self.ax_t
        self.t_p1, = a.plot([], [], color=COL["p1"], lw=2.2, label="chance within 1 s")
        self.t_p3, = a.plot([], [], color=COL["p3"], lw=2.2, label="chance within 3 s")
        self.t_now = a.axvline(0, color=COL["ink"], lw=1.2)
        a.set_ylim(0, 1.02); a.set_yticks([0, 0.5, 1.0]); a.set_yticklabels(["0", "50%", "100%"])
        a.set_xlabel("time [s]"); a.grid(color=COL["grid"], lw=0.8); a.spines[["top", "right"]].set_visible(False)
        a.legend(loc="upper left", fontsize=10.5, frameon=False, ncol=2)
        self.ax_band.set_title("Alarm (band) and chance over time", fontsize=15, loc="left", color=COL["ink"], pad=6)
        self.band = self.ax_band.imshow(np.zeros((1, 10, 4)), aspect="auto", interpolation="nearest", extent=(0, 1, 0, 1))
        self.events = []
        # disturbances
        self.ax_c = f.add_axes(px(x0, 60, 740, 150)); self.ax_c.axis("off")
        self.ax_c.text(0.0, 1.0, "Disturbances (ground truth, hidden from the model)", fontsize=15, color=COL["ink"],
                       va="top", transform=self.ax_c.transAxes)
        self.c_name, self.c_val, self.c_bar, self.c_bg = {}, {}, {}, {}
        for k, c in enumerate(CAUSE_NAMES):
            xc = 0.01 + k * 0.198
            self.c_name[c] = self.ax_c.text(xc, 0.62, CAUSE_NAMES[c], fontsize=13.5, weight="bold", transform=self.ax_c.transAxes)
            self.c_val[c] = self.ax_c.text(xc, 0.40, "", fontsize=12, transform=self.ax_c.transAxes)
            self.c_bg[c] = self.ax_c.add_patch(self.plt.Rectangle((xc, 0.12), 0.17, 0.12, transform=self.ax_c.transAxes,
                                                                  fc="#e5e7eb", ec="none"))
            self.c_bar[c] = self.ax_c.add_patch(self.plt.Rectangle((xc, 0.12), 0.0, 0.12, transform=self.ax_c.transAxes,
                                                                   fc=COL["imminent"], ec="none"))

    def start(self, ep):
        a = self.ax_t
        for e in self.events:
            e.remove()
        self.events = []
        a.set_xlim(0, ep["T_show"])
        for name, ts in ep["starts"].items():
            ln = a.axvline(ts, color="#6b7280", ls="--", lw=1.1, visible=False)
            tx = a.text(ts, 1.03, CAUSE_NAMES[name], fontsize=10.5, color="#4b5563", ha="center", va="bottom",
                        transform=a.get_xaxis_transform(), visible=False)
            self.events += [ln, tx]
        if ep["fall_t"] is not None:
            ln = a.axvline(ep["fall_t"], color=COL["ink"], lw=2.0, visible=False)
            tx = a.text(ep["fall_t"], 1.03, "fall", fontsize=11, weight="bold", ha="center", va="bottom",
                        transform=a.get_xaxis_transform(), visible=False)
            self.events += [ln, tx]
        self.ax_band.set_xlim(0, 1)
        self.band.set_extent((0, 1, 0, 1))
        self.thr_c.set_ydata([ep["caution_thr"]]); self.thr_i.set_ydata([ep["imminent_thr"]])
        self.lab_c.xy = (3.0, ep["caution_thr"]); self.lab_i.xy = (1.0, ep["imminent_thr"])
        self.title.set_text(ep["title"]); self.sub.set_text(ep["subtitle"])
        for c in CAUSE_NAMES:
            on = c in ep["starts"]
            self.c_name[c].set_color(COL["ink"] if on else "#c0c4cc")
            self.c_val[c].set_color(COL["ink"] if on else "#c0c4cc")
            self.c_val[c].set_text("active in this run" if on else "not in this run")
            self.c_bar[c].set_width(0)

    def draw(self, img, ep, j, slow):
        dt = 0.02
        t = j * dt
        C, al = ep["C"], ep["alarm"]
        self.im.set_data(img)
        self.clock.set_text(f"t = {t:5.2f} s")
        self.slow.set_text("slow motion 0.5x" if slow else ""); self.slow.set_visible(slow)
        warm = np.isnan(C[j, 0])
        st = ep["status"][j]
        bg = {"safe": "#e7f4ec", "caution": "#fcf0dc", "imminent": "#fae3e6", "warm": "#f3f4f6"}[st]
        self.card.set_facecolor(bg)
        word = {"safe": "SAFE", "caution": "CAUTION", "imminent": "IMMINENT FALL", "warm": "WARMING UP"}[st]
        self.s_word.set_text(word); self.s_word.set_color(COL[st if st != "warm" else "warm"])
        if warm:
            self.s_count.set_text("collecting the first 2 s of sensor data ...")
            self.s_prob.set_text("")
            self.r_line.set_ydata(np.zeros(30))
            self.cd_line.set_xdata([np.nan, np.nan])
            verts = np.zeros((0, 2))
        else:
            c = C[j]
            hit = np.where(c >= 0.5)[0]
            if len(hit):
                self.s_count.set_text(f"Predicted fall in  ~{(hit[0] + 1) * 0.1:.1f} s")
                self.cd_line.set_xdata([(hit[0] + 1) * 0.1] * 2)
            else:
                self.s_count.set_text("Fall not yet likely (below 50 %) within 3 s")
                self.cd_line.set_xdata([np.nan, np.nan])
            self.s_prob.set_text(f"chance within 1 s: {100 * c[9]:4.0f} %      chance within 3 s: {100 * c[-1]:4.0f} %")
            self.r_line.set_ydata(c)
            verts = np.r_[[[self.hx[0], 0]], np.c_[self.hx, c], [[self.hx[-1], 0]]]
        self.r_fill.set_verts([verts] if len(verts) else [])
        self.r_fill.set_color(COL["imminent"] if st == "imminent" else COL["caution"] if st == "caution" else COL["safe"])
        ft = ep["fall_t"]
        if ft is not None and t < ft:
            self.s_truth.set_text(f"true time to fall: {ft - t:.1f} s\n(not known to the model)")
        elif ft is not None:
            self.s_truth.set_text("the robot has fallen\n(ground truth)")
        else:
            self.s_truth.set_text("this robot does not fall\n(ground truth)")
        tt = np.arange(j + 1) * dt
        self.t_p1.set_data(tt, C[:j + 1, 9]); self.t_p3.set_data(tt, C[:j + 1, -1])
        self.t_now.set_xdata([t, t])
        n = int(ep["T_show"] / dt)
        band = np.zeros((1, n, 4))
        band[0, :min(j + 1, n)] = ep["band_rgba"][:min(j + 1, n)]
        self.band.set_data(band)
        k = 0
        for name, ts in ep["starts"].items():
            self.events[k].set_visible(t >= ts); self.events[k + 1].set_visible(t >= ts); k += 2
        if ft is not None:
            self.events[k].set_visible(t >= ft); self.events[k + 1].set_visible(t >= ft)
        inf = ep["log"][j]
        for c in ep["starts"]:
            lvl, txt = 0.0, "waiting"
            if t >= ep["starts"][c]:
                if c == "push":
                    fN = np.linalg.norm(inf["push_w"]); lvl, txt = fN / 140, (f"{fN:.0f} N" if fN > 1 else "finished")
                elif c == "slip":
                    lvl, txt = 1 - min(inf["mu"], 1.0), f"friction {inf['mu']:.2f}"
                elif c == "weak_motor":
                    jn = ep["weak_joint"]; s = inf["Y1"][jn] / ep["Y1_0"][jn]
                    lvl, txt = 1 - s, f"{ep['weak_name']} {100 * s:.0f}%"
                elif c == "delay":
                    lvl, txt = inf["lag_ms"] / 130, f"{inf['lag_ms']:.0f} ms"
                elif c == "payload":
                    lvl, txt = inf["kg"] / 14, f"{inf['kg']:.1f} kg"
            self.c_val[c].set_text(txt)
            self.c_bar[c].set_width(0.17 * float(np.clip(lvl, 0, 1)))
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[:, :, :3]

    def card_frame(self, lines):
        f2 = self.plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor="#111827")
        y = 0.62
        for k, (txt, size, color, weight) in enumerate(lines):
            f2.text(0.5, y, txt, ha="center", va="center", fontsize=size, color=color, weight=weight)
            y -= 0.075 if size < 30 else 0.11
        f2.canvas.draw()
        img = np.asarray(f2.canvas.buffer_rgba())[:, :, :3].copy()
        self.plt.close(f2)
        return img


# ------------------------------------------------------------------ main
def choose(picks, episodes):
    rows = list(csv.DictReader(open(os.path.join(DATA, "episodes.csv"))))
    out = []
    if episodes:
        for e in episodes:
            out.append((f"Episode {e}", "", e))
    for p in picks:
        if p not in PRESETS:
            raise SystemExit(f"unknown --pick {p}; choose from {list(PRESETS)}")
        title, desc, rule = PRESETS[p]
        m = [r for r in rows if rule(r)]
        if not m:
            print(f"  no episode matches '{p}', skipped"); continue
        out.append((title, desc, int(m[0]["env"])))
    return out


def open_ff(path):
    return subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                             "-r", str(A.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                             "-preset", "veryfast", path], stdin=subprocess.PIPE)


def segment(title, desc, i, k, part, still_dir):
    """one scenario = one video part, rendered in its OWN process (one OpenGL context per process: reusing
    contexts across episodes produced garbage frames)."""
    import mujoco
    import go2_mj as g
    from np_predictor import NumpyLSTM, episode_X33
    pred = NumpyLSTM(os.path.join(HERE, "predictors", f"{A.model}.npz"))
    t0 = time.time()
    tmp = tempfile.mkdtemp(prefix="go2demo_")
    sim, log, row = resimulate(i, tmp)
    rec = np.load(os.path.join(tmp, f"m{i:05d}.npz"), allow_pickle=True)
    ref = np.load(os.path.join(DATA, f"m{i:05d}.npz"), allow_pickle=True)
    n = min(len(rec["gyro"]), len(ref["gyro"]))
    diff = float(np.max(np.abs(rec["gyro"][:n] - ref["gyro"][:n])))
    X = episode_X33(rec)
    C = pred.chance_episode(X)
    al = pred.alarms(C)
    status = np.where(np.isnan(C[:, 0]), "warm", np.where(al["imminent"], "imminent", np.where(al["caution"], "caution", "safe")))
    fall_t = float(rec["fall_time"]) if np.isfinite(float(rec["fall_time"])) else None
    params = json.loads(str(rec["params_json"]))
    starts = {c: float(rec[f"{c}_start"]) for c in CAUSE_NAMES if np.isfinite(float(rec[f"{c}_start"]))}
    T_all = len(X) * 0.02
    T_show = min(T_all, A.max_s if fall_t is None else max(A.max_s, fall_t + 1.0))
    first = max(0.0, fall_t + 1.0 - A.max_s) if fall_t is not None else 0.0
    weak = params.get("weak_motor")
    wj = g.ISAAC_JOINTS.index(weak["joint"]) if weak else None
    wjid = mujoco.mj_name2id(sim.m, mujoco.mjtObj.mjOBJ_JOINT, weak["joint"]) if weak else None
    sub = (f"{desc}   |   terrain: {row['terrain'].replace('_', ' ')}   |   MuJoCo test episode {i}"
           + (f"   |   falls at {fall_t:.2f} s" if fall_t else "   |   no fall"))
    rgba = {"safe": (0.18, 0.55, 0.34, 1), "caution": (0.88, 0.61, 0.18, 1), "imminent": (0.82, 0.29, 0.36, 1),
            "warm": (0.8, 0.82, 0.85, 1)}
    ep = {"C": C, "alarm": al, "status": status, "fall_t": fall_t, "starts": starts, "T_show": T_show,
          "title": title, "subtitle": sub, "log": log, "caution_thr": pred.caution_thr, "imminent_thr": pred.imminent_thr,
          "weak_joint": wj, "weak_name": (weak["joint"].replace("_joint", "").replace("_", " ") if weak else ""),
          "Y1_0": log[0]["Y1"], "band_rgba": np.array([rgba[s_] for s_ in status])}
    ff = open_ff(part)
    dash = Dashboard()
    hold = lambda img, sec: [ff.stdin.write(img.tobytes()) for _ in range(int(sec * A.fps))]
    hold(dash.card_frame([(title, 46, "white", "bold"), (desc, 22, "#d1d5db", "normal"),
                          (f"terrain: {row['terrain'].replace('_', ' ')}", 18, "#9ca3af", "normal")]), 2.5)
    dash.start(ep)
    scene = Scene3D(sim, A.look)
    j_end = min(len(log), int(T_show / 0.02))
    js, j = [], int(first / 0.02)
    while j < j_end:
        slow = (not A.no_slowmo) and fall_t is not None and fall_t - 1.5 <= j * 0.02 <= fall_t + 0.5
        js.append((j, slow))
        j += 1 if slow else 2
    still_at = int(((fall_t - 0.6) if fall_t else 0.6 * T_show) / 0.02)
    saved = False
    frame = None
    for j, slow in js:
        q = log[j]["qpos"]
        ww = 1.0 - log[j]["Y1"][wj] / log[0]["Y1"][wj] if wj is not None else 0.0
        img = scene.frame(q, log[j], status[j], wjid, ww, ground_z(sim, q[0], q[1]))
        frame = dash.draw(img, ep, j, slow)
        ff.stdin.write(np.ascontiguousarray(frame).tobytes())
        if not saved and j >= still_at:
            import matplotlib.image as mpimg
            mpimg.imsave(os.path.join(still_dir, f"still_{k}_{title.lower().replace(' ', '_')}.png"), np.ascontiguousarray(frame))
            saved = True
    hold(frame, 1.0)
    # ---- result of this scenario: when did each alarm level first switch on? ----
    tt = np.arange(len(status)) * 0.02
    end = fall_t if fall_t is not None else T_show
    first_on = lambda mask: (tt[np.where(mask & (tt <= end))[0][0]] if (mask & (tt <= end)).any() else None)
    on_c = first_on(np.isin(status, ["caution", "imminent"]))
    on_i = first_on(status == "imminent")
    if fall_t is not None:
        res = [(f"fell at {fall_t:.2f} s" + (f"   (first cause at {min(starts.values()):.2f} s)" if starts else ""), "white"),
               (f"caution alarm  {fall_t - on_c:.1f} s before the fall" if on_c is not None else "no caution alarm before the fall",
                "#f2c46d" if on_c is not None else "#9ca3af"),
               (f"imminent alarm  {fall_t - on_i:.1f} s before the fall" if on_i is not None else "no imminent alarm before the fall",
                "#ef8a98" if on_i is not None else "#9ca3af")]
    else:
        sh = (tt <= T_show)
        tc = float(np.isin(status[sh], ["caution", "imminent"]).sum() * 0.02)
        ti = float((status[sh] == "imminent").sum() * 0.02)
        res = [("did not fall", "white"),
               ("no alarm at all  (correct)" if tc == 0 else f"caution alarm on for {tc:.1f} s in total  (false alarm)",
                "#8fd3a8" if tc == 0 else "#f2c46d"),
               ("" if ti == 0 else f"imminent alarm on for {ti:.1f} s  (false alarm)", "#ef8a98")]
    hold(dash.card_frame([(f"Result - {title}", 40, "white", "bold")] + [(t_, 22, c_, "normal") for t_, c_ in res]), 3.0)
    ff.stdin.close(); ff.wait()
    scene.r.close()
    print(f"  {title:24s} episode {i:5d}  {row['terrain']:11s}  " + "  |  ".join(t_ for t_, _ in res if t_)
          + f"   [re-sim vs recording max diff {diff:.1e}, {time.time() - t0:.0f} s]", flush=True)


def main():
    from np_predictor import NumpyLSTM
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is missing:  sudo apt install ffmpeg")
    out = os.path.expanduser(A.out)
    odir = os.path.dirname(out)
    os.makedirs(odir, exist_ok=True)
    if A._part:                                          # child process: one scenario
        segment(A._title, A._desc, A._ep, A._k, A._part, odir)
        return
    pred = NumpyLSTM(os.path.join(HERE, "predictors", f"{A.model}.npz"))
    print(f"predictor {A.model} ({pred.name}): {len(pred.signals)} inputs; NumPy = PyTorch within {pred.check_err:.1e}")
    for f in os.listdir(odir):
        if f.startswith("still_") or f.startswith("part_"):
            os.remove(os.path.join(odir, f))
    parts = [os.path.join(odir, "part_00_intro.mp4")]
    ff = open_ff(parts[0])
    dash = Dashboard()
    model_txt = "robot model: LSTM, 21 inputs (IMU + joint positions)" if A.model == "lstm21" else "LSTM, 33 inputs"
    card = dash.card_frame([("Predicting falls of a walking quadruped", 40, "white", "bold"),
                            ("Unitree Go2 in MuJoCo  -  predictor trained only in Isaac Lab (zero-shot)", 20, "#d1d5db", "normal"),
                            (model_txt, 18, "#9ca3af", "normal"),
                            ("", 12, "white", "normal"),
                            ("Ring under the robot and band:   green = safe    amber = caution (fall likely within 3 s)"
                             "    red = imminent (within 1 s)", 17, "#e5e7eb", "normal"),
                            ("Red arrow = push    box = payload    red glow = weak motor    blue patches = slippery ground",
                             17, "#e5e7eb", "normal")])
    for _ in range(int(6.0 * A.fps)):
        ff.stdin.write(card.tobytes())
    ff.stdin.close(); ff.wait()
    jobs = choose(A.pick, A.episode)
    procs = []
    for k, (title, desc, i) in enumerate(jobs, 1):
        part = os.path.join(odir, f"part_{k:02d}.mp4")
        parts.append(part)
        cmd = [sys.executable, os.path.abspath(__file__), "--model", A.model, "--out", out, "--fps", str(A.fps), "--look", A.look,
               "--max_s", str(A.max_s), "--_part", part, "--_title", title, "--_desc", desc, "--_ep", str(i), "--_k", str(k)]
        if A.no_slowmo:
            cmd.append("--no_slowmo")
        procs.append(subprocess.Popen(cmd))
        while sum(p.poll() is None for p in procs) >= A.jobs:
            time.sleep(0.5)
    bad = [p.wait() for p in procs]
    if any(bad):
        raise SystemExit("a scenario failed - see the messages above")
    lst = os.path.join(odir, "parts.txt")
    with open(lst, "w") as fh:
        fh.writelines(f"file '{p}'\n" for p in parts)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", out], check=True)
    for p in parts + [lst]:
        os.remove(p)
    print(f"\nvideo: {out}\nstills: {odir}/still_*.png")


if __name__ == "__main__":
    main()
