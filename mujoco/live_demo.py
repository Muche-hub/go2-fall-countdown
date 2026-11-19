"""live_demo.py - INTERACTIVE demo: you disturb the walking Go2 in MuJoCo and watch the fall predictor react live.

    python3 ~/go2_fall_countdown/mujoco/live_demo.py                       (flat ground)
    python3 ~/go2_fall_countdown/mujoco/live_demo.py --terrain stairs_up   (rough, slope_up, slope_down, stairs_down)

Two windows open:
  * the MuJoCo 3D view (drag with the mouse to move the camera; the robot is followed automatically)
  * the dashboard with buttons. Click it once, then use the keys:
        P  push (sustained shove, random direction; strength from the slider)
        W  add 4 kg payload (up to 14 kg)          S  slippery floor on / off
        M  weaken one leg motor on / off           D  add 40 ms motor delay (up to 120 ms)
        R  reset the robot (all disturbances off)  Q  quit
The predictor is the trained LSTM (NumPy), with its own thresholds from Isaac validation, fed only with the
robot's own IMU + joint sensors, exactly like a real robot would be. It runs every control step (50 Hz).
Disturbances use the same physics as the recorder (force on the trunk, friction, motor torque limit,
command delay, extra trunk mass). After a fall the robot resets by itself after 3 s.
"""
import argparse
import os
import sys
import time
from collections import deque
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
COL = {"safe": "#2e8b57", "caution": "#e09b2d", "imminent": "#d1495b", "warm": "#8a8f98", "fallen": "#111827"}


# =========================================================== dashboard (own process, own window)
def dashboard(q_in, q_cmd, info):
    import matplotlib
    for bk in ("TkAgg", "QtAgg", "Qt5Agg"):
        try:
            matplotlib.use(bk, force=True)
            import matplotlib.pyplot as plt
            plt.figure().clf(); plt.close("all")
            break
        except Exception:
            continue
    else:
        print("no window backend for matplotlib - install one:  sudo apt install python3-tk"); q_cmd.put("quit"); return
    from matplotlib.widgets import Button, Slider
    plt.rcParams.update({"font.size": 11, "toolbar": "None"})
    fig = plt.figure(figsize=(9.5, 9.0), facecolor="white")
    try:
        fig.canvas.manager.set_window_title("Go2 fall predictor - live")
    except Exception:
        pass
    fig.text(0.04, 0.965, "Live fall prediction", fontsize=18, weight="bold")
    fig.text(0.04, 0.937, f"{info['model']}  |  terrain: {info['terrain']}  |  trained in Isaac Lab, running in MuJoCo",
             fontsize=10.5, color="#6b7280")
    ax_card = fig.add_axes([0.04, 0.77, 0.92, 0.15]); ax_card.axis("off")
    card = plt.Rectangle((0, 0), 1, 1, transform=ax_card.transAxes, fc="#f3f4f6", ec="none"); ax_card.add_patch(card)
    s_word = ax_card.text(0.03, 0.70, "", fontsize=28, weight="bold", va="center")
    s_count = ax_card.text(0.03, 0.38, "", fontsize=15, va="center")
    s_prob = ax_card.text(0.03, 0.13, "", fontsize=12, va="center", color="#6b7280")
    s_rt = ax_card.text(0.98, 0.13, "", fontsize=10, va="center", ha="right", color="#9ca3af")
    # risk curve
    ax_r = fig.add_axes([0.10, 0.52, 0.85, 0.19])
    hx = np.arange(1, 31) * 0.1
    r_line, = ax_r.plot(hx, np.zeros(30), color="#1f2328", lw=2.2)
    ax_r.axhline(0.5, color="#9ca3af", ls=":", lw=1)
    ax_r.plot([3.0], [info["caution_thr"]], "D", color=COL["caution"], ms=8)
    ax_r.plot([1.0], [info["imminent_thr"]], "D", color=COL["imminent"], ms=8)
    ax_r.annotate("imminent threshold", (1.0, info["imminent_thr"]), xytext=(8, 0), textcoords="offset points",
                  fontsize=9, color=COL["imminent"], va="center")
    ax_r.annotate("caution threshold", (3.0, info["caution_thr"]), xytext=(-8, 10), textcoords="offset points",
                  fontsize=9, color=COL["caution"], ha="right")
    ax_r.set_xlim(0, 3.05); ax_r.set_ylim(0, 1); ax_r.set_yticks([0, 0.5, 1]); ax_r.set_yticklabels(["0", "50%", "100%"])
    ax_r.set_title("Chance of falling within t (predicted now)", loc="left", fontsize=12)
    ax_r.set_xlabel("time ahead t [s]"); ax_r.grid(color="#e5e7eb"); ax_r.spines[["top", "right"]].set_visible(False)
    # scrolling timeline (last 10 s)
    ax_t = fig.add_axes([0.10, 0.27, 0.85, 0.16])
    ax_b = fig.add_axes([0.10, 0.435, 0.85, 0.018]); ax_b.axis("off")
    N = 500
    tl1, = ax_t.plot([], [], color=COL["imminent"], lw=1.8, label="chance within 1 s")
    tl3, = ax_t.plot([], [], color=COL["caution"], lw=1.8, label="chance within 3 s")
    ax_t.set_ylim(0, 1.02); ax_t.set_xlim(-10, 0); ax_t.set_yticks([0, 0.5, 1]); ax_t.set_yticklabels(["0", "50%", "100%"])
    ax_t.set_xlabel("seconds ago"); ax_t.grid(color="#e5e7eb"); ax_t.spines[["top", "right"]].set_visible(False)
    ax_t.legend(loc="upper left", fontsize=9, frameon=False, ncol=2)
    band = ax_b.imshow(np.ones((1, N, 3)), aspect="auto", extent=(0, 1, 0, 1), interpolation="nearest")
    ax_b.set_title("alarm over the last 10 s", loc="left", fontsize=10, color="#6b7280", pad=2)
    marks = []
    # disturbance read-out
    d_txt = fig.text(0.04, 0.215, "", fontsize=11, family="monospace", va="top")
    # controls
    ax_sl = fig.add_axes([0.20, 0.135, 0.30, 0.025])
    sl = Slider(ax_sl, "push N", 30, 140, valinit=90, valstep=5)
    ax_v = fig.add_axes([0.64, 0.135, 0.25, 0.025])
    sv = Slider(ax_v, "speed", 0.25, 0.6, valinit=info["vx"], valstep=0.05)
    names = [("Push (P)", "push"), ("+4 kg (W)", "payload"), ("Slip (S)", "slip"), ("Weak motor (M)", "weak"),
             ("+40 ms (D)", "delay"), ("Reset (R)", "reset")]
    btns = []
    for k, (lab, cmd) in enumerate(names):
        b = Button(fig.add_axes([0.04 + k * 0.155, 0.04, 0.145, 0.06]), lab, color="#eef2f7", hovercolor="#dbe4f0")
        b.on_clicked(lambda _e, c=cmd: q_cmd.put(c if c != "push" else f"push {sl.val}"))
        btns.append(b)
    sv.on_changed(lambda v: q_cmd.put(f"speed {v}"))
    keymap = {"p": None, "w": "payload", "s": "slip", "m": "weak", "d": "delay", "r": "reset", "q": "quit"}
    for k_ in ("keymap.save", "keymap.quit", "keymap.fullscreen", "keymap.grid", "keymap.yscale", "keymap.xscale",
               "keymap.pan", "keymap.zoom", "keymap.home", "keymap.back", "keymap.forward"):
        plt.rcParams[k_] = []

    def on_key(e):
        if e.key in keymap:
            q_cmd.put(f"push {sl.val}" if e.key == "p" else keymap[e.key])
            if e.key == "q":
                plt.close(fig)
    fig.canvas.mpl_connect("key_press_event", on_key)
    hist1, hist3, hstat = deque(maxlen=N), deque(maxlen=N), deque(maxlen=N)
    rgb = {"safe": (0.18, 0.55, 0.34), "caution": (0.88, 0.61, 0.18), "imminent": (0.82, 0.29, 0.36),
           "warm": (0.85, 0.86, 0.88), "fallen": (0.1, 0.1, 0.12)}
    last = None
    plt.ion(); plt.show()
    while plt.fignum_exists(fig.number):
        got = False
        while not q_in.empty():
            msg = q_in.get()
            if msg == "quit":
                plt.close(fig); return
            if msg.get("reset"):
                hist1.clear(); hist3.clear(); hstat.clear()
            c = msg["C"]
            hist1.append(np.nan if c is None else c[9]); hist3.append(np.nan if c is None else c[-1]); hstat.append(msg["status"])
            last, got = msg, True
        if got and last is not None:
            st, c = last["status"], last["C"]
            word = {"safe": "SAFE", "caution": "CAUTION", "imminent": "IMMINENT FALL", "warm": "WARMING UP",
                    "fallen": "FALLEN"}[st]
            s_word.set_text(word); s_word.set_color(COL[st])
            card.set_facecolor({"safe": "#e7f4ec", "caution": "#fcf0dc", "imminent": "#fae3e6", "warm": "#f3f4f6",
                                "fallen": "#e5e7eb"}[st])
            if st == "fallen":
                s_count.set_text("the robot fell - it will reset in a moment"); s_prob.set_text("")
            elif c is None:
                s_count.set_text("collecting the first 2 s of sensor data ..."); s_prob.set_text(""); r_line.set_ydata(np.zeros(30))
            else:
                hit = np.where(c >= 0.5)[0]
                s_count.set_text(f"Predicted fall in ~{(hit[0] + 1) * 0.1:.1f} s" if len(hit) else
                                 "Fall not yet likely (below 50 %) within 3 s")
                s_prob.set_text(f"chance within 1 s: {100 * c[9]:3.0f} %     chance within 3 s: {100 * c[-1]:3.0f} %")
                r_line.set_ydata(c)
            s_rt.set_text(f"sim t = {last['t']:5.1f} s   speed x{last['rt']:.2f} real time   predictor {last['ms']:.1f} ms")
            n = len(hist1)
            x = (np.arange(n) - n + 1) * 0.02
            tl1.set_data(x, list(hist1)); tl3.set_data(x, list(hist3))
            b = np.ones((1, N, 3))
            if n:
                b[0, N - n:] = [rgb[s] for s in hstat]
            band.set_data(b)
            dd = last["dist"]
            d_txt.set_text(f"hidden disturbances now:  push {dd['push']:5.0f} N   payload {dd['kg']:4.1f} kg   "
                           f"friction {dd['mu']:4.2f}\n                          weak motor {dd['weak']:<16s}  delay {dd['lag_ms']:3.0f} ms")
        plt.pause(0.08)
    q_cmd.put("quit")


# =========================================================== simulation (main process, MuJoCo viewer)
class Disturbances:
    """live versions of the recorder's causes; each moves smoothly toward its target (no instant jumps)."""

    def __init__(self, sim, rng):
        self.sim, self.rng = sim, rng
        self.reset()

    def reset(self):
        self.pushes = []                                  # (start, duration, peak N, unit dir body frame)
        self.kg_t = self.kg = 0.0
        self.mu_t = self.mu = 1.0
        self.weak_j, self.ws_t, self.ws = None, 1.0, 1.0
        self.lag_t = self.lag = 0.0
        self.Y1_0, self.Y2_0 = self.sim.Y1.copy(), self.sim.Y2.copy()

    def command(self, cmd, t):
        import go2_mj as g
        if cmd.startswith("push"):
            a = self.rng.uniform(0, 2 * np.pi)
            self.pushes.append((t, 1.0, float(cmd.split()[1]), np.array([np.cos(a), np.sin(a), 0.0])))
        elif cmd == "payload":
            self.kg_t = min(14.0, self.kg_t + 4.0)
        elif cmd == "slip":
            self.mu_t = 0.05 if self.mu_t > 0.5 else 1.0
        elif cmd == "weak":
            if self.ws_t < 1.0:
                self.ws_t = 1.0
            else:
                pool = [j for j, n in enumerate(g.ISAAC_JOINTS) if "thigh" in n or "calf" in n]
                self.weak_j, self.ws_t = int(self.rng.choice(pool)), 0.0
        elif cmd == "delay":
            self.lag_t = min(120.0, self.lag_t + 40.0)

    def apply(self, t, k, dt):
        f = np.zeros(3)
        for (t0, dur, F, u) in self.pushes:
            tau = t - t0
            if 0 <= tau <= dur:
                f += u * F * min(tau / 0.25, (dur - tau) / 0.25, 1.0)
        self.pushes = [p for p in self.pushes if t - p[0] <= p[1]]
        step = lambda v, tgt, rate: tgt if abs(tgt - v) <= rate * dt else v + np.sign(tgt - v) * rate * dt
        self.kg, self.mu = step(self.kg, self.kg_t, 6.0), step(self.mu, self.mu_t, 0.7)
        self.ws, self.lag = step(self.ws, self.ws_t, 0.5), step(self.lag, self.lag_t, 40.0)
        if k % 5 == 0:
            self.sim.set_payload(self.kg, 0.1, 0.02)
            self.sim.set_friction(self.mu)
        sc = np.ones(12)
        if self.weak_j is not None:
            sc[self.weak_j] = self.ws
        self.sim.Y1, self.sim.Y2 = self.Y1_0 * sc, self.Y2_0 * sc
        self.sim.set_lag(int(round(self.lag / 5.0)))
        return f

    def readout(self, f):
        import go2_mj as g
        w = "off" if self.weak_j is None or self.ws > 0.99 else \
            f"{g.ISAAC_JOINTS[self.weak_j].replace('_joint', '')} {100 * self.ws:.0f}%"
        return {"push": float(np.linalg.norm(f)), "kg": self.kg, "mu": self.mu, "weak": w, "lag_ms": self.lag}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--terrain", default="flat", choices=["flat", "rough", "slope_up", "slope_down", "stairs_up", "stairs_down"])
    ap.add_argument("--model", default="lstm21")
    ap.add_argument("--look", default="real")
    ap.add_argument("--vx", type=float, default=0.4)
    a = ap.parse_args()
    import mujoco
    import mujoco.viewer
    import go2_mj as g
    from np_predictor import NumpyLSTM
    pred = NumpyLSTM(os.path.join(HERE, "predictors", f"{a.model}.npz"))
    sim = g.Go2Sim(seed=0, terrain=a.terrain, look=a.look)
    rng = np.random.default_rng()
    ctx = get_context("spawn")
    q_out, q_cmd = ctx.Queue(maxsize=200), ctx.Queue()
    info = {"model": "robot model: LSTM, 21 inputs" if a.model == "lstm21" else "LSTM, 33 inputs", "terrain": a.terrain,
            "caution_thr": pred.caution_thr, "imminent_thr": pred.imminent_thr, "vx": a.vx}
    dash = ctx.Process(target=dashboard, args=(q_out, q_cmd, info), daemon=True)
    dash.start()

    def fresh():
        sim.reset(yaw=0.0, cmd=(a.vx, 0.0), heading=0.0)
        return Disturbances(sim, rng), deque(maxlen=pred.win), {"caution": [False, 0], "imminent": [False, 0]}

    dist, buf, alarm = fresh()
    k, fall_at, vx = 0, None, a.vx
    with mujoco.viewer.launch_passive(sim.m, sim.d, show_left_ui=False, show_right_ui=False) as v:
        v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        v.cam.trackbodyid = sim.base
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 2.6, -18.0, 135.0
        wall0, sim0 = time.time(), 0.0
        while v.is_running():
            while not q_cmd.empty():
                c = q_cmd.get()
                if c == "quit":
                    v.close(); break
                if c == "reset":
                    dist, buf, alarm = fresh(); k, fall_at = 0, None; wall0, sim0 = time.time(), 0.0
                    q_out.put_nowait({"reset": True, "C": None, "status": "warm", "t": 0.0, "rt": 1.0, "ms": 0.0,
                                      "dist": dist.readout(np.zeros(3))}) if not q_out.full() else None
                elif c.startswith("speed"):
                    vx = float(c.split()[1]); sim.cmd_xy[0] = vx
                else:
                    dist.command(c, k * g.DT)
            if not v.is_running():
                break
            t = k * g.DT
            f = dist.apply(t, k, g.DT)
            s = sim.sensors()
            buf.append(np.concatenate([s["gyro"], s["acc"], s["proj_grav"], s["joint_pos"], s["joint_vel"]]))
            sim.step(push_body=f)
            k += 1
            t0 = time.time()
            C = None
            if len(buf) == pred.win:
                C = 1.0 - np.cumprod(1.0 - pred.danger(np.asarray(buf)[None][:, :, pred.cols])[0])
            ms = 1000 * (time.time() - t0)
            for name, col, thr in (("caution", -1, pred.caution_thr), ("imminent", 9, pred.imminent_thr)):
                st = alarm[name]
                v_ = 0.0 if C is None else C[col]
                st[1] = st[1] + 1 if v_ >= thr else 0
                if not st[0] and st[1] >= pred.hold:
                    st[0] = True
                elif st[0] and v_ < pred.hyst * thr:
                    st[0] = False
            rl, pt = sim.tilt_deg()
            if fall_at is None and k > 25 and (abs(rl) > g.FALL_DEG or abs(pt) > g.FALL_DEG
                                               or (sim.contacts()[0] and not a.terrain.startswith("stairs"))):
                fall_at = t
            status = "fallen" if fall_at is not None else ("warm" if C is None else "imminent" if alarm["imminent"][0]
                                                          else "caution" if alarm["caution"][0] else "safe")
            # 3D overlays in the viewer (status ring + push arrow)
            try:
                sc = v.user_scn
                sc.ngeom = 0
                p = sim.d.xpos[sim.base]
                ring = {"safe": (0.18, 0.55, 0.34), "caution": (0.88, 0.61, 0.18), "imminent": (0.82, 0.29, 0.36),
                        "warm": (0.54, 0.56, 0.6), "fallen": (0.1, 0.1, 0.1)}[status]
                mujoco.mjv_initGeom(sc.geoms[0], mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([0.42, 0.004, 0]),
                                    np.array([p[0], p[1], p[2] - s["base_height"] + sim.ground0 + 0.006]) if a.terrain in ("flat", "rough")
                                    else np.array([p[0], p[1], p[2] - 0.33]), np.eye(3).ravel(), np.array([*ring, 0.45], np.float32))
                sc.ngeom = 1
                fw = sim.R() @ f
                if np.linalg.norm(fw) > 1.0:
                    u = fw / np.linalg.norm(fw)
                    mujoco.mjv_initGeom(sc.geoms[1], mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                                        np.array([0.85, 0.1, 0.1, 0.95], np.float32))
                    mujoco.mjv_connector(sc.geoms[1], mujoco.mjtGeom.mjGEOM_ARROW, 0.035,
                                         p - u * (0.2 + 0.004 * np.linalg.norm(fw)), p - u * 0.14)
                    sc.ngeom = 2
            except Exception:
                pass
            v.sync()
            rt = (k * g.DT - sim0) / max(time.time() - wall0, 1e-6)
            if not q_out.full():
                q_out.put_nowait({"C": None if C is None else C.copy(), "status": status, "t": t, "rt": rt, "ms": ms,
                                  "dist": dist.readout(f)})
            ahead = (k * g.DT - sim0) - (time.time() - wall0)
            if ahead > 0:
                time.sleep(ahead)                           # keep to real time
            if fall_at is not None and t - fall_at > 3.0:
                dist, buf, alarm = fresh(); k, fall_at = 0, None; wall0, sim0 = time.time(), 0.0
                if not q_out.full():
                    q_out.put_nowait({"reset": True, "C": None, "status": "warm", "t": 0.0, "rt": 1.0, "ms": 0.0,
                                      "dist": dist.readout(np.zeros(3))})
    try:
        q_out.put_nowait("quit")
    except Exception:
        pass
    dash.join(timeout=2)


if __name__ == "__main__":
    main()
