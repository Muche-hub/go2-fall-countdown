"""record_mujoco_scen.py = record_mujoco.py + a default-OFF scenario hook (SCEN table, fault_frac).  With SCEN empty every
episode is identical to record_mujoco.py.  Original docstring follows.

record_mujoco.py - record Go2 fall-countdown episodes in MuJoCo, with the SAME recipe as the Isaac recorder.

Copied from isaac/record_countdown.py (v3): same groups (healthy 40 %, 5 single causes, 10 pairs, 10 triples,
all five), same balanced deck per terrain, same cause strengths, ramps, onsets, sudden share (20 %), mix
softness, mild healthy variation, commands, fall rule, early cut (1 s after the fall), skip rules and the same
.npz / episodes.csv format, so tools/build_labels.py and train/prepare.py work unchanged.

Nothing is tuned on MuJoCo: the cause strengths are the Isaac ones, fixed before any scoring.
Differences that MuJoCo forces (written in the paper):
  * friction: MuJoCo uses ONE sliding friction per contact and takes the LARGER of the two surfaces, so every
    geom (ground + robot) gets the friction level (Isaac: robot static mu, ground 1.0, combine = multiply).
  * one robot at a time on its own copy of the terrain; several CPU processes in parallel.

    python3 ~/go2_fall_countdown/mujoco/record_mujoco.py --out ~/go2_fall_countdown/data/mujoco_sample --n 60
    python3 ~/go2_fall_countdown/mujoco/record_mujoco.py --out ~/go2_fall_countdown/data/mujoco --n 1200 --rec_seed 7002
"""
import argparse
import csv
import json
import os
import sys
import time
from itertools import combinations
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=60, help="number of episodes (20 s each)")
ap.add_argument("--first", type=int, default=0, help="index of the first episode (to ADD to a folder)")
ap.add_argument("--rec_seed", type=int, default=7001)
ap.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 2) - 2)))
ap.add_argument("--healthy_frac", type=float, default=0.40)
ap.add_argument("--sudden_frac", type=float, default=0.20)
ap.add_argument("--fall_deg", type=float, default=46.0)
A = ap.parse_args()

# ---------------- recipe: identical to record_countdown.py v3 ----------------
SINGLE = ["push", "slip", "weak_motor", "delay", "payload"]
GROUPS = [(c,) for c in SINGLE] + list(combinations(SINGLE, 2)) + list(combinations(SINGLE, 3)) + [tuple(SINGLE)]
SOFT_OF = {1: 1.0, 2: 0.6, 3: 0.35, 5: 0.15}
TERR = ["flat", "rough", "slope_up", "slope_down", "stairs_up", "stairs_down"]
PUSH_N, PUSH_DUR, PUSH_RAMP_FRAC = (30.0, 140.0), (0.3, 3.0), (0.2, 0.35)
SLIP_MU, SLIP_RAMP = (0.08, 0.01), (1.0, 2.0)
WEAK_SCALE, WEAK_RAMP = (0.10, 0.0), (1.0, 3.0)
DELAY_MS, DELAY_RAMP = (40.0, 120.0), (1.0, 3.0)
PAYLOAD_KG, PAYLOAD_OX, PAYLOAD_OY, PAYLOAD_RAMP = (8.0, 14.0), (0.08, 0.16), (0.0, 0.05), (1.0, 2.0)
SUDDEN_RAMP, SUDDEN_PUSH_RAMP = (0.02, 0.2), (0.02, 0.1)
TICK = 5
SCEN = {}      # episode index -> {"fault","s","onset","dur","ramp","vx","vy"}; empty = the normal recipe (set by scenario_study.py)


def fault_frac(t, start, ramp, off=float("inf"), back=1.0):
    """0..1 size of a fault at time t: ramps up over `ramp` s from `start`, and (if `off` is finite) back down over `back` s
    from `off`.  With off = inf this is exactly the recorder's clip((t - start) / ramp, 0, 1)."""
    up = min(max((t - start) / ramp, 0.0), 1.0)
    down = 1.0 - min(max((t - off) / back, 0.0), 1.0)
    return up * down
MU_LEVELS = [0.8, 0.6, 0.45, 0.35, 0.25, 0.18, 0.15, 0.12, 0.10, 0.08, 0.06, 0.05, 0.04, 0.03, 0.02, 0.015, 0.01]
MILD_MU, MILD_KG, MILD_MOTOR, MILD_LAG = (0.8, 1.2), (0.0, 0.3), (0.98, 1.0), (0, 2)
ONSET, MIX_GAP, VX, VY = (4.0, 6.0), (0.5, 1.5), (0.25, 0.6), (-0.15, 0.15)
POSE_XY, TILE_HALF = 0.5, 26.0 / 2 - 0.4
T_STEPS = 1000                                   # 20 s at 50 Hz
KEYS = ["gyro", "acc", "proj_grav", "joint_pos", "joint_vel", "torque", "foot_contact", "cmd", "base_height",
        "base_lin_vel", "push_force", "action", "pos_xy"]


def lerp(r, s):
    return r[0] + s * (r[1] - r[0])


# ---------------- balanced plan (main process): every terrain draws from its own shuffled deck ----------------
def make_plan(n_total, seed, hf):
    plan_rng = np.random.default_rng(seed)
    decks = {t: [] for t in TERR}

    def refill():
        dk = list(GROUPS)
        dk += [()] * int(round(len(dk) * hf / (1.0 - hf)))
        return [dk[i] for i in plan_rng.permutation(len(dk))]

    plan = []
    for i in range(n_total):
        t = TERR[i % len(TERR)]
        if not decks[t]:
            decks[t] = refill()
        plan.append((i, t, decks[t].pop()))
    return plan


_SIMS = {}


def get_sim(terrain):
    import go2_mj as g
    if terrain not in _SIMS:
        _SIMS[terrain] = g.Go2Sim(seed=0, terrain=terrain)         # contact settings = setting C (default)
    return _SIMS[terrain]


def run_episode(job):
    import go2_mj as g
    i, terrain, group = job
    out = os.path.expanduser(A.out)
    rng = np.random.default_rng(A.rec_seed * 100000 + i)
    sim = get_sim(terrain)
    sim.rng = np.random.default_rng(A.rec_seed * 100000 + i + 50000)   # observation noise stream
    active = np.array([c in group for c in SINGLE])
    ncause = int(active.sum())

    # ---- healthy start state + command (Isaac: reset_base pose +-0.5 m, any yaw; heading command) ----
    yaw0, heading = rng.uniform(-np.pi, np.pi), rng.uniform(-np.pi, np.pi)
    vx, vy = rng.uniform(*VX), rng.uniform(*VY)
    mu0, kg0 = rng.uniform(*MILD_MU), rng.uniform(*MILD_KG)
    m0 = rng.uniform(*MILD_MOTOR, 12)
    lag0 = int(rng.integers(MILD_LAG[0], MILD_LAG[1] + 1))
    xy0 = rng.uniform(-POSE_XY, POSE_XY, 2)

    # ---- timing ----
    start = np.full(5, np.nan)
    first = rng.uniform(*ONSET)
    gaps = rng.uniform(*MIX_GAP, 5)
    order = np.argsort(rng.random(5))
    act_ids = [j for j in order if active[j]]
    for r_, j in enumerate(act_ids):
        start[j] = first if r_ == 0 else first + gaps[j]

    # ---- strengths ----
    s = rng.random(5) * SOFT_OF.get(ncause, 1.0)
    push_F, push_D = lerp(PUSH_N, s[0]), rng.uniform(*PUSH_DUR)
    push_ru, push_ang = push_D * rng.uniform(*PUSH_RAMP_FRAC), rng.uniform(0, 2 * np.pi)
    slip_mu, slip_r = lerp(SLIP_MU, s[1]), rng.uniform(*SLIP_RAMP)
    slip_idx = int(np.argmin(np.abs(np.array(MU_LEVELS) - slip_mu)))
    weak_pool = [j for j, n in enumerate(g.ISAAC_JOINTS) if "thigh" in n or "calf" in n]
    weak_j = weak_pool[int(rng.integers(0, len(weak_pool)))]
    weak_sc, weak_r = lerp(WEAK_SCALE, s[2]), rng.uniform(*WEAK_RAMP)
    delay_ms, delay_r = lerp(DELAY_MS, s[3]), rng.uniform(*DELAY_RAMP)
    lag_tgt = int(np.clip(np.round(delay_ms / 1000.0 / g.PHYS_DT), 0, g.MAX_LAG))
    kg, ox, oy = lerp(PAYLOAD_KG, s[4]), rng.uniform(*PAYLOAD_OX), rng.uniform(*PAYLOAD_OY)
    pay_r = rng.uniform(*PAYLOAD_RAMP)
    sudden = bool(rng.random() < A.sudden_frac) and ncause > 0
    sr = rng.uniform(*SUDDEN_RAMP, 4)
    if sudden:
        slip_r, weak_r, delay_r, pay_r = sr
        push_ru = min(rng.uniform(*SUDDEN_PUSH_RAMP), push_D / 2)
    onset_type = "none" if ncause == 0 else ("sudden" if sudden else "gradual")
    scen = SCEN.get(i)
    off_t = float("inf")
    if scen and ncause == 1:                                    # ---- controlled scenario: ONE fault, fixed strength / time ----
        jf = SINGLE.index(scen["fault"])
        assert active[jf], "scenario fault must be the episode's only cause"
        sv, sudden, onset_type = float(scen["s"]), False, "scenario"
        s = np.zeros(5); s[jf] = sv
        start[:] = np.nan; start[jf] = scen["onset"]
        vx, vy = scen.get("vx", vx), scen.get("vy", vy)
        if jf == 0:
            push_F, push_D = lerp(PUSH_N, sv), scen["dur"]
            push_ru = 0.275 * push_D
        elif jf == 1:
            slip_mu, slip_r = lerp(SLIP_MU, sv), scen["ramp"]
            slip_idx = int(np.argmin(np.abs(np.array(MU_LEVELS) - slip_mu)))
        elif jf == 2:
            weak_sc, weak_r = lerp(WEAK_SCALE, sv), scen["ramp"]
        elif jf == 3:
            delay_ms, delay_r = lerp(DELAY_MS, sv), scen["ramp"]
            lag_tgt = int(np.clip(np.round(delay_ms / 1000.0 / g.PHYS_DT), 0, g.MAX_LAG))
        else:
            kg, pay_r = lerp(PAYLOAD_KG, sv), scen["ramp"]
        if jf != 0:
            off_t = scen["onset"] + scen["dur"]                 # inf for a permanent fault

    # ---- reset ----
    sim.reset(yaw=yaw0, cmd=(vx, vy), heading=heading, mu=mu0, extra_kg=0.0, motor=m0, lag=0)
    sim.set_lag(lag0)
    sim.m.body_mass[sim.base] = sim.mass0[sim.base] + kg0          # mild extra mass, no COM shift (as Isaac)
    sim.d.qpos[0:2] = xy0
    import mujoco
    mujoco.mj_forward(sim.m, sim.d)
    Y1_0, Y2_0 = sim.Y1.copy(), sim.Y2.copy()
    BIG = 1e6
    p_on = start[0] if active[0] else BIG
    w_on = start[2] if active[2] else BIG
    d_on = start[3] if active[3] else BIG
    p_dir = np.array([np.cos(push_ang), np.sin(push_ang), 0.0])
    onehot = np.eye(12)[weak_j]
    lag_last, slip_cur, pay_last = lag0, -1, 0.0
    use_contact = not terrain.startswith("stairs")
    rec = {k: [] for k in KEYS}
    fidx, left_idx, reason = None, None, ""
    applied = np.zeros(12)

    for k in range(T_STEPS):
        t = k * g.DT
        tau = t - p_on
        ramp = max(0.0, min(tau / push_ru, (push_D - tau) / push_ru, 1.0))
        mag = push_F * ramp if 0.0 <= tau <= push_D else 0.0
        if active[2]:
            w = fault_frac(t, w_on, weak_r, off_t)
            sc = 1.0 - onehot * (w * (1.0 - weak_sc))
            sim.Y1, sim.Y2 = Y1_0 * sc, Y2_0 * sc
        if active[3]:
            wd = fault_frac(t, d_on, delay_r, off_t)
            lag_now = int(round(lag0 + wd * (lag_tgt - lag0)))
            if lag_now != lag_last:
                sim.set_lag(lag_now); lag_last = lag_now
        if k % TICK == 0:
            if active[1] and t >= start[1]:
                lvl = int(round(fault_frac(t, start[1], slip_r, off_t) * slip_idx))
                if lvl != slip_cur:
                    sim.set_friction(mu0 if (scen and lvl == 0) else MU_LEVELS[lvl]); slip_cur = lvl
            if active[4]:
                wp = fault_frac(t, start[4], pay_r, off_t) if t >= start[4] else 0.0
                if abs(wp - pay_last) > 1e-6:
                    sim.set_payload(wp * kg, ox, oy); pay_last = wp

        # ---- record the state at time t (before this control step), like Isaac ----
        sn = sim.sensors()
        base_hit, feet = sim.contacts()
        rec["gyro"].append(sn["gyro"]); rec["acc"].append(sn["acc"]); rec["proj_grav"].append(sn["proj_grav"])
        rec["joint_pos"].append(sn["joint_pos"]); rec["joint_vel"].append(sn["joint_vel"])
        rec["torque"].append(applied.copy()); rec["foot_contact"].append(feet)
        rec["cmd"].append(sim.command()); rec["base_height"].append(sn["base_height"] - sim.ground0)
        rec["base_lin_vel"].append(sn["base_lin_vel"]); rec["pos_xy"].append(sn["pos_xy"])
        rec["push_force"].append(mag)

        rec["action"].append(sim.step(push_body=p_dir * mag).copy())
        applied = sim.applied.copy()

        # ---- fall rule (same as Isaac): roll or pitch > 46 deg, or trunk on the ground (not on stairs) ----
        pg = sn["proj_grav"]
        roll, pitch = np.degrees(np.arctan2(pg[1], -pg[2])), np.degrees(np.arctan2(pg[0], -pg[2]))
        tilt_bad = abs(roll) > A.fall_deg or abs(pitch) > A.fall_deg
        contact_bad = base_hit and use_contact
        if fidx is None and k >= 25 and (tilt_bad or contact_bad):
            fidx, reason = k, ("contact" if contact_bad and not tilt_bad else "tilt")
        if fidx is None and left_idx is None and np.abs(sn["pos_xy"]).max() > TILE_HALF:
            left_idx = k
        if fidx is not None and k >= fidx + 50:
            break
        if left_idx is not None and fidx is None:
            break

    fell = fidx is not None
    L = min(T_STEPS, fidx + 51) if fell else (left_idx if left_idx is not None else T_STEPS)
    L = min(L, len(rec["gyro"]))
    first_t = float(np.nanmin(np.where(active, start, np.inf))) if ncause else np.inf
    first_step = int(round(first_t / g.DT)) if ncause else 10 ** 6
    gname = "+".join(group) or "none"
    base_row = {"terrain": terrain, "group": gname, "n_causes": ncause}
    if L < 150 or (ncause > 0 and first_step >= L - 25):
        return ("skip", {"batch": 0, "env": i, **base_row,
                         "why": reason if fell else "left_tile",
                         "time_s": round((fidx if fell else L) * g.DT, 2),
                         "first_cause_time": round(first_t, 2) if ncause else ""})
    ft = fidx * g.DT if fell else np.nan
    pre = int(fell and (ncause == 0 or ft < first_t))
    lead = ft - first_t if (fell and ncause > 0) else np.nan
    st = {c: (float(start[j]) if active[j] else np.nan) for j, c in enumerate(SINGLE)}
    params = {
        "push": {"peak_N": push_F, "dur_s": push_D, "ramp_s": push_ru, "angle_deg": float(np.degrees(push_ang))} if active[0] else None,
        "slip": {"mu": MU_LEVELS[slip_idx], "ramp_s": slip_r} if active[1] else None,
        "weak_motor": {"joint": g.ISAAC_JOINTS[weak_j], "scale": weak_sc, "ramp_s": weak_r} if active[2] else None,
        "delay": {"ms": lag_tgt * g.PHYS_DT * 1000.0, "ramp_s": delay_r} if active[3] else None,
        "payload": {"kg": kg, "ox": ox, "oy": oy, "ramp_s": pay_r} if active[4] else None,
        "strength_s": [float(x) if active[j] else None for j, x in enumerate(s)],
        "mild": {"mu": mu0, "kg": kg0, "lag": lag0}, "sim": "mujoco",
    }
    fname = f"m{i:05d}.npz"
    arr = {k_: np.asarray(rec[k_][:L], dtype=np.float32) for k_ in KEYS}
    np.savez_compressed(os.path.join(out, fname), t=np.arange(L) * g.DT, **arr,
                        fall_time=ft, fall_reason=reason, terrain=terrain, group=gname, n_causes=ncause,
                        first_cause_time=(first_t if ncause else np.nan), **{f"{c}_start": st[c] for c in SINGLE},
                        onset_type=onset_type, end_time=float((L - 1) * g.DT), left_tile=int((not fell) and left_idx is not None),
                        pre_cause_fall=pre, params_json=json.dumps(params), sim="mujoco")
    bh = arr["base_height"]
    row = {"file": fname, "batch": 0, "env": i, **base_row, "onset_type": onset_type,
           "first_cause_time": round(first_t, 3) if ncause else "",
           **{f"{c}_start": (round(st[c], 3) if active[j] else "") for j, c in enumerate(SINGLE)},
           "push_peak_N": round(push_F, 1) if active[0] else "", "push_dur_s": round(push_D, 2) if active[0] else "",
           "push_angle_deg": round(float(np.degrees(push_ang)), 0) if active[0] else "",
           "slip_mu": MU_LEVELS[slip_idx] if active[1] else "", "slip_ramp_s": round(slip_r, 2) if active[1] else "",
           "weak_joint": g.ISAAC_JOINTS[weak_j] if active[2] else "", "weak_scale": round(weak_sc, 3) if active[2] else "",
           "weak_ramp_s": round(weak_r, 2) if active[2] else "",
           "delay_ms": round(lag_tgt * g.PHYS_DT * 1000.0, 1) if active[3] else "",
           "delay_ramp_s": round(delay_r, 2) if active[3] else "",
           "payload_kg": round(kg, 2) if active[4] else "", "payload_ramp_s": round(pay_r, 2) if active[4] else "",
           "cmd_vx": round(vx, 2), "cmd_vy": round(vy, 2),
           "fell": int(fell), "fall_time": round(ft, 3) if fell else "", "fall_reason": reason,
           "lead_s": round(lead, 3) if not np.isnan(lead) else "", "pre_cause_fall": pre,
           "length_s": round(L * g.DT, 2), "left_tile": int((not fell) and left_idx is not None),
           "height_change_m": round(float(bh[(L - 1) if not fell else max(fidx - 1, 0)] - bh[min(50, L - 1)]), 2),
           "rec_seed": A.rec_seed}
    return ("ok", row)


def report(rows, skips):
    print(f"\nMuJoCo: saved {len(rows)}, skipped {len(skips)}")
    for sk in skips[:20]:
        print(f"   skipped: {sk['why']} at {sk['time_s']} s [{sk['terrain']}, {sk['group']}]")
    isaac = os.path.expanduser("~/go2_fall_countdown/data/full/episodes.csv")
    I = list(csv.DictReader(open(isaac))) if os.path.exists(isaac) else []

    def rate(rs, f):
        g_ = [r for r in rs if f(r)]
        return (f"{100 * np.mean([int(r['fell']) for r in g_]):5.1f}% of {len(g_):<5d}" if g_ else "      -        ")

    print(f"\n  {'':26s} {'MuJoCo fell':>16s}   {'Isaac fell':>16s}")
    for k_ in (0, 1, 2, 3, 5):
        f = lambda r, k_=k_: int(r["n_causes"]) == k_
        print(f"  {str(k_) + ' cause(s)':26s} {rate(rows, f)}   {rate(I, f)}")
    for c in SINGLE:
        f = lambda r, c=c: r["group"] == c
        print(f"  {c + ' alone':26s} {rate(rows, f)}   {rate(I, f)}")
    for t in TERR:
        f = lambda r, t=t: r["terrain"] == t and int(r["n_causes"]) == 0
        hs = [s_ for s_ in skips if s_["terrain"] == t and s_["n_causes"] == 0 and s_["why"] != "left_tile"]
        nh = sum(int(r["fell"]) for r in rows if f(r)) + len(hs)
        print(f"  {'HEALTHY on ' + t:26s} {rate(rows, f)}   {rate(I, f)}" + ("   <-- PROBLEM" if nh else ""))
    pre = sum(int(r["pre_cause_fall"]) for r in rows if int(r["n_causes"]) > 0)
    if pre:
        print(f"  WARNING: {pre} robots fell BEFORE their first cause")
    ld = [float(r["lead_s"]) for r in rows if r["lead_s"] != ""]
    if ld:
        print(f"  time from first cause to fall: median {np.median(ld):.2f} s")


def main():
    out = os.path.expanduser(A.out)
    os.makedirs(out, exist_ok=True)
    plan = make_plan(A.first + A.n, A.rec_seed, A.healthy_frac)[A.first:]
    print(f"REC MuJoCo: {A.n} episodes -> {out}  ({A.workers} processes, rec_seed {A.rec_seed})")
    t0 = time.time()
    rows, skips = [], []
    with get_context("fork").Pool(A.workers) as pool:       # fork: workers share the parsed arguments
        for n_done, (kind, r) in enumerate(pool.imap_unordered(run_episode, plan, chunksize=1), 1):
            (rows if kind == "ok" else skips).append(r)
            if n_done % max(1, A.n // 20) == 0 or n_done == A.n:
                el = time.time() - t0
                print(f"  {n_done}/{A.n} done   {el / 60:.1f} min, about {el / n_done * (A.n - n_done) / 60:.1f} min left", flush=True)
    rows.sort(key=lambda r: r["file"]); skips.sort(key=lambda r: r["env"])
    csv_path = os.path.join(out, "episodes.csv")
    old = [r for r in csv.DictReader(open(csv_path))] if (A.first > 0 and os.path.exists(csv_path)) else []
    old = [r for r in old if r["file"] not in {x["file"] for x in rows}]
    allrows = old + rows
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(allrows)
    sk_path = os.path.join(out, "skipped.csv")
    old_sk = [r for r in csv.DictReader(open(sk_path))] if (A.first > 0 and os.path.exists(sk_path)) else []
    with open(sk_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["batch", "env", "terrain", "group", "n_causes", "why", "time_s", "first_cause_time"])
        w.writeheader(); w.writerows(old_sk + skips)
    report(rows, skips)
    print(f"\nREC saved {len(rows)} episodes in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
