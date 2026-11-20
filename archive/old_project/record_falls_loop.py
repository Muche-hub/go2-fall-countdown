"""record_falls.py - record Go2 fall data in Isaac Lab with a trained checkpoint.

One .npz per episode + episodes.csv (same format as the MuJoCo collector).
Fall rule: roll OR pitch beyond --fall_deg (46), or the trunk touches the ground on FLAT tiles.
All terminations are off, so every robot walks the whole 20 s; each saved episode is cut 1 s after its fall.
Faults (push, slip, weak_motor, delay, payload, mixed) start at a random time (onset).
NOTE: Isaac joint order is [4 hips, 4 thighs, 4 calves], so do not use --extra track with this data.
"""
import argparse
import csv
import os
import sys

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Record fall data in Isaac Lab.")
parser.add_argument("--task", type=str, default="Unitree-Go2-Final-Play")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--batches", type=int, default=1, help="each batch = num_envs episodes of 20 s")
parser.add_argument("--out", type=str, default=os.path.expanduser("~/fall_data_isaac"))
parser.add_argument("--terrains", type=str, default="flat",
                    help="comma list from: flat, stairs (= up and down), stairs_up, stairs_down, slope, slope_inv, rough, boxes")
parser.add_argument("--slope", type=float, default=0.25, help="slope of the slope tiles (0.25 = about 14 degrees)")
parser.add_argument("--box", type=float, default=0.06, help="box height of the boxes tiles [m]")
parser.add_argument("--step", type=float, default=0.08, help="stair step height [m]")
parser.add_argument("--fall_deg", type=float, default=46.0)
parser.add_argument("--noise", type=float, default=1.0, help="multiplier of the sensor noise added to saved signals")
parser.add_argument("--no_faults", action="store_true", help="healthy robots only")
parser.add_argument("--healthy_frac", type=float, default=None,
                    help="share of episodes with NO fault, e.g. 0.85 (default: 0.10 as before). The faults keep their relative weights")
parser.add_argument("--rec_seed", type=int, default=0)
parser.add_argument("--tile", type=float, default=8.0,
                    help="side length of one terrain tile [m]. 26 lets a robot walk straight for 20 s without leaving it")
parser.add_argument("--fault_level", type=str, default="normal", choices=["normal", "strong"],
                    help="strong = wider delay, slip and payload ranges (the normal ones almost never make this policy fall)")
parser.add_argument("--first_batch", type=int, default=0,
                    help="number of the first round. Use it to ADD rounds to an existing folder from a fresh start of the program")
parser.add_argument("--react", type=str, default="none", choices=["none", "stop", "slow"],
                    help="protective reaction tried after the fault starts: stop = command 0, slow = forward 0.15 m/s only")
parser.add_argument("--safe_checkpoint", type=str, default="", help="protective policy: robots whose reaction has started switch to it")
parser.add_argument("--react_delays", type=str, default="0.0,0.1,0.2,0.3,0.5,1.0",
                    help="seconds after the fault start at which the reaction begins; every fault robot gets one of these or none (equal chance)")
parser.add_argument("--cmd_mode", type=str, default="recorder", choices=["recorder", "play"],
                    help="recorder = new command every 3-5 s (as before); play = keep the commands of the Play config "
                         "(one command per episode, as in training)")
parser.add_argument("--show", action="store_true")
parser.add_argument("--alarm_model", type=str, default="", help="saved 33-value model: the alarm runs live and stops the robot (closed loop)")
parser.add_argument("--alarm_pair", type=str, default="0,1", help="which level 1 and level 2 thresholds of the model form the cascade")
parser.add_argument("--alarm_delay", type=float, default=0.1, help="seconds between the alarm and the stop command")
parser.add_argument("--alarm_frac", type=float, default=0.5, help="share of the robots whose alarm really stops them (the others only log the alarm)")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(visualizer="none")
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app

import importlib.metadata as metadata

import gymnasium as gym
import numpy as np
import torch
from packaging import version
from rsl_rl.runners import OnPolicyRunner

installed_version = metadata.version("rsl-rl-lib")

import isaaclab.terrains as terrain_gen
import isaaclab.utils.math as math_utils
import isaaclab_tasks  # noqa: F401
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils.hydra import hydra_task_config

import unitree_rl_lab.tasks  # noqa: F401
from unitree_rl_lab.tasks.locomotion import mdp

CAUSE_NAMES = ["none", "push", "slip", "weak_motor", "delay", "payload", "mixed"]
CAUSE_PROBS = [0.10, 0.15, 0.15, 0.15, 0.15, 0.10, 0.20]
if args_cli.healthy_frac is not None:
    _o = np.array(CAUSE_PROBS[1:])
    CAUSE_PROBS = [args_cli.healthy_frac] + list(_o / _o.sum() * (1.0 - args_cli.healthy_frac))
SINGLE = ["push", "slip", "weak_motor", "delay", "payload"]       # column order of the "active" matrix
ONSET_S, RAMP_S = (2.5, 8.0), (0.0, 0.5)
PUSH_SPEED = (0.6, 2.5)             # m/s velocity kick
SLIP_MU = (0.04, 0.15)              # friction after the slip starts
WEAK, WEAK_ONE_LEG = (0.10, 0.35), 0.5
DELAY_MS = (25.0, 70.0)
PAYLOAD_KG, PAYLOAD_OX, PAYLOAD_OY = (2.0, 6.0), (0.08, 0.16), (0.0, 0.05)
MILD_MU, MILD_KG, MILD_MOTOR, MILD_LAG = (0.8, 1.2), (0.0, 0.3), (0.98, 1.0), (0, 2)
NOISE = dict(gyro=0.03, acc=0.2, proj_grav=0.005, joint_pos=0.0015, joint_vel=0.05, torque=0.1)
LEGS = ["FL", "FR", "RL", "RR"]
SLIP_DYN, MAX_LAG = (0.03, 0.12), 14
if args_cli.fault_level == "strong":
    DELAY_MS, MAX_LAG = (25.0, 120.0), 24            # up to 120 ms needs a longer delay buffer
    SLIP_MU, SLIP_DYN = (0.02, 0.10), (0.01, 0.08)
    PAYLOAD_KG = (3.0, 10.0)
print(f"REC faults ({args_cli.fault_level}): delay {DELAY_MS} ms, slip mu {SLIP_MU}, payload {PAYLOAD_KG} kg, push {PUSH_SPEED} m/s, weak motor {WEAK}")
TILE_HALF = args_cli.tile / 2 - 0.4      # m: an episode is cut when the robot leaves its tile


def tt(x):
    if isinstance(x, torch.Tensor):
        return x
    try:
        import warp as wp
        return wp.to_torch(x)
    except Exception:
        return x.torch


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)
    if not args_cli.checkpoint:
        raise SystemExit("give --checkpoint /path/to/model_XXXX.pt")
    resume_path = retrieve_file_path(args_cli.checkpoint)
    N = args_cli.num_envs
    env_cfg.scene.num_envs = N

    # ---- no resets except the 20 s time-out; policy sees noisy observations like in training ----
    env_cfg.terminations.base_contact = None
    env_cfg.terminations.bad_orientation = None
    env_cfg.observations.policy.enable_corruption = True

    # ---- terrain: flat and/or stairs of one fixed step height ----
    want = [x.strip() for x in args_cli.terrains.split(",") if x.strip()]
    TERRAIN_GROUPS = {"flat": ["flat"], "stairs": ["stairs_up", "stairs_down"], "stairs_up": ["stairs_up"],
                      "stairs_down": ["stairs_down"], "slope": ["slope"], "slope_inv": ["slope_inv"],
                      "rough": ["rough"], "boxes": ["boxes"]}
    bad = [w for w in want if w not in TERRAIN_GROUPS]
    if bad:
        raise SystemExit(f"--terrains: unknown {bad}; choose from {list(TERRAIN_GROUPS)}")
    h = args_cli.step
    per_group = max(len(TERRAIN_GROUPS[w]) for w in want)        # columns per requested group

    def make(name, prop):
        if name == "flat":
            return terrain_gen.MeshPlaneTerrainCfg(proportion=prop)
        if name in ("stairs_up", "stairs_down"):
            cls = terrain_gen.MeshInvertedPyramidStairsTerrainCfg if name == "stairs_up" else terrain_gen.MeshPyramidStairsTerrainCfg
            return cls(proportion=prop, step_height_range=(h, h), step_width=0.31, platform_width=3.0, border_width=1.0, holes=False)
        if name in ("slope", "slope_inv"):
            cls = terrain_gen.HfPyramidSlopedTerrainCfg if name == "slope" else terrain_gen.HfInvertedPyramidSlopedTerrainCfg
            return cls(proportion=prop, slope_range=(args_cli.slope, args_cli.slope), platform_width=2.0, border_width=0.25)
        if name == "rough":
            return terrain_gen.HfRandomUniformTerrainCfg(proportion=prop, noise_range=(0.01, 0.06), noise_step=0.01, border_width=0.25)
        return terrain_gen.MeshRandomGridTerrainCfg(proportion=prop, grid_width=0.45,
                                                    grid_height_range=(args_cli.box, args_cli.box), platform_width=2.0)

    sub = {}
    for w in want:                                               # every requested group gets the same share
        members = TERRAIN_GROUPS[w]
        for m in members:
            sub[m] = make(m, 1.0 / len(want) / len(members))
    group_of = {"stairs_up": "stairs", "stairs_down": "stairs", "slope_inv": "slope"}
    tg = env_cfg.scene.terrain.terrain_generator
    tg.sub_terrains = sub
    tg.num_rows = 1
    tg.num_cols = len(want) * per_group
    tg.border_width = 5.0
    tg.size = (args_cli.tile, args_cli.tile)
    tg.curriculum = True                       # columns -> terrain types by proportion (known mapping)
    env_cfg.scene.terrain.max_init_terrain_level = None

    # ---- motor delay buffer must reach 50 ms; remove the training-time randomisation we control ourselves ----
    for a_ in env_cfg.scene.robot.actuators.values():
        if hasattr(a_, "max_delay"):
            a_.min_delay, a_.max_delay = 0, MAX_LAG
    for name in ("default", "physx", "newton"):
        ev = getattr(env_cfg.events, name, None)
        if ev is None:
            continue
        for term in ("push_robot", "physics_material", "add_base_mass", "base_com", "actuator_gains", "motor_strength"):
            if hasattr(ev, term):
                setattr(ev, term, None)
    cmd = env_cfg.commands.base_velocity
    if args_cli.cmd_mode == "recorder":
        cmd.ranges.lin_vel_x, cmd.ranges.lin_vel_y, cmd.ranges.ang_vel_z = (0.2, 0.6), (-0.2, 0.2), (-1.0, 1.0)
        cmd.rel_standing_envs = 0.0
        cmd.resampling_time_range = (3.0, 5.0)
    print(f"REC commands ({args_cli.cmd_mode}): vx {cmd.ranges.lin_vel_x}, vy {cmd.ranges.lin_vel_y}, yaw {cmd.ranges.ang_vel_z}, "
          f"resample {cmd.resampling_time_range}, heading {getattr(cmd, 'heading_command', None)}, standing {cmd.rel_standing_envs}")

    env = gym.make(args_cli.task, cfg=env_cfg)
    u = env.unwrapped
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=u.device)
    print(f"REC checkpoint: {resume_path}")
    policy2 = None
    if args_cli.safe_checkpoint:
        runner2 = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner2.load(os.path.expanduser(args_cli.safe_checkpoint))
        policy2 = runner2.get_inference_policy(device=u.device)
        print(f"REC protective policy: {args_cli.safe_checkpoint}")

    dev, dt = u.device, u.step_dt
    phys_dt = float(u.cfg.sim.dt)
    T = int(u.max_episode_length)
    robot, d, sensor = u.scene["robot"], u.scene["robot"].data, u.scene["contact_forces"]
    foot_ids = sensor.find_bodies(".*_foot")[0]
    base_id = sensor.find_bodies("base")[0][0]
    act = robot.actuators["GO2HV"]
    legcol = torch.tensor([next(i for i, l in enumerate(LEGS) if n.startswith(l)) for n in act.joint_names], device=dev)

    # terrain name of every robot (same column -> type rule as the Isaac Lab generator)
    names = list(sub.keys())
    props = torch.tensor([s.proportion for s in sub.values()], dtype=torch.float64)
    cum = torch.cumsum(props / props.sum(), dim=0)

    def col_name(col):
        return names[int(torch.nonzero(col / tg.num_cols + 0.001 < cum)[0, 0])]

    tile = [col_name(int(c)) for c in u.scene.terrain.terrain_types.cpu()]
    is_flat = np.array([t == "flat" for t in tile])
    use_contact = np.array([not t.startswith(("stairs", "boxes")) for t in tile])   # trunk on the ground = fall (not on stairs/boxes)
    label = [group_of.get(t, t) for t in tile]
    print("REC tiles:", {t: tile.count(t) for t in set(tile)})

    env.reset()
    y1_0, y2_0 = act._effort_y1.clone(), act._effort_y2.clone()
    m_base = float(tt(d.default_mass)[0, 0])

    # ---- event helpers that can run in the middle of an episode ----
    arm_base = SceneEntityCfg("robot", body_names="base"); arm_base.resolve(u.scene)
    arm_all = SceneEntityCfg("robot", body_names=".*"); arm_all.resolve(u.scene)

    def mu_params(s, dyn):
        return dict(static_friction_range=s, dynamic_friction_range=dyn, restitution_range=(0.0, 0.0),
                    num_buckets=64, asset_cfg=arm_all)

    def mk(cls, **params):
        return cls(EventTerm(func=cls, mode="reset", params=params), u)

    mass_term = mk(mdp.randomize_rigid_body_mass, asset_cfg=arm_base, mass_distribution_params=MILD_KG, operation="add")
    com_term = mk(mdp.randomize_rigid_body_com, asset_cfg=arm_base, com_range={})
    mu_mild_p, mu_slip_p = mu_params(MILD_MU, (0.7, 1.1)), mu_params(SLIP_MU, SLIP_DYN)
    mu_mild = mk(mdp.randomize_rigid_body_material, **mu_mild_p)
    mu_slip = mk(mdp.randomize_rigid_body_material, **mu_slip_p)
    all_ids = torch.arange(N, device=dev, dtype=torch.int32)

    def set_motor(ids, leg_scale):
        ids = ids.long()
        scale = leg_scale[:, legcol]
        act._effort_y1[ids] = y1_0[ids] * scale
        act._effort_y2[ids] = y2_0[ids] * scale

    def set_lag(ids, lag):
        ids = ids.long()
        for buf in (act.positions_delay_buffer, act.velocities_delay_buffer, act.efforts_delay_buffer):
            buf.set_time_lag(lag.to(torch.int), ids)

    meta, n_saved = [], 0
    os.makedirs(args_cli.out, exist_ok=True)
    _csv = os.path.join(args_cli.out, "episodes.csv")
    if args_cli.first_batch > 0 and os.path.exists(_csv):          # keep the rounds that are already in the folder
        meta = [r for r in csv.DictReader(open(_csv)) if not r["file"].startswith(tuple(
            f"b{k:03d}_" for k in range(args_cli.first_batch, args_cli.first_batch + args_cli.batches)))]
        print(f"REC adding to {args_cli.out}: {len(meta)} episodes already there")
    obs = env.get_observations()

    for b in range(args_cli.first_batch, args_cli.first_batch + args_cli.batches):
        rng = np.random.default_rng(args_cli.rec_seed * 100000 + b)
        if b > args_cli.first_batch:  # start every round exactly like round 0: a full, explicit reset
            with torch.inference_mode():
                env.reset()
                obs = env.get_observations()

        # ---- healthy start state ----
        mu_mild(u, all_ids, **mu_mild_p)
        mass_term(u, all_ids, asset_cfg=arm_base, mass_distribution_params=MILD_KG, operation="add")
        com_term(u, all_ids, com_range={}, asset_cfg=arm_base)
        m0 = torch.empty(N, 4, device=dev).uniform_(*MILD_MOTOR)
        set_motor(all_ids, m0)
        lag0 = torch.randint(MILD_LAG[0], MILD_LAG[1] + 1, (N,), device=dev)
        set_lag(all_ids, lag0)
        m0n = m0.cpu().numpy()

        # ---- sample the faults of this batch ----
        cause = rng.choice(CAUSE_NAMES, size=N, p=CAUSE_PROBS)
        active = np.zeros((N, 5), bool)
        for i, c in enumerate(cause):
            if c in SINGLE:
                active[i, SINGLE.index(c)] = True
            elif c == "mixed":
                active[i, rng.choice(5, size=int(rng.integers(2, 4)), replace=False)] = True
        if args_cli.no_faults:
            cause, active = np.array(["none"] * N), np.zeros((N, 5), bool)
        onset, ramp = rng.uniform(*ONSET_S, N), rng.uniform(*RAMP_S, N)
        push_t, slip_t = rng.uniform(*ONSET_S, N), rng.uniform(*ONSET_S, N)
        sp, ang = rng.uniform(*PUSH_SPEED, N), rng.uniform(0, 2 * np.pi, N)
        pvx, pvy = sp * np.cos(ang), sp * np.sin(ang)
        wscale, one_leg, leg = rng.uniform(*WEAK, N), rng.random(N) < WEAK_ONE_LEG, rng.integers(0, 4, N)
        tgt = m0n.copy()
        weak_leg = [""] * N
        for i in range(N):
            if active[i, 2]:
                if one_leg[i]:
                    tgt[i, leg[i]] = wscale[i]; weak_leg[i] = LEGS[leg[i]]
                else:
                    tgt[i, :] = wscale[i]; weak_leg[i] = "all"
        delay_ms = rng.uniform(*DELAY_MS, N)
        lag_tgt = np.round(delay_ms / 1000.0 / phys_dt).astype(int)
        kg, ox, oy = rng.uniform(*PAYLOAD_KG, N), rng.uniform(*PAYLOAD_OX, N), rng.uniform(*PAYLOAD_OY, N)

        on_step = np.round(onset / dt).astype(int)
        push_step, slip_step = np.round(push_t / dt).astype(int), np.round(slip_t / dt).astype(int)
        # ---- protective reaction arms (drawn last, so the faults stay identical to a run without --react) ----
        react_delay = np.full(N, np.nan)
        react_step = np.full(N, 10 ** 7)
        if args_cli.react != "none":
            dl = [float(x) for x in args_cli.react_delays.split(",")]
            pick = rng.integers(0, len(dl) + 1, N)                              # 0 = no reaction
            for i in range(N):
                st_ = [s_[i] for s_, a_ in ((push_step, active[i, 0]), (slip_step, active[i, 1]),
                                            (on_step, any(active[i, 2:5]))) if a_]
                if st_ and pick[i] > 0:
                    react_delay[i] = dl[pick[i] - 1]
                    react_step[i] = min(st_) + int(round(dl[pick[i] - 1] / dt))
            REACT_CMD = torch.tensor([0.0, 0.0, 0.0] if args_cli.react == "stop" else [0.15, 0.0, 0.0], device=dev)
            print(f"REC reaction '{args_cli.react}' arms: none + delays {dl} s after the fault start; "
                  f"heading command = {getattr(env_cfg.commands.base_velocity, 'heading_command', None)}")
        react_step_t = torch.tensor(react_step, device=dev)
        loop_arm = np.zeros(N, int)
        alarm_step_t = torch.full((N,), -1, device=dev, dtype=torch.long)
        if args_cli.alarm_model:
            from live_alarm import LiveAlarm
            loop_arm = (rng.random(N) < args_cli.alarm_frac).astype(int)
            arm_t = torch.tensor(loop_arm.astype(bool), device=dev)
            live = LiveAlarm(args_cli.alarm_model, dev, *[int(x) for x in args_cli.alarm_pair.split(",")])
            nz_live = torch.tensor(args_cli.noise * rng.uniform(0.5, 1.5, N), device=dev, dtype=torch.float32)[:, None]
            nz_std = torch.tensor([NOISE["gyro"]] * 3 + [NOISE["acc"]] * 3 + [NOISE["proj_grav"]] * 3 + [NOISE["joint_pos"]] * 12
                                  + [NOISE["joint_vel"]] * 12, device=dev, dtype=torch.float32)[None, :]
            loop_delay = int(round(args_cli.alarm_delay / dt))
            LOOP_CMD = torch.zeros(3, device=dev)
            loop_stop = torch.zeros(N, device=dev, dtype=torch.bool)
            print(f"REC closed loop: {int(loop_arm.sum())} of {N} robots are stopped {args_cli.alarm_delay} s after their alarm")
        by_step = lambda mask, steps: {s: [i for i in np.where(mask)[0] if steps[i] == s] for s in set(steps[mask])}
        push_at, slip_at, pay_at = by_step(active[:, 0], push_step), by_step(active[:, 1], slip_step), by_step(active[:, 4], on_step)
        flag_w = torch.tensor(active[:, 2], device=dev); flag_d = torch.tensor(active[:, 3], device=dev)
        onset_t, ramp_t = torch.tensor(onset, device=dev, dtype=torch.float32), torch.tensor(ramp, device=dev, dtype=torch.float32)
        tgt_t = torch.tensor(tgt, device=dev, dtype=torch.float32)
        lagt_t = torch.tensor(lag_tgt, device=dev, dtype=torch.float32)
        lag0_f = lag0.float()
        w_last = torch.zeros(N, device=dev); lag_last = lag0.clone()
        push_flag = torch.tensor(active[:, 0], device=dev)
        push_step_t = torch.tensor(push_step, device=dev)

        keys = ["gyro", "acc", "proj_grav", "joint_pos", "joint_vel", "torque", "foot_contact", "cmd", "base_height",
                "base_lin_vel", "base_force", "pushing", "action", "pos_xy"]
        rec = {k: [] for k in keys}
        early_done = False
        for k in range(T):
            t = k * dt
            for i in push_at.get(k, []):
                mdp.push_by_setting_velocity(u, torch.tensor([i], device=dev, dtype=torch.int32),
                                             {"x": (float(pvx[i]), float(pvx[i])), "y": (float(pvy[i]), float(pvy[i]))})
            if k in slip_at:
                mu_slip(u, torch.tensor(slip_at[k], device=dev, dtype=torch.int32), **mu_slip_p)
            for i in pay_at.get(k, []):
                ids = torch.tensor([i], device=dev, dtype=torch.int32)
                ratio = kg[i] / (m_base + kg[i])
                mass_term(u, ids, asset_cfg=arm_base, mass_distribution_params=(float(kg[i]), float(kg[i])), operation="add")
                cx, cy, cz = float(ratio * ox[i]), float(ratio * oy[i]), float(ratio * 0.05)
                com_term(u, ids, com_range={"x": (cx, cx), "y": (cy, cy), "z": (cz, cz)}, asset_cfg=arm_base)
            w = torch.clamp((t - onset_t) / ramp_t.clamp(min=1e-6), 0.0, 1.0) * (t >= onset_t).float()
            w_weak = w * flag_w.float()
            ch = (w_weak != w_last).nonzero().flatten()
            if len(ch):
                set_motor(ch, m0[ch] + w_weak[ch, None] * (tgt_t[ch] - m0[ch]))
                w_last[ch] = w_weak[ch]
            lag_now = torch.where(flag_d, torch.round(lag0_f + w * (lagt_t - lag0_f)), lag0_f).to(torch.long)
            ch = (lag_now != lag_last).nonzero().flatten()
            if len(ch):
                set_lag(ch, lag_now[ch]); lag_last[ch] = lag_now[ch]

            pg = tt(d.projected_gravity_b)
            a_w = tt(d.body_lin_acc_w)[:, 0]
            acc = math_utils.quat_apply_inverse(tt(d.root_quat_w), a_w) - 9.81 * pg
            forces = tt(sensor.data.net_forces_w)
            rec["gyro"].append(tt(d.root_ang_vel_b).clone()); rec["acc"].append(acc.clone()); rec["proj_grav"].append(pg.clone())
            rec["joint_pos"].append(tt(d.joint_pos).clone()); rec["joint_vel"].append(tt(d.joint_vel).clone())
            rec["torque"].append(tt(d.applied_torque).clone())
            rec["foot_contact"].append((forces[:, foot_ids].norm(dim=-1) > 1.0).float())
            rec["cmd"].append(tt(u.command_manager.get_command("base_velocity")).clone())
            rec["base_height"].append(tt(d.root_pos_w)[:, 2] - u.scene.env_origins[:, 2])
            rec["base_lin_vel"].append(tt(d.root_lin_vel_b).clone())
            rec["base_force"].append(forces[:, base_id].norm(dim=-1))
            rec["pos_xy"].append((tt(d.root_pos_w)[:, :2] - u.scene.env_origins[:, :2]).clone())
            rec["pushing"].append((push_flag & (push_step_t <= k) & (k < push_step_t + 10)).float())
            if args_cli.alarm_model:
                x_live = torch.cat([rec["gyro"][-1], rec["acc"][-1], rec["proj_grav"][-1], rec["joint_pos"][-1], rec["joint_vel"][-1]], dim=1)
                x_live = x_live + nz_live * nz_std * torch.randn_like(x_live)        # the same sensor noise as in the saved files
                new_al = live.step(x_live) & (alarm_step_t < 0)
                alarm_step_t[new_al] = k
                loop_stop = arm_t & (alarm_step_t >= 0) & (k >= alarm_step_t + loop_delay)
            with torch.inference_mode():
                if args_cli.alarm_model and loop_stop.any():
                    u.command_manager.get_term("base_velocity").vel_command_b[loop_stop] = LOOP_CMD
                if args_cli.react != "none":
                    rm = react_step_t <= k
                    if rm.any():
                        u.command_manager.get_term("base_velocity").vel_command_b[rm] = REACT_CMD
                actions = policy(obs)
                if policy2 is not None and args_cli.react != "none" and rm.any():
                    actions = torch.where(rm[:, None], policy2(obs), actions)
                obs, _, dones, _ = env.step(actions)
                if version.parse(installed_version) >= version.parse("4.0.0"):
                    policy.reset(dones)
            rec["action"].append(actions.clone())
            if dones.any() and k < T - 1 and not early_done:
                early_done = True
                print(f"REC WARNING: a robot was reset early at step {k} (should only happen at the time-out)")
        A = {k: torch.stack(v).cpu().numpy() for k, v in rec.items()}      # (T, N, ...)

        # ---- label the falls ----
        pgn = A["proj_grav"]
        roll = np.degrees(np.arctan2(pgn[..., 1], -pgn[..., 2])); pitch = np.degrees(np.arctan2(pgn[..., 0], -pgn[..., 2]))
        tilt_bad = (np.abs(roll) > args_cli.fall_deg) | (np.abs(pitch) > args_cli.fall_deg)
        contact_bad = (A["base_force"] > 1.0) & use_contact[None, :]
        tilt_bad[:25] = False; contact_bad[:25] = False
        fm = tilt_bad | contact_bad
        fell, fidx = fm.any(0), fm.argmax(0)
        dist = np.abs(A["pos_xy"]).max(-1)                       # distance from the tile centre
        left_idx = np.where((dist > TILE_HALF).any(0), (dist > TILE_HALF).argmax(0), T)
        fell = fell & (fidx < left_idx)                          # a fall after leaving the tile does not count
        first_fault = np.full(N, 10 ** 6)
        for i in range(N):
            steps_ = [s_[i] for s_, a_ in ((push_step, active[i, 0]), (slip_step, active[i, 1]),
                                           (on_step, any(active[i, 2:5]))) if a_]
            if steps_:
                first_fault[i] = min(steps_)
        skipped = 0
        skip_info = []
        for i in range(N):
            L = min(T, fidx[i] + int(round(1.0 / dt)) + 1) if fell[i] else min(T, int(left_idx[i]))
            if L < 150 or (cause[i] != "none" and first_fault[i] >= L - 25):    # fault never acted
                skipped += 1
                skip_info.append((f"{'contact' if contact_bad[fidx[i], i] and not tilt_bad[fidx[i], i] else 'tilt'} fall at {fidx[i] * dt:.1f} s" if fell[i] else f"left tile at {left_idx[i] * dt:.1f} s") + f" [{tile[i]}, {cause[i]}]")
                continue
            nz = args_cli.noise * rng.uniform(0.5, 1.5)
            sl = {k: A[k][:L, i].astype(np.float32) for k in keys}
            for k_, s_ in NOISE.items():
                sl[k_] = sl[k_] + (nz * s_ * rng.standard_normal(sl[k_].shape)).astype(np.float32)
            used = any(active[i, 2:5])
            fname = f"b{b:03d}_e{i:04d}.npz"
            np.savez_compressed(
                os.path.join(args_cli.out, fname), t=np.arange(L) * dt, **{k: sl[k] for k in keys if k != "base_force"},
                fall_time=(fidx[i] * dt if fell[i] else np.nan), terrain=label[i], cause=str(cause[i]),
                active_causes=",".join(np.array(SINGLE)[active[i]]) or "none", onset_time=(onset[i] if used else np.nan))
            reason = ("contact" if contact_bad[fidx[i], i] and not tilt_bad[fidx[i], i] else "tilt") if fell[i] else ""
            meta.append({
                "file": fname, "terrain": label[i], "tile": tile[i], "cause": str(cause[i]),
                "active_causes": "+".join(np.array(SINGLE)[active[i]]) or "none", "fell": int(fell[i]),
                "fall_time": round(float(fidx[i] * dt), 2) if fell[i] else "", "fall_reason": reason,
                "length_s": round(L * dt, 2), "left_tile": int((not fell[i]) and left_idx[i] < T), "motor_scale": round(float(tgt[i].min()), 3) if active[i, 2] else "",
                "weak_leg": weak_leg[i], "delay_ms": round(float(delay_ms[i]), 1) if active[i, 3] else "",
                "onset_start": round(float(onset[i]), 2) if used else "", "onset_ramp": round(float(ramp[i]), 2) if used else "",
                "slip_start": round(float(slip_t[i]), 2) if active[i, 1] else "",
                "payload_kg": round(float(kg[i]), 2) if active[i, 4] else "",
                "payload_offset_x": round(float(ox[i]), 3) if active[i, 4] else "",
                "push_speed": round(float(sp[i]), 2) if active[i, 0] else "", "noise_scale": round(float(nz), 2),
                "push_start": round(float(push_t[i]), 2) if active[i, 0] else "",
                "push_angle_deg": round(float(np.degrees(ang[i])), 0) if active[i, 0] else "",
                "react_delay": "" if np.isnan(react_delay[i]) else round(float(react_delay[i]), 2),
                "loop_arm": int(loop_arm[i]) if args_cli.alarm_model else "",
                "alarm_time": round(float(alarm_step_t[i].item() * dt), 2) if alarm_step_t[i].item() >= 0 else ""})
        n_saved += N
        with open(os.path.join(args_cli.out, "episodes.csv"), "w", newline="") as fh:
            w_ = csv.DictWriter(fh, fieldnames=list(meta[0].keys())); w_.writeheader(); w_.writerows(meta)

        # ---- quick report of this batch ----
        print(f"REC batch {b}: {N} episodes, falls {int(fell.sum())}, skipped {skipped} (left the tile or fault never acted)")
        if skip_info:
            print("REC   skipped: " + "; ".join(skip_info[:30]))
        for c in CAUSE_NAMES:
            m = cause == c
            if m.any():
                print(f"REC   {c:<11} {int(fell[m].sum()):>4}/{int(m.sum()):<4} fell ({100 * fell[m].mean():.0f}%)")
        for lab in sorted(set(tile)):
            m = np.array([l == lab for l in tile])
            hm = m & (cause == "none")
            print(f"REC   tile {lab:<12} {int(fell[m].sum()):>4}/{int(m.sum()):<4} fell"
                  + (f"   healthy only: {int(fell[hm].sum())}/{int(hm.sum())} ({100 * fell[hm].mean():.1f}%)" if hm.any() else ""))
        hz = (cause == "none") & is_flat
        if hz.any():
            print(f"REC check: acc_z mean (healthy flat, 1-3 s) = {A['acc'][50:150, hz, 2].mean():.2f} (should be about 9.8); "
                  f"base_height mean = {A['base_height'][50:150, hz].mean():.2f} m")
        wk = np.where(active[:, 2])[0]
        if len(wk):
            lc = legcol.cpu().numpy()
            pre, post, lim = [], [], []
            for i in wk:
                wj = tgt[i][lc] < m0n[i][lc] - 1e-6                    # joints of the weakened legs
                end = int(fidx[i]) if fell[i] else T
                if wj.any() and end > on_step[i] + 40:
                    pre.append(np.abs(A["torque"][:max(on_step[i], 1), i][:, wj]).max())
                    post.append(np.abs(A["torque"][on_step[i] + 40:end, i][:, wj]).max())
                    lim.append(23.4 * tgt[i][lc][wj].max())
            if pre:
                print(f"REC check: weakened legs only ({len(pre)} robots): max |torque| before onset {np.median(pre):.1f} Nm, "
                      f"after onset {np.median(post):.1f} Nm, expected limit about {np.median(lim):.1f} Nm")
        if args_cli.show:
            for i in range(min(N, 16)):
                print(f"REC env {i:>3} {tile[i]:<12} {str(cause[i]):<11} fell={int(fell[i])} "
                      f"t_fall={(fidx[i] * dt if fell[i] else float('nan')):.2f} onset={onset[i]:.1f}")
    print(f"REC saved {n_saved} episodes to {args_cli.out}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
