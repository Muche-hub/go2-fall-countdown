"""record_countdown.py - Go2 fall-COUNTDOWN data recorder (Isaac Lab, walking policy 15998).

New project (go2_fall_countdown). Built from the old record_falls_loop.py, with these changes:
  * hand push  = a sustained force on the trunk (ramp up -> hold -> ramp down, 0.5-3 s), not a speed kick
  * slip, weak motor, delay, payload come in GRADUALLY (like a tyre losing air), not all at once
  * weak motor = ONE motor (one joint out of 12)
  * every cause saves its OWN start time; mixes start at slightly different times
  * groups: healthy, each cause alone (5), every pair (10), every triple (10), all five (1),
    spread evenly over 6 terrains: flat, rough, slope_up, slope_down, stairs_up, stairs_down
  * one walking command per episode (as in training), 26 m tiles so the slope/stairs last the whole run
  * clean signals are saved (no noise added); labels are NOT saved here (build_labels.py does that)
Fall rule (same as before): roll or pitch > 46 deg, or trunk touching the ground (not used on stairs tiles).
A healthy robot must NEVER fall; the batch report prints healthy falls per terrain.

Run from ~/unitree_rl_lab, for example:
  cd ~/unitree_rl_lab && ~/isaaclab/IsaacLab/isaaclab.sh -p ~/go2_fall_countdown/isaac/record_countdown.py \
      --checkpoint /home/muche/unitree_rl_lab/logs/rsl_rl/unitree_go2_final/2026-10-25_10-00-28/model_15998.pt \
      --batches 4 --out ~/go2_fall_countdown/data/sample --rec_seed 1001
"""
import argparse
import csv
import json
import os
import sys
from itertools import combinations

from isaaclab.app import AppLauncher

RL_SCRIPTS = os.path.expanduser("~/unitree_rl_lab/scripts/rsl_rl")   # where cli_args.py lives
if RL_SCRIPTS not in sys.path:
    sys.path.insert(0, RL_SCRIPTS)
import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Record Go2 fall-countdown data in Isaac Lab.")
parser.add_argument("--task", type=str, default="Unitree-Go2-Final-Play")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--batches", type=int, default=4, help="each batch = num_envs episodes of 20 s")
parser.add_argument("--first_batch", type=int, default=0, help="number of the first batch (to ADD batches to a folder)")
parser.add_argument("--out", type=str, default=os.path.expanduser("~/go2_fall_countdown/data/sample"))
parser.add_argument("--rec_seed", type=int, default=1001, help="sample 1001, full 2001, locked test 3001")
parser.add_argument("--terrains", type=str, default="flat,rough,slope_up,slope_down,stairs_up,stairs_down")
parser.add_argument("--tile", type=float, default=26.0, help="tile side [m]; 26 = slope/stairs last the whole 20 s")
parser.add_argument("--slope", type=float, default=0.25, help="slope of slope tiles (0.25 = about 14 deg)")
parser.add_argument("--step", type=float, default=0.08, help="stair step height [m] (max 0.08)")
parser.add_argument("--fall_deg", type=float, default=46.0)
parser.add_argument("--healthy_frac", type=float, default=0.40)
parser.add_argument("--w_single", type=int, default=1, help="copies of each single-cause group per deck")
parser.add_argument("--w_pair", type=int, default=1)
parser.add_argument("--w_triple", type=int, default=1)
parser.add_argument("--w_all", type=int, default=1)
parser.add_argument("--sudden_frac", type=float, default=0.20, help="share of fault runs whose causes come in SUDDENLY (0.02-0.2 s)")
parser.add_argument("--mix_soft", type=str, default="1.0,0.6,0.35,0.15",
                    help="max strength for 1 / 2 / 3 / 5 causes (mixes are softer so they do not ALWAYS fall)")
parser.add_argument("--onset", type=str, default="4.0,6.0", help="first cause starts at a random time in this range [s]")
parser.add_argument("--mix_gap", type=str, default="0.5,1.5", help="other causes of a mix start this much later [s]")
parser.add_argument("--vx", type=str, default="0.25,0.6", help="forward speed command range [m/s]")
parser.add_argument("--push_n", type=str, default="30,140", help="push peak force range [N] (weak -> strong)")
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


def pair(s):
    a, b = [float(x) for x in s.split(",")]
    return a, b


# ------------------------------------------------------------------------------------------------
# causes and their strength ranges: value = weak end + s * (strong end - weak end), s in [0, 1]
# ------------------------------------------------------------------------------------------------
SINGLE = ["push", "slip", "weak_motor", "delay", "payload"]
GROUPS = ([(c,) for c in SINGLE] + list(combinations(SINGLE, 2)) + list(combinations(SINGLE, 3)) + [tuple(SINGLE)])
SOFT = [float(x) for x in args_cli.mix_soft.split(",")]
SOFT_OF = {1: SOFT[0], 2: SOFT[1], 3: SOFT[2], 5: SOFT[3]}

PUSH_N = pair(args_cli.push_n)          # peak force [N]   (Go2 weighs about 15 kg)
PUSH_DUR = (0.3, 3.0)                   # total push time [s]  v3: was 0.5-3
PUSH_RAMP_FRAC = (0.2, 0.35)            # ramp-up (and ramp-down) as a share of the push time
SLIP_MU = (0.08, 0.01)                  # final friction (training saw 0.3-1.25)  v2: was 0.15-0.03
SLIP_RAMP = (1.0, 2.0)                  # s
WEAK_SCALE = (0.10, 0.0)                # final strength of ONE motor (0 = dead motor)  v3: was 0.15-0
WEAK_JOINTS = ("thigh", "calf")         # v2: only thigh or calf motors (a weak hip rarely matters)
WEAK_RAMP = (1.0, 3.0)
DELAY_MS = (40.0, 120.0)                # final delay (training saw 0-20 ms)
DELAY_RAMP = (1.0, 3.0)
MAX_LAG = 26                            # physics steps (5 ms) -> 130 ms buffer
PAYLOAD_KG = (8.0, 14.0)                # final extra mass (training saw -1..+3 kg)  v3: was 5-12
PAYLOAD_OX, PAYLOAD_OY = (0.08, 0.16), (0.0, 0.05)
PAYLOAD_RAMP = (1.0, 2.0)
SUDDEN_RAMP = (0.02, 0.2)               # v3: ramp of a SUDDEN cause [s]
SUDDEN_PUSH_RAMP = (0.02, 0.1)          # v3: ramp-up of a sudden (shove-like) push [s]
TICK = 5                                # slip and payload are updated every 5 steps (0.1 s)
# friction ladder walked down during a slip (each level is a ready-made event term)
MU_LEVELS = [0.8, 0.6, 0.45, 0.35, 0.25, 0.18, 0.15, 0.12, 0.10, 0.08, 0.06, 0.05, 0.04, 0.03, 0.02, 0.015, 0.01]
# mild healthy variation at the start of every batch (same as the old recorder)
MILD_MU, MILD_KG, MILD_MOTOR, MILD_LAG = (0.8, 1.2), (0.0, 0.3), (0.98, 1.0), (0, 2)
ONSET, MIX_GAP, VX = pair(args_cli.onset), pair(args_cli.mix_gap), pair(args_cli.vx)
TILE_HALF = args_cli.tile / 2 - 0.4
print(f"REC v3 causes (sudden share {args_cli.sudden_frac}): push {PUSH_N} N for {PUSH_DUR} s | slip mu {SLIP_MU} | weak one motor {WEAK_SCALE} | "
      f"delay {DELAY_MS} ms | payload {PAYLOAD_KG} kg | mix softness {SOFT_OF}")


def tt(x):
    if isinstance(x, torch.Tensor):
        return x
    try:
        import warp as wp
        return wp.to_torch(x)
    except Exception:
        return x.torch


def lerp(rng_, s):
    return rng_[0] + s * (rng_[1] - rng_[0])


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)
    if not args_cli.checkpoint:
        raise SystemExit("give --checkpoint /path/to/model_15998.pt")
    resume_path = retrieve_file_path(args_cli.checkpoint)
    N = args_cli.num_envs
    env_cfg.scene.num_envs = N
    env_cfg.seed = args_cli.rec_seed

    # ---- no resets except the 20 s time-out; policy sees noisy observations like in training ----
    env_cfg.terminations.base_contact = None
    env_cfg.terminations.bad_orientation = None
    env_cfg.observations.policy.enable_corruption = True

    # ---- terrain: one column per type, fixed slope / step height ----
    want = [x.strip() for x in args_cli.terrains.split(",") if x.strip()]
    known = ["flat", "rough", "slope_up", "slope_down", "stairs_up", "stairs_down"]
    bad = [w for w in want if w not in known]
    if bad:
        raise SystemExit(f"--terrains: unknown {bad}; choose from {known}")
    if args_cli.step > 0.08 + 1e-9:
        raise SystemExit("--step must be at most 0.08 m")
    h = args_cli.step

    def make(name, prop):
        # robot spawns in the tile centre: pyramid = on top -> walks DOWN; inverted = in a pit -> walks UP
        if name == "flat":
            return terrain_gen.MeshPlaneTerrainCfg(proportion=prop)
        if name == "rough":
            return terrain_gen.HfRandomUniformTerrainCfg(proportion=prop, noise_range=(0.01, 0.06), noise_step=0.01,
                                                         border_width=0.25)
        if name.startswith("slope"):
            cls = terrain_gen.HfInvertedPyramidSlopedTerrainCfg if name == "slope_up" else terrain_gen.HfPyramidSlopedTerrainCfg
            return cls(proportion=prop, slope_range=(args_cli.slope, args_cli.slope), platform_width=2.0, border_width=0.25)
        cls = terrain_gen.MeshInvertedPyramidStairsTerrainCfg if name == "stairs_up" else terrain_gen.MeshPyramidStairsTerrainCfg
        return cls(proportion=prop, step_height_range=(h, h), step_width=0.31, platform_width=3.0, border_width=1.0,
                   holes=False)

    sub = {w: make(w, 1.0 / len(want)) for w in want}
    tg = env_cfg.scene.terrain.terrain_generator
    tg.sub_terrains = sub
    tg.num_rows = 1
    tg.num_cols = len(want)
    tg.border_width = 5.0
    tg.size = (args_cli.tile, args_cli.tile)
    tg.curriculum = True                       # columns -> terrain types by proportion (known mapping)
    env_cfg.scene.terrain.max_init_terrain_level = None
    env_cfg.curriculum.terrain_levels = None

    # ---- delay buffer must reach 130 ms; remove the training-time randomisation we control ourselves ----
    for a_ in env_cfg.scene.robot.actuators.values():
        if hasattr(a_, "max_delay"):
            a_.min_delay, a_.max_delay = 0, MAX_LAG
    for name in ("default", "physx", "newton"):
        ev = getattr(env_cfg.events, name, None)
        if ev is None:
            continue
        for term in ("push_robot", "physics_material", "add_base_mass", "base_com", "actuator_gains", "motor_strength",
                     "base_external_force_torque"):
            if hasattr(ev, term):
                setattr(ev, term, None)
    for term in ("push_robot", "physics_material", "add_base_mass", "base_com", "actuator_gains", "motor_strength",
                 "base_external_force_torque"):
        if hasattr(env_cfg.events, term):
            setattr(env_cfg.events, term, None)

    # ---- one command per episode (as in training), always walking forward ----
    cmd = env_cfg.commands.base_velocity
    cmd.ranges.lin_vel_x, cmd.ranges.lin_vel_y = VX, (-0.15, 0.15)
    cmd.rel_standing_envs = 0.0
    cmd.resampling_time_range = (env_cfg.episode_length_s, env_cfg.episode_length_s)
    print(f"REC commands: vx {cmd.ranges.lin_vel_x}, vy {cmd.ranges.lin_vel_y}, heading {getattr(cmd, 'heading_command', None)}, "
          f"one command per {env_cfg.episode_length_s} s episode")

    env = gym.make(args_cli.task, cfg=env_cfg)
    u = env.unwrapped
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=u.device)
    print(f"REC checkpoint: {resume_path}")

    dev, dt = u.device, u.step_dt
    phys_dt = float(u.cfg.sim.dt)
    T = int(u.max_episode_length)
    robot, d, sensor = u.scene["robot"], u.scene["robot"].data, u.scene["contact_forces"]
    foot_ids = sensor.find_bodies(".*_foot")[0]
    base_id = sensor.find_bodies("base")[0][0]
    base_body_ids = robot.find_bodies("base")[0]
    act = robot.actuators["GO2HV"]
    joint_names = list(act.joint_names)
    NJ = len(joint_names)
    weak_pool = np.array([j for j, n in enumerate(joint_names) if any(w in n for w in WEAK_JOINTS)])
    print(f"REC weak motor candidates: {[joint_names[j] for j in weak_pool]}")

    # terrain name of every robot (same column -> type rule as the Isaac Lab generator)
    names = list(sub.keys())
    props = torch.tensor([s.proportion for s in sub.values()], dtype=torch.float64)
    cum = torch.cumsum(props / props.sum(), dim=0)

    def col_name(col):
        return names[int(torch.nonzero(col / tg.num_cols + 0.001 < cum)[0, 0])]

    tile = [col_name(int(c)) for c in u.scene.terrain.terrain_types.cpu()]
    use_contact = np.array([not t.startswith("stairs") for t in tile])   # trunk on the ground = fall (not on stairs)
    print("REC tiles:", {t: tile.count(t) for t in names})

    env.reset()
    y1_0, y2_0 = act._effort_y1.clone(), act._effort_y2.clone()
    m_base = float(tt(d.default_mass)[0, 0])

    # ---- event helpers that can run in the middle of an episode (reused from the old recorder) ----
    arm_base = SceneEntityCfg("robot", body_names="base"); arm_base.resolve(u.scene)
    arm_all = SceneEntityCfg("robot", body_names=".*"); arm_all.resolve(u.scene)

    def mu_params(s, dyn):
        return dict(static_friction_range=s, dynamic_friction_range=dyn, restitution_range=(0.0, 0.0),
                    num_buckets=64, asset_cfg=arm_all)

    def mk(cls, **params):
        return cls(EventTerm(func=cls, mode="reset", params=params), u)

    mass_term = mk(mdp.randomize_rigid_body_mass, asset_cfg=arm_base, mass_distribution_params=MILD_KG, operation="add")
    com_term = mk(mdp.randomize_rigid_body_com, asset_cfg=arm_base, com_range={})
    mu_mild_p = mu_params(MILD_MU, (0.7, 1.1))
    mu_mild = mk(mdp.randomize_rigid_body_material, **mu_mild_p)
    # NOTE: the material term samples its friction values when it is BUILT, so one term per friction level
    mu_lvl_p = [mu_params((m, m), (0.85 * m, 0.85 * m)) for m in MU_LEVELS]
    mu_lvl = [mk(mdp.randomize_rigid_body_material, **p) for p in mu_lvl_p]
    all_ids = torch.arange(N, device=dev, dtype=torch.int32)
    all_ids_long = all_ids.long()

    def set_motor(ids, joint_scale):
        ids = ids.long()
        act._effort_y1[ids] = y1_0[ids] * joint_scale
        act._effort_y2[ids] = y2_0[ids] * joint_scale

    def set_lag(ids, lag):
        ids = ids.long()
        for buf in (act.positions_delay_buffer, act.velocities_delay_buffer, act.efforts_delay_buffer):
            buf.set_time_lag(lag.to(torch.int), ids)

    # ---- hand push = external force on the trunk (body frame), set every control step ----
    push_api = {"name": None}

    def set_push(forces):                         # forces: (N, 3) torch, body frame
        f = forces[:, None, :].contiguous()
        tq = torch.zeros_like(f)
        tries = []
        if hasattr(robot, "set_external_force_and_torque"):
            tries.append(("set_external_force_and_torque",
                          lambda: robot.set_external_force_and_torque(f, tq, body_ids=base_body_ids, env_ids=all_ids_long)))
        pwc = getattr(robot, "permanent_wrench_composer", None)
        if pwc is not None:
            tries.append(("permanent_wrench_composer",
                          lambda: pwc.set_forces_and_torques(forces=f, torques=tq, body_ids=base_body_ids, env_ids=all_ids_long)))
        if push_api["name"] is not None:
            tries = [x for x in tries if x[0] == push_api["name"]]
        last = None
        for nm, fn in tries:
            try:
                fn()
                if push_api["name"] is None:
                    push_api["name"] = nm
                    print(f"REC push: using robot.{nm}")
                return
            except Exception as e:  # try the next API
                last = e
        raise RuntimeError(f"could not apply the push force: {last}")

    # ---- balanced plan: every terrain draws groups from its own shuffled deck ----
    W = {1: args_cli.w_single, 2: args_cli.w_pair, 3: args_cli.w_triple, 5: args_cli.w_all}
    plan_rng = np.random.default_rng(args_cli.rec_seed)
    decks = {t: [] for t in names}

    def refill():
        dk = []
        for g in GROUPS:
            dk += [g] * W[len(g)]
        hf = args_cli.healthy_frac
        dk += [()] * int(round(len(dk) * hf / (1.0 - hf)))
        return [dk[i] for i in plan_rng.permutation(len(dk))]

    def draw(tname):
        if not decks[tname]:
            decks[tname] = refill()
        return decks[tname].pop()

    meta, n_saved = [], 0
    os.makedirs(os.path.expanduser(args_cli.out), exist_ok=True)
    out = os.path.expanduser(args_cli.out)
    _csv = os.path.join(out, "episodes.csv")
    if args_cli.first_batch > 0 and os.path.exists(_csv):
        meta = [r for r in csv.DictReader(open(_csv)) if not r["file"].startswith(tuple(
            f"b{k:03d}_" for k in range(args_cli.first_batch, args_cli.first_batch + args_cli.batches)))]
        print(f"REC adding to {out}: {len(meta)} episodes already there")
        for _ in range(args_cli.first_batch):          # keep the plan identical to a run that did all batches at once
            for t_ in tile:
                draw(t_)
    obs = env.get_observations()
    weak_onehot_base = torch.eye(NJ, device=dev)

    for b in range(args_cli.first_batch, args_cli.first_batch + args_cli.batches):
        rng = np.random.default_rng(args_cli.rec_seed * 100000 + b)
        if b > args_cli.first_batch:
            with torch.inference_mode():
                env.reset()
                obs = env.get_observations()

        # ---- healthy start state ----
        mu_mild(u, all_ids, **mu_mild_p)
        mass_term(u, all_ids, asset_cfg=arm_base, mass_distribution_params=MILD_KG, operation="add")
        com_term(u, all_ids, com_range={}, asset_cfg=arm_base)
        m0 = torch.empty(N, NJ, device=dev).uniform_(*MILD_MOTOR)
        set_motor(all_ids, m0)
        lag0 = torch.randint(MILD_LAG[0], MILD_LAG[1] + 1, (N,), device=dev)
        set_lag(all_ids, lag0)
        set_push(torch.zeros(N, 3, device=dev))

        # ---- groups of this batch ----
        group = [draw(t_) for t_ in tile]
        active = np.zeros((N, 5), bool)
        for i, g in enumerate(group):
            for c in g:
                active[i, SINGLE.index(c)] = True
        ncause = active.sum(1)

        # ---- timing: first cause at ONSET, the others of a mix MIX_GAP later (each its own time) ----
        start = np.full((N, 5), np.nan)
        first = rng.uniform(*ONSET, N)
        gaps = rng.uniform(*MIX_GAP, (N, 5))
        order = np.argsort(rng.random((N, 5)), axis=1)
        for i in range(N):
            act_ids = [j for j in order[i] if active[i, j]]
            for r_, j in enumerate(act_ids):
                start[i, j] = first[i] if r_ == 0 else first[i] + gaps[i, j]

        # ---- strengths (drawn for every robot so the random stream does not depend on the group) ----
        smax = np.array([SOFT_OF.get(int(k), 1.0) for k in ncause])
        s = rng.random((N, 5)) * smax[:, None]
        push_F = lerp(PUSH_N, s[:, 0]); push_D = rng.uniform(*PUSH_DUR, N)
        push_ru = push_D * rng.uniform(*PUSH_RAMP_FRAC, N); push_ang = rng.uniform(0, 2 * np.pi, N)
        slip_mu = lerp(SLIP_MU, s[:, 1]); slip_r = rng.uniform(*SLIP_RAMP, N)
        slip_idx = np.array([int(np.argmin(np.abs(np.array(MU_LEVELS) - m))) for m in slip_mu])
        weak_j = weak_pool[rng.integers(0, len(weak_pool), N)]; weak_sc = lerp(WEAK_SCALE, s[:, 2]); weak_r = rng.uniform(*WEAK_RAMP, N)
        delay_ms = lerp(DELAY_MS, s[:, 3]); delay_r = rng.uniform(*DELAY_RAMP, N)
        lag_tgt = np.clip(np.round(delay_ms / 1000.0 / phys_dt), 0, MAX_LAG).astype(int)
        kg = lerp(PAYLOAD_KG, s[:, 4]); ox, oy = rng.uniform(*PAYLOAD_OX, N), rng.uniform(*PAYLOAD_OY, N)
        pay_r = rng.uniform(*PAYLOAD_RAMP, N)
        # ---- v3: sudden onset for a share of the fault runs (all causes of that run come in fast) ----
        sudden = (rng.random(N) < args_cli.sudden_frac) & (ncause > 0)
        sr = rng.uniform(*SUDDEN_RAMP, (N, 4))
        slip_r = np.where(sudden, sr[:, 0], slip_r); weak_r = np.where(sudden, sr[:, 1], weak_r)
        delay_r = np.where(sudden, sr[:, 2], delay_r); pay_r = np.where(sudden, sr[:, 3], pay_r)
        push_ru = np.where(sudden, np.minimum(rng.uniform(*SUDDEN_PUSH_RAMP, N), push_D / 2), push_ru)
        onset_type = np.where(ncause == 0, "none", np.where(sudden, "sudden", "gradual"))

        # ---- tensors for the per-step updates ----
        F = lambda a: torch.tensor(a, device=dev, dtype=torch.float32)
        BIG = 1e6
        p_on = F(np.where(active[:, 0], start[:, 0], BIG)); p_D, p_ru, p_F = F(push_D), F(push_ru), F(push_F)
        p_dir = torch.stack([torch.cos(F(push_ang)), torch.sin(F(push_ang)), torch.zeros(N, device=dev)], 1)
        w_on, w_r, w_sc = F(np.where(active[:, 2], start[:, 2], BIG)), F(weak_r), F(weak_sc)
        onehot = weak_onehot_base[torch.tensor(weak_j, device=dev)]
        d_on, d_r = F(np.where(active[:, 3], start[:, 3], BIG)), F(delay_r)
        lagt_f, lag0_f = F(lag_tgt), lag0.float()
        w_last = torch.zeros(N, device=dev); lag_last = lag0.clone()
        slip_cur = np.full(N, -1)                    # current friction level index (-1 = healthy)
        pay_last = np.zeros(N)
        any_push = bool(active[:, 0].any())

        keys = ["gyro", "acc", "proj_grav", "joint_pos", "joint_vel", "torque", "foot_contact", "cmd", "base_height",
                "base_lin_vel", "base_force", "push_force", "action", "pos_xy"]
        rec = {k: [] for k in keys}
        early_done = False
        for k in range(T):
            t = k * dt
            # hand push: trapezoid ramp up -> hold -> ramp down
            tau = t - p_on
            ramp = torch.minimum(torch.minimum(tau / p_ru, (p_D - tau) / p_ru), torch.ones_like(tau)).clamp(min=0.0)
            mag = p_F * ramp * ((tau >= 0) & (tau <= p_D)).float()
            if any_push:
                set_push(p_dir * mag[:, None])
            # weak motor: one joint fades to its final strength
            w = ((t - w_on) / w_r).clamp(0.0, 1.0)
            ch = (w != w_last).nonzero().flatten()
            if len(ch):
                sc = m0[ch] * (1.0 - onehot[ch] * (w[ch, None] * (1.0 - w_sc[ch, None])))
                set_motor(ch, sc); w_last[ch] = w[ch]
            # delay grows step by step
            wd = ((t - d_on) / d_r).clamp(0.0, 1.0)
            lag_now = torch.round(lag0_f + wd * (lagt_f - lag0_f)).to(torch.long)
            ch = (lag_now != lag_last).nonzero().flatten()
            if len(ch):
                set_lag(ch, lag_now[ch]); lag_last[ch] = lag_now[ch]
            # slip and payload: every 0.1 s
            if k % TICK == 0:
                ws = np.clip((t - start[:, 1]) / slip_r, 0.0, 1.0)
                lvl = np.where(active[:, 1] & (t >= np.nan_to_num(start[:, 1], nan=BIG)), np.round(ws * slip_idx), -1).astype(int)
                for L_ in sorted(set(lvl[lvl != slip_cur]) - {-1}):
                    ids = np.where((lvl == L_) & (lvl != slip_cur))[0]
                    mu_lvl[L_](u, torch.tensor(ids, device=dev, dtype=torch.int32), **mu_lvl_p[L_])
                slip_cur = np.where(lvl >= 0, lvl, slip_cur)
                wp_ = np.clip((t - np.nan_to_num(start[:, 4], nan=BIG)) / pay_r, 0.0, 1.0) * active[:, 4]
                for i in np.where(np.abs(wp_ - pay_last) > 1e-6)[0]:
                    ids = torch.tensor([i], device=dev, dtype=torch.int32)
                    m_add = float(wp_[i] * kg[i])
                    ratio = m_add / (m_base + m_add)
                    mass_term(u, ids, asset_cfg=arm_base, mass_distribution_params=(m_add, m_add), operation="add")
                    cx, cy, cz = float(ratio * ox[i]), float(ratio * oy[i]), float(ratio * 0.05)
                    com_term(u, ids, com_range={"x": (cx, cx), "y": (cy, cy), "z": (cz, cz)}, asset_cfg=arm_base)
                    pay_last[i] = wp_[i]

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
            rec["push_force"].append(mag.clone())
            with torch.inference_mode():
                actions = policy(obs)
                obs, _, dones, _ = env.step(actions)
                if version.parse(installed_version) >= version.parse("4.0.0"):
                    policy.reset(dones)
            rec["action"].append(actions.clone())
            if dones.any() and k < T - 1 and not early_done:
                early_done = True
                print(f"REC WARNING: a robot was reset early at step {k} (should only happen at the time-out)")
        set_push(torch.zeros(N, 3, device=dev))
        A = {k: torch.stack(v).cpu().numpy() for k, v in rec.items()}      # (T, N, ...)

        # ---- label the falls (same rule as before) ----
        pgn = A["proj_grav"]
        roll = np.degrees(np.arctan2(pgn[..., 1], -pgn[..., 2])); pitch = np.degrees(np.arctan2(pgn[..., 0], -pgn[..., 2]))
        tilt_bad = (np.abs(roll) > args_cli.fall_deg) | (np.abs(pitch) > args_cli.fall_deg)
        contact_bad = (A["base_force"] > 1.0) & use_contact[None, :]
        tilt_bad[:25] = False; contact_bad[:25] = False
        fm = tilt_bad | contact_bad
        fell, fidx = fm.any(0), fm.argmax(0)
        dist = np.abs(A["pos_xy"]).max(-1)
        left_idx = np.where((dist > TILE_HALF).any(0), (dist > TILE_HALF).argmax(0), T)
        fell = fell & (fidx < left_idx)
        first_t = np.nanmin(np.where(active, start, np.inf), axis=1)          # inf = no cause
        first_step = np.where(np.isfinite(first_t), np.round(first_t / dt), 10 ** 6).astype(int)

        skipped, skip_info, bstats, skip_rows = 0, [], [], []
        for i in range(N):
            L = min(T, fidx[i] + int(round(1.0 / dt)) + 1) if fell[i] else min(T, int(left_idx[i]))
            if L < 150 or (ncause[i] > 0 and first_step[i] >= L - 25):          # too short, or the cause never acted
                skipped += 1
                sreason = ("contact" if contact_bad[fidx[i], i] and not tilt_bad[fidx[i], i] else "tilt") if fell[i] else "left_tile"
                skip_rows.append({"batch": b, "env": i, "terrain": tile[i], "group": "+".join(group[i]) or "none",
                                  "n_causes": int(ncause[i]), "why": sreason,
                                  "time_s": round(float((fidx[i] if fell[i] else left_idx[i]) * dt), 2),
                                  "first_cause_time": round(float(first_t[i]), 2) if ncause[i] > 0 else ""})
                skip_info.append((f"fall at {fidx[i] * dt:.1f} s" if fell[i] else f"left tile at {left_idx[i] * dt:.1f} s")
                                 + f" [{tile[i]}, {'+'.join(group[i]) or 'none'}]")
                continue
            reason = ("contact" if contact_bad[fidx[i], i] and not tilt_bad[fidx[i], i] else "tilt") if fell[i] else ""
            ft = float(fidx[i] * dt) if fell[i] else np.nan
            pre = int(bool(fell[i]) and (ncause[i] == 0 or ft < first_t[i]))
            lead = ft - first_t[i] if (fell[i] and ncause[i] > 0) else np.nan
            st = {c: (float(start[i, j]) if active[i, j] else np.nan) for j, c in enumerate(SINGLE)}
            params = {
                "push": {"peak_N": float(push_F[i]), "dur_s": float(push_D[i]), "ramp_s": float(push_ru[i]),
                         "angle_deg": float(np.degrees(push_ang[i]))} if active[i, 0] else None,
                "slip": {"mu": MU_LEVELS[slip_idx[i]], "ramp_s": float(slip_r[i])} if active[i, 1] else None,
                "weak_motor": {"joint": joint_names[weak_j[i]], "scale": float(weak_sc[i]), "ramp_s": float(weak_r[i])} if active[i, 2] else None,
                "delay": {"ms": float(lag_tgt[i] * phys_dt * 1000.0), "ramp_s": float(delay_r[i])} if active[i, 3] else None,
                "payload": {"kg": float(kg[i]), "ox": float(ox[i]), "oy": float(oy[i]), "ramp_s": float(pay_r[i])} if active[i, 4] else None,
                "strength_s": [float(x) if active[i, j] else None for j, x in enumerate(s[i])],
            }
            fname = f"b{b:03d}_e{i:04d}.npz"
            gname = "+".join(group[i]) or "none"
            np.savez_compressed(
                os.path.join(out, fname), t=np.arange(L) * dt,
                **{k_: A[k_][:L, i].astype(np.float32) for k_ in keys if k_ != "base_force"},
                fall_time=ft, fall_reason=reason, terrain=tile[i], group=gname, n_causes=int(ncause[i]),
                first_cause_time=(float(first_t[i]) if ncause[i] > 0 else np.nan),
                **{f"{c}_start": st[c] for c in SINGLE},
                onset_type=str(onset_type[i]), end_time=float((L - 1) * dt), left_tile=int((not fell[i]) and left_idx[i] < T), pre_cause_fall=pre,
                params_json=json.dumps(params))
            row = {"file": fname, "batch": b, "env": i, "terrain": tile[i], "group": gname, "n_causes": int(ncause[i]),
                   "onset_type": str(onset_type[i]),
                   "first_cause_time": round(float(first_t[i]), 3) if ncause[i] > 0 else "",
                   **{f"{c}_start": (round(st[c], 3) if active[i, j] else "") for j, c in enumerate(SINGLE)},
                   "push_peak_N": round(float(push_F[i]), 1) if active[i, 0] else "",
                   "push_dur_s": round(float(push_D[i]), 2) if active[i, 0] else "",
                   "push_angle_deg": round(float(np.degrees(push_ang[i])), 0) if active[i, 0] else "",
                   "slip_mu": MU_LEVELS[slip_idx[i]] if active[i, 1] else "",
                   "slip_ramp_s": round(float(slip_r[i]), 2) if active[i, 1] else "",
                   "weak_joint": joint_names[weak_j[i]] if active[i, 2] else "",
                   "weak_scale": round(float(weak_sc[i]), 3) if active[i, 2] else "",
                   "weak_ramp_s": round(float(weak_r[i]), 2) if active[i, 2] else "",
                   "delay_ms": round(float(lag_tgt[i] * phys_dt * 1000.0), 1) if active[i, 3] else "",
                   "delay_ramp_s": round(float(delay_r[i]), 2) if active[i, 3] else "",
                   "payload_kg": round(float(kg[i]), 2) if active[i, 4] else "",
                   "payload_ramp_s": round(float(pay_r[i]), 2) if active[i, 4] else "",
                   "cmd_vx": round(float(A["cmd"][0, i, 0]), 2), "cmd_vy": round(float(A["cmd"][0, i, 1]), 2),
                   "fell": int(fell[i]), "fall_time": round(ft, 3) if fell[i] else "", "fall_reason": reason,
                   "lead_s": round(float(lead), 3) if not np.isnan(lead) else "", "pre_cause_fall": pre,
                   "length_s": round(L * dt, 2), "left_tile": int((not fell[i]) and left_idx[i] < T),
                   "height_change_m": round(float(A["base_height"][L - 1 if not fell[i] else max(fidx[i] - 1, 0), i]
                                                  - A["base_height"][50, i]), 2),
                   "rec_seed": args_cli.rec_seed}
            meta.append(row); bstats.append(row)
        n_saved += N - skipped
        with open(_csv, "w", newline="") as fh:
            w_ = csv.DictWriter(fh, fieldnames=list(meta[0].keys())); w_.writeheader(); w_.writerows(meta)
        _sk = os.path.join(out, "skipped.csv")
        old_sk = [r for r in csv.DictReader(open(_sk)) if int(r["batch"]) != b] if os.path.exists(_sk) else []
        allsk = old_sk + skip_rows
        with open(_sk, "w", newline="") as fh:
            w_ = csv.DictWriter(fh, fieldnames=["batch", "env", "terrain", "group", "n_causes", "why", "time_s", "first_cause_time"])
            w_.writeheader(); w_.writerows(allsk)

        # ---- quick report of this batch ----
        print(f"\nREC batch {b}: {N} robots, saved {N - skipped}, skipped {skipped}")
        if skip_info:
            print("REC   skipped: " + "; ".join(skip_info[:20]))
        for k_ in (0, 1, 2, 3, 5):
            g = [r for r in bstats if r["n_causes"] == k_]
            if g:
                print(f"REC   {k_} cause(s): {sum(r['fell'] for r in g):>4}/{len(g):<4} fell")
        for c in SINGLE:
            g = [r for r in bstats if r["group"] == c]
            if g:
                ld = [r["lead_s"] for r in g if r["lead_s"] != ""]
                print(f"REC   {c:<11} alone: {sum(r['fell'] for r in g)}/{len(g)} fell"
                      + (f", lead median {np.median(ld):.2f} s" if ld else ""))
        for tn in names:
            g = [r for r in bstats if r["terrain"] == tn]
            hg = [r for r in g if r["n_causes"] == 0]
            hc = [r["height_change_m"] for r in hg if not r["fell"]]
            hs = [r for r in skip_rows if r["terrain"] == tn and r["n_causes"] == 0 and r["why"] != "left_tile"]
            nh = sum(r["fell"] for r in hg) + len(hs)
            print(f"REC   tile {tn:<12} {sum(r['fell'] for r in g):>3}/{len(g):<3} fell   HEALTHY fell (incl. skipped): "
                  f"{nh}/{len(hg) + len(hs)}{'  <-- PROBLEM' if nh else ''}   healthy height change {np.mean(hc) if hc else float('nan'):+.2f} m")
        early = [r for r in skip_rows if r["why"] != "left_tile" and (r["n_causes"] == 0 or r["first_cause_time"] == "" or r["time_s"] < float(r["first_cause_time"] or 1e9))]
        if early:
            print(f"REC   WARNING: {len(early)} robots fell before any cause (skipped as too short) -> see skipped.csv")
        pre = sum(r["pre_cause_fall"] for r in bstats if r["n_causes"] > 0)
        if pre:
            print(f"REC   WARNING: {pre} robots fell BEFORE their first cause started")
        for ot in ("gradual", "sudden"):
            g = [r for r in bstats if r["onset_type"] == ot]
            l2 = [r["lead_s"] for r in g if r["lead_s"] != ""]
            if g:
                print(f"REC   {ot:<8} onset: {sum(r['fell'] for r in g)}/{len(g)} fell"
                      + (f", lead median {np.median(l2):.2f} s" if l2 else ""))
        ld = np.array([r["lead_s"] for r in bstats if r["lead_s"] != ""], float)
        if len(ld):
            print(f"REC   lead (first cause -> fall): median {np.median(ld):.2f} s, >=1 s {np.mean(ld >= 1) * 100:.0f}%, "
                  f">=2 s {np.mean(ld >= 2) * 100:.0f}%, >=3 s {np.mean(ld >= 3) * 100:.0f}%")
        # push check: does the trunk really move along the push direction while pushed?
        pidx = [i for i in range(N) if group[i] == ("push",)]
        if pidx:
            dv = []
            for i in pidx:
                on = A["push_force"][:, i] > 1.0
                if on.sum() > 5:
                    v = A["base_lin_vel"][:, i, :2] @ np.array([np.cos(push_ang[i]), np.sin(push_ang[i])])
                    before = v[max(int(start[i, 0] / dt) - 25, 0):int(start[i, 0] / dt)].mean()
                    dv.append(v[on].mean() - before)
            if dv:
                print(f"REC   push check: speed along the push while pushed, minus before = {np.median(dv):+.2f} m/s "
                      f"(should be clearly > 0; API {push_api['name']})")
    print(f"\nREC saved {n_saved} episodes to {out}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
