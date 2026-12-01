"""train_safe_policy_v4.py - SAFE policy v4: trained on the SAME faults as the fall test.  Isaac Lab + RSL-RL.

NEW FILE (v3 = train_safe_policy.py stays as it is).  Nothing in your task or old runs is changed: the config is edited in
memory (every change is printed) and a new run folder "<timestamp>_safe_v4" is made.

Why v4: the per-cause analysis of the final test (seed 9302) showed that the v3 safe policy only trained on ONE of the five
test faults (delay).  The other four were much weaker in training than in the test:
    weak motor : v3 all joints 0.5-1.0 at reset    test: ONE thigh/calf joint fades to 0.10-0.0 during the episode
    payload    : v3 -1..6 kg at reset              test: 8-14 kg, 8-16 cm forward, ramped in during the episode
    slip       : v3 friction 0.10-1.25 at reset    test: friction walks down to 0.08-0.01 during the episode
    push       : v3 short velocity kicks           test: steady force 30-140 N for 0.3-3 s
v4 injects these faults DURING training with the same recipe as isaac/record_countdown.py (same groups, onsets, ramps,
sudden share, mix softness), reusing the recorder's Isaac code (it already ran on this machine).

Differences to the recorder (written in the paper):
  * payload = weight force + its torque on the trunk (cheap, every step, on the GPU), not a change of mass/inertia.
  * faults start at 0.5-4 s (recorder 4-6 s) so the policy spends more time with a fault; episodes restart after a fall.
  * difficulty --fault_hard 0..1 moves every fault range from mild (about what the walking policy saw) to the test range.

New rewards (safe mode):  body-height floor (sinking), torque saturation penalty (weak motor / payload), foot slip penalty
(ice), support bonus (3-4 feet on the ground when told to stand), and NO speed-tracking reward while a push is active
(the robot may step with the push instead of fighting it).

Run from ~/unitree_rl_lab.  Recommended order (commands are in the README / chat):
  1) --dry     prints the config changes, creates nothing
  2) --smoke   64 robots, 400 steps: checks that every fault and reward really works (prints numbers), about 2 min
  3) --eval    falls per robot-minute (all + per cause) of a checkpoint in the v4 fault setting
  4) training in stages: --fault_hard 0.3, then 0.6, then 1.0, each resuming from the previous stage

NOT TESTED HERE (no Isaac Lab in my sandbox).  The fault code is copied from the recorder that worked on your machine; the
new parts are checked by --smoke.  Send me the --smoke printout before the long training.
"""
import argparse
import datetime
import functools
import os
import sys
from itertools import combinations

from isaaclab.app import AppLauncher

RL_SCRIPTS = os.path.expanduser("~/unitree_rl_lab/scripts/rsl_rl")
if RL_SCRIPTS not in sys.path:
    sys.path.insert(0, RL_SCRIPTS)
import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Safe policy v4: fine-tune with the test's fault recipe.")
parser.add_argument("--task", type=str, default="Unitree-Go2-Final")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--num_envs", type=int, default=2048)
parser.add_argument("--iters", type=int, default=2000)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--base_hard", type=float, default=0.6, help="v3 settings (commands, kicks, near-fall starts) at this "
                    "difficulty; 0.6 = what the chosen v3 checkpoint 17750 was trained with")
parser.add_argument("--fault_hard", type=float, default=1.0, help="test-fault difficulty 0..1 (1 = the test's ranges)")
parser.add_argument("--healthy_frac", type=float, default=0.30, help="share of episodes without a fault")
parser.add_argument("--warmup", type=int, default=0, help="first N iterations: only the critic learns")
parser.add_argument("--seed", type=int, default=7101)
parser.add_argument("--no_new_rewards", action="store_true", help="ablation: faults only, no new reward terms")
parser.add_argument("--fall_weight", type=float, default=-200.0,
                    help="weight of the fall penalty.  Isaac Lab multiplies EVERY reward by weight x step time (0.02 s), so the "
                         "v3 value -3 cost only 0.06 per fall (about 1 %% of an episode return); -200 costs 4 per fall (Isaac Lab's "
                         "own locomotion examples use -200)")
parser.add_argument("--dry", action="store_true")
parser.add_argument("--smoke", action="store_true", help="64 robots, 400 steps, print fault/reward checks, stop")
parser.add_argument("--eval", action="store_true")
parser.add_argument("--eval_steps", type=int, default=1500)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app

import importlib.metadata as metadata

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

installed_version = metadata.version("rsl-rl-lib")

import isaaclab_tasks  # noqa: F401
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils.hydra import hydra_task_config

import unitree_rl_lab.tasks  # noqa: F401
from unitree_rl_lab.tasks.locomotion import mdp

# ================================================================================================ v3 settings (kept)
CMD_X, CMD_Y, CMD_WZ = (-0.2, 0.5), (-0.15, 0.15), (-0.5, 0.5)
CMD_STANDING = 0.5
CMD_RESAMPLE_S = (3.0, 8.0)
FRICTION_STATIC, FRICTION_DYNAMIC = (0.10, 1.25), (0.08, 1.0)
PAYLOAD_KG_V3 = (-1.0, 6.0)
PUSH_VEL = {"x": (-1.0, 1.0), "y": (-1.0, 1.0)}
PUSH_INTERVAL_S = (2.0, 5.0)
RESET_POSE = {"roll": (-0.35, 0.35), "pitch": (-0.35, 0.35)}
RESET_VEL = {"x": (-0.5, 0.8), "y": (-0.5, 0.5), "z": (-0.2, 0.2), "roll": (-1.0, 1.0), "pitch": (-1.0, 1.0), "yaw": (-1.0, 1.0)}
REWARD_WEIGHTS = {"flat_orientation_l2": -2.0, "track_lin_vel_xy": 1.0}
REWARD_SCALE = {"action_rate": 1.5, "action_rate_l2": 1.5}
REWARD_OFF = ("stall",)
SAVE_EVERY = 250

# ================================================================================================ v4: the test's faults
SINGLE = ["push", "slip", "weak_motor", "delay", "payload"]
GROUPS = [(c,) for c in SINGLE] + list(combinations(SINGLE, 2)) + list(combinations(SINGLE, 3)) + [tuple(SINGLE)]
SOFT_OF = {1: 1.0, 2: 0.6, 3: 0.35, 5: 0.15}          # mixes are softer (same as the recorder)
# (weak end, strong end) of every fault.  H0 = at --fault_hard 0 (mild), H1 = the test (record_countdown.py v3)
H0 = {"push_n": (10.0, 40.0), "slip_mu": (0.40, 0.30), "weak": (0.60, 0.40), "delay_ms": (10.0, 30.0), "kg": (2.0, 4.0)}
H1 = {"push_n": (30.0, 140.0), "slip_mu": (0.08, 0.01), "weak": (0.10, 0.0), "delay_ms": (40.0, 120.0), "kg": (8.0, 14.0)}
PUSH_DUR, PUSH_RAMP_FRAC = (0.3, 3.0), (0.2, 0.35)
SLIP_RAMP, WEAK_RAMP, DELAY_RAMP, PAYLOAD_RAMP = (1.0, 2.0), (1.0, 3.0), (1.0, 3.0), (1.0, 2.0)
PAYLOAD_OX, PAYLOAD_OY, PAYLOAD_OZ = (0.08, 0.16), (0.0, 0.05), 0.05
SUDDEN_FRAC, SUDDEN_RAMP, SUDDEN_PUSH_RAMP = 0.20, (0.02, 0.2), (0.02, 0.1)
ONSET, MIX_GAP = (0.5, 4.0), (0.5, 1.5)
MAX_LAG = 26                                            # physics steps of 5 ms (130 ms buffer)
TICK = 5                                                # friction is changed every 5 control steps (0.1 s)
MU_LEVELS = [0.8, 0.6, 0.45, 0.35, 0.25, 0.18, 0.15, 0.12, 0.10, 0.08, 0.06, 0.05, 0.04, 0.03, 0.02, 0.015, 0.01]
MILD_MU, MILD_MU_DYN = (0.3, 1.25), (0.3, 1.15)         # healthy friction, restored at every reset after a slip
MILD_LEG = (0.85, 1.0)                                  # healthy per-leg motor strength (as the final task)
MILD_LAG = (0, 6)                                       # healthy delay, physics steps (0-30 ms, as the final task)

# ================================================================================================ v4: new rewards
NEW_REWARDS = {            # name: weight
    "safe_height_floor": -1.0,      # 0..1 when the trunk sinks below MIN_HEIGHT above the ground
    "safe_torque_sat": -0.5,        # share of joints whose torque is cut by the motor limit
    "safe_foot_slip": -0.25,        # foot speed while the foot is on the ground [m/s, summed over feet]
    "safe_support": 0.3,            # told to stand: 0..1 for 3..4 feet on the ground
}
MIN_HEIGHT, HEIGHT_BAND = 0.22, 0.08   # m: penalty grows from 0 at 0.22 m to 1 at 0.14 m


def say(*a):
    print("SAFE4", *a, flush=True)


def tt(x):
    """Isaac Lab 3.0 data can be warp arrays -> torch."""
    if isinstance(x, torch.Tensor):
        return x
    try:
        import warp as wp
        return wp.to_torch(x)
    except Exception:
        return x.torch


def lerp(old, new, h):
    if isinstance(new, dict):
        base = old if isinstance(old, dict) else {}
        out = dict(base)
        for k, v in new.items():
            zero = tuple(0.0 for _ in v) if isinstance(v, (tuple, list)) else 0.0
            out[k] = lerp(base.get(k, zero), v, h)
        return out
    if isinstance(new, (tuple, list)):
        return tuple(float(o) + h * (float(n) - float(o)) for o, n in zip(old, new))
    return float(old) + h * (float(new) - float(old))


def fault_range(key, h):
    return lerp(H0[key], H1[key], h)


# ================================================================================================ reward functions
_WARNED = set()


def _warn_once(key, msg):
    if key not in _WARNED:
        _WARNED.add(key)
        say(f"WARNING {msg}")


def _foot_contact(env):
    """(N, 4) bool feet on the ground, and the robot's foot body ids (cached)."""
    c = getattr(env, "_safe4_feet", None)
    if c is None:
        sensor = env.scene.sensors["contact_forces"]
        c = (sensor, sensor.find_bodies(".*_foot")[0], env.scene["robot"].find_bodies(".*_foot")[0])
        env._safe4_feet = c
    sensor, sids, rids = c
    f = tt(sensor.data.net_forces_w)[:, sids]
    return torch.linalg.norm(f, dim=-1) > 1.0, rids


def safe_height_floor(env):
    robot = env.scene["robot"]
    z = tt(robot.data.root_pos_w)[:, 2]
    hs = env.scene.sensors.get("height_scanner") if hasattr(env.scene, "sensors") else None
    if hs is not None:
        hz = tt(hs.data.ray_hits_w)[..., 2]
        ok = torch.isfinite(hz)
        ground = torch.where(ok, hz, torch.zeros_like(hz)).sum(1) / ok.sum(1).clamp(min=1)
    else:
        _warn_once("hs", "no 'height_scanner' sensor: body height measured from the tile origin (rough on stairs)")
        ground = env.scene.env_origins[:, 2]
    h = z - ground
    return ((MIN_HEIGHT - h) / HEIGHT_BAND).clamp(0.0, 1.0)


def safe_torque_sat(env):
    d = env.scene["robot"].data
    try:
        comp, appl = tt(d.computed_torque), tt(d.applied_torque)
    except Exception:
        _warn_once("tq", "computed/applied torque not available: torque-saturation reward is 0")
        return torch.zeros(env.num_envs, device=env.device)
    return ((comp.abs() - appl.abs()) > 1.0).float().mean(1)


def safe_foot_slip(env):
    contact, rids = _foot_contact(env)
    try:
        v = tt(env.scene["robot"].data.body_lin_vel_w)[:, rids, :2]
    except Exception:
        _warn_once("fv", "foot velocity not available: foot-slip reward is 0")
        return torch.zeros(env.num_envs, device=env.device)
    return (contact.float() * torch.linalg.norm(v, dim=-1)).sum(1)


def safe_support(env):
    contact, _ = _foot_contact(env)
    cmd = env.command_manager.get_command("base_velocity")[:, :2]
    still = (torch.linalg.norm(cmd, dim=1) < 0.1).float()
    return still * ((contact.float().sum(1) - 2.0) / 2.0).clamp(0.0, 1.0)


def push_aware(func):
    """wrap a reward function: it gives 0 while a push is active (the injector sets env._safe4_push_on).
    functools.wraps keeps the original signature, which Isaac Lab checks against the term's params."""
    @functools.wraps(func)
    def wrapped(env, **kw):
        r = func(env, **kw)
        m = getattr(env, "_safe4_push_on", None)
        return r if m is None else r * (1.0 - m)
    return wrapped


# ================================================================================================ config changes
def find_terms(env_cfg, name):
    out = []
    ev = env_cfg.events
    if getattr(ev, name, None) is not None:
        out.append((f"events.{name}", ev, getattr(ev, name)))
    for grp in ("default", "physx", "newton"):
        g_ = getattr(ev, grp, None)
        if g_ is not None and getattr(g_, name, None) is not None:
            out.append((f"events.{grp}.{name}", g_, getattr(g_, name)))
    return out


def set_param(where, term, key, value, h):
    params = getattr(term, "params", None)
    if params is None or key not in params:
        say(f"  {where}: parameter '{key}' not found -> left unchanged")
        return
    old = params[key]
    params[key] = lerp(old, value, h)
    say(f"  {where}.{key}: {old} -> {params[key]}")


def apply_changes(env_cfg, agent_cfg):
    hb, hf = args_cli.base_hard, args_cli.fault_hard
    say(f"=== config changes (old -> new): v3 settings at --base_hard {hb}, test faults at --fault_hard {hf} ===")
    env_cfg.observations.policy.enable_corruption = True

    cmd = env_cfg.commands.base_velocity
    for nm in ("ranges", "limit_ranges"):
        rng = getattr(cmd, nm, None)
        if rng is not None:
            rng.lin_vel_x, rng.lin_vel_y, rng.ang_vel_z = CMD_X, CMD_Y, CMD_WZ
    cmd.rel_standing_envs = CMD_STANDING
    cmd.resampling_time_range = CMD_RESAMPLE_S
    say(f"  commands: x {CMD_X} y {CMD_Y} wz {CMD_WZ}, standing {CMD_STANDING}, new command every {CMD_RESAMPLE_S} s")
    if getattr(env_cfg.curriculum, "lin_vel_cmd_levels", None) is not None:
        env_cfg.curriculum.lin_vel_cmd_levels = None

    for name in ("push_robot", "physics_material", "add_base_mass", "reset_base", "motor_strength",
                 "base_external_force_torque"):
        found = find_terms(env_cfg, name)
        if not found:
            say(f"  event '{name}': not in this task")
        for where, grp, term in found:
            if name == "push_robot":
                set_param(where, term, "velocity_range", PUSH_VEL, hb)
                if hasattr(term, "interval_range_s"):
                    term.interval_range_s = lerp(term.interval_range_s, PUSH_INTERVAL_S, hb)
                    say(f"  {where}.interval_range_s -> {term.interval_range_s}")
            elif name == "physics_material":
                set_param(where, term, "static_friction_range", FRICTION_STATIC, hb)
                set_param(where, term, "dynamic_friction_range", FRICTION_DYNAMIC, hb)
            elif name == "add_base_mass":
                set_param(where, term, "mass_distribution_params", PAYLOAD_KG_V3, hb)
            elif name == "reset_base":
                set_param(where, term, "pose_range", RESET_POSE, hb)
                set_param(where, term, "velocity_range", RESET_VEL, hb)
            elif name in ("motor_strength", "base_external_force_torque"):
                setattr(grp, name, None)   # the injector sets motor strength and trunk forces itself, every step
                say(f"  {where}: switched off (the fault injector controls it)")

    for jname, a_ in env_cfg.scene.robot.actuators.items():
        if hasattr(a_, "max_delay"):
            say(f"  actuator '{jname}' delay buffer: {a_.min_delay}-{a_.max_delay} -> 0-{MAX_LAG} (the injector sets the lag)")
            a_.min_delay, a_.max_delay = 0, MAX_LAG

    r = env_cfg.rewards
    for nm, w in REWARD_WEIGHTS.items():
        t = getattr(r, nm, None)
        if t is not None:
            say(f"  reward '{nm}' weight: {t.weight} -> {w}")
            t.weight = w
    for nm, f in REWARD_SCALE.items():
        t = getattr(r, nm, None)
        if t is not None:
            say(f"  reward '{nm}' weight: {t.weight} -> {t.weight * f}")
            t.weight = t.weight * f
    for nm in REWARD_OFF:
        if getattr(r, nm, None) is not None:
            setattr(r, nm, None)
            say(f"  reward '{nm}' switched off")
    fn = getattr(mdp, "is_terminated", None)
    if fn is None:
        from isaaclab.envs.mdp import is_terminated as fn
    r.fall_penalty = RewTerm(func=fn, weight=args_cli.fall_weight)
    step_dt = float(env_cfg.sim.dt) * float(env_cfg.decimation)
    say(f"  reward 'fall_penalty': weight {args_cli.fall_weight}  ->  one fall costs {args_cli.fall_weight * step_dt:.3f} "
        f"in the episode return (step time {step_dt:.3f} s; v3 used weight -3 = {-3.0 * step_dt:.3f})")

    if args_cli.no_new_rewards:
        say("  ABLATION --no_new_rewards: no new reward terms, tracking reward unchanged during pushes")
    else:
        funcs = {"safe_height_floor": safe_height_floor, "safe_torque_sat": safe_torque_sat,
                 "safe_foot_slip": safe_foot_slip, "safe_support": safe_support}
        for nm, w in NEW_REWARDS.items():
            setattr(r, nm, RewTerm(func=funcs[nm], weight=w))
            say(f"  reward '{nm}' added: weight {w}")
        t = getattr(r, "track_lin_vel_xy", None)
        if t is not None and callable(t.func) and not isinstance(t.func, type):
            t.func = push_aware(t.func)
            say("  reward 'track_lin_vel_xy': gives 0 while a push is active")
        else:
            say("  reward 'track_lin_vel_xy': could not be wrapped (left as it is)")

    alg = agent_cfg.algorithm
    alg.learning_rate = args_cli.lr
    if hasattr(alg, "schedule"):
        alg.schedule = "fixed"
    agent_cfg.save_interval = SAVE_EVERY
    agent_cfg.max_iterations = args_cli.iters
    say(f"  learning rate {args_cli.lr} (fixed), save every {SAVE_EVERY}, iterations {args_cli.iters}, envs {env_cfg.scene.num_envs}")
    say(f"  test faults at --fault_hard {hf}: push {fault_range('push_n', hf)} N, slip mu {fault_range('slip_mu', hf)}, "
        f"weak motor {fault_range('weak', hf)}, delay {fault_range('delay_ms', hf)} ms, payload {fault_range('kg', hf)} kg; "
        f"healthy share {args_cli.healthy_frac}")
    say("=== end of changes ===")


# ================================================================================================ the fault injector
class FaultInjector(gym.Wrapper):
    """Puts the test's faults into every training episode.  Each robot draws its own fault group at every reset, and the
    faults come in during the episode (same groups, ramps and softness as isaac/record_countdown.py)."""

    def __init__(self, env, fault_hard, healthy_frac, seed):
        super().__init__(env)
        u = env.unwrapped
        self.u, self.N, self.dev = u, u.num_envs, u.device
        self.dt, self.phys_dt = float(u.step_dt), float(u.cfg.sim.dt)
        self.h, self.healthy_frac = fault_hard, healthy_frac
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(seed)
        robot = u.scene["robot"]
        self.robot, self.base_ids = robot, robot.find_bodies("base")[0]
        self.act = robot.actuators["GO2HV"]
        names = list(self.act.joint_names)
        self.NJ = len(names)
        self.weak_pool = torch.tensor([j for j, n in enumerate(names) if "thigh" in n or "calf" in n], device=self.dev)
        legs = ["FL", "FR", "RL", "RR"]
        self.leg_of = torch.tensor([next((i for i, l in enumerate(legs) if n.startswith(l)), 0) for n in names],
                                   device=self.dev)
        self.y1_0, self.y2_0 = self.act._effort_y1.clone(), self.act._effort_y2.clone()
        say(f"injector: {self.N} robots, weak-motor joints {[names[j] for j in self.weak_pool.tolist()]}, "
            f"torque-limit table {tuple(self.y1_0.shape)}")
        # friction terms (one per level: the material term draws its values when it is built) - as the recorder
        arm_all = SceneEntityCfg("robot", body_names=".*")
        arm_all.resolve(u.scene)

        def mk(params):
            cls = mdp.randomize_rigid_body_material
            return cls(EventTerm(func=cls, mode="reset", params=params), u), params

        base = dict(restitution_range=(0.0, 0.0), num_buckets=64, asset_cfg=arm_all)
        self.mu_mild = mk(dict(static_friction_range=MILD_MU, dynamic_friction_range=MILD_MU_DYN, **base))
        self.mu_lvl = [mk(dict(static_friction_range=(m, m), dynamic_friction_range=(0.85 * m, 0.85 * m), **base))
                       for m in MU_LEVELS]
        self.group_mask = torch.zeros(len(GROUPS), 5, dtype=torch.bool, device=self.dev)
        for gi, g in enumerate(GROUPS):
            for c in g:
                self.group_mask[gi, SINGLE.index(c)] = True
        f = lambda: torch.zeros(self.N, device=self.dev)
        self.active = torch.zeros(self.N, 5, dtype=torch.bool, device=self.dev)
        self.start = torch.full((self.N, 5), 1e6, device=self.dev)
        self.pF, self.pD, self.pR, self.pdir = f(), f() + 1.0, f() + 1.0, torch.zeros(self.N, 3, device=self.dev)
        self.slip_idx = torch.zeros(self.N, dtype=torch.long, device=self.dev)
        self.slip_r, self.slip_cur = f() + 1.0, torch.full((self.N,), -1, dtype=torch.long, device=self.dev)
        self.weak_j = torch.zeros(self.N, dtype=torch.long, device=self.dev)
        self.weak_sc, self.weak_r = f() + 1.0, f() + 1.0
        self.m0 = torch.ones(self.N, self.NJ, device=self.dev)
        self.lag0 = torch.zeros(self.N, dtype=torch.long, device=self.dev)
        self.lag_tgt, self.lag_last = self.lag0.clone(), self.lag0.clone()
        self.delay_r = f() + 1.0
        self.kg, self.pay_r = f(), f() + 1.0
        self.pay_off = torch.zeros(self.N, 3, device=self.dev)
        self.group_id = torch.full((self.N,), -1, dtype=torch.long, device=self.dev)   # -1 = healthy
        self.k = 0
        self.wrench_api = None
        self.stats = {"push_max_N": 0.0, "payload_max_N": 0.0, "weak_min": 1.0, "lag_max": 0, "slip_min_mu": 9.0,
                      "slip_calls": 0}

    def __getattr__(self, name):            # gymnasium >= 1.0 does not forward attributes by itself
        if name == "env":
            raise AttributeError(name)
        return getattr(self.env, name)

    # ---------------------------------------------------------------- helpers (copied from the recorder)
    def _u(self, n, lo, hi):
        return lo + (hi - lo) * torch.rand(n, device=self.dev, generator=self.gen)

    def set_lag(self, ids, lag):
        for buf in (self.act.positions_delay_buffer, self.act.velocities_delay_buffer, self.act.efforts_delay_buffer):
            buf.set_time_lag(lag.to(torch.int), ids.long())

    def set_wrench(self, force_b, torque_b):
        f, tq = force_b[:, None, :].contiguous(), torque_b[:, None, :].contiguous()
        ids = torch.arange(self.N, device=self.dev, dtype=torch.long)
        tries = []
        if hasattr(self.robot, "set_external_force_and_torque"):
            tries.append(("set_external_force_and_torque",
                          lambda: self.robot.set_external_force_and_torque(f, tq, body_ids=self.base_ids, env_ids=ids)))
        pwc = getattr(self.robot, "permanent_wrench_composer", None)
        if pwc is not None:
            tries.append(("permanent_wrench_composer",
                          lambda: pwc.set_forces_and_torques(forces=f, torques=tq, body_ids=self.base_ids, env_ids=ids)))
        if self.wrench_api is not None:
            tries = [x for x in tries if x[0] == self.wrench_api]
        last = None
        for nm, fn in tries:
            try:
                fn()
                if self.wrench_api is None:
                    self.wrench_api = nm
                    say(f"injector: trunk forces use robot.{nm}")
                return
            except Exception as e:  # noqa: BLE001
                last = e
        raise RuntimeError(f"could not apply the trunk force: {last}")

    # ---------------------------------------------------------------- draw new faults for robots that restarted
    def resample(self, ids):
        if len(ids) == 0:
            return
        n, h, dev = len(ids), self.h, self.dev
        if (self.slip_cur[ids] >= 0).any():                       # undo the ice of robots that had a slip
            back = ids[self.slip_cur[ids] >= 0]
            term, p = self.mu_mild
            term(self.u, back.to(torch.int32), **p)
            self.stats["slip_calls"] += 1
        self.slip_cur[ids] = -1
        healthy = torch.rand(n, device=dev, generator=self.gen) < self.healthy_frac
        gid = torch.randint(0, len(GROUPS), (n,), device=dev, generator=self.gen)
        gid = torch.where(healthy, torch.full_like(gid, -1), gid)
        self.group_id[ids] = gid
        act = torch.where(healthy[:, None], torch.zeros(n, 5, dtype=torch.bool, device=dev),
                          self.group_mask[gid.clamp(min=0)])
        self.active[ids] = act
        ncause = act.sum(1)
        soft = torch.ones(n, device=dev)
        for k_, v_ in SOFT_OF.items():
            soft = torch.where(ncause == k_, torch.full_like(soft, v_), soft)
        s = torch.rand(n, 5, device=dev, generator=self.gen) * soft[:, None]
        # timing: first cause at ONSET, the others MIX_GAP later, in random order
        first = self._u(n, *ONSET)
        gaps = self._u(n * 5, *MIX_GAP).view(n, 5)
        key = torch.rand(n, 5, device=dev, generator=self.gen) + (~act).float() * 10.0
        rank = torch.argsort(torch.argsort(key, dim=1), dim=1)
        st = first[:, None] + gaps * (rank > 0).float()
        self.start[ids] = torch.where(act, st, torch.full_like(st, 1e6))
        sudden = (torch.rand(n, device=dev, generator=self.gen) < SUDDEN_FRAC) & (ncause > 0)
        sr = lambda: self._u(n, *SUDDEN_RAMP)
        pick = lambda normal: torch.where(sudden, sr(), normal)
        lo, hi = fault_range("push_n", h)
        self.pF[ids] = lo + s[:, 0] * (hi - lo)
        D = self._u(n, *PUSH_DUR)
        self.pD[ids] = D
        self.pR[ids] = torch.where(sudden, torch.minimum(self._u(n, *SUDDEN_PUSH_RAMP), D / 2), D * self._u(n, *PUSH_RAMP_FRAC))
        ang = self._u(n, 0.0, 2 * torch.pi)
        self.pdir[ids] = torch.stack([torch.cos(ang), torch.sin(ang), torch.zeros_like(ang)], 1)
        lo, hi = fault_range("slip_mu", h)
        mu = lo + s[:, 1] * (hi - lo)
        lv = torch.tensor(MU_LEVELS, device=dev)
        self.slip_idx[ids] = torch.argmin((lv[None, :] - mu[:, None]).abs(), dim=1)
        self.slip_r[ids] = pick(self._u(n, *SLIP_RAMP))
        self.weak_j[ids] = self.weak_pool[torch.randint(0, len(self.weak_pool), (n,), device=dev, generator=self.gen)]
        lo, hi = fault_range("weak", h)
        self.weak_sc[ids] = lo + s[:, 2] * (hi - lo)
        self.weak_r[ids] = pick(self._u(n, *WEAK_RAMP))
        leg = self._u(n * 4, *MILD_LEG).view(n, 4)
        self.m0[ids] = leg[:, self.leg_of]
        lo, hi = fault_range("delay_ms", h)
        ms = lo + s[:, 3] * (hi - lo)
        self.lag0[ids] = torch.randint(MILD_LAG[0], MILD_LAG[1] + 1, (n,), device=dev, generator=self.gen)
        self.lag_tgt[ids] = torch.clamp(torch.round(ms / 1000.0 / self.phys_dt).long(), 0, MAX_LAG)
        self.delay_r[ids] = pick(self._u(n, *DELAY_RAMP))
        self.set_lag(ids, self.lag0[ids])
        self.lag_last[ids] = self.lag0[ids]
        lo, hi = fault_range("kg", h)
        self.kg[ids] = lo + s[:, 4] * (hi - lo)
        self.pay_r[ids] = pick(self._u(n, *PAYLOAD_RAMP))
        self.pay_off[ids] = torch.stack([self._u(n, *PAYLOAD_OX), self._u(n, *PAYLOAD_OY),
                                         torch.full((n,), PAYLOAD_OZ, device=dev)], 1)

    # ---------------------------------------------------------------- apply the faults at the current episode time
    def apply(self):
        t = self.u.episode_length_buf.float() * self.dt
        a = self.active
        # push: trapezoid (ramp up, hold, ramp down), body frame as in the recorder
        tau = t - self.start[:, 0]
        ramp = torch.minimum(torch.minimum(tau / self.pR, (self.pD - tau) / self.pR), torch.ones_like(tau)).clamp(min=0.0)
        mag = self.pF * ramp * ((tau >= 0) & (tau <= self.pD) & a[:, 0]).float()
        self.u._safe4_push_on = (mag > 1.0).float()
        force = self.pdir * mag[:, None]
        # payload: its weight pulls down (gravity direction in the body frame) at an offset -> force + torque
        wp_ = ((t - self.start[:, 4]) / self.pay_r).clamp(0.0, 1.0) * a[:, 4].float()
        W = wp_ * self.kg * 9.81
        g_b = tt(self.robot.data.projected_gravity_b)
        f_pay = W[:, None] * g_b
        torque = torch.cross(self.pay_off, f_pay, dim=1)
        self.set_wrench(force + f_pay, torque)
        # weak motor: one joint fades to its final strength (on top of the healthy per-leg strength)
        w = ((t - self.start[:, 2]) / self.weak_r).clamp(0.0, 1.0) * a[:, 2].float()
        onehot = torch.nn.functional.one_hot(self.weak_j, self.NJ).float()
        scale = self.m0 * (1.0 - onehot * (w * (1.0 - self.weak_sc))[:, None])
        self.act._effort_y1[:] = self.y1_0 * scale
        self.act._effort_y2[:] = self.y2_0 * scale
        # delay grows step by step
        wd = ((t - self.start[:, 3]) / self.delay_r).clamp(0.0, 1.0) * a[:, 3].float()
        lag_now = torch.round(self.lag0.float() + wd * (self.lag_tgt - self.lag0).float()).long()
        ch = (lag_now != self.lag_last).nonzero().flatten()
        if len(ch):
            self.set_lag(ch, lag_now[ch])
            self.lag_last[ch] = lag_now[ch]
        # slip: friction walks down the ladder, every TICK steps
        if self.k % TICK == 0 and a[:, 1].any():
            ws = ((t - self.start[:, 1]) / self.slip_r).clamp(0.0, 1.0)
            on = a[:, 1] & (t >= self.start[:, 1])
            lvl = torch.where(on, torch.round(ws * self.slip_idx.float()).long(), torch.full_like(self.slip_cur, -1))
            chg = (lvl != self.slip_cur) & (lvl >= 0)
            if chg.any():
                for L_ in torch.unique(lvl[chg]).tolist():
                    ids = ((lvl == L_) & chg).nonzero().flatten().to(torch.int32)
                    term, p = self.mu_lvl[L_]
                    term(self.u, ids, **p)
                    self.stats["slip_calls"] += 1
                    self.stats["slip_min_mu"] = min(self.stats["slip_min_mu"], MU_LEVELS[L_])
                self.slip_cur = torch.where(chg, lvl, self.slip_cur)
        self.k += 1
        st = self.stats
        st["push_max_N"] = max(st["push_max_N"], float(mag.max()))
        st["payload_max_N"] = max(st["payload_max_N"], float(W.max()))
        st["weak_min"] = min(st["weak_min"], float(scale.min()))
        st["lag_max"] = max(st["lag_max"], int(self.lag_last.max()))

    # ---------------------------------------------------------------- gym API
    def reset(self, **kw):
        out = self.env.reset(**kw)
        self.resample(torch.arange(self.N, device=self.dev))
        return out

    def step(self, action):
        self.apply()
        obs, rew, term, trunc, extras = self.env.step(action)
        self.last_fell = term.bool() if isinstance(term, torch.Tensor) else torch.as_tensor(term, device=self.dev).bool()
        self.last_group = self.group_id.clone()
        self.last_active = self.active.clone()
        done = self.last_fell | (trunc.bool() if isinstance(trunc, torch.Tensor) else torch.as_tensor(trunc, device=self.dev).bool())
        self.resample(done.nonzero().flatten())
        return obs, rew, term, trunc, extras


# ================================================================================================ eval / smoke
def evaluate(env, inj, policy, steps, n_envs, label="EVAL"):
    """falls per robot-minute, overall, without faults, and for every cause (a robot counts for a cause while its fault
    group contains it, from the reset on)."""
    obs = env.get_observations()
    falls = torch.zeros(7, device=inj.dev)        # 0 all, 1 healthy, 2..6 causes
    steps_in = torch.zeros(7, device=inj.dev)
    for _ in range(steps):
        a = inj.active.clone()
        healthy = ~a.any(1)
        steps_in[0] += inj.N
        steps_in[1] += healthy.sum()
        steps_in[2:] += a.sum(0)
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, dones, extras = env.step(actions)
            if hasattr(policy, "reset"):
                try:
                    policy.reset(dones)
                except Exception:  # noqa: BLE001
                    pass
        fell = inj.last_fell
        la = inj.last_active
        falls[0] += fell.sum()
        falls[1] += (fell & ~la.any(1)).sum()
        falls[2:] += (fell[:, None] & la).sum(0)
    minutes = steps_in * inj.dt / 60.0
    rate = (falls / minutes.clamp(min=1e-9)).tolist()
    say(f"{label}  FALLS PER ROBOT-MINUTE: {rate[0]:.3f}   (robot-minutes {float(minutes[0]):.0f}, falls {int(falls[0])}, "
        f"--fault_hard {inj.h})")
    names = ["healthy"] + SINGLE
    say(f"{label}  per group: " + "  ".join(f"{nm} {rate[i + 1]:.3f}" for i, nm in enumerate(names)))
    return rate[0]


def smoke(env, inj, policy):
    say("SMOKE: 400 control steps with the loaded policy ...")
    obs = env.get_observations()
    rmgr = inj.u.reward_manager
    sums = {}
    for _ in range(400):
        with torch.inference_mode():
            obs, _, _, _ = env.step(policy(obs))
        for nm in NEW_REWARDS:
            try:
                idx = rmgr.active_terms.index(nm)
                sums[nm] = sums.get(nm, 0.0) + float(rmgr._step_reward[:, idx].mean())
            except Exception:  # noqa: BLE001
                pass
    st = inj.stats
    say(f"SMOKE faults: push max {st['push_max_N']:.0f} N | payload weight max {st['payload_max_N']:.0f} N | "
        f"weakest motor {st['weak_min']:.2f} | lag max {st['lag_max']} x {inj.phys_dt * 1000:.0f} ms | "
        f"lowest friction {st['slip_min_mu']} | friction calls {st['slip_calls']} | trunk-force API {inj.wrench_api}")
    say("SMOKE new rewards (mean per step, before weight): " + ", ".join(f"{k} {v / 400:.4f}" for k, v in sums.items()))
    say("SMOKE expected: push max > 50 N, payload > 50 N, weakest motor < 0.2, lag max > 8, lowest friction <= 0.08 "
        "(at --fault_hard 1.0), and no WARNING lines.  Then send me this printout.")


# ================================================================================================ main
@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)
    if not args_cli.checkpoint:
        raise SystemExit("give --checkpoint /path/to/model.pt (v3: .../2026-11-27_23-49-18_safe/model_17750.pt)")
    resume_path = retrieve_file_path(args_cli.checkpoint)
    if args_cli.smoke:
        args_cli.num_envs = 64
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = agent_cfg.seed = args_cli.seed
    apply_changes(env_cfg, agent_cfg)
    if args_cli.dry:
        say("dry run: nothing was created or trained.")
        return

    env = gym.make(args_cli.task, cfg=env_cfg)
    inj = FaultInjector(env, args_cli.fault_hard, args_cli.healthy_frac, args_cli.seed)
    u = env.unwrapped
    env = RslRlVecEnvWrapper(inj, clip_actions=agent_cfg.clip_actions)

    root = os.path.join(os.path.expanduser("~/unitree_rl_lab/logs/rsl_rl"), agent_cfg.experiment_name)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + "_safe_v4"
    log_dir = None if (args_cli.eval or args_cli.smoke) else os.path.join(root, stamp)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        say(f"new run folder (old runs untouched): {log_dir}")
        with open(os.path.join(log_dir, "safe_v4_settings.txt"), "w") as fh:
            fh.write(f"checkpoint {resume_path}\nargs {vars(args_cli)}\nH0 {H0}\nH1 {H1}\nNEW_REWARDS {NEW_REWARDS}\n")
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    try:
        runner.load(resume_path, load_optimizer=False)
    except TypeError:
        runner.load(resume_path)
        try:
            for pg in runner.alg.optimizer.param_groups:
                pg["lr"] = args_cli.lr
        except Exception:  # noqa: BLE001
            pass
    say(f"loaded {resume_path}")

    if args_cli.smoke:
        smoke(env, inj, runner.get_inference_policy(device=u.device))
        return
    if args_cli.eval:
        evaluate(env, inj, runner.get_inference_policy(device=u.device), args_cli.eval_steps, args_cli.num_envs)
        return

    left = args_cli.iters
    if args_cli.warmup > 0:
        actor = getattr(runner.alg, "actor", None)
        if actor is None:
            actor = getattr(getattr(runner.alg, "policy", None), "actor", None)
        if actor is not None:
            for p_ in actor.parameters():
                p_.requires_grad_(False)
            say(f"WARM-UP: {args_cli.warmup} iterations, only the critic learns")
            runner.learn(num_learning_iterations=args_cli.warmup, init_at_random_ep_len=True)
            for p_ in actor.parameters():
                p_.requires_grad_(True)
            left = max(args_cli.iters - args_cli.warmup, 1)
        else:
            say("WARM-UP skipped: actor not found in this rsl_rl version")
    runner.learn(num_learning_iterations=left, init_at_random_ep_len=True)
    say(f"STAGE fault_hard={args_cli.fault_hard} done. checkpoints are in {log_dir}")


if __name__ == "__main__":
    main()
    simulation_app.close()
