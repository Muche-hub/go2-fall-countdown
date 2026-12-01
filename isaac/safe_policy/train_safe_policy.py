"""train_safe_policy.py - fine-tune the walking policy (checkpoint 15998) into a SAFE policy.  Isaac Lab + RSL-RL.

NEW FILE.  It does not change your task, your config or any old run: it loads the final task, edits the config IN MEMORY
(everything it changes is printed), resumes from 15998 and trains a few thousand iterations into a NEW run folder.

The safe policy has the SAME inputs (225) and outputs (12) as the walking policy, so the MuJoCo test can swap it in.

v3 (after the first run got WORSE than the walking policy: 4.1 -> 7.5 -> 9.9 falls per robot-minute within 500 iterations):
  --hard H     difficulty 0..1.  0 = the final task's own settings, 1 = the full safe-training settings.  Train in stages
               (0.3, then 0.6, then 1.0), each stage resuming from the previous one.  --eval always uses --hard 1.0 by default.
  --warmup N   the first N iterations train only the CRITIC (the actor is frozen), so the old critic can adapt to the new
               rewards before it is allowed to change the policy.
  --lr         now 1e-4 by default and the schedule is FIXED (the adaptive schedule can raise the rate by itself).
  smaller reward changes (flat_orientation -2.0, fall penalty -3).

Run from ~/unitree_rl_lab, in this order (first one is quick and creates no environment):

  cd ~/unitree_rl_lab
  # 1) DRY RUN: prints every change to the config, then stops
  ~/isaaclab/IsaacLab/isaaclab.sh -p ~/go2_fall_countdown/isaac/safe_policy/train_safe_policy.py --dry \
      --checkpoint ~/unitree_rl_lab/logs/rsl_rl/unitree_go2_final/2026-10-25_10-00-28/model_15998.pt --headless

  # 2) BASELINE: how often does the walking policy 15998 fall in the safe-training setting? (about 2 min)
  ~/isaaclab/IsaacLab/isaaclab.sh -p ~/go2_fall_countdown/isaac/safe_policy/train_safe_policy.py --eval \
      --checkpoint ~/unitree_rl_lab/logs/rsl_rl/unitree_go2_final/2026-10-25_10-00-28/model_15998.pt --headless

  # 3) TRAIN (a few hours; stop it any time, checkpoints are saved every 250 iterations)
  ~/isaaclab/IsaacLab/isaaclab.sh -p ~/go2_fall_countdown/isaac/safe_policy/train_safe_policy.py --iters 3000 \
      --checkpoint ~/unitree_rl_lab/logs/rsl_rl/unitree_go2_final/2026-10-25_10-00-28/model_15998.pt --headless

  # 4) EVAL a new checkpoint in the same setting and compare with step 2
  ~/isaaclab/IsaacLab/isaaclab.sh -p ~/go2_fall_countdown/isaac/safe_policy/train_safe_policy.py --eval \
      --checkpoint <the new model_XXXXX.pt> --headless

Task name: default Unitree-Go2-Final (the TRAIN task; your recorder uses ...-Final-Play).  If gym says it does not
exist, list the tasks with  ./unitree_rl_lab.sh -l  and pass --task.

NOT TESTED HERE: written without access to Isaac Lab or to your final_upgrades.py.  Names are checked with hasattr and
every change is printed, so a wrong name shows up as "not found", never as a silent change.  Send me the printout.
"""
import argparse
import datetime
import os
import sys

from isaaclab.app import AppLauncher

RL_SCRIPTS = os.path.expanduser("~/unitree_rl_lab/scripts/rsl_rl")   # where cli_args.py lives
if RL_SCRIPTS not in sys.path:
    sys.path.insert(0, RL_SCRIPTS)
import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Fine-tune the Go2 walking policy into a safe policy.")
parser.add_argument("--task", type=str, default="Unitree-Go2-Final")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--iters", type=int, default=3000, help="extra training iterations (about 4-6 hours is a good first try)")
parser.add_argument("--lr", type=float, default=1e-4, help="learning rate for the fine-tune (gentle; kept FIXED)")
parser.add_argument("--hard", type=float, default=1.0, help="difficulty 0..1 (0 = final task settings, 1 = full safe settings)")
parser.add_argument("--warmup", type=int, default=0, help="first N iterations: train only the critic (actor frozen)")
parser.add_argument("--seed", type=int, default=7001)
parser.add_argument("--dry", action="store_true", help="print the config changes and stop (no environment)")
parser.add_argument("--eval", action="store_true", help="measure the fall rate of --checkpoint in the safe setting and stop")
parser.add_argument("--eval_steps", type=int, default=1500, help="control steps (20 ms) for --eval (1500 = 30 s)")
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
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils.hydra import hydra_task_config

import unitree_rl_lab.tasks  # noqa: F401
from unitree_rl_lab.tasks.locomotion import mdp

# ------------------------------------------------------------------------------------------------
# WHAT MAKES THE SAFE POLICY SAFE  (all settings in one place)
# ------------------------------------------------------------------------------------------------
# commands: many "stand still" commands and slow walking, changed in the middle of the episode, so that the moment
# of the switch (walking -> safe policy, command -> 0 or <= 0.2 m/s) is part of training
CMD_X, CMD_Y, CMD_WZ = (-0.2, 0.5), (-0.15, 0.15), (-0.5, 0.5)
CMD_STANDING = 0.5                       # share of robots told to stand still
CMD_RESAMPLE_S = (3.0, 8.0)
# faults: wider than the final walking policy saw.  Test faults (record_countdown.py) are stronger on purpose:
# friction down to 0.01, payload 8-14 kg, delay 40-120 ms.  Here the safe policy sees a hard but LEARNABLE part of that.
FRICTION_STATIC, FRICTION_DYNAMIC = (0.10, 1.25), (0.08, 1.0)
PAYLOAD_KG = (-1.0, 6.0)
DELAY_MAX_STEPS = 24                     # physics steps of 5 ms = 120 ms
MOTOR_SCALE = (0.5, 1.0)                 # motor strength (final task had 0.85-1.0); the MuJoCo test goes down to 0.1 on ONE motor
PUSH_VEL = {"x": (-1.0, 1.0), "y": (-1.0, 1.0)}
PUSH_INTERVAL_S = (2.0, 5.0)
# near-fall starts: the robot is born tilted and moving, like the states at the moment the alarm switches on
RESET_POSE = {"roll": (-0.35, 0.35), "pitch": (-0.35, 0.35)}
RESET_VEL = {"x": (-0.5, 0.8), "y": (-0.5, 0.5), "z": (-0.2, 0.2), "roll": (-1.0, 1.0), "pitch": (-1.0, 1.0), "yaw": (-1.0, 1.0)}
# rewards (only terms that exist are changed; the old value is printed)
REWARD_WEIGHTS = {"flat_orientation_l2": -2.0,       # stay level (stairs run used -0.5, stock -2.5); v2 used -5 and the policy got worse
                  "track_lin_vel_xy": 1.0}           # follow the (mostly zero / slow) command, but do not chase it
REWARD_SCALE = {"action_rate": 1.5, "action_rate_l2": 1.5}   # smoother actions (x old weight)
REWARD_OFF = ("stall",)                              # the stairs 'do not stand still' penalty would fight the stand command
TERMINATION_PENALTY = -3.0                           # one-off cost of ending an episode by a fall
SAVE_EVERY = 250
EVENT_TERMS = ("push_robot", "physics_material", "add_base_mass", "base_com", "actuator_gains", "motor_strength",
               "base_external_force_torque", "reset_base")


def say(*a):
    print("SAFE", *a, flush=True)


def find_terms(env_cfg, name):
    """every event term called `name` (top level or inside the physx / default / newton groups)."""
    out = []
    ev = env_cfg.events
    if getattr(ev, name, None) is not None:
        out.append((f"events.{name}", getattr(ev, name)))
    for grp in ("default", "physx", "newton"):
        g_ = getattr(ev, grp, None)
        if g_ is not None and getattr(g_, name, None) is not None:
            out.append((f"events.{grp}.{name}", getattr(g_, name)))
    return out


def lerp(old, new, h):
    """old + h * (new - old), for numbers, tuples and dicts of tuples (keys missing in `old` start from 0)."""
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


def set_param(where, term, key, value):
    params = getattr(term, "params", None)
    if params is None or key not in params:
        say(f"  {where}: parameter '{key}' not found (params: {sorted(params) if params else None}) -> left unchanged")
        return
    old = params[key]
    params[key] = lerp(old, value, args_cli.hard)
    say(f"  {where}.{key}: {old} -> {params[key]}")


def apply_safe_changes(env_cfg, agent_cfg):
    say(f"=== config changes (old -> new), difficulty --hard {args_cli.hard} ===")
    env_cfg.observations.policy.enable_corruption = True            # the policy sees noisy sensors, as before

    # ---- commands ----
    cmd = env_cfg.commands.base_velocity
    for nm in ("ranges", "limit_ranges"):
        rng = getattr(cmd, nm, None)
        if rng is not None:
            say(f"  commands.{nm}: x {rng.lin_vel_x} y {rng.lin_vel_y} wz {rng.ang_vel_z} -> x {CMD_X} y {CMD_Y} wz {CMD_WZ}")
            rng.lin_vel_x, rng.lin_vel_y, rng.ang_vel_z = CMD_X, CMD_Y, CMD_WZ
    say(f"  commands.rel_standing_envs: {cmd.rel_standing_envs} -> {CMD_STANDING}")
    cmd.rel_standing_envs = CMD_STANDING
    say(f"  commands.resampling_time_range: {cmd.resampling_time_range} -> {CMD_RESAMPLE_S}")
    cmd.resampling_time_range = CMD_RESAMPLE_S
    if getattr(env_cfg.curriculum, "lin_vel_cmd_levels", None) is not None:
        say("  curriculum.lin_vel_cmd_levels switched off (it would widen the command range again)")
        env_cfg.curriculum.lin_vel_cmd_levels = None

    # ---- events (faults and near-fall starts) ----
    for name in EVENT_TERMS:
        found = find_terms(env_cfg, name)
        if not found:
            say(f"  event term '{name}': not in this task")
        for where, term in found:
            if name == "push_robot":
                set_param(where, term, "velocity_range", PUSH_VEL)
                if hasattr(term, "interval_range_s"):
                    new_iv = lerp(term.interval_range_s, PUSH_INTERVAL_S, args_cli.hard)
                    say(f"  {where}.interval_range_s: {term.interval_range_s} -> {new_iv}")
                    term.interval_range_s = new_iv
            elif name == "physics_material":
                set_param(where, term, "static_friction_range", FRICTION_STATIC)
                set_param(where, term, "dynamic_friction_range", FRICTION_DYNAMIC)
            elif name == "add_base_mass":
                set_param(where, term, "mass_distribution_params", PAYLOAD_KG)
            elif name == "reset_base":
                set_param(where, term, "pose_range", RESET_POSE)
                set_param(where, term, "velocity_range", RESET_VEL)
            elif name == "motor_strength":
                set_param(where, term, "scale_range", MOTOR_SCALE)
            else:
                say(f"  {where}: left unchanged, params = {getattr(term, 'params', None)}")

    # ---- motor delay (weak motors: see README, the final task's own motor_strength term is kept as it is) ----
    for jname, a_ in env_cfg.scene.robot.actuators.items():
        if hasattr(a_, "max_delay"):
            new_max = int(round(lerp(a_.max_delay, DELAY_MAX_STEPS, args_cli.hard)))
            say(f"  actuator '{jname}' delay steps: {a_.min_delay}-{a_.max_delay} -> 0-{new_max}")
            a_.min_delay, a_.max_delay = 0, new_max

    # ---- rewards ----
    r = env_cfg.rewards
    for nm, w in REWARD_WEIGHTS.items():
        t = getattr(r, nm, None)
        if t is None:
            say(f"  reward '{nm}': not in this task")
        else:
            say(f"  reward '{nm}' weight: {t.weight} -> {w}")
            t.weight = w
    for nm, f in REWARD_SCALE.items():
        t = getattr(r, nm, None)
        if t is not None:
            say(f"  reward '{nm}' weight: {t.weight} -> {t.weight * f}")
            t.weight = t.weight * f
    for nm in REWARD_OFF:
        if getattr(r, nm, None) is not None:
            say(f"  reward '{nm}' (weight {getattr(r, nm).weight}) switched off")
            setattr(r, nm, None)
    fn = getattr(mdp, "is_terminated", None)
    if fn is None:
        from isaaclab.envs.mdp import is_terminated as fn
    r.fall_penalty = RewTerm(func=fn, weight=TERMINATION_PENALTY)
    say(f"  reward 'fall_penalty' added: weight {TERMINATION_PENALTY}")

    # ---- terminations stay as they are (a fall ends the episode); print them for the record ----
    for nm in ("base_contact", "bad_orientation", "time_out"):
        t = getattr(env_cfg.terminations, nm, None)
        say(f"  termination '{nm}': {None if t is None else getattr(t, 'params', 'on')} (unchanged)")

    # ---- learning ----
    alg = agent_cfg.algorithm
    say(f"  algorithm.learning_rate: {alg.learning_rate} -> {args_cli.lr}")
    alg.learning_rate = args_cli.lr
    if hasattr(alg, "schedule"):
        say(f"  algorithm.schedule: {alg.schedule} -> fixed   (the adaptive schedule can raise the rate by itself)")
        alg.schedule = "fixed"
    agent_cfg.save_interval = SAVE_EVERY
    agent_cfg.max_iterations = args_cli.iters
    say(f"  save every {SAVE_EVERY} iterations; extra iterations {args_cli.iters}; envs {env_cfg.scene.num_envs}")
    say("=== end of changes ===")


def set_actor_trainable(runner, flag):
    """freeze / unfreeze the actor (policy network and its action std).  Returns False if it cannot be found."""
    actor = getattr(runner.alg, "actor", None)
    if actor is None:
        actor = getattr(getattr(runner.alg, "policy", None), "actor", None)
    if actor is None:
        return False
    n = 0
    for prm in actor.parameters():
        prm.requires_grad_(flag)
        n += prm.numel()
    say(f"actor {'UNFROZEN' if flag else 'FROZEN'} ({n} weights)")
    return True


def evaluate(env, policy, steps, n_envs):
    """falls = episodes that ended before the time-out.  The main number is falls per robot-minute, because the
    'share of ended episodes' counts a robot that falls and restarts many times more than one that survives."""
    obs = env.get_observations()
    falls = timeouts = 0
    for _ in range(steps):
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, dones, extras = env.step(actions)
            if hasattr(policy, "reset"):
                try:
                    policy.reset(dones)
                except Exception:
                    pass
        to = extras.get("time_outs") if isinstance(extras, dict) else None
        d = dones.bool()
        t = to.bool() if to is not None else torch.zeros_like(d)
        falls += int((d & ~t).sum())
        timeouts += int((d & t).sum())
    n = falls + timeouts
    minutes = n_envs * steps * 0.02 / 60.0
    say(f"EVAL  episodes ended: {n}  falls: {falls}  time-outs (survived): {timeouts}  "
        f"fall share of ended episodes: {100.0 * falls / max(n, 1):.1f} %")
    say(f"EVAL  FALLS PER ROBOT-MINUTE: {falls / minutes:.3f}   (robot-minutes simulated: {minutes:.0f})")
    say("EVAL  compare 'falls per robot-minute' between the walking policy 15998 and the new checkpoint; lower is better.")


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)
    if not args_cli.checkpoint:
        raise SystemExit("give --checkpoint /path/to/model_15998.pt")
    resume_path = retrieve_file_path(args_cli.checkpoint)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed
    agent_cfg.seed = args_cli.seed
    apply_safe_changes(env_cfg, agent_cfg)
    if args_cli.dry:
        say("dry run: nothing was created or trained.")
        return

    env = gym.make(args_cli.task, cfg=env_cfg)
    u = env.unwrapped
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    root = os.path.join(os.path.expanduser("~/unitree_rl_lab/logs/rsl_rl"), agent_cfg.experiment_name)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + "_safe"
    log_dir = None if args_cli.eval else os.path.join(root, stamp)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        say(f"new run folder (the old runs are untouched): {log_dir}")
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    try:
        runner.load(resume_path, load_optimizer=False)           # weights only: fresh optimizer, gentle learning rate
    except TypeError:
        runner.load(resume_path)
        try:
            for pg in runner.alg.optimizer.param_groups:
                pg["lr"] = args_cli.lr
            runner.alg.learning_rate = args_cli.lr
        except Exception as e:                                    # noqa: BLE001
            say(f"could not reset the learning rate ({e}); the checkpoint's value is used")
    say(f"loaded {resume_path}")

    if args_cli.eval:
        evaluate(env, runner.get_inference_policy(device=u.device), args_cli.eval_steps, args_cli.num_envs)
        return
    say(f"training {args_cli.iters} iterations ... (stop with Ctrl+C any time; model_*.pt are saved every {SAVE_EVERY})")
    left = args_cli.iters
    if args_cli.warmup > 0:
        if set_actor_trainable(runner, False):
            say(f"WARM-UP: {args_cli.warmup} iterations, only the critic learns")
            runner.learn(num_learning_iterations=args_cli.warmup, init_at_random_ep_len=True)
            set_actor_trainable(runner, True)
            left = max(args_cli.iters - args_cli.warmup, 1)
        else:
            say("WARM-UP skipped: could not find the actor network in this rsl_rl version (training normally)")
    runner.learn(num_learning_iterations=left, init_at_random_ep_len=True)
    say(f"done. checkpoints are in {log_dir}")


if __name__ == "__main__":
    main()
    simulation_app.close()
