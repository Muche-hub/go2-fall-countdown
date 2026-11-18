"""Unitree Go2 - BLIND stair climbing, up AND down, with observation memory (stairs v3).

Policy (actor) = same 6 sensor terms as the stock Go2 task, but with the last 5 steps of each
(history_length = 5). With memory a blind robot can recognise "my front foot just dropped / hit
a step" and adapt. go2_ctrl supports this (history_length is written to deploy.yaml).
Critic = privileged info incl. terrain height map (simulation only, not needed on the robot).

Checked against the Isaac Lab / unitree_rl_lab (isaaclab3.0) source:
- history order: Isaac Lab "term" order (each term's 5 steps, oldest first) == go2_ctrl default
- clip-then-scale order and history back-fill on reset match go2_ctrl
- curriculum runs before reset -> final robot position is used
- Isaac Lab sends robots that solve the top level to a RANDOM level (mean would saturate ~4.5 and
  hide progress) -> here robots on the top level just stay there, so the logged level = real skill
- stairs tiles: 6 steps from 3.0 m (outer edge) inwards, platform in the centre
Fixes vs v1/v2:
- curriculum uses the square "ring" distance max(|dx|,|dy|) = how many stair rings were crossed
  (straight distance was wrong for diagonal walking), and only demotes forward-walking robots
- one command per episode (20 s): no mid-episode turn-around that ruins the distance check
- heading kept out of deploy.yaml (only lin_vel_x/y, ang_vel_z are needed by go2_ctrl)
The original Go2 config and the rough task are NOT modified.
"""

import math

import torch
import warp as wp

import isaaclab.terrains as terrain_gen
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from unitree_rl_lab.tasks.locomotion import mdp
from unitree_rl_lab.tasks.locomotion.robots.go2_rough.rough_env_cfg import RoughEnvCfg

# ----------------------------------------------------------------------------------------------
# settings you may want to change
# ----------------------------------------------------------------------------------------------
STEP_HEIGHT = (0.05, 0.22)      # v4: level 0 -> 5 cm ... level 9 -> ~20-22 cm (17 cm ~ level 7)
HISTORY = 5                     # policy memory: last 5 control steps (0.1 s)
PLAY_DIFFICULTY = (0.5, 1.0)    # v4 play: step = 5 + 17*d cm -> 0.5 = 13.5 cm, 0.7 = 17 cm, 1.0 = 22 cm
PROMOTE_RING = 3.0              # m: crossed all stair rings (outer stair edge is at 3.0 m)
DEMOTE_RING = 1.5               # m: still on the platform / first step
DEMOTE_MIN_VX = 0.3             # only robots told to walk forward >= 0.3 m/s can be demoted


def _t(x):
    """Isaac Lab 3.0 data can be warp arrays -> torch."""
    if isinstance(x, torch.Tensor):
        return x
    try:
        return wp.to_torch(x)
    except Exception:
        return x.torch


def _stairs_columns(tg_cfg, device):
    """Which terrain columns are stairs (same column->type rule as Isaac Lab's curriculum generator)."""
    names = list(tg_cfg.sub_terrains.keys())
    props = torch.tensor([sub.proportion for sub in tg_cfg.sub_terrains.values()], dtype=torch.float64)
    cum = torch.cumsum(props / props.sum(), dim=0)
    is_stairs = []
    for col in range(tg_cfg.num_cols):
        idx = int(torch.nonzero(col / tg_cfg.num_cols + 0.001 < cum)[0, 0])
        is_stairs.append(names[idx].startswith("stairs"))
    return torch.tensor(is_stairs, device=device)


def terrain_levels_stairs(env, env_ids, asset_cfg=SceneEntityCfg("robot")):
    """Stairs curriculum (v3). Returns the mean level of robots on STAIRS tiles only."""
    asset = env.scene[asset_cfg.name]
    terrain = env.scene.terrain
    command = env.command_manager.get_command("base_velocity")
    root = _t(asset.data.root_pos_w)
    d = root[env_ids, :2] - env.scene.env_origins[env_ids, :2]
    ring = torch.max(torch.abs(d), dim=1).values        # square distance = stair rings crossed
    at_top = terrain.terrain_levels[env_ids] >= terrain.max_terrain_level - 1
    move_up = (ring > PROMOTE_RING) & ~at_top          # top robots stay on the hardest stairs
    move_down = (ring < DEMOTE_RING) & (command[env_ids, 0] >= DEMOTE_MIN_VX) & ~move_up
    terrain.update_env_origins(env_ids, move_up, move_down)

    if not hasattr(env, "_stairs_cols"):
        env._stairs_cols = _stairs_columns(terrain.cfg.terrain_generator, terrain.terrain_types.device)
    on_stairs = env._stairs_cols[terrain.terrain_types]
    return torch.mean(terrain.terrain_levels[on_stairs].float())


def stall_penalty(env, command_name="base_velocity", min_cmd=0.3, ratio=0.3, asset_cfg=SceneEntityCfg("robot")):
    """1 when the robot is told to walk (>= min_cmd m/s) but its speed along the command
    is below ratio * command, i.e. it stands still in front of the stairs. Used with a negative weight."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, :2]
    vel = _t(asset.data.root_lin_vel_b)[:, :2]
    cmd_n = torch.linalg.norm(cmd, dim=1)
    along = torch.sum(vel * cmd, dim=1) / cmd_n.clamp(min=1e-6)
    return ((cmd_n >= min_cmd) & (along < ratio * cmd_n)).float()


def roll_penalty(env, asset_cfg=SceneEntityCfg("robot")):
    """v4: squared sideways tilt (gravity y in the body frame). Used with a negative weight.
    Pitch is NOT punished here, because the body must pitch on stairs."""
    asset = env.scene[asset_cfg.name]
    return torch.square(_t(asset.data.projected_gravity_b)[:, 1])


def _stairs(cls, proportion, width):
    return cls(
        proportion=proportion,
        step_height_range=STEP_HEIGHT,
        step_width=width,
        platform_width=3.0,
        border_width=1.0,
        holes=False,
    )


# 20 columns: 4 stairs types x 3 columns (= 60 %), boxes 3, rough 3, flat 2
STAIRS_BLIND_TERRAIN_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 1.0),
    curriculum=True,
    use_cache=False,
    sub_terrains={
        # stairs FIRST (the curriculum metric relies on the "stairs" name prefix, not the order)
        # robot spawns in the tile centre: pyramid = on top -> walks DOWN, inverted = in a pit -> walks UP
        "stairs_down_26": _stairs(terrain_gen.MeshPyramidStairsTerrainCfg, 0.15, 0.26),
        "stairs_down_31": _stairs(terrain_gen.MeshPyramidStairsTerrainCfg, 0.15, 0.31),
        "stairs_up_26": _stairs(terrain_gen.MeshInvertedPyramidStairsTerrainCfg, 0.15, 0.26),
        "stairs_up_31": _stairs(terrain_gen.MeshInvertedPyramidStairsTerrainCfg, 0.15, 0.31),
        "boxes": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.15, grid_width=0.45, grid_height_range=(0.03, 0.10), platform_width=2.0
        ),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.15, noise_range=(0.01, 0.06), noise_step=0.01, border_width=0.25
        ),
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.10),
    },
)


@configclass
class StairsBlindEnvCfg(RoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()  # rough: motor delay, gain/CoM randomisation, critic height map, ...

        # ---------------- policy memory ----------------
        self.observations.policy.history_length = HISTORY

        # ---------------- terrain + curriculum ----------------
        self.scene.terrain.terrain_generator = STAIRS_BLIND_TERRAIN_CFG
        self.scene.terrain.max_init_terrain_level = 5   # v4 (resume): start spread over levels 0-5
        self.curriculum.terrain_levels = CurrTerm(func=terrain_levels_stairs)
        self.curriculum.lin_vel_cmd_levels = None

        # ---------------- commands: turn to a heading, then walk straight; 1 command per episode ----------------
        cmd = self.commands.base_velocity
        cmd.resampling_time_range = (self.episode_length_s, self.episode_length_s)
        cmd.heading_command = True
        cmd.rel_heading_envs = 1.0
        cmd.heading_control_stiffness = 0.5
        cmd.rel_standing_envs = 0.1
        for rng in (cmd.ranges, cmd.limit_ranges):
            rng.lin_vel_x = (-0.3, 0.8)
            rng.lin_vel_y = (-0.15, 0.15)
            rng.ang_vel_z = (-1.0, 1.0)
        cmd.ranges.heading = (-math.pi, math.pi)
        cmd.limit_ranges.heading = None   # limit_ranges is what goes into deploy.yaml

        # ---------------- events: softer pushes on stairs ----------------
        for name in ("default", "physx"):
            ev = getattr(self.events, name, None)
            if ev is not None and getattr(ev, "push_robot", None) is not None:
                ev.push_robot.params["velocity_range"] = {"x": (-0.7, 0.7), "y": (-0.7, 0.7)}  # v4 (was 0.5)

        # ---------------- rewards (stock + rough, re-tuned for stairs) ----------------
        r = self.rewards
        feet = SceneEntityCfg("robot", body_names=".*_foot")
        feet_sensor = SceneEntityCfg("contact_forces", body_names=".*_foot")
        r.base_linear_velocity.weight = -0.5     # stock -2.0 punishes the vertical motion of climbing
        r.flat_orientation_l2.weight = -0.5      # stock -2.5: body must pitch on stairs
        r.joint_pos.weight = -0.4                # stock -0.7: legs need bigger motions on tall steps
        r.feet_clearance = RewTerm(              # swing feet ~13-14 cm above the stance feet
            func=mdp.feet_height_body,
            weight=-2.0,
            params={"command_name": "base_velocity", "asset_cfg": feet, "target_height": -0.17, "tanh_mult": 2.0},
        )
        r.feet_stumble = RewTerm(func=mdp.feet_stumble, weight=-0.5, params={"sensor_cfg": feet_sensor})
        r.undesired_contacts.weight = -1.5       # shins/thighs/head hitting step edges (stock -1.0)
        # v3b: robots learned to STOP in front of ~10 cm steps (safe but useless) -> make standing costly
        r.track_lin_vel_xy.weight = 2.0          # was 1.5
        r.stall = RewTerm(func=stall_penalty, weight=-1.0, params={"min_cmd": 0.3, "ratio": 0.3})
        r.roll = RewTerm(func=roll_penalty, weight=-1.0)   # v4: robot fell SIDEWAYS on 17 cm steps in MuJoCo
        r.feet_impact = RewTerm(                 # hard landings (stepping down): force above 200 N
            func=mdp.contact_forces, weight=-0.002, params={"threshold": 200.0, "sensor_cfg": feet_sensor}
        )


        from .final_upgrades import apply_final_upgrades
        apply_final_upgrades(self)


@configclass
class StairsBlindPlayEnvCfg(StairsBlindEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.terrain.max_init_terrain_level = None
        tg = self.scene.terrain.terrain_generator
        tg.num_rows = 6
        tg.num_cols = 6
        tg.border_width = 5.0
        tg.curriculum = False
        tg.difficulty_range = PLAY_DIFFICULTY
        tg.sub_terrains = {k: v for k, v in tg.sub_terrains.items() if k.startswith("stairs")}
        self.curriculum.terrain_levels = None
        cmd = self.commands.base_velocity
        cmd.ranges.lin_vel_x = (0.4, 0.6)       # play: all robots walk forward 0.4-0.6 m/s
        cmd.ranges.lin_vel_y = (0.0, 0.0)
        cmd.rel_standing_envs = 0.0
        self.observations.policy.enable_corruption = False
        for name in ("default", "physx", "newton"):   # no random pushes while watching
            ev = getattr(self.events, name, None)
            if ev is not None:
                ev.push_robot = None
