"""go2_mj.py - Go2 + walking policy 15998 in MuJoCo, built to match our Isaac Lab setup.

Matches Isaac (env.yaml / deploy.yaml / record_countdown.py):
  * physics 0.005 s, policy every 4 physics steps (50 Hz)
  * policy input 225 = 6 terms x 5-step history (oldest -> newest per term), with the same observation
    noise the policy saw while we recorded (enable_corruption = True), noise added BEFORE scaling
  * action: joint target = default + 0.25 * action (Isaac joint order)
  * motor = Unitree actuator: PD (kp 25, kd 0.5) on a DELAYED target, then the torque-speed limit
    (Y1 20.2 / Y2 23.4 N m, knee X1 13.5 rad/s, no-load X2 30 rad/s)
  * heading control: yaw rate command = 0.5 * heading error, clipped to +-1 rad/s
  * every joint is found BY NAME, so the three different joint orders (Isaac, MuJoCo, SDK) cannot get mixed
Sensors are returned in the units and Isaac joint order that the fall predictor expects.
"""
import os

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCENE = os.path.expanduser("~/unitree_mujoco/unitree_robots/go2/scene.xml")
POLICY = os.path.join(HERE, "policy_15998.npz")

ISAAC_JOINTS = ["FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint",
                "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint",
                "FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint"]
DEFAULT = np.array([0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5])
PHYS_DT, DECIM = 0.005, 4
DT = PHYS_DT * DECIM
ACTION_SCALE = 0.25
KP, KD = 25.0, 0.5
Y1, Y2, X1, X2 = 20.2, 23.4, 13.5, 30.0
MAX_LAG = 26                                    # physics steps (130 ms), as in the recorder
OBS_NOISE = {"ang_vel": 0.2, "grav": 0.05, "jpos": 0.01, "jvel": 1.5}   # uniform +-, raw units
OBS_SCALE = {"ang_vel": 0.2, "jvel": 0.05}
HIST = 5
FALL_DEG = 46.0


class Policy:
    def __init__(self, path=POLICY):
        z = np.load(path)
        self.W = [z[f"W{i}"] for i in range(int(z["n"]))]
        self.b = [z[f"b{i}"] for i in range(int(z["n"]))]
        self.act = str(z["act"])

    def __call__(self, x):
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = W @ x + b
            if i < len(self.W) - 1:
                x = np.where(x > 0, x, np.exp(np.minimum(x, 0)) - 1.0) if self.act == "elu" else np.maximum(x, 0)
        return x


# ---------------- terrains (same shapes as the Isaac recorder: record_countdown.py make()) ----------------
TERRAINS = ("flat", "rough", "slope_up", "slope_down", "stairs_up", "stairs_down", "unitree")
SLOPE, STEP_H, STEP_W = 0.25, 0.08, 0.31          # Isaac: --slope 0.25 (about 14 deg), --step 0.08, step width 0.31
STAIR_PLATFORM, SLOPE_PLATFORM = 3.0, 2.0          # Isaac platform widths [m]
N_STEPS, OUTER = 37, 13.0                          # stairs fill the whole 26 m tile like Isaac (37 x 0.31 m = 11.5 m)
HF_HALF, HF_RES = 13.0, 0.1                        # height field: 26 m tile (Isaac --tile 26), 0.1 m cells (Isaac)


def _box(spec, name, cx, cy, hx, hy, top):
    spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, hy, top / 2.0],
                            pos=[cx, cy, top / 2.0], rgba=[0.55, 0.55, 0.6, 1.0])


def build_model(scene, terrain, terrain_seed=0, look="plain"):
    """Returns (model, ground height under the start point). Our terrain geoms are named 'terr*'; every other
    non-plane world geom from Unitree's scene (bumps + 15 cm staircase) is switched off afterwards."""
    assert terrain in TERRAINS, f"terrain must be one of {TERRAINS}"
    spec = mujoco.MjSpec.from_file(scene)
    ground0, hdata = 0.0, None
    a0 = STAIR_PLATFORM / 2.0
    if terrain == "stairs_down":                   # pyramid: start on the top platform, walk DOWN
        for i in range(1, N_STEPS + 1):
            b = a0 + (N_STEPS - i) * STEP_W
            _box(spec, f"terr_s{i}", 0.0, 0.0, b, b, i * STEP_H)
        ground0 = N_STEPS * STEP_H
    elif terrain == "stairs_up":                   # inverted pyramid: start in the pit, walk UP
        for i in range(1, N_STEPS + 1):
            a = a0 + (i - 1) * STEP_W
            w, c, top = (OUTER - a) / 2.0, (OUTER + a) / 2.0, i * STEP_H
            _box(spec, f"terr_s{i}_px", +c, 0.0, w, OUTER, top)
            _box(spec, f"terr_s{i}_nx", -c, 0.0, w, OUTER, top)
            _box(spec, f"terr_s{i}_py", 0.0, +c, a, w, top)
            _box(spec, f"terr_s{i}_ny", 0.0, -c, a, w, top)
    elif terrain in ("slope_up", "slope_down", "rough"):
        n = int(round(2 * HF_HALF / HF_RES)) + 1
        x = np.linspace(-HF_HALF, HF_HALF, n)
        X, Y = np.meshgrid(x, x)
        r = np.maximum(np.abs(X), np.abs(Y))
        run = np.clip(r - SLOPE_PLATFORM / 2.0, 0.0, HF_HALF - 0.25 - SLOPE_PLATFORM / 2.0)
        if terrain == "slope_up":
            H = SLOPE * run
        elif terrain == "slope_down":
            H = SLOPE * (run.max() - run)
        else:                                      # Isaac HfRandomUniform: 0.01-0.06 m in 0.01 m steps
            H = np.random.default_rng(terrain_seed).integers(1, 7, size=X.shape) * 0.01
        lo, hi = float(H.min()), float(H.max())
        hdata = ((H - lo) / (hi - lo)).astype(np.float32)
        hf = spec.add_hfield(name="terr_hf", size=[HF_HALF, HF_HALF, hi - lo, 0.1], nrow=n, ncol=n)
        hf.userdata = hdata.ravel().tolist()        # MuJoCo needs the heights at compile time (or a file)
        geom = spec.worldbody.add_geom(name="terr_hfgeom", type=mujoco.mjtGeom.mjGEOM_HFIELD,
                                       pos=[0.0, 0.0, lo], rgba=[0.5, 0.55, 0.5, 1.0])
        geom.hfieldname = "terr_hf"
        ground0 = float(H[n // 2, n // 2])
    if look == "real":
        try:
            _dress(spec, terrain)
        except Exception as ex:                          # the look is optional: fall back to the plain one
            print(f"note: real-world look not available ({type(ex).__name__}: {ex}); using the plain look")
            look = "plain"
    m = spec.compile()
    if look == "real":
        m.vis.quality.shadowsize = 8192
        m.vis.headlight.ambient[:] = [0.32, 0.32, 0.34]
        m.vis.headlight.diffuse[:] = [0.35, 0.35, 0.35]
        m.vis.headlight.specular[:] = [0.05, 0.05, 0.05]
    if hdata is not None:
        m.hfield_data[:] = hdata.ravel()
    if terrain != "unitree":
        for gi in np.where(m.geom_bodyid == 0)[0]:
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(gi)) or ""
            if m.geom_type[gi] != mujoco.mjtGeom.mjGEOM_PLANE and not nm.startswith("terr"):
                m.geom_contype[gi] = 0
                m.geom_conaffinity[gi] = 0
                m.geom_rgba[gi, 3] = 0.0
                m.geom_group[gi] = 3                 # hidden group (also skipped by our ground-height rays)
    return m, ground0


# ---------------- "real-world" look for videos only (visual: textures, sky, light; physics unchanged) ----------------
TEX_DIR = os.path.join(HERE, "textures")


def _value_noise(n, cells, rng):
    """smooth random field in [0, 1] (bilinear value noise), n x n pixels, `cells` random values per side."""
    g = rng.random((cells + 1, cells + 1))
    x = np.linspace(0, cells, n, endpoint=False)
    i = x.astype(int); f = x - i
    f = f * f * (3 - 2 * f)
    a = g[i][:, i] * (1 - f)[None, :] + g[i][:, i + 1] * f[None, :]
    b = g[i + 1][:, i] * (1 - f)[None, :] + g[i + 1][:, i + 1] * f[None, :]
    return a * (1 - f)[:, None] + b * f[:, None]


def make_textures(n=512):
    """writes tileable-enough PNG textures: concrete paving, concrete steps, dirt/gravel, grass."""
    import matplotlib.image as mpimg
    os.makedirs(TEX_DIR, exist_ok=True)
    rng = np.random.default_rng(3)
    fbm = lambda: sum(_value_noise(n, c, rng) * w for c, w in ((4, 0.5), (16, 0.3), (64, 0.2)))
    speck = lambda: rng.random((n, n))

    def save(name, base, var, extra=None):
        v = fbm()[..., None]
        img = np.clip(np.asarray(base)[None, None, :] + (v - 0.5) * np.asarray(var)[None, None, :]
                      + (speck()[..., None] - 0.5) * 0.04, 0, 1)
        if extra is not None:
            img = extra(img)
        mpimg.imsave(os.path.join(TEX_DIR, f"{name}.png"), (np.clip(img, 0, 1) * 255).astype(np.uint8))

    def joints(img):                                    # paving slabs: darker grout every 128 px
        img = img.copy(); k = np.arange(n)
        line = ((k % 128) < 3)
        img[line, :, :] *= 0.72; img[:, line, :] *= 0.72
        return img

    def pebbles(img):
        img = img.copy(); m = speck() > 0.985
        img[m] = img[m] * 0.55 + 0.15
        return img

    def blades(img):
        img = img.copy(); m = speck() > 0.93
        img[m] = img[m] * np.array([0.7, 0.85, 0.6])
        return img

    save("paving", [0.60, 0.60, 0.58], [0.18, 0.18, 0.17], joints)
    save("steps", [0.70, 0.69, 0.66], [0.12, 0.12, 0.11])
    save("dirt", [0.46, 0.39, 0.31], [0.30, 0.26, 0.22], pebbles)
    save("grass", [0.32, 0.44, 0.22], [0.16, 0.20, 0.12], blades)


def _dress(spec, terrain):
    if not os.path.exists(os.path.join(TEX_DIR, "grass.png")):
        make_textures()
    T = mujoco.mjtTexture
    for name, rep in (("paving", 0.5), ("steps", 1.5), ("dirt", 0.6), ("grass", 0.5)):
        spec.add_texture(name=f"real_{name}", type=T.mjTEXTURE_2D, file=os.path.join(TEX_DIR, f"{name}.png"))
        mat = spec.add_material(name=f"real_{name}", texrepeat=[rep, rep], texuniform=True, reflectance=0.0)
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"real_{name}"
    ground = {"flat": "paving", "rough": "dirt", "slope_up": "grass", "slope_down": "grass",
              "stairs_up": "paving", "stairs_down": "paving"}.get(terrain, "paving")
    for gm in (spec.worldbody.geoms if hasattr(spec.worldbody, "geoms") else spec.geoms):
        nm = gm.name or ""
        if gm.type == mujoco.mjtGeom.mjGEOM_PLANE:
            gm.material = f"real_{ground}"; gm.rgba = [1, 1, 1, 1]
        elif nm.startswith("terr_hf"):
            gm.material = f"real_{ground}"; gm.rgba = [1, 1, 1, 1]
        elif nm.startswith("terr_s"):
            k = int(nm.split("_")[1][1:])
            shade = 0.93 + 0.07 * (k % 2)                # alternate step shade a little, like real stair nosing
            gm.material = "real_steps"; gm.rgba = [shade, shade, shade, 1]
    for tx in spec.textures:                            # light daytime sky instead of the dark gradient
        if tx.type == T.mjTEXTURE_SKYBOX:
            tx.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
            tx.rgb1 = [0.55, 0.72, 0.92]; tx.rgb2 = [0.95, 0.96, 0.98]
    base = spec.body("base_link") if hasattr(spec, "body") else spec.find_body("base_link")   # a "sun" following the robot
    lt = base.add_light(name="sun", pos=[1.5, 1.0, 5.0], dir=[-0.3, -0.2, -1.0], castshadow=True,
                        diffuse=[0.75, 0.72, 0.66], specular=[0.15, 0.15, 0.15])
    lt.mode = mujoco.mjtCamLight.mjCAMLIGHT_TRACK
    try:
        lt.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    except Exception:
        lt.directional = True


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Go2Sim:
    def __init__(self, seed=0, scene=SCENE, isaac_joint_params=True, obs_noise=True,
                 cone="elliptic", impratio=100.0, integrator="implicitfast", substeps=1,
                 motor_dt=PHYS_DT, contact_tc=None, lag_range=(0, 0), terrain="flat", terrain_seed=0, look="plain"):
        """Contact / integrator settings: chosen from HEALTHY walking only (compare_physics.py), before any
        faults or predictor scoring. substeps: MuJoCo steps per 5 ms motor update (torque held constant).
        terrain: Unitree's scene.xml has two 8 cm bumps (x = 1.2, 1.6 m) and a 15 cm staircase (x = 2.1-3.7 m)
        right in front of the start point. They are always switched off (no contact, invisible); the Unitree file
        itself is not changed. Our own terrain (same shapes as the Isaac recorder) is added instead:
        flat, rough, slope_up, slope_down, stairs_up, stairs_down. terrain="unitree" keeps Unitree's obstacles."""
        self.m, self.ground0 = build_model(scene, terrain, terrain_seed, look=look)   # look: visual only
        self.terrain = terrain
        self.substeps = int(substeps)
        self.motor_dt = float(motor_dt)                       # how often the motor model (PD + limits) updates
        self.decim = int(round(DT / self.motor_dt))          # motor updates per 20 ms policy step
        self.m.opt.timestep = self.motor_dt / self.substeps
        self.lag_range = lag_range                            # motor delay in Isaac physics steps (5 ms each)
        if contact_tc is not None:                            # stiffer ground contact (MuJoCo default time constant 0.02 s)
            self.m.geom_solref[:, 0] = float(contact_tc)
        if cone is not None:
            self.m.opt.cone = {"pyramidal": mujoco.mjtCone.mjCONE_PYRAMIDAL, "elliptic": mujoco.mjtCone.mjCONE_ELLIPTIC}[cone]
        if impratio is not None:
            self.m.opt.impratio = float(impratio)
        if integrator is not None:
            self.m.opt.integrator = {"euler": mujoco.mjtIntegrator.mjINT_EULER,
                                     "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
                                     "rk4": mujoco.mjtIntegrator.mjINT_RK4}[integrator]
        self.settings = dict(cone=cone, impratio=impratio, integrator=integrator, substeps=substeps,
                             isaac_joint_params=isaac_joint_params, motor_dt=motor_dt, contact_tc=contact_tc,
                             lag_range=lag_range, terrain=terrain)
        self.d = mujoco.MjData(self.m)
        m = self.m
        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ISAAC_JOINTS]
        assert min(jid) >= 0, "joint names not found in the MuJoCo model"
        self.qadr = np.array([m.jnt_qposadr[j] for j in jid])
        self.vadr = np.array([m.jnt_dofadr[j] for j in jid])
        self.aid = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n.replace("_joint", "")) for n in ISAAC_JOINTS])
        assert min(self.aid) >= 0, "actuator names not found"
        if isaac_joint_params:                      # Isaac: no joint damping / armature, (almost) no joint friction
            m.dof_damping[self.vadr] = 0.0
            m.dof_armature[self.vadr] = 0.0
            m.dof_frictionloss[self.vadr] = 0.0
        self.base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self.feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{l}_foot") for l in ("FL", "FR", "RL", "RR")]
        calves = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{l}_calf") for l in ("FL", "FR", "RL", "RR")]
        self.foot_geom_of = []                                # per leg: sphere geoms on the calf or foot body
        for fb, cb in zip(self.feet, calves):
            self.foot_geom_of.append({int(g) for g in np.where((np.isin(m.geom_bodyid, [fb, cb])) &
                                                               (m.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE))[0]})
        self.base_geoms = set(np.where(m.geom_bodyid == self.base)[0].tolist())
        self.world_geoms = set(np.where(m.geom_bodyid == 0)[0].tolist())
        self.foot_geoms = set(np.where(np.isin(m.geom_bodyid, self.feet))[0].tolist())
        sadr = lambda n: (m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, n)])
        self.s_acc, self.s_gyro = sadr("imu_acc"), sadr("imu_gyro")
        self.mass0 = m.body_mass.copy(); self.ipos0 = m.body_ipos.copy(); self.fric0 = m.geom_friction.copy()
        self.policy = Policy()
        self.rng = np.random.default_rng(seed)
        self.obs_noise = obs_noise
        self.reset()

    # ---------------- state ----------------
    def reset(self, z=None, yaw=0.0, cmd=(0.4, 0.0), heading=None, mu=1.0, extra_kg=0.0, motor=None, lag=0):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        m.body_mass[:] = self.mass0; m.body_ipos[:] = self.ipos0; m.geom_friction[:] = self.fric0
        self.set_friction(mu)
        self.set_payload(extra_kg, 0.0, 0.0)
        # the robot's pose is set LAST, so nothing afterwards can overwrite it
        d.qpos[0:3] = [0.0, 0.0, self.ground0 + 0.4 if z is None else z]
        d.qpos[3:7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        d.qpos[self.qadr] = DEFAULT
        d.qvel[self.vadr] = self.rng.uniform(-1.0, 1.0, 12) * 0.0      # Isaac scales default vel 0 -> 0
        self.Y1 = np.full(12, Y1) * (1.0 if motor is None else motor)
        self.Y2 = np.full(12, Y2) * (1.0 if motor is None else motor)
        if lag is None or lag == 0:
            lag = int(self.rng.integers(self.lag_range[0], self.lag_range[1] + 1))
        self.set_lag(lag)
        self.target_buf = [DEFAULT.copy() for _ in range(int(MAX_LAG * PHYS_DT / self.motor_dt) + 2)]
        self.cmd_xy = np.array(cmd, dtype=float)
        self.heading = yaw if heading is None else heading
        self.last_action = np.zeros(12)
        self.hist = None
        self.target = DEFAULT.copy()
        self.push_world = np.zeros(3)
        self.k = 0
        mujoco.mj_forward(m, d)

    def set_lag(self, lag_phys_steps):
        """motor delay given in Isaac physics steps (5 ms), stored in motor-model steps"""
        self.lag_phys = int(lag_phys_steps)
        self.lag = int(round(self.lag_phys * PHYS_DT / self.motor_dt))

    def set_friction(self, mu):
        """MuJoCo uses the LARGER friction of the two touching surfaces, so every geom (ground and robot)
        gets the same sliding friction; otherwise a slippery floor would not make the feet slip."""
        self.m.geom_friction[:, 0] = mu

    def set_payload(self, kg, ox, oy):
        """extra mass on the trunk, with its centre of mass moved (same rule as the Isaac recorder)."""
        m0 = self.mass0[self.base]
        self.m.body_mass[self.base] = m0 + kg
        r = kg / (m0 + kg) if kg > 0 else 0.0
        self.m.body_ipos[self.base] = self.ipos0[self.base] + r * np.array([ox, oy, 0.05])
        # NOTE: no mj_setConst here - it resets the robot to the model's zero pose (that was the collapse bug);
        # MuJoCo uses body_mass / body_ipos directly in every step, so nothing else is needed

    # ---------------- measurements ----------------
    def R(self):
        Rm = np.zeros(9); mujoco.mju_quat2Mat(Rm, self.d.qpos[3:7]); return Rm.reshape(3, 3)

    def yaw(self):
        w, x, y, z = self.d.qpos[3:7]
        return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def sensors(self):
        d = self.d
        R = self.R()
        proj_grav = R.T @ np.array([0.0, 0.0, -1.0])
        return {"gyro": d.qvel[3:6].copy(),                                # free joint: body-frame angular velocity
                "acc": d.sensordata[self.s_acc:self.s_acc + 3].copy(),     # specific force, +9.81 on z standing still
                "proj_grav": proj_grav,
                "joint_pos": d.qpos[self.qadr].copy(),
                "joint_vel": d.qvel[self.vadr].copy(),
                "base_lin_vel": R.T @ d.qvel[0:3],
                "base_height": float(d.qpos[2]),
                "pos_xy": d.qpos[0:2].copy()}

    def contacts(self):
        base_hit, feet = False, np.zeros(4)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in self.base_geoms and g2 in self.world_geoms) or (g2 in self.base_geoms and g1 in self.world_geoms):
                base_hit = True
            for j, fg in enumerate(self.foot_geom_of):
                if (g1 in fg and g2 in self.world_geoms) or (g2 in fg and g1 in self.world_geoms):
                    feet[j] = 1.0
        return base_hit, feet

    def tilt_deg(self):
        g = self.R().T @ np.array([0.0, 0.0, -1.0])
        return np.degrees(np.arctan2(g[1], -g[2])), np.degrees(np.arctan2(g[0], -g[2]))

    # ---------------- policy ----------------
    def command(self):
        wz = float(np.clip(0.5 * wrap(self.heading - self.yaw()), -1.0, 1.0))
        return np.array([self.cmd_xy[0], self.cmd_xy[1], wz])

    def observe(self):
        s = self.sensors()
        n = (lambda k, size: self.rng.uniform(-OBS_NOISE[k], OBS_NOISE[k], size)) if self.obs_noise else (lambda k, size: 0.0)
        terms = [(s["gyro"] + n("ang_vel", 3)) * OBS_SCALE["ang_vel"],
                 s["proj_grav"] + n("grav", 3),
                 self.command(),
                 (s["joint_pos"] - DEFAULT) + n("jpos", 12),
                 (s["joint_vel"] + n("jvel", 12)) * OBS_SCALE["jvel"],
                 self.last_action.copy()]
        if self.hist is None:                      # Isaac fills the whole history with the first observation
            self.hist = [[t.copy() for _ in range(HIST)] for t in terms]
        else:
            for h, t in zip(self.hist, terms):
                h.pop(0); h.append(t)
        return np.clip(np.concatenate([np.concatenate(h) for h in self.hist]), -100, 100)

    # ---------------- motor model ----------------
    def torques(self):
        q, qd = self.d.qpos[self.qadr], self.d.qvel[self.vadr]
        tgt = self.target_buf[-1 - self.lag]                 # delayed command, as in Isaac's DelayedPDActuator
        tau = KP * (tgt - q) - KD * qd
        same = qd * tau > 0
        lim = np.where(same, self.Y1, self.Y2)
        aqd = np.abs(qd)
        knee = np.clip((X2 - aqd) / (X2 - X1), 0.0, 1.0)    # straight line from the knee X1 to zero at X2
        lim = np.where(aqd < X1, lim, lim * knee)
        return np.clip(tau, -lim, lim)

    # ---------------- one control step (20 ms) ----------------
    def step(self, push_body=None):
        """push_body: (3,) force on the trunk in the BODY frame [N], held for this control step."""
        obs = self.observe()
        action = np.clip(self.policy(obs), -100, 100)
        self.last_action = action
        self.target = DEFAULT + ACTION_SCALE * action
        for _ in range(self.decim):
            self.target_buf.pop(0); self.target_buf.append(self.target.copy())
            tau = self.torques()
            self.d.ctrl[self.aid] = tau
            self.d.xfrc_applied[self.base, :] = 0.0
            if push_body is not None:
                self.d.xfrc_applied[self.base, 0:3] = self.R() @ np.asarray(push_body, float)
            for _ in range(self.substeps):
                mujoco.mj_step(self.m, self.d)
        self.k += 1
        self.applied = tau
        return action
