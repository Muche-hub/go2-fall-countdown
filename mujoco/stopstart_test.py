"""stopstart_test.py - drive policy 15998 in MuJoCo like in the lab (walk, stop, turn) and score the fall monitor."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from go2_mj import Go2Sim
from np_predictor import NumpyLSTM

DT, T = 0.02, 60.0
SEEDS = [0, 1, 2]

def steady(t):
    return 0.4, 0.0, 0.0
def lab_like(t):
    c = t % 4.5
    if c < 2.5: return 0.5, 0.0, 0.0
    if c < 3.0: return 0.0, 0.0, 0.0
    return 0.0, 0.0, -0.6
def stop_start(t):
    return (0.5, 0.0, 0.0) if t % 4.5 < 2.5 else (0.0, 0.0, 0.0)
def turn_only(t):
    return (0.0, 0.0, -0.6) if t % 4.0 < 2.0 else (0.0, 0.0, 0.0)
SCEN = {"steady forward 0.4 m/s": steady, "lab-like: walk-stop-turn": lab_like,
        "walk-stop (no turn)": stop_start, "turn on the spot only": turn_only}

class DrivenSim(Go2Sim):
    def command(self):
        return np.array(self.cmd_now, dtype=float)

def run(fn, seed):
    sim = DrivenSim(seed=seed, terrain="flat")
    sim.reset(cmd=(0.0, 0.0)); sim.cmd_now = (0.0, 0.0, 0.0)
    for _ in range(100):
        sim.step()
    X, fell = [], False
    for k in range(int(T / DT)):
        sim.cmd_now = fn(k * DT)
        sim.step()
        s = sim.sensors()
        X.append(np.concatenate([s["gyro"], s["acc"], s["proj_grav"], s["joint_pos"]]))
        if s["base_height"] < sim.ground0 + 0.15: fell = True
    return np.array(X), fell

pred = NumpyLSTM(os.path.join(HERE, "predictors", "lstm21.npz"))
print(f"monitor lstm21, CAUTION line {pred.caution_thr:.3f}, IMMINENT line {pred.imminent_thr:.3f}\n")
for name, fn in SCEN.items():
    on_c = on_i = 0; secs = 0.0; pieces = pc = pi = 0; t_on = 0.0; falls = 0; F = []
    for sd in SEEDS:
        X, fell = run(fn, sd); falls += fell
        C = pred.chance_episode(X); al = pred.alarms(C)
        v = ~np.isnan(C[:, 0]); secs += v.sum() * DT
        ca, im = al["caution"].astype(int), al["imminent"].astype(int)
        on_c += int((np.diff(np.r_[0, ca]) == 1).sum()); on_i += int((np.diff(np.r_[0, im]) == 1).sum())
        t_on += ca[v].sum() * DT; F.append(C[v, -1])
        v0 = int(np.argmax(v))
        for k in range((len(X) - v0) // 1000):
            s = v0 + k * 1000; pieces += 1; pc += int(ca[s:s+1000].any()); pi += int(im[s:s+1000].any())
    F = np.concatenate(F)
    print(f"{name:26s} {secs/60:4.1f} min | CAUTION alarms {on_c:3d} ({on_c/secs*3600:5.0f}/h), on {100*t_on/secs:4.1f}% of time, "
          f"20 s pieces with CAUTION {pc}/{pieces} | IMMINENT {on_i} | chance median {np.median(F):.2f}, 90th {np.percentile(F,90):.2f} | falls {falls}")
