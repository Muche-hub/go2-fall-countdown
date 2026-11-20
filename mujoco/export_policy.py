"""export_policy.py - turn policy 15998 (TorchScript) into plain numpy weights, and CHECK the copy.

Run with the Isaac Lab python (it has torch):
    ~/isaaclab/IsaacLab/isaaclab.sh -p ~/go2_fall_countdown/mujoco/export_policy.py
Writes ~/go2_fall_countdown/mujoco/policy_15998.npz  (W0, b0, W1, b1, ... and the activation name)
"""
import os

import numpy as np
import torch

SRC = os.environ.get("GO2_POLICY_PT", os.path.expanduser("~/unitree_rl_lab/logs/rsl_rl/unitree_go2_final/2026-10-25_10-00-28/exported/policy.pt"))
OUT = os.path.expanduser("~/go2_fall_countdown/mujoco/policy_15998.npz")

p = torch.jit.load(SRC, map_location="cpu").eval()
params = [(n, t.detach().numpy().astype(np.float64)) for n, t in p.named_parameters()]
print("parameters:")
for n, t in params:
    print(f"  {n:40s} {t.shape}")
Ws = [t for n, t in params if n.endswith("weight")]
bs = [t for n, t in params if n.endswith("bias")]
assert len(Ws) == len(bs) and all(W.ndim == 2 for W in Ws), "unexpected layout - send me this output"

ACTS = {"elu": lambda x: np.where(x > 0, x, np.exp(np.minimum(x, 0)) - 1.0),
        "relu": lambda x: np.maximum(x, 0), "tanh": np.tanh,
        "leaky_relu": lambda x: np.where(x > 0, x, 0.01 * x)}


def run(x, act):
    for i, (W, b) in enumerate(zip(Ws, bs)):
        x = x @ W.T + b
        if i < len(Ws) - 1:
            x = ACTS[act](x)
    return x


rng = np.random.default_rng(0)
X = rng.normal(0, 1, (256, Ws[0].shape[1]))
with torch.no_grad():
    Yt = p(torch.tensor(X, dtype=torch.float32)).numpy()
best = min(ACTS, key=lambda a: np.abs(run(X, a) - Yt).max())
err = np.abs(run(X, best) - Yt).max()
print(f"activation: {best}   max difference numpy vs torch: {err:.2e}")
if err > 1e-4:
    raise SystemExit("the numpy copy does NOT match the policy - send me this output")
np.savez(OUT, act=best, n=len(Ws), **{f"W{i}": W for i, W in enumerate(Ws)}, **{f"b{i}": b for i, b in enumerate(bs)})
print(f"saved {OUT}   input {Ws[0].shape[1]} -> output {Ws[-1].shape[0]}")
