"""export_safe_policy.py (v2) - turn a training CHECKPOINT (model_XXXX.pt) into plain numpy weights, and CHECK the copy.

NEW FILE (export_policy.py is not touched: it writes policy_15998.npz, this one writes policy_safe.npz).
v2 reads the rsl_rl checkpoint directly, so you do NOT need play.py or exported/policy.pt.

Run with the Isaac Lab python (it has torch):
    ~/isaaclab/IsaacLab/isaaclab.sh -p ~/go2_fall_countdown/mujoco/export_safe_policy.py \
        --ckpt ~/unitree_rl_lab/logs/rsl_rl/unitree_go2_final/<run>_safe/model_19997.pt \
        --check_walk ~/unitree_rl_lab/logs/rsl_rl/unitree_go2_final/2026-10-25_10-00-28/model_15998.pt

--check_walk converts the WALKING checkpoint with the same code and compares it with your existing policy_15998.npz.
If they are identical, the converter is right (and then the safe policy is converted right too).

Writes mujoco/policy_safe.npz (or --out).
"""
import argparse
import os
import re

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True, help="model_XXXX.pt of the safe policy")
ap.add_argument("--check_walk", default=None, help="model_15998.pt: converted and compared with policy_15998.npz")
ap.add_argument("--out", default=os.path.join(HERE, "policy_safe.npz"))
args = ap.parse_args()


def actor_layers(path):
    """-> list of (W, b) of the actor MLP, in order, as float64."""
    ck = torch.load(os.path.expanduser(path), map_location="cpu", weights_only=False)
    sd = None
    for key in ("actor_state_dict", "model_state_dict", "actor"):
        if isinstance(ck, dict) and key in ck and isinstance(ck[key], dict):
            sd = ck[key]
            break
    if sd is None:
        raise SystemExit(f"no actor weights found in {path}; keys: {list(ck)[:10] if isinstance(ck, dict) else type(ck)}")
    layers = {}
    for k, v in sd.items():
        m = re.search(r"(?:^|\.)(\d+)\.(weight|bias)$", k)
        if m and "critic" not in k and "normalizer" not in k:
            layers.setdefault(int(m.group(1)), {})[m.group(2)] = v.detach().cpu().numpy().astype(np.float64)
    out = [(layers[i]["weight"], layers[i]["bias"]) for i in sorted(layers) if "weight" in layers[i] and layers[i]["weight"].ndim == 2]
    if not out:
        raise SystemExit(f"could not find the MLP layers; keys: {list(sd)[:20]}")
    return out


L = actor_layers(args.ckpt)
print("layers:", [W.shape for W, b in L])

if args.check_walk:
    walk_npz = os.path.join(HERE, "policy_15998.npz")
    if not os.path.exists(walk_npz):
        print(f"(skip walking check: {walk_npz} not found)")
    else:
        Lw = actor_layers(args.check_walk)
        z = np.load(walk_npz)
        n = int(z["n"])
        diff = max(max(np.abs(Lw[i][0] - z[f"W{i}"]).max(), np.abs(Lw[i][1] - z[f"b{i}"]).max()) for i in range(n)) if len(Lw) == n else float("inf")
        print(f"walking checkpoint vs policy_15998.npz: max weight difference {diff:.2e}")
        if diff > 1e-5:
            raise SystemExit("the converter does NOT reproduce policy_15998.npz - send me this output, do not use the result")
        print("converter check: OK (identical to the policy you already use in MuJoCo)")
        if (L[0][0].shape[1], L[-1][0].shape[0]) != (z["W0"].shape[1], z[f"W{n - 1}"].shape[0]):
            raise SystemExit("safe policy input/output size differs from the walking policy: cannot swap")
        print(f"same input/output size as the walking policy ({z['W0'].shape[1]} -> {z[f'W{n - 1}'].shape[0]}): OK")

np.savez(args.out, act="elu", n=len(L), **{f"W{i}": W for i, (W, b) in enumerate(L)}, **{f"b{i}": b for i, (W, b) in enumerate(L)})
print(f"saved {args.out}   input {L[0][0].shape[1]} -> output {L[-1][0].shape[0]}   (activation elu, as in the printout of your actor)")
