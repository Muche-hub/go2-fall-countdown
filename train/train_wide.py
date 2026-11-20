"""train_wide.py - train.py / evaluate_run, unchanged, but able to use the extra signals of the 68-signal cache.

    train:  isaaclab.sh -p train/train_wide.py --model lstm --cache data/full_cache68 --signals all64 --tag wide/all64_s0 ...
    score:  isaaclab.sh -p train/train_wide.py score results/wide/all64_s0 data/mujoco_cache68 mujoco_labels mujoco

Only ADDS names to train/data.py's tables in memory (nothing is written to data.py), so every old model behaves
exactly as before. New groups for --signals: torque, foot, action, cmd, linvel, height, plus short names:
   s33 = gyro,acc,grav,jpos,jvel     s45 = s33 + torque     s49 = s45 + foot
   all64 = s49 + action + cmd        oracle68 = all64 + linvel + height
   all64-torque, all64-foot, all64-action, all64-cmd = all64 without that group
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data  # noqa: E402

# training noise (uniform +- level, physical units; x --noise) and per-episode bias for the new groups (our choice):
#   torque: motor-current based estimates are rough -> 1 N m;  foot contact, action, command: exact signals -> 0
#   body velocity / height (oracle only): small estimation error
data.NOISE.update({"torque": 1.0, "foot_contact": 0.0, "action": 0.0, "cmd": 0.0, "base_lin_vel": 0.1, "base_height": 0.01})
data.BIAS.update({"torque": 0.5, "foot_contact": 0.0, "action": 0.0, "cmd": 0.0, "base_lin_vel": 0.05, "base_height": 0.02})
data.SIGNAL_GROUPS.update({"torque": "torque_", "foot": "foot_contact_", "action": "action_", "cmd": "cmd_",
                           "linvel": "base_lin_vel_", "height": "base_height_"})
S33 = ["gyro", "acc", "grav", "jpos", "jvel"]
ALL64 = S33 + ["torque", "foot", "action", "cmd"]
SETS = {"s33": S33, "s45": S33 + ["torque"], "s49": S33 + ["torque", "foot"], "all64": ALL64,
        "oracle68": ALL64 + ["linvel", "height"]}
for g in ("torque", "foot", "action", "cmd"):
    SETS[f"all64-{g}"] = [x for x in ALL64 if x != g]


def expand(argv):
    if "--signals" in argv:
        i = argv.index("--signals") + 1
        if argv[i] in SETS:
            argv[i] = ",".join(SETS[argv[i]])
    return argv


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "score":
        run, cache, labels, tag = sys.argv[2:6]
        from evaluate import evaluate_run
        evaluate_run(run, cache, "test", "cuda", None, tag=tag, labels=labels)
        print(f"scored {run} on {cache} -> metrics_{tag}.json")
    else:
        sys.argv = expand(sys.argv)
        import train
        train.main()
