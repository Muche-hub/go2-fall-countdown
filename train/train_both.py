"""train_both.py - train.py / evaluate_run, unchanged, plus two small additions for item 11 (in memory only):

  * filters 'sim:isaac', 'sim:mujoco', 'reason:contact' (sinking falls + all non-falls), 'reason:tilt' (tipping falls + all non-falls)
  * MJ_FRAC=0.25  -> keep only 25 % of the MuJoCo TRAINING episodes (the others are not used at all)
    ONLY_SIM=mujoco -> train and validate on MuJoCo episodes only (the reverse direction)

    train:  [MJ_FRAC=0.25] isaaclab.sh -p train/train_both.py --model lstm --cache data/both_cache --tag both/... ...
    score:  isaaclab.sh -p train/train_both.py score <run> <cache> <split> <tag> [only]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data  # noqa: E402

_match = data.match


def match(m, spec):
    kind, val = spec.split(":", 1)
    if kind == "sim":
        return m.get("sim", "isaac") == val
    if kind == "reason":            # only this fall type, PLUS every episode without a fall (so AUROC and
        r = m.get("reason", "")     # false-alarm numbers stay defined): sinking falls vs all non-falls
        return r == val or (r == "" and int(float(m["fell"])) == 0)
    return _match(m, spec)


data.match = match
_init = data.Cache.__init__


def init(self, *a, **k):
    _init(self, *a, **k)
    frac = float(os.environ.get("MJ_FRAC", "1"))
    only = os.environ.get("ONLY_SIM", "")
    n = 0
    for m in self.meta:
        if m.get("sim") is None:
            continue
        if only and m["sim"] != only and m["split"] in ("train", "val"):
            m["split"] = "unused"; n += 1
        elif m["sim"] == "mujoco" and m["split"] == "train" and float(m["mj_rank"]) >= frac:
            m["split"] = "unused"; n += 1
    if n:
        print(f"train_both: {n} episodes set aside (MJ_FRAC={frac:g}, ONLY_SIM={only or '-'})")


data.Cache.__init__ = init

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "score":
        run, cache, split, tag = sys.argv[2:6]
        only = sys.argv[6] if len(sys.argv) > 6 else None
        from evaluate import evaluate_run
        evaluate_run(run, cache, split, "cuda", None, tag=tag, labels="full_labels", only=only)
        print(f"scored {run}: {split} {only or ''} -> metrics_{tag}.json")
    else:
        import train
        train.main()
