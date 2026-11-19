"""mismatch.py - train/test noise mismatch table (locked test set).

    python train/mismatch.py

For each model type, AUROC (fall within 1 s and 3 s), mean +- SD over 5 seeds, for all four combinations:
    trained clean  / tested clean      trained clean  / tested with noise x1
    trained noisy  / tested clean      trained noisy  / tested with noise x1
The noisy test data is the same for every model (fixed seed). Predictions are cached and reused.
Writes results/mismatch_test.json.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stats as st  # noqa: E402

TRAINED = {"clean": st.SETS["clean"], "noisy": st.SETS["noisy"]}
TESTS = {"clean": None, "noise x1": "noise=1"}


def main():
    out = {}
    for model in ["LSTM", "TCN", "MLP", "LogReg", "Tilt rule"]:
        out[model] = {}
        for tr, sets in TRAINED.items():
            runs = [r for r in sets[model] if os.path.exists(os.path.join(st.RES, r, "best.pt"))]
            for te, spec in TESTS.items():
                st.CORRUPT = spec
                vals = {1.0: [], 3.0: []}
                for r in runs:
                    p = st.predict_cached(r)
                    masks = st.horizon_masks(p["Y"])
                    sc = st.scores(p["C"], masks, np.arange(len(p["owner"])))
                    for h in vals:
                        vals[h].append(sc[f"AUROC {h:g} s"])
                out[model][f"train {tr} / test {te}"] = {f"{h:g}s": [float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v)]
                                                          for h, v in vals.items()}
                print(f"  {model}: train {tr}, test {te} done ({len(runs)} runs)")
    json.dump(out, open(os.path.join(st.RES, "mismatch_test.json"), "w"), indent=1)

    combos = [f"train {tr} / test {te}" for tr in TRAINED for te in TESTS]
    for h in ("1s", "3s"):
        print(f"\nAUROC, fall within {h[:-1]} s  (locked test, mean ± SD over seeds)")
        short = [c.replace("train ", "").replace(" / test ", " -> ").replace("noise x1", "noisy") for c in combos]
        print("  (trained -> tested)")
        print(f"{'model':11s}" + "".join(f"{c:>17s}" for c in short))
        for model, d in out.items():
            print(f"{model:11s}" + "".join(f"{d[c][h][0]:>10.3f} ± {d[c][h][1]:.3f}" for c in combos))
    print("\ncost of a mismatch = (train noisy / test clean) - (train clean / test clean), and"
          "\n                     (train clean / test noise) - (train noisy / test noise)")
    for h in ("1s", "3s"):
        print(f"  {h}: " + ", ".join(
            f"{m} {d['train noisy / test clean'][h][0] - d['train clean / test clean'][h][0]:+.3f} / "
            f"{d['train clean / test noise x1'][h][0] - d['train noisy / test noise x1'][h][0]:+.3f}" for m, d in out.items()))
    print(f"\nsaved {st.RES}/mismatch_test.json")


if __name__ == "__main__":
    main()
