"""np_predictor.py - the trained LSTM fall predictor in plain NumPy (no PyTorch needed).

Made from a finished run by export_predictor.py; checks itself against PyTorch outputs saved at export time.
The same file can later run on the real robot's computer.

    from np_predictor import NumpyLSTM
    p = NumpyLSTM("~/go2_fall_countdown/mujoco/predictors/lstm21.npz")
    C = p.chance_episode(X33)          # (T, 30): chance of falling within 0.1 ... 3.0 s, NaN for the first 2 s
"""
import os

import numpy as np

SIGNALS33 = ([f"gyro_{c}" for c in "xyz"] + [f"acc_{c}" for c in "xyz"] + [f"proj_grav_{c}" for c in "xyz"]
             + [f"joint_pos_{i}" for i in range(12)] + [f"joint_vel_{i}" for i in range(12)])


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


class NumpyLSTM:
    def __init__(self, path, check=True):
        z = np.load(os.path.expanduser(path), allow_pickle=True)
        self.name = str(z["run"])
        self.signals = [str(s) for s in z["signals"]]
        self.cols = [SIGNALS33.index(s) for s in self.signals]
        self.mean, self.std = z["mean"].astype(np.float64), z["std"].astype(np.float64)
        self.win, self.n_box, self.clip = int(z["win"]), int(z["n_box"]), float(z["clip"])
        self.caution_thr, self.imminent_thr = float(z["caution_thr"]), float(z["imminent_thr"])
        self.hyst, self.hold = float(z["hyst"]), int(z["hold"])
        self.layers = []
        k = 0
        while f"p_lstm.weight_ih_l{k}" in z:
            self.layers.append((z[f"p_lstm.weight_ih_l{k}"].astype(np.float64), z[f"p_lstm.weight_hh_l{k}"].astype(np.float64),
                                (z[f"p_lstm.bias_ih_l{k}"] + z[f"p_lstm.bias_hh_l{k}"]).astype(np.float64)))
            k += 1
        self.Wo, self.bo = z["p_head.weight"].astype(np.float64), z["p_head.bias"].astype(np.float64)
        if check:
            out = self.danger(z["test_x"])
            err = float(np.max(np.abs(out - z["test_out"])))
            if err > 1e-4:
                raise RuntimeError(f"NumPy predictor differs from PyTorch by {err:.2e}")
            self.check_err = err

    def danger(self, x_raw):
        """x_raw: (B, win, n_in) raw sensor values (already the model's signals) -> danger rates (B, n_box)."""
        x = np.clip((np.asarray(x_raw, np.float64) - self.mean) / self.std, -self.clip, self.clip)
        for Wih, Whh, b in self.layers:
            B, T, _ = x.shape
            H = Whh.shape[1]
            pre = x @ Wih.T + b                                  # input part for all time steps at once
            h, c = np.zeros((B, H)), np.zeros((B, H))
            out = np.empty((B, T, H))
            for t in range(T):
                g = pre[:, t] + h @ Whh.T
                i, f, gg, o = _sig(g[:, :H]), _sig(g[:, H:2 * H]), np.tanh(g[:, 2 * H:3 * H]), _sig(g[:, 3 * H:])
                c = f * c + i * gg
                h = o * np.tanh(c)
                out[:, t] = h
            x = out
        return _sig(x[:, -1] @ self.Wo.T + self.bo)

    def chance_episode(self, X33, batch=256):
        """X33: (T, 33) one episode in recording order -> chance of falling within each box (T, n_box);
        rows before a full 2 s window exists are NaN (the model needs 2 s of history)."""
        X = np.asarray(X33)[:, self.cols]
        T = len(X)
        C = np.full((T, self.n_box), np.nan)
        ends = np.arange(self.win - 1, T)
        idx = ends[:, None] + np.arange(-self.win + 1, 1)[None, :]
        for s in range(0, len(ends), batch):
            D = self.danger(X[idx[s:s + batch]])
            C[ends[s:s + batch]] = 1.0 - np.cumprod(1.0 - D, axis=1)
        return C

    def alarms(self, C):
        """two-level alarm exactly as in train/evaluate.py: on after `hold` steps >= threshold, off below hyst*thr."""
        out = {}
        for name, col, thr in (("caution", -1, self.caution_thr), ("imminent", int(round(1.0 / 0.1)) - 1, self.imminent_thr)):
            c = np.nan_to_num(C[:, col], nan=0.0)
            state, run, a = False, 0, np.zeros(len(c), bool)
            for i, v in enumerate(c):
                run = run + 1 if v >= thr else 0
                if not state and run >= self.hold and not np.isnan(C[i, col]):
                    state = True
                elif state and v < self.hyst * thr:
                    state = False
                a[i] = state
            out[name] = a
        return out


def episode_X33(npz):
    """33 sensor columns of a recorded episode (same order as train/prepare.py)."""
    return np.concatenate([np.asarray(npz[k], np.float64).reshape(len(npz["t"]), -1)
                           for k in ("gyro", "acc", "proj_grav", "joint_pos", "joint_vel")], axis=1)
