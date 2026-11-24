"""Load fixture runs, check API inputs, and build the 21-value input array."""
import numpy as np
from np_predictor import SIGNALS33

# the 4 sensor groups in model input order, with their widths (CLAUDE.md, lstm21 inputs)
GROUPS = [("gyro", 3), ("acc", 3), ("proj_grav", 3), ("joint_pos", 12)]
SIGNALS = SIGNALS33[:21]  # gyro_x ... joint_pos_11: the served model's signals, in this order

RATE_HZ = 50
MAX_RUN_STEPS = 15000  # 5 min at 50 Hz, as in the old API
WINDOW_STEPS = 100     # the model's window (2 s); /predict/window needs at least this many steps

# columns of the 21-value array: gyro 0-2, acc 3-5, proj_grav 6-8, joint_pos 9-20
PROJ_GRAV = slice(6, 9)
CALVES = slice(9 + 8, 9 + 12)  # joint_pos joints 8 to 11: FL, FR, RL, RR calf

# input warnings (CLAUDE.md, Input checks). On the 30 fixture runs the mean calf angle is
# -1.85 to -1.42 rad per run (-2.14 to -1.31 per 100-step window), and the proj_grav length
# is exactly 1 at every step (the old Isaac runs: 0.971 to 1.024).
CALF_LIMIT = -0.5  # rad; standing is about -1.5, so a mean above this suggests offsets
PROJ_GRAV_LENGTH = (0.9, 1.1)


def load_run(path):
    """Read one fixture run (Muche's format: t, x, signals).
    Returns (groups, t): a dict of the 4 sensor arrays, and the times in s."""
    with np.load(path, allow_pickle=False) as z:
        signals = [str(s) for s in z["signals"]]
        x, t = z["x"], z["t"]
    if signals != SIGNALS:
        raise ValueError(f"{path}: signals {signals} differ from the model's {SIGNALS}")
    groups, start = {}, 0
    for name, width in GROUPS:
        groups[name] = x[:, start:start + width]
        start += width
    return groups, t


def stack_inputs(groups):
    """Return an (n, 21) float32 array from the 4 groups.

    Raises ValueError on a missing group, a wrong width, unequal lengths, or a NaN or infinite value.
    """
    parts = []
    n = None
    for name, width in GROUPS:
        if name not in groups:
            raise ValueError(f"missing sensor group '{name}'")
        try:
            # a value too large for float32 becomes inf here; the finite check below reports it,
            # so numpy's own overflow warning is silenced for this one cast only
            with np.errstate(over="ignore"):
                x = np.asarray(groups[name], np.float32)
        except ValueError:  # numpy cannot build a 2D array when the rows have different lengths
            raise ValueError(f"'{name}' rows must all have {width} values")
        if x.ndim != 2 or x.shape[1] != width:
            raise ValueError(f"'{name}' must have shape (n, {width}), got {x.shape}")
        if n is None:
            n = x.shape[0]
        elif x.shape[0] != n:
            raise ValueError(f"'{name}' has {x.shape[0]} steps, but '{GROUPS[0][0]}' has {n}")
        bad = ~np.isfinite(x).all(axis=1)
        if bad.any():
            raise ValueError(f"'{name}' has a NaN or infinite value at step {int(np.argmax(bad))} "
                             "(or a value too large for float32)")
        parts.append(x)
    return np.concatenate(parts, axis=1)


def check_inputs(groups, rate_hz, min_steps, max_steps):
    """Check one API request and return its (n, 21) input array. Raises ValueError with a clear message."""
    if rate_hz != RATE_HZ:
        raise ValueError(f"rate_hz must be {RATE_HZ} (the model was trained at 50 Hz), got {rate_hz}")
    # check the lengths before converting, so an over-long request is rejected cheaply
    for name, _ in GROUPS:
        if name in groups and not min_steps <= len(groups[name]) <= max_steps:
            raise ValueError(f"'{name}' has {len(groups[name])} steps; expected {min_steps} to {max_steps}")
    return stack_inputs(groups)


def input_warnings(x):
    """Messages for inputs that look wrong but are still scored. Returns an empty list when all looks fine."""
    warnings = []
    calf = float(x[:, CALVES].mean())
    if calf > CALF_LIMIT:
        warnings.append(f"mean calf angle is {calf:.2f} rad, above {CALF_LIMIT} rad (standing is about -1.5): "
                        "joint_pos may be offsets from the standing pose instead of absolute angles")
    length = float(np.linalg.norm(x[:, PROJ_GRAV], axis=1).mean())
    low, high = PROJ_GRAV_LENGTH
    if not low <= length <= high:
        warnings.append(f"mean proj_grav length is {length:.2f}, expected {low} to {high}: "
                        "proj_grav must be the unit gravity direction, not gravity in m/s^2")
    return warnings
