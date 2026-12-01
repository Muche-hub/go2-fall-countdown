"""Tests for mujoco/reflex_test_safe.py that need NO MuJoCo: the switching state machine, the governor,
the seed guard and the summary tables (on made-up rows)."""
import csv
import os
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mujoco"))
import reflex_test_safe as R  # noqa: E402


class FakeSim:
    def __init__(self, cmd=(0.4, 0.1), heading=1.0, yaw=0.3):
        self.cmd_xy, self.heading, self._yaw = np.array(cmd, float), heading, yaw

    def yaw(self):
        return self._yaw


def run(ref, steps, caution_from=None, caution_to=None, imminent_from=None, imminent_to=None, c3=0.0):
    """drive the state machine like the simulator does; return a log of (k, mode, cmd, w_safe)."""
    log, was = [], {"caution": False, "imminent": False}
    for k in range(steps):
        on = {"caution": caution_from is not None and caution_from <= k < (caution_to or 10 ** 9),
              "imminent": imminent_from is not None and imminent_from <= k < (imminent_to or 10 ** 9)}
        rose = {n: on[n] and not was[n] for n in on}
        was = on
        ref.update(k, on, rose, c3)
        log.append((k, ref.mode, ref.sim.cmd_xy.copy(), ref.w_safe, ref.w_brace))
    return log


def test_governor_scale_endpoints():
    thr = 0.2
    assert R.governor_scale(0.0, thr) == 1.0
    assert R.governor_scale(0.5 * thr, thr) == pytest.approx(1.0)
    assert R.governor_scale(2.0 * thr, thr) == pytest.approx(0.0)
    assert R.governor_scale(5.0, thr) == 0.0
    assert 0 < R.governor_scale(1.0 * thr, thr) < 1


def test_cap_speed_keeps_direction():
    v = R.cap_speed([0.4, 0.3], 0.2)
    assert np.linalg.norm(v) == pytest.approx(0.2)
    assert v[1] / v[0] == pytest.approx(0.75)
    assert np.allclose(R.cap_speed([0.1, 0.0], 0.2), [0.1, 0.0])


def test_safe_at_imminent_stops_swaps_and_restores():
    sim = FakeSim()
    ref = R.Reflex(sim, {"safe": "imminent"}, 0, None, 0.2)
    log = run(ref, 400, imminent_from=100, imminent_to=130)
    assert all(m == "none" for _, m, *_ in log[:101])                    # nothing before the alarm (+1 step)
    k, mode, cmd, ws, _ = log[102]
    assert mode == "zero" and np.allclose(cmd, 0) and 0 < ws <= 1.0
    assert sim.cmd_xy.tolist() == [0.4, 0.1] and sim.heading == 1.0      # restored at the end
    assert log[-1][3] == 0.0 and log[-1][1] == "none"
    # minimum on-time 50 steps + hold 50 steps after the alarm went off (step 130) -> still on at step 170
    assert log[170][1] == "zero"
    assert ref.n_trig == 1


def test_stop_heading_is_current_yaw():
    ref2 = R.Reflex(FakeSim(yaw=0.3), {"stop": "caution"}, 0, None, 0.2)
    run(ref2, 70, caution_from=50, caution_to=60)
    assert ref2.sim.heading == 0.3                                       # holds the current heading while stopped


def test_slow_then_stand_escalates_and_returns():
    sim = FakeSim(cmd=(0.4, 0.0))
    ref = R.Reflex(sim, {"slow": "caution", "safe": "imminent"}, 0, None, 0.2)
    log = run(ref, 500, caution_from=100, caution_to=200, imminent_from=150, imminent_to=170)
    assert log[110][1] == "slow" and np.linalg.norm(log[110][2]) == pytest.approx(R.SLOW_V)
    assert log[110][3] > 0                                               # safe policy already blended in at CAUTION
    assert log[160][1] == "zero" and np.allclose(log[160][2], 0)
    assert sim.heading == 1.0 and sim.cmd_xy.tolist() == [0.4, 0.0]       # all restored
    assert log[-1][1] == "none"


def test_oracle_stays_on_to_the_end():
    sim = FakeSim()
    ref = R.Reflex(sim, {"safe": "oracle"}, 0, 200, 0.2)
    log = run(ref, 600)
    assert log[199][1] == "none" and log[201][1] == "zero" and log[-1][1] == "zero" and log[-1][3] == 1.0


def test_governor_scales_and_restores():
    sim = FakeSim(cmd=(0.4, 0.0))
    ref = R.Reflex(sim, {"limit": "always"}, 0, None, 0.2)
    ref.update(0, {}, {}, 0.1)
    assert sim.cmd_xy[0] == pytest.approx(0.4)                           # below 0.5 x thr: untouched
    ref.update(1, {}, {}, 0.3)
    assert 0 < sim.cmd_xy[0] < 0.4 and ref.n_trig == 1
    ref.update(2, {}, {}, 0.9)
    assert sim.cmd_xy[0] == pytest.approx(0.0)
    ref.update(3, {}, {}, 0.0)
    assert sim.cmd_xy.tolist() == [0.4, 0.0] and ref.saved is None


def test_old_combo_matches_first_test_logic():
    """STOP at caution + BRACE at imminent: stop from caution, brace weight rises only after imminent."""
    sim = FakeSim()
    ref = R.Reflex(sim, {"stop": "caution", "brace": "imminent"}, 0, None, 0.2)
    log = run(ref, 400, caution_from=100, caution_to=140, imminent_from=120, imminent_to=130)
    assert log[110][1] == "zero" and log[110][4] == 0.0
    assert log[125][4] > 0 and log[125][3] == 0.0


def test_latency_delays_start():
    sim = FakeSim()
    ref = R.Reflex(sim, {"safe": "imminent"}, 5, None, 0.2)
    log = run(ref, 200, imminent_from=100, imminent_to=110)
    assert log[104][1] == "none" and log[106][1] == "zero"


def test_seed_guard_refuses_seen_seed():
    with pytest.raises(SystemExit):
        R.main(["--rec_seed", "9301", "--summary_only"])


def test_mcnemar_and_wilson():
    assert R.mcnemar_exact(0, 0) == 1.0
    assert R.mcnemar_exact(23, 8) == pytest.approx(0.0107, abs=0.001)    # the number in the paper
    lo, hi = R.wilson(50, 100)
    assert lo < 50 < hi and 39 < lo < 41 and 59 < hi < 61


def test_summary_on_made_up_rows():
    rng = np.random.default_rng(0)
    rows = []
    for e in range(120):
        group = "push" if e % 3 else "none"
        fell0 = int(group != "none" and rng.random() < 0.7)
        base = dict(episode=e, terrain="flat", group=group, n_causes=int(group != "none"), fell=fell0,
                    fall_time=8.0 if fell0 else "", reason="tilt" if fell0 else "", length_s=20, speed=0.4,
                    n_trig=0, active_s=0.0, kind="ok", cond="none")
        rows.append(base)
        for c in R.CONDS:
            if "oracle" in c["chans"].values() and not fell0:
                continue
            better = c["name"] == R.PRIMARY
            fell = int(fell0 and rng.random() < (0.5 if better else 0.8))
            rows.append(dict(base, cond=c["name"], fell=fell, fall_time=9.0 if fell else "", n_trig=int(fell0 or e % 5 == 0),
                             active_s=2.0, speed=0.3))
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "rows.csv")
        keys = sorted({k for r in rows for k in r})
        with open(p, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        R.summarize(p, d, "t", "lstm21", 9999)
        txt = open(os.path.join(d, "t_summary.txt")).read()
    assert "<- PRIMARY" in txt and "PRIMARY test A" in txt and "PRIMARY test B" in txt
    assert "ORACLE SAFE 1.0 s before" in txt
