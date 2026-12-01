import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "mujoco"))
import cautious_study as C
import reflex_test_safe as R


class _Sim:
    def __init__(self):
        self.cmd_xy, self.heading = np.array([0.35, 0.0]), 0.0

    def yaw(self):
        return 0.0


def _run(rf, k0, k1, cau):
    for k in range(k0, k1):
        rose = {"caution": True} if cau and k == k0 else {}
        rf.update(k, {"caution": cau, "imminent": False}, rose, None)


def test_probe_then_full_speed_and_latch_after_third_alarm():
    R.OFF_HOLD = 150
    C.PARAMS.update(on=True, probe=250, v=0.15, max_act=3, window=500)
    sim = _Sim()
    rf = C.Cautious(sim, {"safe": "caution", "brace": "imminent"}, 0, None, 0.5)
    _run(rf, 0, 60, True)                                       # alarm 1: stand
    assert np.allclose(sim.cmd_xy, 0) and rf.acts == 1
    _run(rf, 60, 215, False)                                    # 150 steps quiet -> released at ~211, probe starts
    assert abs(np.linalg.norm(sim.cmd_xy) - 0.15) < 1e-9 and rf.mode == "probe"
    _run(rf, 215, 470, False)                                   # probe over (250 steps) -> full speed
    assert abs(sim.cmd_xy[0] - 0.35) < 1e-9
    _run(rf, 470, 530, True)                                    # alarm 2: stand again
    assert np.allclose(sim.cmd_xy, 0) and rf.acts == 2 and not rf.latched
    _run(rf, 530, 690, False)                                   # released -> probing at 0.15 (full speed kept from before)
    assert abs(np.linalg.norm(sim.cmd_xy) - 0.15) < 1e-9
    _run(rf, 690, 750, True)                                    # alarm 3 during the probe: stand and latch
    assert rf.latched and np.allclose(sim.cmd_xy, 0)
    _run(rf, 750, 1500, False)                                  # never released
    assert np.allclose(sim.cmd_xy, 0)
    R.OFF_HOLD = 50


def test_without_latch_keeps_retrying():
    R.OFF_HOLD = 150
    C.PARAMS.update(on=True, probe=250, v=0.15, max_act=None, window=500)
    sim = _Sim()
    rf = C.Cautious(sim, {"safe": "caution", "brace": "imminent"}, 0, None, 0.5)
    for j in range(4):
        _run(rf, j * 600, j * 600 + 60, True)
        _run(rf, j * 600 + 60, j * 600 + 600, False)
    assert not rf.latched and rf.acts == 4 and abs(sim.cmd_xy[0] - 0.35) < 1e-9
    R.OFF_HOLD = 50


def test_off_behaves_like_return3():
    R.OFF_HOLD = 150
    C.PARAMS.update(on=False)
    sim = _Sim()
    rf = C.Cautious(sim, {"safe": "caution", "brace": "imminent"}, 0, None, 0.5)
    _run(rf, 0, 60, True)
    _run(rf, 60, 215, False)
    assert abs(sim.cmd_xy[0] - 0.35) < 1e-9                    # straight back to full speed
    R.OFF_HOLD = 50


def test_merge_and_conds():
    saved = [{"episode": "1", "cond": "none", "fell": "1"}, {"episode": "1", "cond": "X", "fell": "0"},
             {"episode": "2", "cond": "none", "fell": "0"}]
    new = [{"episode": 1, "cond": "none", "fell": "1"}, {"episode": 1, "cond": C.CAUT, "fell": "0"}]
    rows, diff = C.merge(new, saved)
    assert diff == 0 and {r["cond"] for r in rows} == {"none", "X", C.CAUT} and len(rows) == 3
    assert [c["name"] for c in C.build_conds("final")][0] == C.SC.P_RET3
    assert len(C.build_conds("map")) == 2


def test_merge_detects_a_changed_outcome():
    saved = [{"episode": "1", "cond": "none", "fell": "1"}]
    rows, diff = C.merge([{"episode": 1, "cond": "none", "fell": 0}], saved)
    assert diff == 1


def test_alarm_in_normal_walking_still_stops_and_old_alarms_do_not_count():
    R.OFF_HOLD = 150
    C.PARAMS.update(on=True, probe=250, v=0.15, max_act=3, window=500)
    sim = _Sim()
    rf = C.Cautious(sim, {"safe": "caution", "brace": "imminent"}, 0, None, 0.5)
    _run(rf, 0, 300, False)                                     # normal walking, no alarm
    assert abs(sim.cmd_xy[0] - 0.35) < 1e-9
    _run(rf, 300, 360, True)                                    # alarm in NORMAL walking -> stops
    assert np.allclose(sim.cmd_xy, 0) and rf.acts == 1
    _run(rf, 360, 1500, False)                                  # test walk passed, then a long normal walk (> 10 s)
    assert abs(sim.cmd_xy[0] - 0.35) < 1e-9
    for j in range(3):                                          # three more alarms, each after a long normal walk
        _run(rf, 1500 + j * 1300, 1560 + j * 1300, True)
        assert np.allclose(sim.cmd_xy, 0)                       # every alarm still stops the robot
        _run(rf, 1560 + j * 1300, 2800 + j * 1300, False)
        assert rf.acts == 1 and not rf.latched                  # unrelated alarms: count restarts, never gives up
    assert abs(sim.cmd_xy[0] - 0.35) < 1e-9
    R.OFF_HOLD = 50
