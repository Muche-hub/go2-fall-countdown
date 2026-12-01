import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "mujoco"))
import map2_study as M2
import reflex_test_safe as R


class _Sim:
    def __init__(self):
        self.cmd_xy, self.heading = np.array([0.35, 0.0]), 0.0

    def yaw(self):
        return 0.0


def _step(rf, k, cau, imm, rose):
    rf.update(k, {"caution": cau, "imminent": imm}, rose, None)


def test_crouch_fix_ignores_a_blink_but_not_a_real_alarm():
    M2.CONFIRM["steps"] = 10
    sim = _Sim()
    rf = M2.Confirm(sim, {"safe": "caution", "brace": "imminent"}, 0, None, 0.5)
    for k in range(0, 5):                                   # imminent blinks for 5 steps (0.1 s)
        _step(rf, k, True, True, {"caution": True, "imminent": True} if k == 0 else {})
    for k in range(5, 40):
        _step(rf, k, True, False, {})
    assert rf.w_brace == 0.0 and not rf.ch["brace"]["active"]
    for k in range(40, 60):                                 # a real imminent alarm (20 steps)
        _step(rf, k, True, True, {"imminent": True} if k == 40 else {})
    assert rf.ch["brace"]["active"] and rf.ch["brace"]["since"] == 50
    M2.CONFIRM["steps"] = 0


def test_without_fix_crouches_at_once():
    M2.CONFIRM["steps"] = 0
    rf = M2.Confirm(_Sim(), {"safe": "caution", "brace": "imminent"}, 0, None, 0.5)
    _step(rf, 0, True, True, {"caution": True, "imminent": True})
    _step(rf, 1, True, True, {})
    assert rf.ch["brace"]["active"]


def test_grid_and_sizes():
    assert len(M2.cells2()) == (12 + 15 + 12 + 12) * 6
    assert M2.real_size("push", 2.2727) == "280 N" and M2.real_size("payload", -1 / 3) == "6 kg"
    assert M2.real_size("delay", 1.125) == "130 ms" and M2.real_size("weak_motor", -2.0) == "motor at 30%"
    plan, scen = M2.M.map_plan(1290, 9411, M2.cells2())
    cnt = {}
    for i, v in scen.items():
        cnt[(v["fault"], v["s"], v["dur"], plan[i][1])] = cnt.get((v["fault"], v["s"], v["dur"], plan[i][1]), 0) + 1
    assert len(cnt) == 306 and min(cnt.values()) >= 4


def test_tables_and_rule():
    rows = []
    ep = 0
    for f, s, d, t in [c for c in M2.cells2() if c[3] == "flat"][:20]:
        for _ in range(4):
            b = dict(episode=str(ep), sc_fault=f, sc_s=str(s), sc_dur=str(d), terrain=t, v_pre="0.3")
            rows += [dict(b, cond="none", fell="1", reason="tilt", v_last5="nan"),
                     dict(b, cond=M2.BEST, fell="0", reason="", v_last5="0"),
                     dict(b, cond=M2.DESIGN, fell="1", reason="contact", v_last5="nan"),
                     dict(b, cond=M2.FIX, fell="0", reason="", v_last5="0.3")]
            ep += 1
    stats, healthy = M2.box_stats(rows, {"flat": 1.0})
    txt = M2.tables(stats, healthy)
    assert "PRE-DECLARED RULE" in txt and "== push ==" in txt
