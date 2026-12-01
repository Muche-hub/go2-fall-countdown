import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "mujoco"))
import scenario_study as SC
import reflex_test_study2 as S

_argv = sys.argv
sys.argv = ["x", "--out", "/tmp/x"]
import record_mujoco_scen as rms
sys.argv = _argv


def test_fault_frac_equals_recorder_clip_when_never_off():
    for start, ramp in ((5.0, 1.0), (4.2, 0.02), (6.0, 3.0)):
        for t in np.arange(0, 20, 0.02):
            assert rms.fault_frac(t, start, ramp) == float(np.clip((t - start) / ramp, 0.0, 1.0))


def test_fault_frac_returns_to_zero():
    assert rms.fault_frac(8.0, 5.0, 0.5, off=9.0) == 1.0
    assert abs(rms.fault_frac(9.5, 5.0, 0.5, off=9.0, back=1.0) - 0.5) < 1e-9
    assert rms.fault_frac(10.5, 5.0, 0.5, off=9.0) == 0.0
    assert rms.fault_frac(3.0, 5.0, 0.5, off=9.0) == 0.0


def test_plan_is_deterministic_and_single_fault():
    cells = SC.all_cells()
    p1, s1 = SC.scenario_plan(100, 9404, cells)
    p2, s2 = SC.scenario_plan(100, 9404, cells)
    assert p1 == p2 and s1 == s2
    for i, ter, grp in p1:
        if grp:
            assert len(grp) == 1 and s1[i]["fault"] == grp[0] and s1[i]["onset"] == 5.0
        else:
            assert i not in s1
    assert sum(1 for _, _, g in p1 if not g) == 10
    assert all(0 < s1[i]["s"] <= 1.0 for i in s1)


def test_plan_covers_every_cell_equally():
    cells = SC.all_cells()
    n = 9 * len(cells) // 9 * 10 // 1          # 10 per... just run a multiple
    p, s = SC.scenario_plan(10 * len(cells) // 9 * 1 + 0, 1, cells)
    # 48 cells; episodes needed so that (n*9/10) is a multiple of 48 -> 480 episodes = 432 faulty = 9 each
    p, s = SC.scenario_plan(480, 1, cells)
    cnt = {}
    for i, v in s.items():
        k = SC.cell_key(v["fault"], v["s"], p[i][1])
        cnt[k] = cnt.get(k, 0) + 1
    assert len(cnt) == 48 and set(cnt.values()) == {9}


def test_speed_windows():
    dt = 0.02
    t = np.arange(0, 30, dt)
    pos = np.stack([0.4 * t, 0 * t], 1)
    w = SC.speed_windows(pos, dt, fell=False, full_len=len(t))
    assert abs(w["v_pre"] - 0.4) < 1e-6 and abs(w["v_last5"] - 0.4) < 1e-6
    assert np.isnan(SC.speed_windows(pos, dt, fell=True)["v_last5"])
    assert np.isnan(SC.speed_windows(pos[:900], dt, fell=False, full_len=len(t))["v_last5"])


def test_episode_success():
    r = lambda fell, vp, vl: {"fell": fell, "v_pre": vp, "v_last5": vl}
    assert SC.episode_success(r(1, 0.4, 0.4)) == 0
    assert SC.episode_success(r(0, 0.4, 0.35)) == 1
    assert SC.episode_success(r(0, 0.4, 0.2)) == 0
    assert SC.episode_success(r(0, 0.4, "nan")) is None
    assert SC.episode_success(r(0, 0.4, 0.0), perm=True) == 1


def _row(ep, cond, fell, **kw):
    d = {"episode": str(ep), "cond": cond, "fell": str(fell), "terrain": "flat", "sc_fault": "slip", "sc_s": "0.65",
         "v_pre": "0.4", "v_last5": "0.4"}
    d.update(kw)
    return d


def test_cell_qualification_rule():
    rows = []
    for ep in range(5):                                   # 5 episodes, all fall, oracle saves 4 -> qualifies
        rows.append(_row(ep, "none", 1))
        rows.append(_row(ep, S.ORS, 0 if ep < 4 else 1))
    for ep in range(5, 10):                               # other cell (push): only 2/5 fall -> no
        rows.append(_row(ep, "none", 1 if ep < 7 else 0, sc_fault="push"))
        if ep < 7:
            rows.append(_row(ep, S.ORS, 0, sc_fault="push"))
    txt, ok = SC.cell_qualification(rows)
    assert ok == [["slip", 0.65, "flat"]]
    assert "QUALIFYING CELLS: 1 of 2" in txt


def test_scenario_tables_smoke():
    rows = []
    for ep in range(6):
        rows.append(_row(ep, "none", 1))
        rows.append(_row(ep, SC.R.REF_COMBO, 1 if ep < 4 else 0, v_last5="0.1"))
        rows.append(_row(ep, SC.P_RET3, 0 if ep < 5 else 1))
        rows.append(_row(ep, S.ORS, 0))
    rows.append(_row(99, "none", 0, sc_fault="", sc_s=""))
    rows.append(_row(99, SC.P_RET3, 0, sc_fault="", sc_s=""))
    txt = SC.scenario_tables(rows)
    assert "PRIMARY" in txt and "HEALTHY CONTROL" in txt and "FAULT: slip" in txt
    assert "only first   5" in txt or "only first" in txt


def test_conditions():
    c = SC.build_scen_conds("scen_test")
    names = [x["name"] for x in c]
    assert SC.P_RET3 in names and SC.P_LATCH in names and S.ORS in names
    r3 = [x for x in c if x["name"] == SC.P_RET3][0]
    assert r3["off_hold"] == 150 and r3["ramp_out"] == 100 and r3["pose"] == "crouch"
    assert [x["name"] for x in SC.build_scen_conds("scen_calib")] == [S.ORS]


class _Sim:
    def __init__(self):
        self.cmd_xy, self.heading = np.array([0.35, 0.0]), 0.0

    def yaw(self):
        return 0.0


def test_wslow_caps_walking_command_and_releases():
    import reflex_test_safe as R
    R.OFF_HOLD = 150
    sim = _Sim()
    rf = SC.Reflex3(sim, {"wslow": "caution", "brace": "imminent"}, 0, None, 0.5)
    rf.update(0, {"caution": True, "imminent": False}, {"caution": True}, None)
    rf.update(1, {"caution": True, "imminent": False}, {}, None)
    assert abs(np.linalg.norm(sim.cmd_xy) - SC.WSLOW_V) < 1e-9 and rf.w_safe == 0.0     # walking policy, slower
    for k in range(2, 260):
        rf.update(k, {"caution": False, "imminent": False}, {}, None)
    assert abs(sim.cmd_xy[0] - 0.35) < 1e-9                                               # back to normal speed
    R.OFF_HOLD = 50


def test_set_grid_and_stem_defaults():
    old = (SC.SC_FAULTS, SC.SC_LEVELS, SC.SC_TERR)
    SC.set_grid("push", "0.15,0.25", "")
    assert SC.SC_FAULTS == ("push",) and SC.SC_LEVELS == (0.15, 0.25) and SC.SC_TERR == old[2]
    assert len(SC.all_cells()) == 2 * 4
    SC.SC_FAULTS, SC.SC_LEVELS, SC.SC_TERR = old
    assert len(SC.all_cells()) == 48


def test_extra_runs_variants():
    import extra_runs as X
    X.install()
    a = S.build_parser().parse_args(["--variants", "leads", "--rec_seed", "9407"])
    assert a.variants == "leads"
    L = S.build_conds(False, "leads")
    names = [c["name"] for c in L]
    assert S.ORS in names and X.DESIGN in names and "v3 ORACLE SAFE 3.0 s before" in names
    assert [c["lead"] for c in L if "lead" in c] == [25, 50, 100, 150]
    T = S.build_conds(False, "latency")
    assert [c["lat"] for c in T if c["name"].startswith(X.DESIGN)] == [0, 5, 10, 25]
    assert S.primary_for("latency", False) == X.DESIGN
    assert S.build_conds(False, "final")[0]["name"] == S.R.REF_COMBO      # normal variants untouched
