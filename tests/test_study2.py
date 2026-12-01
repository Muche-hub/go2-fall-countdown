"""Tests for mujoco/reflex_test_study2.py and mujoco/analyze_leadtime.py that need NO MuJoCo."""
import csv
import os
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mujoco"))
import reflex_test_safe as R  # noqa: E402
import reflex_test_study2 as S  # noqa: E402
import analyze_leadtime as AL  # noqa: E402
from test_reflex_safe import FakeSim, run  # noqa: E402


def test_always_slow_stays_on_and_caps_the_command():
    sim = FakeSim(cmd=(0.5, 0.0))
    ref = S.Reflex2(sim, {"slow": "always"}, 0, None, 0.2)
    log = run(ref, 600)                                                  # no alarm at all
    assert np.linalg.norm(log[300][2]) == pytest.approx(R.SLOW_V)        # capped long after MIN_ON
    assert log[599][3] == pytest.approx(1.0)                             # safe policy fully blended in
    assert log[-1][1] == "slow"


def test_always_safe_policy_keeps_the_walking_command():
    sim = FakeSim(cmd=(0.5, 0.0))
    ref = S.Reflex2(sim, {"safe": "never", "pol": "always"}, 0, None, 0.2)
    log = run(ref, 100)
    assert all(np.allclose(c, [0.5, 0.0]) for _, _, c, _, _ in log)      # command untouched
    assert all(ws == 1.0 for _, _, _, ws, _ in log)                      # safe policy the whole time
    assert ref.n_trig == 1


def test_never_level_channel_never_fires():
    sim = FakeSim()
    ref = S.Reflex2(sim, {"safe": "never", "pol": "always"}, 0, None, 0.2)
    run(ref, 50, caution_from=5, imminent_from=10)
    assert not ref.ch["safe"]["active"]                                  # an alarm does not wake the 'never' channel


def test_terrain_aware_chooses_combo_on_stairs_only():
    c = [x for x in S.build_conds(True) if x["name"].startswith("v4 TERRAIN-AWARE")][0]
    assert S.chans_for(c, "stairs_down") == S.HAND_CH
    assert S.chans_for(c, "stairs_up") == S.HAND_CH
    assert S.chans_for(c, "flat") == S.COMBO_CH and S.chans_for(c, "slope_up") == S.COMBO_CH


def test_conditions_are_complete_and_unique():
    names = [c["name"] for c in S.build_conds(True)]
    assert len(names) == len(set(names))
    assert S.P3 in names and S.P4 in names and R.REF_COMBO in names
    assert all(c["name"].startswith("v3") or c["name"].startswith("v4") or "STOP" in c["name"] for c in S.build_conds(True))
    assert not any(c["name"].startswith("v4") for c in S.build_conds(False))


def test_feasibility_push_beyond_grip():
    f = dict(push_peak_N=140.0, push_dur_s=1.0, mu0=0.8, kg0=0.1, payload_kg="")
    assert S.feasibility("flat", f, 15.0) == "push beyond grip"          # 0.8*15.1*9.81 = 118 N < 140 N
    f["push_peak_N"] = 100.0
    assert S.feasibility("flat", f, 15.0) == ""
    f.update(push_peak_N=140.0, push_dur_s=0.3)                          # too short to count as a steady push
    assert S.feasibility("flat", f, 15.0) == ""


def test_feasibility_ice_on_slope_only():
    f = dict(slip_mu=0.05)
    assert S.feasibility("slope_up", f, 15.0) == "ice on slope"
    assert S.feasibility("slope_down", f, 15.0) == "ice on slope"
    assert S.feasibility("flat", f, 15.0) == ""
    assert S.feasibility("stairs_up", f, 15.0) == ""


def test_lead_bins():
    assert S.lead_bin(None) == "none/<0.2 s" and S.lead_bin(-1.0) == "none/<0.2 s"
    assert S.lead_bin(0.3) == "0.2-0.5 s" and S.lead_bin(0.7) == "0.5-1 s" and S.lead_bin(2.0) == ">=1 s"


def _rows():
    """6 paired episodes, two conditions; episode 0-3 fall without reflex."""
    out = []
    def add(e, cond, fell, **kw):
        out.append(dict(episode=str(e), cond=cond, terrain="flat", group="push", n_causes="1", fell=str(fell),
                        fall_time=kw.get("ft", "5.0"), first_caution=kw.get("fc", ""), first_imminent="", reason="tilt",
                        feasible_class="feasible", weak_scale="", payload_kg=""))
    for e in range(6):
        fell = int(e < 4)
        add(e, "none", fell, fc=str(100 if e < 2 else ""))              # alarm at step 100 = 2 s for ep 0-1
    for e in range(4):
        add(e, "A", int(e >= 2)); add(e, "B", 1)
    return out


def test_mcnemar_pair_counts():
    by = {}
    for r in _rows():
        by.setdefault(r["episode"], {})[r["cond"]] = r
    a, b, p = S.mcnemar_pair(by, "A", "B")
    assert (a, b) == (2, 0) and p == pytest.approx(0.5)                  # 2 vs 0 -> exact two-sided p = 0.5


def test_breakdown_prevented_numbers():
    txt = S.breakdown(_rows(), ["A", "B"], "t", lambda r: [r["group"]])
    line = [l for l in txt.splitlines() if l.startswith("push")][0]
    assert "2/4" in line and "0/4" in line                               # A saves 2 of 4 falls, B none


def test_leadtime_table_on_made_up_rows():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "rows.csv")
        rows = _rows()
        keys = sorted({k for r in rows for k in r})
        with open(p, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
        txt = AL.analyze(p, switch="A")
    assert "with a caution alarm before the fall" in txt


def test_hold_variants_have_longer_release_and_unique_names():
    C = S.build_conds(False, "hold")
    names = [c["name"] for c in C]
    assert len(names) == len(set(names)) and S.P3 in names
    assert [c.get("off_hold") for c in C if "hold 5 s" in c["name"]] == [250]
    assert all(c["off_hold"] > 10 ** 6 for c in C if "LATCH" in c["name"])


def test_longer_hold_keeps_the_reflex_on(monkeypatch):
    from test_reflex_safe import FakeSim, run
    def go(hold):
        monkeypatch.setattr(R, "OFF_HOLD", hold)
        ref = S.Reflex2(FakeSim(), {"safe": "caution"}, 0, None, 0.2)
        return run(ref, 700, caution_from=50, caution_to=80)             # alarm on for 0.6 s only
    short, long_ = go(50), go(500)
    assert short[-1][1] == "none"                                        # released about 1 s after the alarm went off
    assert long_[400][1] == "zero" and long_[-1][1] == "none"            # still stand-still 6 s later, released after 10 s


# ---------------------------------------------------------------- curve / long variants (added)
def test_curve_conditions_unique_latched_and_capped():
    C = S.build_conds(False, "curve")
    names = [c["name"] for c in C]
    assert len(names) == len(set(names))
    for v in S.SLOW_CAPS:
        sl = [c for c in C if c["name"] == S.slow_latch_name(v)][0]
        al = [c for c in C if c["name"] == S.always_slow_name(v)][0]
        assert sl["vmax"] == v and al["vmax"] == v and sl["off_hold"] > 10 ** 6
    stop = [c for c in C if c["name"] == S.L_STOP][0]
    assert "pol" not in stop and stop["chans"] == {"stop": "caution"}      # walking policy, no safe policy
    assert S.always_slow_name(0.2) == "v3 ALWAYS-SLOW (safe policy, 0.2 m/s cap)"   # same name as the main run
    L = S.build_conds(False, "long")
    assert [c.get("vmax") for c in L if "SLOW" in c["name"]] == [0.2, 0.2]


def test_slow_cap_can_be_changed_per_condition(monkeypatch):
    monkeypatch.setattr(R, "SLOW_V", 0.3)
    sim = FakeSim(cmd=(0.5, 0.0))
    ref = S.Reflex2(sim, {"slow": "always"}, 0, None, 0.2)
    log = run(ref, 300)
    assert np.linalg.norm(log[200][2]) == pytest.approx(0.3)


def test_latched_slow_never_released(monkeypatch):
    monkeypatch.setattr(R, "OFF_HOLD", S.LATCH)
    ref = S.Reflex2(FakeSim(cmd=(0.5, 0.0)), {"slow": "caution"}, 0, None, 0.2)
    log = run(ref, 900, caution_from=50, caution_to=80)
    assert log[-1][1] == "slow"


def _curve_rows():
    out = []
    def add(e, cond, fell, speed, n_trig=0, active=0.0):
        out.append(dict(episode=str(e), cond=cond, fell=str(fell), speed=str(speed), n_trig=str(n_trig),
                        active_s=str(active), length_s="20.0" if not fell else "9.0"))
    # 4 falls without reflex (ep 0-3), 4 fine robots (ep 4-7) walking 0.4 m/s
    for e in range(8):
        add(e, "none", int(e < 4), 0.4)
    for e in range(4):                                   # oracle saves 2, the latch saves 1
        add(e, "v3 ORACLE SAFE 1.0 s before", int(e >= 2), 0.1)
        add(e, "L", int(e >= 1), 0.1, 1, 10.0)
    for e in range(4, 8):                                # latch starts on 2 of 4 fine robots, losing 0.2 m/s each
        trig = e < 6
        add(e, "L", 0, 0.2 if trig else 0.4, int(trig), 10.0 if trig else 0.0)
    return out


def test_curve_cost_is_averaged_over_all_fine_robots():
    recs, ep = S.curve_rows(_curve_rows())
    L = [x for x in recs if x["cond"] == "L"][0]
    assert L["prevented_%"] == pytest.approx(25.0) and L["share_of_ceiling_%"] == pytest.approx(50.0)
    assert L["speed_lost_all_mps"] == pytest.approx(0.1)          # (0.2+0.2+0+0)/4, not 0.2
    assert L["safe_on_all_s"] == pytest.approx(5.0) and L["started_%"] == pytest.approx(50.0)
    assert L["left_tile"] == 0 and ep == pytest.approx(20.0)
    txt = S.curve_table(_curve_rows())
    assert "FALLS PREVENTED vs COST" in txt


# ---------------------------------------------------------------- release / calibration / impact (added)
def test_release_conditions():
    C = S.build_conds(False, "release", "slow", 0.3)
    names = [c["name"] for c in C]
    assert len(names) == len(set(names)) and S.ORS in names and R.REF_COMBO in names
    rel = {c["name"]: c for c in C if " release " in c["name"]}
    assert len(rel) == len(S.RELEASE_S)
    n5 = rel[S.release_name("SLOW 0.3 m/s", 5)]
    assert n5["off_hold"] == 250 and n5["vmax"] == 0.3 and n5["chans"] == {"slow": "caution"}
    assert rel[S.release_name("SLOW 0.3 m/s", 60)]["off_hold"] == 3000
    lat = [c for c in C if c["name"] == S.release_name("SLOW 0.3 m/s", "LATCH")][0]
    assert lat["off_hold"] > 10 ** 6
    assert any("ALWAYS-SLOW" in n and "0.3" in n for n in names)
    St = S.build_conds(False, "release", "stand", 0.2)
    assert [c["chans"] for c in St if " release " in c["name"]][0] == {"safe": "caution"}
    assert not any("ALWAYS-SLOW" in c["name"] for c in St)


def test_calib_conditions_are_oracle_only():
    C = S.build_conds(False, "calib")
    assert [c["name"] for c in C] == [S.ORT, S.ORS] and all("oracle" in c["chans"].values() for c in C)


def test_release_time_changes_when_the_reflex_lets_go(monkeypatch):
    def go(hold):
        monkeypatch.setattr(R, "OFF_HOLD", hold)
        ref = S.Reflex2(FakeSim(), {"slow": "caution"}, 0, None, 0.2)
        return run(ref, 2000, caution_from=50, caution_to=80)
    for n in (5, 20):
        log = go(n * 50)
        released = [i for i, x in enumerate(log) if i > 80 and x[1] == "none"]
        assert released and released[0] >= 80 + n * 50 - 5          # not before N seconds after the alarm went off


def test_impact_metrics():
    t = np.arange(0, 3.0, 0.02)
    bl = np.zeros((len(t), 3)); pg = np.tile([0.0, 0.0, -1.0], (len(t), 1)); acc = np.tile([0.0, 0.0, 9.81], (len(t), 1))
    bl[100, 2] = -2.0                                    # body-frame z velocity -2 m/s with gravity along -z -> 2 m/s downward
    acc[101] = [0, 0, 49.05]                             # 5 g spike
    m = S.impact_metrics(t, bl, pg, acc, fall_time=1.9)
    assert m["imp_down_mps"] == pytest.approx(2.0) and m["imp_acc_g"] == pytest.approx(5.0)
    assert S.impact_metrics(t, bl, pg, acc, fall_time=float("nan")) == {}
    m2 = S.impact_metrics(t, bl, pg, acc, fall_time=2.5)  # window starts at 2.3 s, after the spike
    assert m2["imp_acc_g"] == pytest.approx(1.0)


def _impact_rows(delta=-0.5, n=12):
    out = []
    for e in range(n):
        base = dict(episode=str(e), fell="1", imp_down_mps=str(3.0 + 0.1 * e), imp_acc_g=str(4.0))
        out.append(dict(base, cond="none"))
        out.append(dict(base, cond="X", imp_down_mps=str(3.0 + 0.1 * e + delta), imp_acc_g=str(3.0)))
    return out


def test_impact_table_paired_difference():
    txt = S.impact_table(_impact_rows(-0.5))
    line = [l for l in txt.splitlines() if l.strip().startswith("X")][0]
    assert "-0.50" in line and "-1.00" in line                   # speed and acceleration both 'softer'
    assert "no impact columns" in S.impact_table([dict(episode="0", cond="none", fell="1")])


def _calib_rows():
    """40 falls with one fault each: low strength is saved by the perfect warning, high strength is not."""
    out = []
    for e in range(40):
        s_push = 0.1 + 0.02 * e                              # 0.10 ... 0.88
        base = dict(episode=str(e), s_push=str(s_push), s_slip="", s_weak_motor="", s_delay="", s_payload="")
        out.append(dict(base, cond="none", fell="1"))
        out.append(dict(base, cond=S.ORS, fell=str(int(s_push > 0.5))))
        out.append(dict(base, cond=S.ORT, fell="1"))
    return out


def test_calibration_boundary_rule():
    txt = S.calib_tables(_calib_rows(), thetas=(0.5, 0.6, 0.9, 1.0), min_n=10)
    assert "40 falls with at least one injected fault" in txt
    # saved when s <= 0.5: strength < 0.5 -> 20/20 = 100 %, < 0.75 -> 20/33 = 61 %, all -> 20/40 = 50 %
    assert "theta = 90%:  b = 0.50" in txt
    assert "theta = 60%:  b = 0.75" in txt
    assert "theta = 50%:  b = 1.00" in txt
    assert "push" in txt and "STOP saved" in txt


def test_pick_release_shortest_time_reaching_90_percent_of_latch():
    tag = "SLOW 0.2 m/s"
    recs = [dict(cond=S.release_name(tag, n), **{"prevented_full_%": v})
            for n, v in ((1, 26.0), (5, 34.0), (10, 44.0), (20, 47.0), (30, 49.0), (60, 50.0))]
    recs.append(dict(cond=S.release_name(tag, "LATCH"), **{"prevented_full_%": 52.0}))
    res = S.pick_release(recs, 0.9)
    assert res[tag][0] == 20 and res[tag][1] == 52.0              # 47.0 >= 0.9 * 52 = 46.8, 44 is not
    assert S.pick_release(recs, 1.01)[tag][0] is None


def test_curve_marks_robots_that_left_the_tile():
    rows = []
    for e in range(4):
        rows.append(dict(episode=str(e), cond="none", fell="1", speed="0.4", n_trig="0", active_s="0", length_s="9"))
        rows.append(dict(episode=str(e), cond="L", fell="0", speed="0.4", n_trig="1", active_s="3", length_s="40" if e < 2 else "25"))
    for e in range(4, 8):
        rows.append(dict(episode=str(e), cond="none", fell="0", speed="0.4", n_trig="0", active_s="0", length_s="40"))
        rows.append(dict(episode=str(e), cond="L", fell="0", speed="0.4", n_trig="0", active_s="0", length_s="40"))
    recs, ep = S.curve_rows(rows)
    L = [x for x in recs if x["cond"] == "L"][0]
    assert ep == pytest.approx(40.0)
    assert L["prevented_%"] == pytest.approx(100.0) and L["prevented_full_%"] == pytest.approx(50.0)   # 2 of the 4 left the tile
    assert L["unknown_left_%"] == pytest.approx(50.0)


def test_crouch_conditions_and_poses():
    import reflex_test_safe as R
    import reflex_test_study2 as S
    C = S.build_conds(False, "crouch")
    names = [c["name"] for c in C]
    assert len(names) == len(set(names))
    for k in ("brace", "crouch", "deep"):
        c = next(c for c in C if c["name"] == S.CR_NAMES[k])
        assert c["chans"] == {"safe": "caution", "brace": "imminent"}
        assert c["off_hold"] == S.LATCH and c["pose"] == k and c["pol"] == "v3"
    assert S.L_STAND in names and S.ORS in names and S.OR_DEEP in names
    o = next(c for c in C if c["name"] == S.OR_DEEP)
    assert o["chans"] == {"brace": "oracle"} and o["lead"] == 50
    # the mild posture is exactly the first test's brace offsets
    base = [0.15, -0.15, 0.15, -0.15] + [0.15] * 4 + [-0.25] * 4
    assert S.POSE_OFFS["brace"] == base
    # lowering grows with the posture, and stays inside the Go2 calf limit (-2.72 rad) from the default -1.5
    for a, b in (("brace", "crouch"), ("crouch", "deep")):
        assert S.POSE_OFFS[b][8] < S.POSE_OFFS[a][8] and S.POSE_OFFS[b][4] > S.POSE_OFFS[a][4]
    assert -1.5 + S.POSE_OFFS["deep"][8] > -2.72


def test_final_variant_conditions_and_primary():
    import reflex_test_study2 as S
    C = S.build_conds(False, "final")
    names = [c["name"] for c in C]
    assert len(names) == len(set(names)) == 8
    assert S.primary_for("final", False) == S.CR_NAMES["crouch"]
    assert S.primary_for("main", False) == S.P3
    for must in (S.R.REF_COMBO, "LIMIT risk speed governor", S.P3, S.L_STAND, S.CR_NAMES["crouch"], S.ORS):
        assert must in names
    lat = next(c for c in C if c["name"] == S.L_STAND)
    cr = next(c for c in C if c["name"] == S.CR_NAMES["crouch"])
    assert lat["off_hold"] == cr["off_hold"] == S.LATCH and cr["pose"] == "crouch"
    rel = next(c for c in C if "release 20 s" in c["name"])
    assert rel["off_hold"] == 1000 and rel["vmax"] == 0.2
    assert all("lat" in c for c in C)


def test_triage_table_sorts_falls_by_the_perfect_warning():
    import reflex_test_study2 as S
    def row(ep, cond, fell, ft="8", acc="6"):
        return dict(episode=str(ep), cond=cond, fell=str(fell), fall_time=ft if fell else "", imp_acc_g=acc, imp_down_mps="1.0")
    rows = []
    # ep 0,1: perfect warning saves them; ep 2,3,4: it does not
    for ep, orc in ((0, 0), (1, 0), (2, 1), (3, 1), (4, 1)):
        rows += [row(ep, "none", 1), row(ep, S.ORS, orc, "9")]
        rows += [row(ep, "design", 0 if ep in (0, 2) else 1, "10", "4")]
    t = S.triage_table(rows, min_pairs=2)
    assert "PREVENTABLE 2 falls,  UNPREVENTABLE 3 falls" in t
    a = t.split("B. UNPREVENTABLE")[0]
    assert "design" in a and "1/2" in a            # design saves ep 0 of the 2 preventable falls
    b = t.split("B. UNPREVENTABLE")[1]
    assert "1/3" in b                               # ... and ep 2 of the 3 unpreventable ones
    assert "-2.00" in b                             # the two remaining unpreventable falls hit softer: 4 g instead of 6 g
