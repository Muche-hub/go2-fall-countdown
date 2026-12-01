import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "mujoco"))
import map_study as M


def test_cells_and_plan():
    cells = M.map_cells()
    assert len(cells) == 5 * 3 * 3 * 6
    plan, scen = M.map_plan(1140, 9409, cells)
    assert plan == M.map_plan(1140, 9409, cells)[0]
    cnt = {}
    for i, v in scen.items():
        assert plan[i][2] == (v["fault"],) and v["onset"] == 5.0
        cnt[M.cell_key(v["fault"], v["s"], v["dur"], plan[i][1])] = cnt.get(M.cell_key(v["fault"], v["s"], v["dur"], plan[i][1]), 0) + 1
    assert len(cnt) == 270 and min(cnt.values()) >= 4
    assert sum(1 for p in plan if not p[2]) == 57
    assert {v["dur"] for v in scen.values() if v["fault"] == "push"} == {0.3, 1.0, 2.0}
    assert {v["dur"] for v in scen.values() if v["fault"] == "payload"} == {2.0, 5.0, 10.0}


def test_classify():
    assert M.classify(4, 1, 1) == "-"
    assert M.classify(4, 3, 2) == "P"
    assert M.classify(4, 4, 1) == "U"
    assert M.classify(0, 0, 0) == "?"


def _r(ep, cond, fell, f="delay", s="0.65", d="5.0", t="flat", vl="0.35"):
    return {"episode": str(ep), "cond": cond, "fell": str(fell), "sc_fault": f, "sc_s": s, "sc_dur": d, "terrain": t,
            "v_pre": "0.35", "v_last5": vl}


def test_map_tables():
    rows = []
    for ep in range(4):                        # delay 0.65 5 s flat: all fall, best saves 3, design saves 3 and returns
        rows += [_r(ep, "none", 1), _r(ep, M.BEST, 0 if ep < 3 else 1), _r(ep, M.DESIGN, 0 if ep < 3 else 1)]
    for ep in range(4, 8):                     # push 1.0 2 s rough: all fall, none saved
        rows += [_r(ep, "none", 1, "push", "1.0", "2.0", "rough"), _r(ep, M.BEST, 1, "push", "1.0", "2.0", "rough"),
                 _r(ep, M.DESIGN, 1, "push", "1.0", "2.0", "rough")]
    txt, rec = M.map_tables(rows)
    get = lambda f, s, d, t: [x for x in rec if (x["fault"], x["strength"], x["dur_s"], x["terrain"]) == (f, s, d, t)][0]
    a = get("delay", 0.65, 5.0, "flat")
    assert a["label"] == "P" and a["design_succ"] == 3 and a["design_n"] == 4
    assert get("push", 1.0, 2.0, "rough")["label"] == "U"
    assert "PREVENTABLE" in txt and "HOW MANY PREVENTABLE CELLS" in txt
