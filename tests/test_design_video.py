import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "mujoco"))
import design_video as V


def test_pick_rule_is_fixed_and_ordered():
    D = "design"
    rows = []
    for e, (n, d) in enumerate([(1, 0), (0, 0), (1, 1), (1, 0), (1, 0), (1, 1)]):
        rows += [{"episode": str(e), "cond": "none", "fell": str(n)}, {"episode": str(e), "cond": D, "fell": str(d)}]
    assert V.pick_episodes(rows, D, k=2, also_fell=1) == [(0, "prevented"), (3, "prevented"), (2, "still fell")]


def test_status_text():
    st = lambda **k: dict({"caution": False, "imminent": False, "mode": "none", "w_safe": 0.0, "w_brace": 0.0}, **k)
    assert V.status_of(st(), False)[1] == "walk"
    assert V.status_of(st(mode="zero", w_safe=1.0), False)[1] == "caution"
    assert V.status_of(st(w_brace=1.0, w_safe=1.0), True)[1] == "imminent"
    assert V.status_of(st(), True)[1] == "back"
    assert V.ring_of(st(caution=True)) == "caution"


def test_series_and_spans():
    import numpy as np
    assert V.spans([0, 1, 1, 0, 1]) == [(1, 3), (4, 5)]
    st = [dict(caution=c, imminent=False, mode=("zero" if c else "none"), w_safe=(1.0 if c else 0.0), w_brace=0.0,
               cau=0.6, imm=0.2) for c in (False, True, True, False)]
    log = [dict(push_w=np.zeros(3), lag_ms=l, mu=0.9, kg=0.0) for l in (0, 100, 100, 0)]
    s = V.series(log, st, None, True)
    assert list(s["act"]) == [0, 1, 1, 3] and list(s["fault"]) == [False, True, True, False]
    assert list(V.series(log, st, None, False)["act"]) == [0, 0, 0, 0]


def test_pick_terrain_filter():
    D = "design"
    rows = []
    for e, (t, n, d) in enumerate([("flat", 1, 0), ("stairs_up", 1, 0), ("stairs_up", 1, 1), ("stairs_down", 1, 0)]):
        rows += [{"episode": str(e), "cond": "none", "fell": str(n), "terrain": t}, {"episode": str(e), "cond": D, "fell": str(d), "terrain": t}]
    assert V.pick_episodes(rows, D, 1, 1, "stairs_up") == [(1, "prevented"), (2, "still fell")]


def test_pick_fault_filter():
    D = "design"
    rows = []
    spec = [("push", "1.0", "1.0", 1, 0), ("delay", "1.0", "5.0", 1, 0), ("push", "0.65", "1.0", 1, 0), ("push", "1.0", "1.0", 1, 1)]
    for e, (f, s, d, n, x) in enumerate(spec):
        base = {"episode": str(e), "terrain": "flat", "sc_fault": f, "sc_s": s, "sc_dur": d}
        rows += [dict(base, cond="none", fell=str(n)), dict(base, cond=D, fell=str(x))]
    assert V.pick_episodes(rows, D, 5, 5, fault="push") == [(0, "prevented"), (2, "prevented"), (3, "still fell")]
    assert V.pick_episodes(rows, D, 5, 0, fault="push", strength=1.0) == [(0, "prevented")]
    fin = [{"episode": "0", "cond": "none", "fell": "1", "group": "push", "terrain": "flat"},
           {"episode": "0", "cond": D, "fell": "0", "group": "push", "terrain": "flat"},
           {"episode": "1", "cond": "none", "fell": "1", "group": "push+slip", "terrain": "flat"},
           {"episode": "1", "cond": D, "fell": "0", "group": "push+slip", "terrain": "flat"}]
    assert V.pick_episodes(fin, D, 5, 0, fault="push") == [(0, "prevented")]


def test_pick_story_one_example_per_region():
    D, B = "design", "best"
    rows = []
    def ep(e, s, d, nf, nr, df, dr, bf=None):
        base = {"episode": str(e), "sc_fault": "payload", "sc_s": str(s), "sc_dur": str(d), "terrain": "flat"}
        rows.append(dict(base, cond="none", fell=str(nf), reason=nr))
        rows.append(dict(base, cond=D, fell=str(df), reason=dr))
        if bf is not None:
            rows.append(dict(base, cond=B, fell=str(bf), reason=""))
    ep(0, 0.1, 2.0, 0, "", 0, "")                         # copes box
    ep(1, 0.1, 2.0, 0, "", 0, "")
    ep(2, 1.0, 5.0, 1, "tilt", 0, "", 0)                  # preventable box
    ep(3, 1.0, 5.0, 1, "tilt", 1, "contact", 0)
    ep(4, 2.0, 10.0, 1, "tilt", 1, "tilt", 1)             # not preventable box
    ep(5, 2.0, 10.0, 1, "tilt", 1, "contact", 1)
    assert V.pick_story(rows, D, B, "payload") == [(0, "-", 0.1, 2.0), (2, "P", 1.0, 5.0), (5, "U", 2.0, 10.0)]


def test_pick_story_terrain_filter():
    D, B = "design", "best"
    rows = []
    for e, t, nf, df in [(0, "flat", 1, 0), (1, "stairs_up", 0, 0), (2, "stairs_up", 0, 0)]:
        base = {"episode": str(e), "sc_fault": "delay", "sc_s": "1.0", "sc_dur": "5.0", "terrain": t}
        rows += [dict(base, cond="none", fell=str(nf), reason="tilt" if nf else ""), dict(base, cond=D, fell=str(df), reason=""),
                 dict(base, cond=B, fell="0", reason="")]
    assert V.pick_story(rows, D, B, "delay", "stairs_up") == [(1, "-", 1.0, 5.0)]
