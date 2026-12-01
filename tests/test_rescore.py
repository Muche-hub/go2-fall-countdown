import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "mujoco"))
import rescore_success as RS
import scenario_study as SC

ROWS = [  # ep0: none walked on (paired ref 0.20); ep1: none fell -> ref by terrain
    {"episode": "0", "cond": "none", "fell": "0", "terrain": "stairs_down", "v_pre": "0.40", "v_last5": "0.20"},
    {"episode": "0", "cond": "D", "fell": "0", "terrain": "stairs_down", "v_pre": "0.40", "v_last5": "0.18"},
    {"episode": "1", "cond": "none", "fell": "1", "terrain": "stairs_down", "v_pre": "0.30", "v_last5": "nan"},
    {"episode": "1", "cond": "D", "fell": "0", "terrain": "stairs_down", "v_pre": "0.30", "v_last5": "0.13"},
]


def test_three_measures():
    own = {(r["episode"], r["cond"]): r for r in RS.rescore(ROWS, "own")}
    med = {(r["episode"], r["cond"]): r for r in RS.rescore(ROWS, "paired+median")}
    fac = {(r["episode"], r["cond"]): r for r in RS.rescore(ROWS, "paired+factor")}
    assert SC.episode_success(own[("0", "D")]) == 0              # 0.18 < 0.8 * 0.40
    assert SC.episode_success(med[("0", "D")]) == 1              # paired: 0.18 >= 0.8 * 0.20
    assert SC.episode_success(fac[("0", "D")]) == 1
    assert SC.episode_success(med[("1", "D")]) == 0              # 0.13 < 0.8 * median 0.20
    assert abs(RS.terrain_factors(RS._by(ROWS))["stairs_down"] - 0.5) < 1e-9
    assert SC.episode_success(fac[("1", "D")]) == 1              # 0.13 >= 0.8 * 0.30 * 0.5
