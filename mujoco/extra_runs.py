"""extra_runs.py - two exploratory overnight runs on the normal recipe episodes (all faults, mixed), re-using
reflex_test_study2.py WITHOUT changing it (its frozen hash stays valid):

  --variants leads    HOW EARLY must the warning come?  perfect warning (safe policy, held) 0.5 / 1 / 2 / 3 s before the
                      fall, next to the real-alarm design.  Answers "the 1-s perfect warning is not a ceiling".
  --variants latency  WHAT IF THE REAL ROBOT SWITCHES LATE?  the design (safe latch at caution + crouch at imminent) with
                      a switching delay of 0 / 100 / 200 / 500 ms (for the real-robot discussion).

    python3 mujoco/extra_runs.py --variants leads   --n 200 --rec_seed 9407 --ep_s 40
    python3 mujoco/extra_runs.py --variants latency --n 200 --rec_seed 9408 --ep_s 40
All tables are the usual Study 2 tables.  Exploratory: no primary test.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import reflex_test_study2 as S  # noqa: E402

LEADS_S = (0.5, 1.0, 2.0, 3.0)
LAT_MS = (0, 100, 200, 500)
DESIGN = S.CR_NAMES["crouch"]


def oracle_name(sec):
    return f"v3 ORACLE SAFE {sec:.1f} s before"          # 1.0 s gives exactly S.ORS, so the ceiling / triage tables work


def lat_name(ms):
    return DESIGN if ms == 0 else f"{DESIGN}, switch {ms} ms late"


def design(**kw):
    c = dict(name=DESIGN, chans={"safe": "caution", "brace": "imminent"}, pol="v3", off_hold=S.LATCH, pose="crouch", lat=0)
    c.update(kw)
    return c


def extra_conds(variant):
    C = [dict(name=S.R.REF_COMBO, chans=dict(S.HAND_CH), lat=0)]
    if variant == "leads":
        C += [design()]
        C += [dict(name=oracle_name(x), chans={"safe": "oracle"}, lead=int(round(x * 50)), pol="v3", lat=0) for x in LEADS_S]
    elif variant == "latency":
        C += [design(name=lat_name(ms), lat=int(round(ms / 20))) for ms in LAT_MS]
        C += [dict(name=S.ORS, chans={"safe": "oracle"}, lead=50, pol="v3", lat=0)]
    else:
        raise ValueError(variant)
    return C


def install():
    """teach reflex_test_study2 the two new variants (in this process only)."""
    orig_bp, orig_bc, orig_pf = S.build_parser, S.build_conds, S.primary_for

    def bp():
        ap = orig_bp()
        for act in ap._actions:
            if act.dest == "variants":
                act.choices = list(act.choices) + ["leads", "latency"]
        return ap

    def bc(have_v4, variant="main", rule="slow", vmax=0.2):
        return extra_conds(variant) if variant in ("leads", "latency") else orig_bc(have_v4, variant, rule, vmax)

    def pf(variant, have_v4):
        return DESIGN if variant in ("leads", "latency") else orig_pf(variant, have_v4)

    S.build_parser, S.build_conds, S.primary_for = bp, bc, pf


if __name__ == "__main__":
    install()
    S.main()
