"""reflex_mcnemar.py - paired (McNemar exact) tests on the saved reflex episodes. NumPy/stdlib only, no simulation.

Reads  results/reflex/reflex_<model>_rows.csv  (written by reflex_test.py: one row per episode x condition)
and writes results/reflex/reflex_<model>_mcnemar.txt / .json.

Why paired: every reflex condition was run on exactly the same random episodes, so two conditions can be compared
episode by episode. Only episodes where the two conditions DISAGREE carry information. McNemar's exact test asks:
among those disagreeing episodes, is a 23 : 8 split more lopsided than a fair coin (50 : 50) would give?

Test A  (falls prevented):  among the episodes that FELL without a reflex, COMBO prevented the fall but STOP@caution
        did not (b)  versus  STOP@caution prevented it but COMBO did not (c).
Test B  (net effect, all episodes): COMBO against "no reflex" on ALL episodes. It counts falls prevented (fell without
        reflex, did not fall with COMBO) against falls caused (did not fall without reflex, fell with COMBO).

    python3 mujoco/reflex_mcnemar.py                       # model lstm21
    python3 mujoco/reflex_mcnemar.py --model lstm33
"""
import argparse
import csv
import json
import os
from math import comb

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="lstm21")
ap.add_argument("--rows", default=None, help="rows csv (default results/reflex/reflex_<model>_rows.csv)")
ap.add_argument("--a", default="STOP @ caution", help="reference condition for test A")
ap.add_argument("--b", default="COMBO STOP@caution+BRACE@imminent", help="condition under test")
args = ap.parse_args()
OUTD = os.path.join(ROOT, "results", "reflex")
ROWS = args.rows or os.path.join(OUTD, f"reflex_{args.model}_rows.csv")


def norm(s):
    return " ".join(str(s).split()).lower()


def mcnemar_exact(b, c):
    """two-sided exact p for b : c discordant pairs (binomial test, p0 = 0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


rows = list(csv.DictReader(open(ROWS)))
conds = {}
for r in rows:
    conds.setdefault(norm(r["cond"]), {})[r["episode"]] = int(r["fell"])
need = [norm("none"), norm(args.a), norm(args.b)]
for nm in need:
    if nm not in conds:
        raise SystemExit(f"condition '{nm}' not found. Conditions in the file: {sorted(conds)}")
none, A, B = conds[need[0]], conds[need[1]], conds[need[2]]
eps = sorted(set(none) & set(A) & set(B), key=int)

# Test A: only episodes that fell without a reflex
fallers = [e for e in eps if none[e] == 1]
b_only = sum(1 for e in fallers if B[e] == 0 and A[e] == 1)     # B prevented, A did not
a_only = sum(1 for e in fallers if A[e] == 0 and B[e] == 1)     # A prevented, B did not
pA = mcnemar_exact(b_only, a_only)

# Test B: all episodes, B against no reflex
prevented = sum(1 for e in eps if none[e] == 1 and B[e] == 0)
caused = sum(1 for e in eps if none[e] == 0 and B[e] == 1)
pB = mcnemar_exact(prevented, caused)

lines = [f"PAIRED TESTS ON THE REFLEX EPISODES  model {args.model}  ({len(eps)} paired episodes, {len(fallers)} fell without a reflex)",
         f"source: {os.path.relpath(ROWS, ROOT)}", "",
         f"Test A  among the {len(fallers)} falls without a reflex:  '{args.b.strip()}'  vs  '{args.a.strip()}'",
         f"   prevented only by the first : {b_only}",
         f"   prevented only by the second: {a_only}",
         f"   McNemar exact two-sided p   : {pA:.4f}", "",
         f"Test B  all {len(eps)} episodes:  '{args.b.strip()}'  vs  no reflex",
         f"   falls prevented: {prevented}     falls caused: {caused}     net: {prevented - caused:+d}",
         f"   McNemar exact two-sided p   : {pB:.4g}"]
text = "\n".join(lines)
print(text)
os.makedirs(OUTD, exist_ok=True)
stem = os.path.join(OUTD, f"reflex_{args.model}_mcnemar")
open(stem + ".txt", "w").write(text + "\n")
json.dump({"model": args.model, "episodes": len(eps), "falls_without_reflex": len(fallers),
           "testA": {"first": args.b, "second": args.a, "only_first": b_only, "only_second": a_only, "p": pA},
           "testB": {"condition": args.b, "prevented": prevented, "caused": caused, "net": prevented - caused, "p": pB}},
          open(stem + ".json", "w"), indent=1)
print(f"\nsaved {os.path.relpath(stem, ROOT)}.txt / .json")
