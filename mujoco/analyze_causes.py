"""Exploratory: which causes of falls does the safe-policy switch prevent? (new file, reads rows csv only)"""
import csv, sys, math, collections

path = sys.argv[1] if len(sys.argv) > 1 else "results/reflex/reflexsafe_lstm21_seed9302_rows.csv"
norm = lambda s: " ".join(s.split())

def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)

by = collections.defaultdict(dict)
for r in csv.DictReader(open(path)):
    by[norm(r["cond"])][int(r["episode"])] = r
base = by["none"]
fell = lambda r: int(float(r["fell"])) == 1

SHOW = [("SAFE-COMBO", "SAFE-COMBO slow@caution+stand@imminent"),
        ("COMBO", "COMBO STOP@caution+BRACE@imminent"),
        ("ORACLE SAFE", "ORACLE SAFE 1.0 s before"),
        ("ORACLE STOP", "ORACLE STOP 1.0 s before")]
SHOW = [(a, norm(b)) for a, b in SHOW]
missing = [b for a, b in SHOW if b not in by]
if missing:
    print("condition names found in file:", sorted(by)); sys.exit("missing: %s" % missing)

def table(title, keyfun, min_falls=1):
    cats = collections.defaultdict(list)
    for ep, r in base.items():
        for k in keyfun(r):
            cats[k].append(ep)
    print("\n== %s ==" % title)
    head = "%-24s %5s %6s" % ("category", "eps", "falls")
    for a, _ in SHOW:
        head += " | %-22s" % (a + " prevented")
    head += " | SAFE-COMBO caused"
    print(head)
    for k in sorted(cats, key=lambda x: -len(cats[x])):
        eps = cats[k]
        falls = [e for e in eps if fell(base[e])]
        if len(falls) < min_falls:
            continue
        line = "%-24s %5d %6d" % (k[:24], len(eps), len(falls))
        for a, c in SHOW:
            kk = sum(1 for e in falls if not fell(by[c][e]))
            lo, hi = wilson(kk, len(falls))
            line += " | %3d/%-3d %4.0f%% [%2.0f,%3.0f]" % (kk, len(falls), 100 * kk / max(len(falls), 1), lo, hi)
        ok = [e for e in eps if not fell(base[e])]
        cs = sum(1 for e in ok if fell(by[SHOW[0][1]][e]))
        line += " | %d/%d" % (cs, len(ok))
        print(line)

table("each single cause (an episode with 2 causes counts in both)", lambda r: r["group"].split("+"))
table("number of causes in the episode", lambda r: ["%s cause(s)" % r["n_causes"]])
table("terrain", lambda r: [r["terrain"]])
table("exact cause combination (groups with >= 8 falls)", lambda r: [r["group"]], min_falls=8)
print("\nExploratory only. Small groups have wide intervals. Brackets = 95% Wilson interval.")
