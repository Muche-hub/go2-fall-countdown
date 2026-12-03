"""Recount the two closed-loop tests from their per-episode rows, next to the numbers stored in the result files.

Reads two committed files that Muche's scripts wrote, one row per episode and condition:
- results/reflex/reflex_lstm21_rows.csv: the reflex test, seed 9301, 600 episodes (mujoco/reflex_test.py);
- results/reflex/reflexstudy2_lstm21_seed9303_final_40s_rows.csv: the policy-switch main test, seed 9303, 300
  episodes (mujoco/reflex_test_study2.py).
Every condition was run on the same episodes, so each condition is paired with "none" (no system) by episode.

Imports no package (standard library only) and writes nothing. From the repository root:
    .venv/bin/python scripts/checks/recount_reflex.py

Each line is one recount next to one stored number, with its file and line, then N of N MATCH at the end (exit code 1
if anything differs). The p values are exact two-sided McNemar tests: a binomial test with p0 = 0.5 on the two
discordant counts. A p value matches when it rounds to the stored one, written as the file writes it.

After the checks of the policy-switch test come a few lines that are not checks: the same pairing with the robots
that walked off the terrain tile counted as not prevented (60 against 11, 43.5 % of the falls).

Words, as in the scripts that wrote the summaries:
- prevented: fell without the system, did not fall with it; caused: the reverse;
- healthy: no fault (n_causes 0); started: the reaction switched on at least once (n_trig > 0); see
  mujoco/reflex_test.py, lines 138-139.
"""
import csv
import os
import re
import sys
from math import comb

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROWS_9301 = "results/reflex/reflex_lstm21_rows.csv"
ROWS_9303 = "results/reflex/reflexstudy2_lstm21_seed9303_final_40s_rows.csv"
SUMMARY_9301 = "paper/numbers/reflex/reflex_lstm21_summary.txt"
MCNEMAR_9301 = "paper/numbers/reflex/reflex_lstm21_mcnemar.txt"
SUMMARY_9303 = "results/reflex/reflexstudy2_lstm21_seed9303_final_40s_summary.txt"
TABLES = "docs/policy_switch/paper_compact/tables_ours.tex"
NOTE_269 = "docs/NOTE_brace_269.md"
DT = 0.02  # s per step; first_caution is a step number (mujoco/reflex_test.py, line 233)

NONE = "none"
COMBO = "COMBO STOP@caution+BRACE@imminent"  # stop at CAUTION, brace at IMMINENT (the combined reflex)
STOP = "STOP @ caution"
BRACE = "BRACE @ caution"
SWITCH = "v3 SAFE LATCH + CROUCH @ imminent"  # the safe policy at CAUTION, kept on, crouch at IMMINENT

RESULTS = []


def name(cond):
    """A condition's name with runs of spaces as one space: the file writes "STOP  @ caution"."""
    return " ".join(cond.split())


def load(path):
    """{condition: {episode: row}}."""
    out = {}
    with open(os.path.join(ROOT, path), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_episode = out.setdefault(name(row["cond"]), {})
            if row["episode"] in by_episode:
                raise SystemExit(f"{path}: episode {row['episode']} appears twice for {row['cond']!r}")
            by_episode[row["episode"]] = row
    n_rows = sum(len(v) for v in out.values())
    print(f"  {path}: {n_rows:,} rows, {len(out)} conditions, {len(out[NONE])} episodes without the system")
    return out


def fell(row):
    return row["fell"] == "1"


def paired(rows, cond):
    """(row without the system, row with the condition) for every episode that has both."""
    return [(rows[NONE][e], rows[cond][e]) for e in rows[NONE] if e in rows[cond]]


def against_none(rows, cond):
    """Falls prevented and falls caused by a condition, over every episode that has both rows."""
    pairs = paired(rows, cond)
    prevented = sum(1 for base, r in pairs if fell(base) and not fell(r))
    caused = sum(1 for base, r in pairs if not fell(base) and fell(r))
    return prevented, caused


def only_one(rows, first, second):
    """Among the falls without the system: falls saved only by `first`, and only by `second`."""
    falls = [e for e, base in rows[NONE].items() if fell(base) and e in rows[first] and e in rows[second]]
    only_first = sum(1 for e in falls if not fell(rows[first][e]) and fell(rows[second][e]))
    only_second = sum(1 for e in falls if not fell(rows[second][e]) and fell(rows[first][e]))
    return only_first, only_second, len(falls)


def mcnemar_exact(b, c):
    """Two-sided exact p for b against c discordant pairs (binomial test, p0 = 0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def stored(path, pattern, which=0):
    """The `which`-th line of `path` that matches `pattern` (from 0): the match and "path:line"."""
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        found = [(m, f"{path}:{number}") for number, line in enumerate(f.read().splitlines(), 1)
                 for m in [re.search(pattern, line)] if m]
    if len(found) <= which:
        raise SystemExit(f"{path}: no line {which + 1} matches {pattern!r}")
    return found[which]


def rounds_to(p, text):
    """True if p, rounded as `text` is written, gives `text`: 0.0107, 3.109e-10 or 3.1\\times10^{-10}."""
    text = text.replace("\\times10^{", "e").replace("}", "")
    if "e" in text:
        digits = len(text.split("e")[0].replace(".", ""))
        return float(f"{p:.{digits - 1}e}") == float(text)
    return f"{p:.{len(text.split('.')[1])}f}" == text


def check(label, recount, found, group=1):
    """One recount against one number in a file; `found` is (match, "path:line")."""
    m, where = found
    want = m.group(group)
    ok = str(recount) == want
    RESULTS.append(ok)
    print(f"  {'MATCH  ' if ok else 'DIFFERS'} {label}: {recount}   stored {want} ({where})")


def check_p(label, p, found, group=1):
    m, where = found
    want = m.group(group)
    ok = rounds_to(p, want)
    RESULTS.append(ok)
    print(f"  {'MATCH  ' if ok else 'DIFFERS'} {label}: exact p = {p:.4g}   stored {want} ({where})")


def reflex_test():
    print("\nReflex test, seed 9301 (README: 53 prevented against 21 caused; 23 against 8; bracing 62 and 72)")
    rows = load(ROWS_9301)
    base = list(rows[NONE].values())
    baseline = stored(SUMMARY_9301, r"baseline \(no reflex\): (\d+) falls / (\d+) episodes .*healthy (\d+)")
    check("episodes", len(base), baseline, 2)
    check("falls without a reflex", sum(fell(r) for r in base), baseline, 1)
    check("healthy robots", sum(r["n_causes"] == "0" for r in base), baseline, 3)

    prevented, caused = against_none(rows, COMBO)
    result = stored(MCNEMAR_9301, r"falls prevented: (\d+)\s+falls caused: (\d+)")
    check("combined reflex against no reflex, falls prevented", prevented, result, 1)
    check("combined reflex against no reflex, falls caused", caused, result, 2)
    check_p("combined reflex against no reflex", mcnemar_exact(prevented, caused),
            stored(MCNEMAR_9301, r"McNemar exact two-sided p\s*:\s*(\S+)", which=1))

    only_combo, only_stop, falls = only_one(rows, COMBO, STOP)
    check("combined reflex against stop at CAUTION, falls compared", falls,
          stored(MCNEMAR_9301, r"among the (\d+) falls without a reflex"))
    check("  saved only by the combined reflex", only_combo, stored(MCNEMAR_9301, r"only by the first\s*:\s*(\d+)"))
    check("  saved only by stopping", only_stop, stored(MCNEMAR_9301, r"only by the second\s*:\s*(\d+)"))
    check_p("combined reflex against stop at CAUTION", mcnemar_exact(only_combo, only_stop),
            stored(MCNEMAR_9301, r"McNemar exact two-sided p\s*:\s*(\S+)", which=0))

    pairs = paired(rows, BRACE)
    brace_falls = sum(fell(b) for b, r in pairs)
    stayed_up = len(pairs) - brace_falls
    prevented, caused = against_none(rows, BRACE)
    falls_row = stored(SUMMARY_9301, r"BRACE @ caution\s+(\d+)\s+([\d.]+)%")
    cost_row = stored(SUMMARY_9301, r"BRACE @ caution\s+(\d+)\s+[\d.]+%\s+[\d.]+%\s+([\d.]+)%")
    check("bracing at CAUTION, falls with a row", brace_falls, falls_row, 1)
    check(f"  falls prevented: {prevented} of {brace_falls}, in %", f"{100 * prevented / brace_falls:.1f}",
          falls_row, 2)
    check("  robots that stayed up, with a row", stayed_up, cost_row, 1)
    check(f"  falls caused: {caused} of {stayed_up}, in %", f"{100 * caused / stayed_up:.1f}", cost_row, 2)

    missing = sorted((e for e, r in rows[NONE].items() if fell(r) and e not in rows[BRACE]), key=int)
    print(f"  the {len(missing)} falls with no bracing-at-CAUTION row (first CAUTION and fall, in s):")
    for e in missing:
        r = rows[NONE][e]
        print(f"    episode {e:>3}: first CAUTION {int(r['first_caution']) * DT:.2f}, fell at {float(r['fall_time']):.2f}")
    times = [int(rows[NONE][e]["first_caution"]) * DT for e in missing]
    note = stored(NOTE_269, r"first CAUTION came at ([\d.]+)-([\d.]+) s")
    check("  their first CAUTION, earliest", f"{min(times):.1f}", note, 1)
    check("  their first CAUTION, latest", f"{max(times):.1f}", note, 2)


def switch_test():
    print("\nPolicy-switch main test, seed 9303 (README: 64 prevented against 11 caused; 48 against 5; 34 of 119)")
    rows = load(ROWS_9303)
    base = list(rows[NONE].values())
    baseline = stored(SUMMARY_9303, r"baseline \(no reflex\): (\d+) falls / (\d+) episodes .*healthy (\d+)")
    check("episodes", len(base), baseline, 2)
    check("falls without the system", sum(fell(r) for r in base), baseline, 1)
    check("healthy robots", sum(r["n_causes"] == "0" for r in base), baseline, 3)

    prevented, caused = against_none(rows, SWITCH)
    p = mcnemar_exact(prevented, caused)
    table = stored(TABLES, r"vs no system, (\d+) prevented vs (\d+) caused, net \$\+(\d+)\$, \$p=([^$]+)\$")
    summary = stored(SUMMARY_9303, r"v3 SAFE LATCH \+ CROUCH @ imminent\s+none\s+(\d+)\s+(\d+)\s+(\S+)\s+net \+(\d+)")
    check("switch against no system, falls prevented", prevented, table, 1)
    check("switch against no system, falls caused", caused, table, 2)
    check("switch against no system, net", prevented - caused, table, 3)
    check_p("switch against no system", p, table, 4)
    check("switch against no system, falls prevented", prevented, summary, 1)
    check("switch against no system, falls caused", caused, summary, 2)
    check_p("switch against no system", p, summary, 3)

    only_switch, only_combo, falls = only_one(rows, SWITCH, COMBO)
    p = mcnemar_exact(only_switch, only_combo)
    table = stored(TABLES, r"vs stop \+ brace among the falls, (\d+) vs (\d+) discordant, \$p=([^$]+)\$")
    summary = stored(SUMMARY_9303, r"v3 SAFE LATCH \+ CROUCH @ imminent\s+COMBO\s+(\d+)\s+(\d+)\s+(\S+)")
    print(f"  (switch against the combined reflex, among the {falls} falls without the system)")
    check("  saved only by the switch", only_switch, table, 1)
    check("  saved only by the combined reflex", only_combo, table, 2)
    check_p("switch against the combined reflex", p, table, 3)
    check("  saved only by the switch", only_switch, summary, 1)
    check("  saved only by the combined reflex", only_combo, summary, 2)
    check_p("switch against the combined reflex", p, summary, 3)

    pairs = paired(rows, SWITCH)
    up = [(b, r) for b, r in pairs if not fell(b)]
    healthy = [(b, r) for b, r in up if b["n_causes"] == "0"]
    started = sum(int(r["n_trig"]) > 0 for b, r in up)
    healthy_started = sum(int(r["n_trig"]) > 0 for b, r in healthy)
    cost = stored(SUMMARY_9303, r"v3 SAFE LATCH \+ CROUCH @ imminent\s+(\d+)\s+([\d.]+)%\s+([\d.]+)%\s+([\d.]+)%")
    check("robots that stayed up without the system", len(up), cost, 1)
    check(f"  switch started on {started} of {len(up)}, in %", f"{100 * started / len(up):.1f}", cost, 2)
    check(f"  healthy robots stopped: {healthy_started} of {len(healthy)}, in %",
          f"{100 * healthy_started / len(healthy):.1f}", cost, 3)
    check(f"  falls caused: {caused} of {len(up)}, in %", f"{100 * caused / len(up):.1f}", cost, 4)
    strict_count(rows, prevented, caused)


def left_tile(row, episode_s):
    """True if the robot did not fall but its record ends before the episode does: it walked off the terrain tile."""
    return not fell(row) and float(row["length_s"]) < episode_s - 0.05


def strict_count(rows, prevented, caused):
    """The switch against no system, with the robots that walked off the tile counted as not prevented.

    Information only: these lines are not in the MATCH total. The rule is the one in mujoco/reflex_test_study2.py,
    lines 415 and 421: the episode length is the longest record without the system.
    """
    episode_s = max(float(r["length_s"]) for r in rows[NONE].values())
    pairs = paired(rows, SWITCH)
    falls = sum(fell(base) for base, r in pairs)
    left = sum(1 for base, r in pairs if fell(base) and left_tile(r, episode_s))
    strict = prevented - left
    table = stored(TABLES, r"Ours, never walks again\}\s*&\s*\\textbf\{[\d.]+ \[[\d., ]+\] \(([\d.]+)\)\}")
    print(f"\n  Strict count (information only, not in the MATCH total): episodes of {episode_s:.0f} s; a robot that")
    print("  walked off the 26 m tile did not fall, but its record ends early, so its outcome is unknown.")
    print(f"    of the {prevented} prevented, robots that walked off the tile with the switch on: {left}")
    print(f"    counted as not prevented: {strict} prevented against {caused} caused, "
          f"exact p = {mcnemar_exact(strict, caused):.4g}")
    print(f"    {strict} of {falls} falls = {100 * strict / falls:.1f} %   stored ({table[0].group(1)}) ({table[1]})")


def main():
    print("Inputs")
    reflex_test()
    switch_test()
    print(f"\n{sum(RESULTS)} of {len(RESULTS)} MATCH")
    return all(RESULTS)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
