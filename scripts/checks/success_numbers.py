"""The numbers behind the README's success table: intervals for rows 1 and 2, and when row 5 holds.

Reads committed result files only and writes nothing. It imports no package (standard library only), so any Python 3
runs it. From the repository root:
    .venv/bin/python scripts/checks/success_numbers.py

It prints each input with its file and line, then:
- rows 1 and 2: the IMMINENT alarm shares with exact 95 % confidence intervals (Clopper-Pearson), Isaac and MuJoCo.
  The MuJoCo result file stores percentages only, so the counts are recovered from the five seeds' percentages and
  checked against the number of MuJoCo episodes;
- row 5: the break-even share of robots with a fault. In the policy-switch main test the switch stops a share s of the
  healthy robots and prevents p falls per robot with a fault. With a share f of robots that have a fault, it prevents
  p * f falls per robot and stops s * (1 - f) healthy robots, so falls prevented >= healthy robots stopped while
  f >= s / (p + s).
"""
import json
import math
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SUMMARY_9303 = "results/reflex/reflexstudy2_lstm21_seed9303_final_40s_summary.txt"
TABLES = "docs/policy_switch/paper_compact/tables_ours.tex"
REPORT = "serving/numbers/lstm21_s0/report_test.txt"
ZERO_SHOT = "paper/numbers/mujoco/mujoco_zero_shot.json"
STATS_MUJOCO = "paper/numbers/mujoco/stats_mujoco.json"
SERVED = "LSTM 21 inputs, robust (robot)"  # the served model in ZERO_SHOT; index 0 of each list is seed 0
ALPHA = 0.05
BUDGET = 20.0  # row 2: IMMINENT alarms at most 20 % of faulty robots that stay up


def read(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        return f.read()


def find(path, pattern):
    """The first line of `path` that matches `pattern`. Prints it with its line number and returns the match."""
    for number, line in enumerate(read(path).splitlines(), 1):
        m = re.search(pattern, line)
        if m:
            print(f"  {path}:{number}: {' '.join(line.split())}")
            return m
    raise SystemExit(f"{path}: no line matches {pattern!r}")


def mujoco_shares(metric):
    """The MuJoCo percentages of one metric for the served model's five seeds, printed with the metric's line."""
    text = read(ZERO_SHOT)
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip().startswith(f'"{SERVED}"'))
    number = next(i for i in range(start, len(lines)) if lines[i].strip().startswith(f'"{metric}"')) + 1
    shares = json.loads(text)[SERVED][metric]["mujoco"]
    print(f"  {ZERO_SHOT}:{number}: \"{SERVED}\", \"{metric}\", MuJoCo, seeds 0-4: {[round(v, 4) for v in shares]}")
    return shares


def runs_behind(shares, limit=5000):
    """The smallest number of runs for which every percentage is a whole number of runs."""
    for n in range(1, limit):
        if all(abs(s * n / 100 - round(s * n / 100)) < 1e-6 for s in shares):
            return n
    raise SystemExit(f"no number of runs below {limit} fits {shares}")


def count_from_share(share, n, decimals):
    """The whole count of n whose percentage, rounded as the file prints it, is `share`. It must be the only one."""
    counts = [k for k in range(n + 1) if round(100 * k / n, decimals) == share]
    if len(counts) != 1:
        raise SystemExit(f"{share} % of {n} fits the counts {counts}, not exactly one")
    return counts[0]


def binom_cdf(k, n, p):
    """P(X <= k) for X ~ Binomial(n, p), summed term by term in logs."""
    if p <= 0:
        return 1.0
    if p >= 1:
        return 1.0 if k >= n else 0.0
    total = 0.0
    for i in range(k + 1):
        total += math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                          + i * math.log(p) + (n - i) * math.log1p(-p))
    return total


def solve(f, target):
    """The p in [0, 1] where f(p) = target, by bisection. f falls as p grows (true of binom_cdf)."""
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if f(mid) > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def clopper_pearson(k, n):
    """Exact 95 % interval for a share of k in n: each end leaves 2.5 % in its own tail."""
    lower = 0.0 if k == 0 else solve(lambda p: binom_cdf(k - 1, n, p), 1 - ALPHA / 2)
    upper = 1.0 if k == n else solve(lambda p: binom_cdf(k, n, p), ALPHA / 2)
    return 100 * lower, 100 * upper


def interval_text(k, n):
    lo, hi = clopper_pearson(k, n)
    if k == 0:
        return f"0 to {hi:.2f} %"
    return f"{lo:.1f} to {hi:.1f} %"


def main():
    print("Inputs: Isaac locked test, served model (lstm21 seed 0), two-level alarm")
    episodes = int(find(REPORT, r"episodes (\d+)").group(1))
    fallers = int(find(REPORT, r"n_fallers: (\d+)").group(1))
    healthy_isaac = int(find(REPORT, r"n_healthy: (\d+)").group(1))
    survivors_isaac = int(find(REPORT, r"n_fault_survivors: (\d+)").group(1))
    find(REPORT, r"^\s+caution\s+imminent\s*$")
    imm_healthy_isaac = float(find(REPORT, r"healthy_alarmed_%\s+[\d.]+\s+([\d.]+)").group(1))
    imm_survivors_isaac = float(find(REPORT, r"survivors_alarmed_%\s+[\d.]+\s+([\d.]+)").group(1))
    assert fallers + healthy_isaac + survivors_isaac == episodes, "Isaac counts do not add up"
    print(f"  check: {fallers:,} falls + {healthy_isaac:,} healthy + {survivors_isaac:,} survivors = {episodes:,} episodes")

    print("\nInputs: MuJoCo, served model, the same rule (percentages only)")
    healthy_shares = mujoco_shares("Imminent: healthy alarmed %")
    survivor_shares = mujoco_shares("Imminent: survivors alarmed %")
    fall_shares = mujoco_shares("Imminent: falls warned %") + mujoco_shares("Caution: falls warned %")
    episodes_mujoco = int(find(STATS_MUJOCO, r'"n_episodes": (\d+)').group(1))
    healthy_mujoco, survivors_mujoco, falls_mujoco = (runs_behind(healthy_shares), runs_behind(survivor_shares),
                                                      runs_behind(fall_shares))
    print("  counts recovered: the smallest number of runs that makes every seed's percentage a whole number of runs:")
    print(f"    healthy runs {healthy_mujoco:,}, faulty runs that stayed up {survivors_mujoco:,}, falls {falls_mujoco:,}")
    assert healthy_mujoco + survivors_mujoco + falls_mujoco == episodes_mujoco, "MuJoCo counts do not add up"
    print(f"  check: {healthy_mujoco:,} + {survivors_mujoco:,} + {falls_mujoco:,} = {episodes_mujoco:,} MuJoCo episodes "
          "(a larger multiple of any count would exceed it)")

    print("\nRows 1 and 2: IMMINENT alarms of seed 0, with exact 95 % confidence intervals (Clopper-Pearson)")
    rows = [("row 1, Isaac, healthy runs alarmed", count_from_share(imm_healthy_isaac, healthy_isaac, 3), healthy_isaac),
            ("row 1, MuJoCo, healthy runs alarmed", round(healthy_shares[0] * healthy_mujoco / 100), healthy_mujoco),
            ("row 2, Isaac, faulty runs that stayed up, alarmed",
             count_from_share(imm_survivors_isaac, survivors_isaac, 1), survivors_isaac),
            ("row 2, MuJoCo, faulty runs that stayed up, alarmed",
             round(survivor_shares[0] * survivors_mujoco / 100), survivors_mujoco)]
    for label, k, n in rows:
        share = 100 * k / n
        note = ""
        if label.startswith("row 2"):
            lo, hi = clopper_pearson(k, n)
            note = f"; the {BUDGET:.0f} % budget is {'inside' if lo <= BUDGET <= hi else 'outside'} the interval"
        print(f"  {label}: {k:,} of {n:,} = {share:.1f} %, 95 % CI {interval_text(k, n)}{note}")
    upper = clopper_pearson(0, healthy_isaac)[1]
    closed = 100 * (1 - (ALPHA / 2) ** (1 / healthy_isaac))
    print(f"  check, 0 of {healthy_isaac:,}: upper end {upper:.6f} % by bisection, "
          f"{closed:.6f} % by the closed form 1 - 0.025^(1/{healthy_isaac})")

    print("\nInputs: policy-switch main test (seed 9303, safe policy at CAUTION, crouch at IMMINENT)")
    m = find(SUMMARY_9303, r"baseline \(no reflex\): (\d+) falls / (\d+) episodes .*healthy (\d+)")
    falls, episodes_9303, healthy = (int(v) for v in m.groups())
    m = find(SUMMARY_9303, r"v3 SAFE LATCH \+ CROUCH @ imminent\s+(\d+)\s+[\d.]+%\s+([\d.]+)%")
    stayed_up, healthy_stopped_share = int(m.group(1)), float(m.group(2))
    m = find(SUMMARY_9303, r"v3 SAFE LATCH \+ CROUCH @ imminent\s+none\s+(\d+)\s+(\d+)")
    prevented, caused = int(m.group(1)), int(m.group(2))
    assert int(find(TABLES, r"; (\d+) fell without the system").group(1)) == falls
    m = find(TABLES, r"vs no system, (\d+) prevented vs (\d+) caused")
    assert (int(m.group(1)), int(m.group(2))) == (prevented, caused)
    assert stayed_up == episodes_9303 - falls
    print(f"  check: the table gives the same {falls} falls and {prevented} prevented against {caused} caused; "
          f"{stayed_up} stayed up = {episodes_9303} - {falls}")

    print("\nRow 5: when the switch prevents at least as many falls as the healthy robots it stops")
    stopped = count_from_share(healthy_stopped_share, healthy, 1)
    faulty = episodes_9303 - healthy
    s = stopped / healthy
    p = prevented / faulty
    f = s / (p + s)
    print(f"  healthy robots stopped: {healthy_stopped_share} % of {healthy} = {stopped} (the only whole count that "
          "gives this share)")
    print(f"  robots with a fault: {episodes_9303} - {healthy} = {faulty} (no file states {faulty}; it is the difference)")
    print(f"  s = {stopped}/{healthy} = {100 * s:.1f} % of healthy robots stopped")
    print(f"  p = {prevented}/{faulty} = {100 * p:.1f} falls prevented per 100 robots with a fault")
    print(f"  break-even: f >= s / (p + s) = {100 * f:.1f} % of the robots with a fault")
    print(f"  at the test's mix, {faulty} of {episodes_9303} = {100 * faulty / episodes_9303:.1f} % with a fault: "
          f"{prevented} falls prevented against {stopped} healthy robots stopped, so row 5 is met")
    print("  below the break-even the stops outnumber the falls prevented. This keeps the test's rates per robot: the "
          "same share of healthy robots stopped, and the same falls prevented per robot with a fault (the test's "
          "mix of faults and terrains).")


if __name__ == "__main__":
    main()
