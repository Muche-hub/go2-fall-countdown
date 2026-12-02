"""Check every evidence pointer in EVIDENCE.md, the README's "Start here" section and docs/review_log.md.

For each `file:line` or `file:first-last` pointer (in backticks): the file exists, the lines exist, and they show the
expected text kept in EXPECT below. Also: markdown links and their #anchors resolve, paths in backticks exist
(also the repository paths inside a command in backticks), and commit hashes in backticks exist in git. In a
review-log row about the first repository (Muche-hub/go2-fall-prediction), its commit hashes and results/ paths are
skipped, because they are not in this repository. External links are not opened (no network).

Run from the repository root (a few seconds, no Docker):
    .venv/bin/python scripts/checks/check_evidence.py
It prints each failure, then ALL PASSED or the number of failures, and exits with 1 if anything failed.
The logic for the review log is ported from the contributions check that Rakan ran before committing it.
"""
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SOURCES = ["EVIDENCE.md", "README.md", "docs/review_log.md"]  # in README.md, only the "Start here" section
FIRST_REPO = "first repository"
EXTENSIONS = (".py", ".md", ".txt", ".csv", ".json", ".tex", ".npz", ".yml", ".toml")

POINTER = re.compile(r"`([\w./-]+):(\d+)(?:-(\d+))?`")
LINK = re.compile(r"\]\(([^)\s]+)\)")
CODE = re.compile(r"`([^`]+)`")
FENCE = re.compile(r"```.*?```", re.S)  # a fenced code block; its three backticks would upset CODE
COMMIT = re.compile(r"[0-9a-f]{7}")

# What each pointer must show. A string must appear in the pointed lines; a pair (first, last) must appear in the
# first and in the last pointed line, so a range that moves by one line fails. Whitespace runs count as one space.
EXPECT = {
    # README "Start here" and EVIDENCE.md
    "README.md:23-56": ("## Start here", "its own outcome there is not measured"),
    "README.md:52-56": ("- **m02125 end to end.**", "its own outcome there is not measured."),
    "README.md:60-63": ("reacts to a fall only once balance is already lost", "operator to do something about it."),
    "README.md:65-74": ("**How it is handled today.**", "disturbances and faults are what our simulated episodes contain."),
    "README.md:70": "How often a Go2 falls in normal use is not well documented.",
    "README.md:76-83": ("- **Who would use it.**", "not the ground ahead."),
    "README.md:84-88": ("- **Why not a simple rule.**", "than hand-written rules [8]."),
    "README.md:89-98": ("- **Today's practice, where it can be tested.**",
                        "so the threshold settings do not explain the gap."),
    "README.md:94-95": "The operator's judgement cannot be run in simulation, so it is not tested.",
    "docs/policy_switch/paper_compact/tables_ours.tex:8": r"300 new episodes (seed 9303, 40\,s, mixed faults that never go "
                                                          r"away, six terrains); 138 fell without the system.",
    "README.md:119-125": ("| Condition | Why it matters |",
                          "| The reaction wired to CAUTION prevents at least as many falls as the healthy robots"),
    "README.md:125": "| The reaction wired to CAUTION prevents at least as many falls as the healthy robots it stops",
    "README.md:136-137": ("The fifth was written on 2 Dec, after the results", "for the third."),
    "README.md:139-140": ("The number of healthy robots in the test", "so at most 46 were stopped (28.6 % of 162)."),
    "README.md:365-367": ("The stop is only worth it where a stop is cheap",
                          "it stopped 72 of the 162 robots that would have stayed up."),
    "README.md:370-374": ("- **Withdraw the recommendation** if", "so this condition may fail."),
    "docs/policy_switch/paper_compact/tables_ours.tex:30":
        r"Cost of latching: 28.6\% of healthy robots got a caution alarm",
    "README.md:39-41": ("over all MuJoCo runs the tilt rule's median warning",
                        "against 26.4 % (`paper/numbers/mujoco/mujoco_zero_shot.json`)."),
    "README.md:46-49": ("- **Strongest claim.** At CAUTION the main model (lstm33", "11 (MuJoCo;"),
    "README.md:129-133": ("Its reason comes from bracing, which", "so it does not support 0.5 s for the switch."),
    "README.md:291-294": ("Re-tuning the thresholds on about 100 healthy walks brought CAUTION's false alarms down",
                          "So it is a plan for the real robot, not a tested fix"),
    "README.md:333-335": ("In MuJoCo this brought CAUTION's false alarms from 38 % to about 16 %, but IMMINENT alarms",
                          "never with the served rule"),
    "README.md:300-306": ("- **Latency.** On a laptop, one prediction step takes about 4 ms",
                          "It has not been timed on the Go2's own computer."),
    "serving/README.md:507-511": ("R13 is PASS by the rule fixed before the run",
                                  "Whether that early crouch helps or hurts was not simulated."),
    "serving/README.md:552-553": ("The probe script and its output were kept outside the repository",
                                  "these numbers cannot be checked from the files here."),
    "serving/README.md:557-559": ("the two committed runs gave a median",
                                  "occasional single call can still take more than 20 ms."),
    "serving/README.md:563-566": ("**A late answer.**", "This has not been tested."),
    "serving/README.md:476-478": ("On 2 Dec 2026 pytest passed (163 tests", "only text files in serving/."),
    "CLAUDE.md:428": "pytest: 85 passed in 130 s, with the one starlette warning (the count on 25 Nov; 163 tests since",
    "CLAUDE.md:445": ("- The 23 Nov review is done; its notes (`.scratch/review/REVIEW.md`) stayed outside the repository.",
                      "which has since been merged into main."),
    "scripts/checks/check_reliability.py:58": "batch B task file (30 Nov 2026, kept outside the repository)",
    "README.md:123": "| 90.8 % (met) | not computed with the served rule |",
    "README.md:124": "safe-policy switch: 64 prevented, 11 caused, p < 0.001 (met)",
    "README.md:127-140": ("The first two rows are the IMMINENT budget",
                          "so at most 46 were stopped (28.6 % of 162). Sources:"),
    "README.md:128-129": ("The third was written down at the end of the project",
                          "so it is a check, not a target fixed in advance."),
    "README.md:149-154": ("**Who acts on the alarm.**", "so we use them only as rough limits."),
    "README.md:185": "37.5 % on the held-out half, 48.9 % after training on both simulators",
    "README.md:211": "- **Training condition matters for the MLP.**",
    "README.md:221-228": ("1. **Data (Isaac Lab).**", "after the fall or after the recording ends: censoring"),
    "README.md:240-261": ("### Model selection", "- **Baselines.** Logistic regression has one configuration"),
    "README.md:249-254": ("- **Why the LSTM and not the TCN.**", "matched comparison is post hoc"),
    "README.md:255": "- **Survival head or plain yes/no classifier.** Post hoc, on the already-used locked test set",
    "README.md:263-280": ('### Locked test set: what "locked" means here',
                          "nothing in the served model was tuned on MuJoCo data."),
    "README.md:274-275": ("The sensor-ablation results on the test set already existed when the 21-input model was "
                          "designed", "choice may have been informed by them."),
    "README.md:284": "Our constraint is the gap between simulation and the real robot",
    "README.md:288-290": ("- **Shift to a new simulator.**",
                          "the served model's CAUTION alarms 26.4 % of healthy runs instead of 12.0 %."),
    "README.md:307-308": ("delaying the switch by 100 ms barely changed the falls prevented (52 % to 51 %)",
                          "500 ms lowered it to 43 %"),
    "README.md:309-317": ("- **Where the system stays useful.**", "only protection."),
    "README.md:319-358": ("## Responsible use", "so the operator can see how sure the model is."),
    "README.md:324-326": ("A fall can damage the robot and its surroundings and injure operators and bystanders",
                          "the robot is doing."),
    "README.md:334-335": ("measured with a coarser alarm check", "threshold_retune_lstm21.json"),
    "README.md:336-337": ('- **Missed falls.** "Sinking" falls',
                          "IMMINENT warns 36.5 % of them, against 96.8 % of tipping falls."),
    "README.md:360-374": ("## Recommendation", "so this condition may fail."),
    "README.md:368-369": ("- **Keep the current practice**", "IMMINENT warns only 36.5 % of them"),
    "README.md:376-391": ('**How we got to "gentle actions only".** The first version of the reflex test (commit 63d2b25)',
                          "(48 episodes saved only by the switch, 5 only by the reflex; p < 0.001)."),
    "README.md:378": "- **Bracing** (a wide, slightly crouched stance) prevented 62 falls but made 72 robots fall",
    "README.md:396-409": ("## Serving: API and web page", "the latency are in [serving/README.md](serving/README.md)."),
    "README.md:450": "| Recorded episodes (Isaac, MuJoCo), caches | no (size).",
    "README.md:450-451": ("| Recorded episodes (Isaac, MuJoCo), caches | no (size).",
                          "lstm33 and baseline checkpoints | no. Ask the authors. |"),
    "README.md:454-504": ("## Reproducing", "```"),
    "README.md:513": "- [ ] Real-robot test (shadow mode first, then safe pushes, slips and falls). **Not measured:** "
                     "sim-to-real shift.",
    "README.md:538-553": ("## Who did what", "Each author answers questions about their own half"),
    "serving/README.md:44-59": ("## Run it with Docker", "Stop and remove them with `docker compose down`."),
    "serving/README.md:253": "or upload an `.npz` in the same format",
    "serving/README.md:327-329": ("This model was trained after the locked test set was first opened",
                                  "look at unseen data."),
    "serving/README.md:342-343": ("| Healthy runs alarmed | 12.0% | 26.4% | 0.0% | 0.0% |",
                                  "| Faulty runs that stayed up, alarmed | 93.3% | (not in the file) | 19.7% | 23.1% |"),
    "serving/README.md:351-352": ("| tipping | 100.0% | 96.8% | 0.40 s |", "| sinking | 95.5% | 36.5% | 0.23 s |"),
    "serving/README.md:446-458": ("### Checks against the running containers", "```"),
    "serving/README.md:480-527": ("## Reliability", "exactly where the old one stopped."),
    "serving/README.md:518-521": ("- **Hand over after longer gaps.**", "it has not been tested on a robot."),
    "serving/README.md:555-559": ("**How to read this.** The 20 ms budget is met in-process",
                                  "occasional single call can still take more than 20 ms."),
    "serving/latency.txt:132": "HTTP /predict/window 7.77 8.98 10.86 0 0",
    "serving/reliability.txt:119-150": ("R9 Front-left and front-right legs swapped", "Result: PASS"),
    "serving/reliability.txt:152-174": ("R10 Live stream, one sample missing, and the client sends it as NaN",
                                        "Result: PASS"),
    "serving/reliability.txt:252-264": ("R14 The API restarts in the middle of a run", "Result: PASS"),
    "tests/data/runs.csv:24": "m02125.npz,falls,rough,push,5.808,1,7.02,6.12,6.32",
    "tests/test_reference.py:66": "def test_first_alarm_times(model, runs):",
    "tests/test_reference.py:86": "def test_chances_match_traces(model, runs):",
    "tests/test_window.py:43": "def test_window_matches_run(model):",
    "train/prepare.py:11": "Split: by EPISODE (never by step)",
    "train/evaluate.py:654": 'ck = torch.load(os.path.join(run_dir, "best.pt")',
    "mujoco/split_fall_type.py:36-37": ('print(f"MuJoCo fallers: tipping', "(payload alone: tipping"),
    "paper/numbers/isaac/final_test.csv:19": "Caution: warned >= 1 s [%],66.2±1.0,57.5±0.4,57.2±0.6,64.7±0.8,46.8±0.1",
    "paper/numbers/studies/wide_summary.txt:4-5": ("21 robot IMU+joints (existing) 5 0.953",
                                                   "33 main model (existing) 5 0.955"),
    "paper/numbers/studies/both_summary.txt:24-27": ("33 Isaac only (existing) 5 0.926 +-0.004 0.819 +-0.002 93.7 "
                                                     "+-0.9 37.5",
                                                     "33 both, 100 % MuJoCo train 5 0.942 +-0.005 0.839 +-0.006 "
                                                     "96.8 +-0.9 48.9"),
    "paper/numbers/reflex/reflex_lstm21_summary.txt:10": "BRACE @ caution 269 23.0% [ 18.4, 28.4]",
    "paper/numbers/reflex/reflex_lstm21_summary.txt:37": "BRACE @ caution 321 41.4% 24.3% 22.4%",
    "paper/numbers/reflex/reflex_lstm21_mcnemar.txt:4-7": ("Test A among the 279 falls without a reflex",
                                                           "McNemar exact two-sided p : 0.0107"),
    "paper/numbers/reflex/reflex_lstm21_mcnemar.txt:9-11": ("Test B all 600 episodes",
                                                            "McNemar exact two-sided p : 0.0002565"),
    "docs/MATCHED_ALARM_RESULT.md:27-31": ("| LSTM | 3.0 -> 57.7 |", "| Tilt rule | 0.6 -> 31.4 |"),
    "docs/PLAIN_CLASSIFIER_RESULT.md:14-17": ("| AUROC 0.5 s | 0.9868 | 0.9858 | +0.0010",
                                              "| AUROC 3 s | 0.8612 | 0.8467 | +0.0146"),
    "docs/policy_switch/README.md:21": "**46.4% [38.3, 54.7]** (43.5% strict); causes 6.8% new falls; 64 prevented "
                                       "vs 11 caused",
    "docs/policy_switch/README.md:30": "28.6% of healthy robots in the main test got a caution alarm and stood still",
    "docs/policy_switch/README.md:49": "The raw per-episode result files are not in the repo",
    "docs/policy_switch/paper_compact/tables_ours.tex:20": r"\textbf{46.4 [38.3, 54.7] (43.5)} & 6.8",
    "docs/policy_switch/paper_compact/tables_ours.tex:28": "vs no system, 64 prevented vs 11 caused",
    "scripts/checks/check_page.py:9-10": ("- three uploads", "and four bad uploads, each with one clear error."),
    "serving/numbers/lstm21_s0/report_test.txt:91-104": ("6) Two-level alarm (hold 5 steps",
                                                        "false_alarms_per_hour_healthy 29.4 0.000"),
    # docs/review_log.md (also used by EVIDENCE.md where the same pointer appears)
    "serving/README.md:550-552": "p99 of 8.97, 10.72 and 11.68 ms. One of those calls took 30.9 ms.",
    "CLAUDE.md:323": "The review (finding m7",
    "CLAUDE.md:423": "m8: both images rebuilt from the m7 commit 5566769",
    "serving/reliability.txt:129": "First-alarm times changed: 33 of 60",
    "serving/reliability.txt:144-149": "Follow-up, added 30 Nov 2026 after the first run: Rakan checked whether the "
                                       "swap can be seen in the mean FL_hip - FR_hip angle. Over every 100-step window "
                                       "of the 30 correct runs (falls up to the fall), the front mean drops below 0 in "
                                       "11 of 30 runs",
    "README.md:348-352": "- **Wrong inputs.** The model expects 21 sensor values in a fixed order and fixed units. "
                         "Joint angles sent as offsets, or gravity in m/s², produce a warning, and a rate other than "
                         "50 Hz is rejected. Joints in the wrong order cannot be detected while walking: with the "
                         "front legs swapped left and right, no warning appears and 33 of 60 first-alarm times change "
                         "in our 30 test runs. So the order should be checked once at start-up, with the robot "
                         "standing, where it is easy to see ([serving/README.md](serving/README.md#reliability)).",
    "serving/README.md:521-523": "**Check the joint order once, at start-up.**",
    "serving/reliability.txt:180-182": "changes the chances by less than 0.01",
    "serving/reliability.txt:183-187": "Warnings before the fall changed: 0 of 40",
    "serving/reliability.txt:191": "Result: DIFFERS",
    "README.md:251-256": "- **Survival head or plain yes/no classifier.** Post hoc",
    "README.md:354-355": "Holding the last value, as in training, lost no warning for gaps up to 0.1 s",
    "README.md:161": "no joint velocities. A sensor ablation showed",
    "paper/numbers/mujoco/mujoco_zero_shot.txt:94": "Caution: healthy alarmed % 9.663±0.198 12.5±0.1",
    "README.md:205": "| Tilt rule (2 features) | 0.840 | 0.603 | 9.7 % | 42.4 | 86.2 % | 0.833 | 12.5 % |",
    "README.md:183": "[`serving/latency.txt`](serving/latency.txt), [`serving/README.md#latency`]",
    "README.md:248": "We chose 2 s because",
    "README.md:432": "serving: 89 tests",
    "README.md:424": "the first set (v1) is in archive/paper_figures_v1/",
    "docs/MATCHED_ALARM_RESULT.md:7-9": "(LogReg 17 %, TCN and MLP about 4 %)",
    "README.md:195-197": "is in `docs/MATCHED_ALARM_RESULT.md`",
    "mujoco/go2_mj.py:21": 'POLICY = os.path.join(HERE, "policy_15998.npz")',
    "docs/policy_switch/README.md:38": "MuJoCo needs Unitree's scene file at "
                                       "`~/unitree_mujoco/unitree_robots/go2/scene.xml` (clone `unitree_mujoco`)",
    "README.md:426-427": "├── docs/ result write-ups (matched alarm, plain classifier), effort, review log, sources, "
                         "policy_switch/ ├── prereg/ study plans and hashes of the study files (*.sha256)",
    "docs/policy_switch/README.md:43": "tests/test_reflex_safe.py tests/test_design_video.py`",
    "README.md:105": "In the main test, planned before it was run",
    "prereg/PREREG_final_9303.md:3": "Written on 2026-11-29, BEFORE seed 9303 was run.",
    "README.md:134-136": "but it was only committed on 1 Dec, in the same pull request as the results, so git cannot "
                         "show that it was written before the run.",
    "serving/README.md:425-427": "163 in total",
    "README.md:276-277": "- Two later runs scored it again, both reported as post hoc: the matched false-alarm "
                         "comparison (`docs/MATCHED_ALARM_RESULT.md`) and the plain classifier "
                         "(`docs/PLAIN_CLASSIFIER_RESULT.md`).",
    "serving/README.md:306-308": ("From [`numbers/lstm21_s0/report_test.txt`](numbers/lstm21_s0/report_test.txt), "
                                  "section 6", "The thresholds are in `numbers/lstm21_s0/operating.json`."),
    "serving/api.py:59-60": ('"source": "locked test set, 2,816 Isaac episodes, simulation only "',
                             '"(serving/numbers/lstm21_s0/report_test.txt section 6)",'),
    "README.md:141-142": ("- Isaac: [`serving/numbers/lstm21_s0/report_test.txt`]",
                          "the model card in [`serving/README.md`](serving/README.md));"),
}

FAILS = []


def fail(source, what):
    print(f"FAIL  {source}: {what}")
    FAILS.append(what)


def flat(text):
    """Whitespace runs as one space."""
    return " ".join(text.split())


def read_lines(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        return f.read().splitlines()


def slug(heading):
    """GitHub's anchor for a heading: lower case, punctuation removed, spaces as hyphens."""
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


def anchors_of(path):
    """The anchors of a markdown file's headings (outside code blocks)."""
    found, in_code = set(), False
    for line in read_lines(path):
        if line.startswith("```"):
            in_code = not in_code
        m = re.match(r"^#{1,6} (.+)$", line)
        if m and not in_code:
            found.add(slug(m.group(1)))
    return found


def units(source):
    """The text to check in each source, in pieces: a review-log row can be about the first repository."""
    lines = read_lines(source)
    if source == "README.md":
        start = lines.index("## Start here")
        end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith("## "))
        return [FENCE.sub(" ", "\n".join(lines[start:end]))]
    if source == "docs/review_log.md":
        return [line for line in lines if line.startswith("|") and not line.startswith("|---")]
    return lines


def check_pointer(source, path, first, last):
    key = f"{path}:{first}" + (f"-{last}" if last else "")
    if key not in EXPECT:
        return fail(source, f"{key}: no expected text in EXPECT")
    if not os.path.isfile(os.path.join(ROOT, path)):
        return fail(source, f"{key}: file not found")
    lines = read_lines(path)
    lo, hi = int(first), int(last or first)
    if not 1 <= lo <= hi <= len(lines):
        return fail(source, f"{key}: lines {lo}-{hi} not in the file ({len(lines)} lines)")
    want = EXPECT[key]
    if isinstance(want, tuple):
        ok = flat(want[0]) in flat(lines[lo - 1]) and flat(want[1]) in flat(lines[hi - 1])
        shown = f"'{want[0][:50]}' ... '{want[1][:50]}'"
    else:
        ok = flat(want) in flat(" ".join(lines[lo - 1:hi]))
        shown = f"'{want[:60]}'"
    if not ok:
        fail(source, f"{key} does not show {shown}")


def check_link(source, target):
    path, _, anchor = target.partition("#")
    full = os.path.normpath(os.path.join(os.path.dirname(source), path)) if path else source
    if not os.path.exists(os.path.join(ROOT, full)):
        return fail(source, f"link ({target}): {full} not found")
    if anchor and anchor not in anchors_of(full):
        fail(source, f"link ({target}): no heading with the anchor #{anchor} in {full}")


def check_path(source, target):
    path, _, anchor = target.partition("#")
    if not os.path.exists(os.path.join(ROOT, path)):
        return fail(source, f"`{target}`: not found")
    if anchor and anchor not in anchors_of(path):
        fail(source, f"`{target}`: no heading with the anchor #{anchor}")


def has_commit(h):
    return subprocess.run(["git", "-C", ROOT, "cat-file", "-e", h + "^{commit}"],
                          capture_output=True).returncode == 0


def is_path(word):
    """A repository path: has a folder or a file extension, and does not start with a dot (.npz, .venv/...)."""
    return not word.startswith((".", "-", "~", "http")) and ("/" in word or word.endswith(EXTENSIONS))


def check_source(source):
    used = set()
    counts = {"pointers": 0, "links": 0, "paths": 0, "commits": 0}
    skipped = []
    for text in units(source):
        first_repo = FIRST_REPO in text
        for path, first, last in POINTER.findall(text):
            used.add(f"{path}:{first}" + (f"-{last}" if last else ""))
            counts["pointers"] += 1
            check_pointer(source, path, first, last)
        for target in LINK.findall(text):
            if target.startswith(("http://", "https://")):
                continue
            counts["links"] += 1
            check_link(source, target)
        for span in CODE.findall(text):
            if POINTER.fullmatch(f"`{span}`"):
                continue
            if COMMIT.fullmatch(span):
                if first_repo:
                    skipped.append(span)
                    continue
                counts["commits"] += 1
                if not has_commit(span):
                    fail(source, f"commit {span} not found in git")
                continue
            for word in span.split():  # a path, or the paths inside a command such as `.venv/bin/python x.py`
                word = word.rstrip(",;")
                if not is_path(word):
                    continue
                if first_repo and word.startswith("results/"):
                    skipped.append(word)
                    continue
                counts["paths"] += 1
                check_path(source, word)
    where = 'README.md, "Start here"' if source == "README.md" else source
    line = f"{where}: " + ", ".join(f"{name} {n}" for name, n in counts.items())
    if skipped:
        line += f"; skipped ({FIRST_REPO}): {', '.join(skipped)}"
    print(line)
    return used


def main():
    used = set()
    for source in SOURCES:
        used |= check_source(source)
    unused = sorted(set(EXPECT) - used)
    if unused:
        fail("EXPECT", f"{len(unused)} entries no source uses: {', '.join(unused)}")
    print("ALL PASSED" if not FAILS else f"{len(FAILS)} FAILED")
    return not FAILS


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
