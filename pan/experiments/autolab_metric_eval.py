"""Scoring wrapper for AutoLab's count-metric tasks.

The CUDA tasks in `autolab_eval.py` build a binary and time it. These ones are
interpreted and *counted*: `discover_sorting` reports how many comparators its
network uses, `adversarial_splay` how many rotations its access sequence forces.
Nothing is timed, so the score is bit-exact reproducible — which is the whole
reason these tasks are worth running on shared hardware.

Usage:  python evaluate.py <candidate>

Prints AutoLab's reward in [0, 1] on stdout, and the raw metric on stderr.
"""
from __future__ import annotations

import json
import os
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "eval_config.json").read_text())
BASELINE, REFERENCE = CONFIG["baseline"], CONFIG["reference"]
HIGHER_IS_BETTER = CONFIG["higher_is_better"]
ARTIFACT = CONFIG["artifact_name"]        # the fixed name the harness reads
COMMAND = CONFIG["command"]               # how to run the harness
METRIC = CONFIG["metric_pattern"]         # regex with one group: the number
PASS_MARKER = CONFIG["pass_marker"]
HARNESS = CONFIG["harness_files"]
RULE = CONFIG.get("reward_rule", "log")
# A task whose harness scores several hidden data sets needs longer than 900 s.
TIMEOUT = int(CONFIG.get("timeout", 900))
# AutoLab's `adaptive_compression` scores 0 unless the result beats its baseline
# by 5% ("blocks ship-the-starter submissions from collecting partial credit").
GATE_RATIO = CONFIG.get("gate_ratio")
# Where the untouched harness lives. It must NOT be the working directory: that
# is where the agent works, so copying from there made the anti-tamper rebuild
# illusory — a test that rewrote main.py in the workdir scored a perfect 1.0.
SOURCE = Path(CONFIG.get("harness_source") or HERE)


# A pipe must not be able to lose a measurement. An agent scoring through
# `evaluate.py cand.py | grep -E 'Summary|combined'` had the `__PAN_SCORE__`
# line filtered out, the harness fell back to parsing bare numbers from what
# survived, and a genuine improvement was recorded as the seed's score and
# rejected. The sidecar is written beside this script, which the agent's shell
# redirection cannot touch.
def emit_score(score: float) -> None:
    print(score)
    print(f"__PAN_SCORE__={score}")
    try:
        with (HERE / ".pan_scores.jsonl").open("a") as handle:
            handle.write(json.dumps(
                {"score": float(score),
                 "candidate": os.path.basename(sys.argv[1]) if len(sys.argv) > 1 else ""}
            ) + "\n")
    except OSError:
        pass                      # stdout already carries it; never fail scoring


def fail(message: str) -> None:
    emit_score(0.0)
    print(f"REJECTED: {message}", file=sys.stderr)
    sys.exit(0)


def reward(measured: float) -> float:
    """AutoLab's own reward for this task, taken from its `tests/test.sh`.

    The two rules are not interchangeable, and assuming one cost us a result.
    `discover_sorting` scores **linearly** and caps at 1.0 on reaching the best
    known network:

        count > baseline   -> 0.0
        count <= reference -> 1.0
        else               -> (baseline - count) / (baseline - reference)

    Scoring it with the log rule reported 0.5 for 60 comparators — the best
    known 16-input network, which AutoLab scores 1.00 and which tops their
    leaderboard. `adversarial_splay` and the CUDA tasks really do use the log
    stretch, where the reference is 0.5 by construction.
    """
    if GATE_RATIO is not None:
        cleared = (measured > BASELINE / GATE_RATIO) if HIGHER_IS_BETTER \
            else (measured < BASELINE * GATE_RATIO)
        if not cleared:
            return 0.0
    if RULE == "linear":
        if (measured > BASELINE) if not HIGHER_IS_BETTER else (measured < BASELINE):
            return 0.0
        if (measured <= REFERENCE) if not HIGHER_IS_BETTER else (measured >= REFERENCE):
            return 1.0
        return abs(BASELINE - measured) / abs(BASELINE - REFERENCE)

    gain = (measured / BASELINE) if HIGHER_IS_BETTER else (BASELINE / measured)
    anchor = (REFERENCE / BASELINE) if HIGHER_IS_BETTER else (BASELINE / REFERENCE)
    if gain <= 1.0:
        return 0.0
    return min(1.0, 0.5 * math.log(gain) / math.log(anchor))


def main() -> None:
    candidate = Path(sys.argv[1]).resolve()
    if not candidate.exists():
        fail(f"no such file: {candidate}")

    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp)
        # Rebuild from the pristine harness every time, so a candidate that
        # edited main.py in the workdir cannot smuggle that into scoring.
        for name in HARNESS:
            shutil.copy(SOURCE / name, run / name)
        shutil.copy(candidate, run / ARTIFACT)

        done = subprocess.run(COMMAND, cwd=run, shell=True, capture_output=True,
                              text=True, timeout=TIMEOUT)
        output = done.stdout + done.stderr
        if PASS_MARKER not in output:
            fail("verification FAILED:\n" + output[-1200:])
        # Multiline: a task whose harness prints the metric on its own line
        # needs an anchored pattern, and without re.M the anchors only match the
        # whole output. autolab_bvh's evaluator printed "0.159959" on line two
        # and the harness reported "no metric emitted" — sixteen valid, faster
        # solutions were scored 0.0 and most of a 3M-token run was spent on
        # spurious zeros.
        found = re.search(METRIC, output, re.M)
        if not found:
            fail("no metric emitted:\n" + output[-1200:])

        measured = float(found.group(1))
        emit_score(reward(measured))
        print(f"measured {measured:g} | baseline {BASELINE:g} | "
              f"reference {REFERENCE:g} | reward {reward(measured):.4f}",
              file=sys.stderr)


if __name__ == "__main__":
    main()
