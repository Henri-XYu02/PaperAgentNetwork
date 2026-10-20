"""AutoLab scorer, copied into a run's working directory.

Usage:  python evaluate.py <your_solve.cu>

Builds the candidate against AutoLab's own unmodified harness, runs the scored
mode with a **fresh random seed**, and prints AutoLab's reward.

Reward is the leaderboard-comparable number, so it is what the leaderboard's
delta-gate should compare:

    speedup = baseline / measured_ms
    reward  = min(1, 0.5 * log(speedup) / log(baseline / reference))

with `baseline` and `reference` the anchors from the task's own `task.toml`
(0.0 = unoptimised baseline, 0.5 = strong human reference, ~1.0 = practical
optimum). Those anchors are absolute milliseconds from the authors' hardware and
are never re-measured, which is why `scripts/calibrate_autolab.sh` exists: this
machine reproduces them to within 0.8% on this task.

The seed is randomised per call because the harness checks correctness against a
freshly generated reference on held-out input. A candidate that hardcodes an
answer fails correctness rather than scoring well.
"""

import json
import os
import math
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "eval_config.json").read_text())
BASELINE, REFERENCE = CONFIG["baseline_ms"], CONFIG["reference_ms"]
BINARY, SEED_ENV = CONFIG["binary"], CONFIG["seed_env"]
# Not every AutoLab harness prints __VERIFIER_CORRECTNESS__=PASS: the Huffman
# task signals a correct decode with "result=ok" and nothing else, which the
# universal check read as a correctness failure on a perfectly good baseline.
PASS_MARKER = CONFIG.get("pass_marker", "__VERIFIER_CORRECTNESS__=PASS")
# Files the agent may not change; the candidate replaces solve.cu only.
HARNESS = CONFIG["harness_files"]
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


def main() -> None:
    candidate = Path(sys.argv[1]).resolve()
    if not candidate.exists():
        fail(f"no such file: {candidate}")

    with tempfile.TemporaryDirectory() as tmp:
        build = Path(tmp)
        # Rebuild from the pristine harness every time: a candidate that edited
        # main.cu or the Makefile in the workdir cannot smuggle that in here.
        for name in HARNESS:
            shutil.copy(SOURCE / name, build / name)
        shutil.copy(candidate, build / "solve.cu")

        made = subprocess.run(["make"], cwd=build, capture_output=True, text=True, timeout=900)
        if made.returncode != 0:
            fail("build failed:\n" + made.stderr[-1500:])

        env = {**dict(__import__("os").environ), SEED_ENV: str(random.getrandbits(63))}
        run = subprocess.run(
            [f"./{BINARY}", "--benchmark-verify"],
            cwd=build, capture_output=True, text=True, timeout=1800, env=env,
        )
        output = run.stdout + run.stderr
        if PASS_MARKER not in output:
            fail("correctness FAILED on the held-out seed:\n" + output[-1200:])
        match = re.search(r"__VERIFIER_SCORE__=([0-9.]+)", output)
        if not match:
            fail("no score emitted:\n" + output[-1200:])

        measured = float(match.group(1))
        speedup = BASELINE / measured if measured > 0 else 0.0
        if speedup <= 1.0:
            emit_score(0.0)
            print(f"{measured:.3f} ms is not faster than the {BASELINE} ms baseline", file=sys.stderr)
            return
        reward = min(1.0, 0.5 * math.log(speedup) / math.log(BASELINE / REFERENCE))
        emit_score(reward)
        print(f"measured {measured:.3f} ms | speedup {speedup:.2f}x | reward {reward:.4f} "
              f"(0.5 = human reference at {REFERENCE} ms)", file=sys.stderr)


if __name__ == "__main__":
    main()
