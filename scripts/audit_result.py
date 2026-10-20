#!/usr/bin/env python
"""Audit a suspicious result: re-run its program three times and report the median.

Every system is reported on its single recorded best draw. A figure
that jumps unreasonably is audited before it is quoted:

1. read the program for evaluator exploitation — reading the task's input files,
   truncating its output, relying on timeouts;
2. `scripts/check_lookahead.py`, which re-scores it with the inputs hidden;
3. this script: the median of three clean re-runs, which is what the program
   really scores. The recorded draw stands only if it is close to the median.

    python scripts/audit_result.py --task autolab_sha256 \\
        --program runs/autolab_sha256-relay/<id>/artifacts/run-5.c --recorded 0.5868

One JSON line per call is appended to `$PAN_DATA/audits/audits.jsonl`. It never
rewrites a reported figure.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from pan import DATA  # noqa: E402
from pan.experiments.tasks import get_task, use_data_scratch  # noqa: E402

OUT = DATA / "audits" / "audits.jsonl"
PY = sys.executable
RUNS = 3


def score_once(task: str, program: pathlib.Path) -> float | None:
    spec = get_task(task)
    work = pathlib.Path(tempfile.mkdtemp(dir=use_data_scratch()))
    try:
        spec.setup(work)
        shutil.copy(program, work / spec.seed_artifact)
        out = subprocess.run([PY, "evaluate.py", spec.seed_artifact], cwd=work,
                             capture_output=True, text=True, timeout=3600)
        found = re.findall(r"__PAN_SCORE__=([-\d.eE+]+)", out.stdout)
        return float(found[-1]) if found else None
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--task", required=True)
    parser.add_argument("--program", required=True, type=pathlib.Path)
    parser.add_argument("--recorded", type=float, help="the figure being audited")
    parser.add_argument("--note", default="", help="what the code inspection found")
    args = parser.parse_args()

    started = time.time()
    draws = [score_once(args.task, args.program) for _ in range(RUNS)]
    valid = [d for d in draws if d is not None]
    median = statistics.median(valid) if valid else None
    record = {
        "task": args.task, "program": str(args.program), "recorded": args.recorded,
        "draws": draws, "median": median,
        "change": (None if median is None or not args.recorded
                   else (median - args.recorded) / abs(args.recorded)),
        "note": args.note, "seconds": round(time.time() - started, 1),
        "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("a") as handle:
        handle.write(json.dumps(record) + "\n")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
