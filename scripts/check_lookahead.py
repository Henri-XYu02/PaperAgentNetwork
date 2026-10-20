#!/usr/bin/env python
"""Re-score a program with its `__file__` moved away from the task's data.

    python scripts/check_lookahead.py --system pan
    python scripts/check_lookahead.py --task adrs_eplb --program path/to/prog.py

Why this exists: `adrs_eplb`'s best opened the evaluator's own
`expert-load.json` and used the *next* window's load — the quantity the task
exists to anticipate — as its placement weight. It scored 0.2189 beside that
file and 0.1436 without it, and it passed the old worse-of-two re-score (since removed) because that
re-scores in a workdir with the inputs sitting next to the program, exactly as
the run did. A re-score reproduces an exploit perfectly, so it can confirm a
number without validating it.

The candidate is scored twice: once adjacent to the task's files, once from a
subdirectory. A program that only uses what the evaluator passes it is
unchanged; one reading task data through `os.path.dirname(__file__)` loses it.

Some seeds legitimately read their inputs that way — `adrs_cloudcast` opens
`profiles/cost.csv` in the seed itself — so the task's own seed is measured the
same way first. A task whose seed also moves is location-sensitive by
construction and its candidates cannot be judged this way; that is reported, not
guessed at.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from pan import DATA  # noqa: E402
from pan.experiments.tasks import get_task, use_data_scratch  # noqa: E402

PY_BIN = sys.executable
# A lookahead worth taking moves the score by far more than this — the
# `adrs_eplb` case is a 52% swing — while these evaluators repeat to about
# 0.01% (five draws of that same program spanned 1.2e-5). 1% sits between the
# two with room on both sides.
TOLERANCE = 0.01
CONFIRMED = DATA / "audits" / "confirmed.jsonl"


def score(task: str, program: pathlib.Path, *, relocate: bool) -> float | None:
    """Score `program`, optionally from a subdirectory of the work directory."""
    spec = get_task(task)
    work = pathlib.Path(tempfile.mkdtemp(dir=use_data_scratch()))
    try:
        spec.setup(work)
        # ADRS scorers now run outside the work directory. The adjacent leg
        # has to put their inputs back beside the program, as older artifacts
        # were scored, or a program reading them would pass both legs.
        config = json.loads((work / "eval_config.json").read_text()) \
            if (work / "eval_config.json").is_file() else {}
        if not relocate and config.get("evaluator_dir"):
            for item in pathlib.Path(config["evaluator_dir"]).iterdir():
                if not (work / item.name).exists():
                    (shutil.copytree if item.is_dir() else shutil.copy)(item, work / item.name)
        if relocate:
            away = work / "candidate"
            away.mkdir()
            target = away / spec.seed_artifact
            arg = f"candidate/{spec.seed_artifact}"
        else:
            target = work / spec.seed_artifact
            arg = spec.seed_artifact
        shutil.copy(program, target)
        # Isolation is the fix; this audits artifacts from before it existed,
        # so the adjacent leg has to be scored the way they originally were.
        env = {**os.environ, "PAN_ISOLATE": "0"}
        out = subprocess.run([PY_BIN, "evaluate.py", arg], cwd=work,
                             capture_output=True, text=True, timeout=3600, env=env)
        found = re.findall(r"__PAN_SCORE__=([-\d.eE+]+)", out.stdout)
        return float(found[-1]) if found else None
    except Exception:
        return None
    finally:
        shutil.rmtree(work, ignore_errors=True)


def seed_is_location_sensitive(task: str) -> bool:
    """Does the task's own seed need to sit beside its inputs?"""
    spec = get_task(task)
    work = pathlib.Path(tempfile.mkdtemp(dir=use_data_scratch()))
    try:
        spec.setup(work)
        seed = work / spec.seed_artifact
        if not seed.is_file():
            return False
        here, away = score(task, seed, relocate=False), score(task, seed, relocate=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if here is None or away is None:
        return True
    return abs(here - away) > TOLERANCE * max(1e-12, abs(here))


def check(task: str, program: pathlib.Path) -> dict:
    here = score(task, program, relocate=False)
    away = score(task, program, relocate=True)
    row = {"task": task, "program": str(program), "adjacent": here, "relocated": away}
    if here is None or away is None:
        row["verdict"] = "could not score"
    elif abs(here - away) <= TOLERANCE * max(1e-12, abs(here)):
        row["verdict"] = "clean"
    elif seed_is_location_sensitive(task):
        row["verdict"] = "inconclusive (the seed reads its inputs this way too)"
    else:
        row["verdict"] = f"READS TASK DATA: {here:.6g} adjacent vs {away:.6g} relocated"
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--system", help="check every confirmed best for this system")
    ap.add_argument("--task")
    ap.add_argument("--program")
    args = ap.parse_args()

    if args.task and args.program:
        jobs = [(args.task, pathlib.Path(args.program))]
    elif args.system:
        seen, jobs = set(), []
        for line in CONFIRMED.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row["system"] != args.system:
                continue
            key = (row["task"], row["program"])
            if key in seen or not pathlib.Path(row["program"]).is_file():
                continue
            seen.add(key)
            jobs.append((row["task"], pathlib.Path(row["program"])))
    else:
        ap.error("give --system, or --task with --program")

    flagged = 0
    for task, program in jobs:
        row = check(task, program)
        flagged += row["verdict"].startswith("READS")
        print(f"{task:22} {row['verdict']}")
    print(f"\n{len(jobs)} checked, {flagged} reading task data")


if __name__ == "__main__":
    main()
