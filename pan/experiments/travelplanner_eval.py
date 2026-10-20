"""Scoring wrapper for TravelPlanner (sole-planning): the final pass rate.

Usage:  python evaluate.py <planner.py>

The candidate defines `plan(query) -> list of day dicts` and runs in a nested
sandbox that sees the public queries but not the database the constraints are
checked against. Its plans come back as JSON and are graded here with
TravelPlanner's own constraint code; a plan passes only if every commonsense and
every hard constraint holds, as in its `eval.py`.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "eval_config.json").read_text())
GRADER = Path(CONFIG["grader_dir"])
QUERIES = Path(CONFIG["public_dir"]) / "queries.json"
TIMEOUT = int(CONFIG.get("timeout", 900))
SYSTEM = ("/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32", "/etc")


def emit_score(score: float) -> None:
    print(score)
    print(f"__PAN_SCORE__={score}")
    try:
        with (HERE / ".pan_scores.jsonl").open("a") as handle:
            handle.write(json.dumps({"score": float(score),
                                     "candidate": os.path.basename(sys.argv[1])}) + "\n")
    except OSError:
        pass


def fail(message: str) -> None:
    emit_score(0.0)
    print(f"REJECTED: {message}", file=sys.stderr)
    sys.exit(0)


def isolated(argv: list[str], work: Path, timeout: int) -> subprocess.CompletedProcess:
    """Run argv with only the system, the interpreter and `work` visible."""
    args = ["bwrap", "--dev-bind", "/dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
            "--unshare-pid", "--unshare-net", "--die-with-parent"]
    for name in SYSTEM:
        path = Path(name)
        if path.is_symlink():
            args += ["--symlink", os.readlink(path), name]
        elif path.is_dir():
            args += ["--ro-bind", name, name]
    for prefix in {Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()}:
        args += ["--ro-bind", str(prefix), str(prefix)]
    args += ["--bind", str(work), str(work), "--chdir", str(work), "--setenv", "HOME", "/tmp"]
    return subprocess.run(args + argv, capture_output=True, text=True, timeout=timeout)


CHILD = '''
import json, traceback
from planner import plan
plans = []
for query in json.load(open("queries.json")):
    try:
        plans.append(plan(query))
    except Exception:
        traceback.print_exc()
        plans.append([])
print("__PLANS__" + json.dumps(plans))
'''


def passes(query: dict, tested_plan: list) -> bool:
    """One query's final pass, as TravelPlanner's `eval.py` counts it."""
    from commonsense_constraint import evaluation as commonsense_eval
    from hard_constraint import evaluation as hard_eval
    if not tested_plan:
        return False
    commonsense = commonsense_eval(query, tested_plan)
    if not (commonsense and commonsense["is_not_absent"][0]
            and commonsense["is_valid_information_in_sandbox"][0]):
        return False
    hard = hard_eval(query, tested_plan)
    return (all(v[0] is None or v[0] for v in commonsense.values())
            and all(v[0] is None or v[0] for v in hard.values()))


def main() -> None:
    queries = json.loads(QUERIES.read_text())
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        shutil.copy(sys.argv[1], work / "planner.py")
        shutil.copy(QUERIES, work / "queries.json")
        (work / "child.py").write_text(CHILD)
        try:
            done = isolated([sys.executable, "child.py"], work, TIMEOUT)
        except subprocess.TimeoutExpired:
            fail(f"planning took longer than {TIMEOUT}s")
    line = next((l for l in done.stdout.splitlines() if l.startswith("__PLANS__")), None)
    if line is None:
        fail((done.stderr or "the planner printed no plans")[-500:])
    plans = json.loads(line[9:])
    if len(plans) != len(queries):
        fail(f"{len(plans)} plans for {len(queries)} queries")

    # The constraint code reads `../database/...` relative to itself and chdirs there.
    sys.path[:0] = [str(GRADER), str(GRADER / "evaluation")]
    passed = 0
    for query, tested_plan in zip(queries, plans):
        try:
            passed += passes(query, tested_plan)
        except Exception:
            pass          # a plan the checker cannot parse does not pass
    print(f"final pass: {passed}/{len(queries)}", file=sys.stderr)
    emit_score(passed / len(queries))


if __name__ == "__main__":
    main()
