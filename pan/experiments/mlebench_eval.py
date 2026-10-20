"""Scoring wrapper for an MLE-Bench competition: the competition's own metric.

Usage:  python evaluate.py <solution.py>

The candidate runs in a nested sandbox with the competition's public data
mounted read-only at `./data` and writes `submission.csv`. The private answers
are never in reach of it: the submission is graded here, with MLE-Bench's own
`grade` function for the competition.
"""
from __future__ import annotations

import importlib.util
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
PUBLIC = Path(CONFIG["public_dir"])
ANSWERS = Path(CONFIG["answers"])
COMPETITION = CONFIG["competition"]
HIGHER_IS_BETTER = CONFIG["higher_is_better"]
TIMEOUT = int(CONFIG.get("timeout", 1500))
SYSTEM = ("/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32", "/etc")
# A failed candidate must rank last: 0 is the worst AUC, but the best log loss.
FAILED = 0.0 if HIGHER_IS_BETTER else 1e6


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
    emit_score(FAILED)
    print(f"REJECTED: {message}", file=sys.stderr)
    sys.exit(0)


def isolated(argv: list[str], work: Path, timeout: int) -> subprocess.CompletedProcess:
    """Run argv with only the system, the interpreter, `work` and the public data visible."""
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
    args += ["--bind", str(work), str(work), "--ro-bind", str(PUBLIC.resolve()), str(work / "data"),
             "--chdir", str(work), "--setenv", "HOME", "/tmp"]
    return subprocess.run(args + argv, capture_output=True, text=True, timeout=timeout)


def grade_fn():
    """MLE-Bench's `grade` for this competition, imported as a package module so
    its relative imports resolve."""
    sys.path.insert(0, str(GRADER))
    package = GRADER / "mlebench" / "competitions" / COMPETITION
    name = f"mlebench.competitions.{COMPETITION.replace('-', '_')}"
    spec = importlib.util.spec_from_file_location(name, package / "__init__.py",
                                                  submodule_search_locations=[str(package)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    grade = importlib.util.spec_from_file_location(f"{name}.grade", package / "grade.py")
    grade_module = importlib.util.module_from_spec(grade)
    sys.modules[f"{name}.grade"] = grade_module
    grade.loader.exec_module(grade_module)
    return grade_module.grade


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        shutil.copy(sys.argv[1], work / "solution.py")
        (work / "data").mkdir()
        try:
            done = isolated([sys.executable, "solution.py"], work, TIMEOUT)
        except subprocess.TimeoutExpired:
            fail(f"solution.py did not finish within {TIMEOUT}s")
        if done.returncode != 0:
            fail(f"solution.py exited with {done.returncode}: {done.stderr[-800:]}")
        submission = work / "submission.csv"
        if not submission.is_file():
            fail("solution.py wrote no submission.csv")
        grade = grade_fn()
        from mlebench.grade_helpers import InvalidSubmissionError
        from mlebench.utils import read_csv
        try:
            score = grade(read_csv(submission), read_csv(ANSWERS))
        except InvalidSubmissionError as error:
            fail(f"invalid submission: {error}")
        except Exception as error:
            fail(f"grading failed: {type(error).__name__}: {error}"[:500])
    if score is None or score != score:
        fail("the metric returned no value")
    emit_score(float(score))


if __name__ == "__main__":
    main()
