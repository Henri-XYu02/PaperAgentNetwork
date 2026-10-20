"""Scoring wrapper for a SciCode problem: the fraction of its steps whose tests pass.

Usage:  python evaluate.py <candidate.py>

SciCode's own harness runs each test in one process with the expected value
bound to `target`, so a candidate could read it off the caller's frame. Here the
candidate and each test's setup run in a nested sandbox that has no targets: it
evaluates only the value side of every comparison and hands the values back as
JSON. The comparison against the targets happens in this process.
"""
from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "eval_config.json").read_text())
GRADER = Path(CONFIG["grader_dir"])
PROBLEM = json.loads((Path(CONFIG["public_dir"]) / "problem.json").read_text())
TIMEOUT = int(CONFIG.get("timeout", 120))  # per step; 11 steps fit the 1800 s command cap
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


def split(test: str) -> tuple[list[ast.stmt], list[tuple[str, str, str]]]:
    """A test's setup statements, and each (comparator, value, target) in its assert."""
    body = ast.parse(test).body
    final = body[-1]
    calls = final.test.values if isinstance(final.test, ast.BoolOp) else [final.test]
    return body[:-1], [(ast.unparse(c.func), ast.unparse(c.args[0]), ast.unparse(c.args[1]))
                       for c in calls]


CHILD = '''
import json, sys
import numpy as np

def encode(value):
    if isinstance(value, np.ndarray):
        if np.iscomplexobj(value):
            return {"__complex__": [encode(value.real), encode(value.imag)]}
        return {"__ndarray__": value.tolist(), "dtype": str(value.dtype), "shape": list(value.shape)}
    if isinstance(value, (tuple, list)):
        return {"__tuple__" if isinstance(value, tuple) else "__list__": [encode(v) for v in value]}
    if isinstance(value, np.generic):
        return encode(np.asarray(value))
    if isinstance(value, complex):
        return {"__complex__": [value.real, value.imag]}
    return value

# One namespace for the whole step, as SciCode's harness runs a step's tests as
# one script: later tests use names the earlier ones define.
tests = json.load(open("tests.json"))
results = []
space = {}
try:
    exec(open("candidate.py").read(), space)
    for setup, values in tests:
        exec(setup, space)
        results.append([encode(eval(v, space)) for v in values])
except BaseException as error:
    results.append({"error": f"{type(error).__name__}: {error}"[:300]})
print("__VALUES__" + json.dumps(results))
'''


def decode(value):
    if isinstance(value, dict):
        if "__ndarray__" in value:
            return np.array(value["__ndarray__"], dtype=value["dtype"]).reshape(value["shape"])
        if "__complex__" in value:
            real, imag = (decode(v) for v in value["__complex__"])
            return np.asarray(real) + 1j * np.asarray(imag)
        if "__tuple__" in value:
            return tuple(decode(v) for v in value["__tuple__"])
        if "__list__" in value:
            return [decode(v) for v in value["__list__"]]
    return value


def run_step(candidate: str, tests: list[str], targets: list) -> tuple[bool, str]:
    parsed = [split(test) for test in tests]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "candidate.py").write_text(PROBLEM["required_dependencies"] + "\n" + candidate)
        (work / "tests.json").write_text(json.dumps(
            [[ast.unparse(ast.Module(body=setup, type_ignores=[])), [v for _, v, _ in checks]]
             for setup, checks in parsed]))
        (work / "child.py").write_text(CHILD)
        # Tests import SciCode's comparator by its package path.
        (work / "scicode" / "compare").mkdir(parents=True)
        (work / "scicode" / "__init__.py").touch()
        (work / "scicode" / "compare" / "__init__.py").touch()
        shutil.copy(GRADER / "scicode_cmp.py", work / "scicode" / "compare" / "cmp.py")
        try:
            done = isolated([sys.executable, "child.py"], work, TIMEOUT)
        except subprocess.TimeoutExpired:
            return False, f"timed out after {TIMEOUT}s"
    line = next((l for l in done.stdout.splitlines() if l.startswith("__VALUES__")), None)
    if line is None:
        return False, (done.stderr or "no output")[-300:]
    from scicode_cmp import cmp_tuple_or_list   # SciCode's own comparator
    results = json.loads(line[10:])
    if results and isinstance(results[-1], dict):
        return False, results[-1]["error"]
    if len(results) != len(parsed):
        return False, "incomplete output"
    for (setup, checks), values, target in zip(parsed, results, targets):
        # Comparators the test defines itself (e.g. `are_equivalent`): plain
        # functions of their arguments, never candidate code.
        space = {"np": np, "cmp_tuple_or_list": cmp_tuple_or_list, "target": decode(target)}
        exec(compile(ast.Module(body=[s for s in setup if isinstance(s, ast.FunctionDef)],
                                type_ignores=[]), "<test>", "exec"), space)
        for (compare, _, expected), value in zip(checks, values):
            try:
                ok = bool(eval(compare, space)(decode(value), eval(expected, space)))
            except Exception as error:
                return False, f"comparison failed: {type(error).__name__}"
            if not ok:
                return False, "wrong value"
    return True, ""


def main() -> None:
    candidate = Path(sys.argv[1]).read_text()
    sys.path.insert(0, str(GRADER))
    tests = json.loads((GRADER / "tests.json").read_text())
    targets = json.loads((GRADER / "targets.json").read_text())
    passed = 0
    for step in PROBLEM["steps"]:
        number = step["step_number"]
        ok, why = run_step(candidate, tests[number], targets[number])
        passed += ok
        print(f"step {number}: {'pass' if ok else 'fail'}" + (f" ({why})" if why else ""),
              file=sys.stderr)
    emit_score(passed / len(PROBLEM["steps"]))


if __name__ == "__main__":
    main()
