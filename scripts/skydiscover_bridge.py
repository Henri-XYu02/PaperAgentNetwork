"""Run AdaEvolve or OpenEvolve on a PAN task through SkyDiscover, at our budget.

The third and fourth baselines, beside `shinka_bridge.py` and `codeevolve_bridge.py`.
SkyDiscover (UC Berkeley, Apache-2.0) ships
AdaEvolve (arXiv 2602.20133) natively and runs OpenEvolve from codelion's own
`openevolve` package, so both use their authors' code behind one evaluator
interface. ThetaEvolve was considered and not used: it trains a local open model
with RL on 8x80 GB GPUs and cannot run on the API model every other system uses.

Parity with the other baselines, as `codeevolve_bridge.py` enforces it:
- the task's own PAN evaluator scores every candidate, in PAN's interpreter;
- the evaluation cap is counted by this shim across processes and threads
  (OpenEvolve evaluates in worker processes), and past it every candidate gets a
  floor score, so the best within the first `cap` evaluations is what is reported;
- the same model, `gpt-5.6-luna`; everything else is the framework's defaults.

One local override outside this repo: SkyDiscover's
`extras/external/defaults/openevolve_default.yaml` sets `max_code_length: 60000`.
OpenEvolve's own default of 10000 characters rejected every generated program on
`adrs_llm_sql` and `autolab_splay` (seeds of ~16 KB) before scoring, and up to half
of them on `adrs_eplb`; SkyDiscover's native algorithms, AdaEvolve included, allow
60000.

Both frameworks maximise `combined_score`, so a lower-is-better task is negated.
SkyDiscover needs Python >= 3.10 and its own dependencies, so it runs in its own
environment (`PAN_SKYDISCOVER_RUN` names its `skydiscover-run`) and shells out to
`PAN_PY` for scoring.

    python scripts/skydiscover_bridge.py --algo adaevolve --task adrs_prism \\
        --max-evaluations 30 --replicate 1
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from pan import DATA  # noqa: E402
from pan.experiments.tasks import get_task, use_data_scratch  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parent.parent
PAN_PY = sys.executable           # this interpreter scores candidates
SKY_RUN = os.environ.get("PAN_SKYDISCOVER_RUN", "skydiscover-run")
ROOT = DATA / "baselines" / "skydiscover"
ALGOS = {"adaevolve": "adaevolve", "openevolve": "openevolve"}
CODE_COMMENTS = {".py": "#", ".jl": "#", ".c": "//", ".cc": "//", ".cpp": "//",
                 ".h": "//", ".hpp": "//", ".cu": "//", ".rs": "//", ".go": "//"}

SHIM = '''"""Score one candidate with PAN's evaluator, in SkyDiscover's protocol."""
import fcntl
import json
import pathlib
import re
import subprocess

TASK_DIR = pathlib.Path({task_dir!r})
CAP = {cap}
PAN_PY = {pan_py!r}
SIGN = {sign}
# Absolute and locked: OpenEvolve evaluates in worker processes, so the cap has
# to count across all of them rather than per process.
LOG = pathlib.Path({log_path!r})


def evaluate(program_path):
    with open(str(LOG) + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        spent = sum(1 for _ in LOG.open()) if LOG.is_file() else 0
        if spent >= CAP:
            return {{"combined_score": -1e18, "over_cap": 1.0}}
        with LOG.open("a") as handle:
            handle.write(json.dumps({{"n": spent + 1, "score": None}}) + "\\n")
        slot = spent
    done = subprocess.run([PAN_PY, "evaluate.py", str(pathlib.Path(program_path).resolve())],
                          cwd=TASK_DIR, capture_output=True, text=True, timeout=3600)
    found = re.findall(r"__PAN_SCORE__=([-\\d.eE+]+)", done.stdout)
    score = float(found[-1]) if found else 0.0
    # Why a candidate scored nothing, so the overnight guard can tell a search
    # that is failing from a harness that is broken (every build failing alike).
    rejected = next((line[:120] for line in done.stderr.splitlines() if "REJECTED" in line),
                    "" if found else "no score emitted")
    with open(str(LOG) + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = LOG.read_text().splitlines()
        rows[slot] = json.dumps({{"n": slot + 1, "score": score, "rejected": rejected}})
        LOG.write_text("\\n".join(rows) + "\\n")
    feedback = "\\n".join(line for line in done.stderr.splitlines()[-8:])
    return {{"combined_score": SIGN * score, "raw_score": score,
            "artifacts": {{"feedback": feedback}}}}
'''


def slug(algo: str, task_name: str, replicate: int) -> str:
    return f"{algo}_{task_name}__r{replicate}"


def build(algo: str, task_name: str, cap: int, model: str, replicate: int) -> tuple[list[str], pathlib.Path]:
    task = get_task(task_name)
    name = slug(algo, task_name, replicate)
    task_dir, inpt, out = ROOT / "tasks" / name, ROOT / "input" / name, ROOT / "runs" / name
    for path in (task_dir, inpt, out):
        if path.exists():
            shutil.rmtree(path)
    task_dir.mkdir(parents=True)
    inpt.mkdir(parents=True)

    # The task's own harness and evaluator, exactly as a PAN run would get them.
    task.setup(task_dir)
    artifact = task.seed_artifact
    seed = task_dir / artifact if artifact else None
    if seed is None or not seed.is_file():
        raise SystemExit(f"{task_name} has no seed artifact to evolve")

    suffix = pathlib.PurePath(artifact).suffix
    # Code languages use their own comment token; a data format reads the seed's.
    # Reading it off code turned a C seed's `#include` into `# EVOLVE-BLOCK-START`
    # in two earlier bridges.
    comment = CODE_COMMENTS.get(suffix)
    if comment is None:
        first = next((line.strip() for line in seed.read_text().splitlines() if line.strip()), "")
        comment = next((t for t in ("//", "#", ";", "--", "%") if first.startswith(t)), "#")
    program = inpt / f"initial_program{suffix}"
    program.write_text(f"{comment} EVOLVE-BLOCK-START\n{seed.read_text()}\n{comment} EVOLVE-BLOCK-END\n")

    log_path = ROOT / "logs" / f"{name}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.unlink(missing_ok=True)
    evaluator = inpt / "evaluator.py"
    evaluator.write_text(SHIM.format(task_dir=str(task_dir), cap=cap, pan_py=PAN_PY,
                                     sign=1 if task.higher_is_better else -1,
                                     log_path=str(log_path)))

    config = {
        # Twice the cap: an iteration whose generation fails evaluates nothing,
        # so `cap` iterations could end short of the budget. The shim enforces it.
        "max_iterations": 2 * cap,
        "llm": {"models": [{"name": model, "weight": 1.0}],
                "api_base": "https://api.openai.com/v1"},
        "search": {"type": ALGOS[algo]},
        "prompt": {"system_message": task.description[:6000]},
        "evaluator": {"timeout": 3600, "cascade_evaluation": False},
    }
    import yaml
    (inpt / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    command = [SKY_RUN, str(program), str(evaluator), "-c", str(inpt / "config.yaml"),
               "-s", ALGOS[algo], "-m", model, "-i", str(2 * cap), "-o", str(out)]
    return command, log_path


def report(log_path: pathlib.Path, cap: int, higher_is_better: bool) -> None:
    if not log_path.is_file():
        print("no evaluations recorded")
        return
    rows = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
    scores = [r["score"] for r in rows[:cap] if r.get("score") is not None]
    best = (max if higher_is_better else min)(scores) if scores else None
    print(f"evaluations {len(rows)} (cap {cap}) | best within cap: {best}")


def main() -> None:
    use_data_scratch()
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", required=True, choices=sorted(ALGOS))
    parser.add_argument("--task", required=True)
    parser.add_argument("--max-evaluations", type=int, required=True)
    parser.add_argument("--model", default="gpt-5.6-luna")
    parser.add_argument("--replicate", type=int, default=1)
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()

    command, log_path = build(args.algo, args.task, args.max_evaluations, args.model, args.replicate)
    print("built:", " ".join(command))
    if args.build_only:
        return
    key = (REPO / "api_key" / ".api-key.txt").read_text().strip()
    process = subprocess.Popen(command, cwd=str(log_path.parent),
                               env={**__import__("os").environ, "OPENAI_API_KEY": key})
    # Stop once the cap is spent. The framework runs `2 * cap` iterations for
    # headroom, and every iteration past the cap still pays for an LLM call whose
    # candidate only scores the floor — the OpenEvolve smoke run spent 3 of 6.
    while process.poll() is None:
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            if log_path.is_file():
                rows = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
                if len(rows) >= args.max_evaluations and all(r.get("score") is not None for r in rows):
                    process.terminate()
                    try:
                        process.wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        process.kill()
    report(log_path, args.max_evaluations, get_task(args.task).higher_is_better)


if __name__ == "__main__":
    main()
