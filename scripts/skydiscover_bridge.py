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
from pan.orchestration.agent import bedrock_base_url  # noqa: E402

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


# Bedrock names the model `us.openai.gpt-5.6-luna`, which OpenEvolve does not
# recognise as a reasoning model, so it sends `max_tokens` and the call is refused.
# Sent instead: exactly what OpenEvolve sends for a `gpt-5` name, as in the
# OpenAI-served runs. Loaded through PYTHONPATH because workers are spawned.
REASONING_PARAMS = '''try:
    from openevolve.llm import openai as _oe
except ImportError:
    _oe = None
if _oe is not None:
    _call = _oe.OpenAILLM._call_api

    async def _call_api(self, params):
        if "max_tokens" in params:
            params = {k: v for k, v in params.items() if k not in ("temperature", "top_p")}
            params["max_completion_tokens"] = params.pop("max_tokens")
        return await _call(self, params)

    # OpenEvolve keeps no token counts, and Bedrock's usage is visible only
    # inside Amazon: record each call's usage so a run's cost can be reported.
    import json as _json, os as _os

    def _logged(self):
        client = self.client
        if getattr(client.chat.completions, "_pan_logged", False):
            return
        create = client.chat.completions.create

        def create_and_log(**kw):
            response = create(**kw)
            u = response.usage
            cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0
            with open(_os.environ["PAN_TOKEN_LOG"], "a") as f:
                f.write(_json.dumps({"in": u.prompt_tokens, "cached": cached,
                                     "out": u.completion_tokens}) + "\\n")
            return response

        client.chat.completions.create = create_and_log
        client.chat.completions._pan_logged = True

    _init = _oe.OpenAILLM.__init__

    def __init__(self, *a, **kw):
        _init(self, *a, **kw)
        if self.client is not None and _os.environ.get("PAN_TOKEN_LOG"):
            _logged(self)

    _oe.OpenAILLM.__init__ = __init__

    _oe.OpenAILLM._call_api = _call_api

# AdaEvolve uses SkyDiscover's own client. It sends reasoning-model parameters only
# for names starting `gpt-5` on OpenAI's own URL, so the Bedrock id `us.openai.gpt-5...`
# got sampling parameters Bedrock rejects. Its calls are logged like OpenEvolve's.
try:
    import skydiscover.llm.openai as _sd
except ImportError:
    _sd = None
if _sd is not None:
    import json as _json, os as _os
    _is_reasoning = _sd.is_openai_reasoning_model

    def is_openai_reasoning_model(model_name, api_base):
        if "bedrock-runtime" in (api_base or ""):
            return _is_reasoning(model_name.split("us.openai.")[-1], "https://api.openai.com")
        return _is_reasoning(model_name, api_base)

    _sd.is_openai_reasoning_model = is_openai_reasoning_model
    _sd_init = _sd.OpenAILLM.__init__

    def _sd_logged_init(self, *a, **kw):
        _sd_init(self, *a, **kw)
        if not _os.environ.get("PAN_TOKEN_LOG"):
            return
        create = self.client.chat.completions.create

        def create_and_log(**params):
            response = create(**params)
            u = response.usage
            cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0
            with open(_os.environ["PAN_TOKEN_LOG"], "a") as f:
                f.write(_json.dumps({"in": u.prompt_tokens, "cached": cached,
                                     "out": u.completion_tokens}) + "\\n")
            return response

        self.client.chat.completions.create = create_and_log

    _sd.OpenAILLM.__init__ = _sd_logged_init
'''


def slug(algo: str, task_name: str, replicate: int, papers: int = 0) -> str:
    return f"{algo}{'-papers' if papers else ''}_{task_name}__r{replicate}"


def paper_context(task_name: str, papers: int) -> str:
    """The method indexes of the task's first `papers` selected papers.

    The same papers PAN's opening agents get, rendered as the index an agent reads
    first. It answers "is PAN more than an evolution framework with the papers in
    its prompt?", so nothing else about the framework changes.
    """
    from pan import PAPER
    from pan.corpus import paper_text

    chosen = json.loads((PAPER / "pools" / f"{task_name}.selection.json").read_text())["choices"]
    return "\n\n".join(paper_text.read(c["paper_id"]) for c in chosen[:papers])


def build(algo: str, task_name: str, cap: int, model: str, replicate: int,
          papers: int = 0) -> tuple[list[str], pathlib.Path]:
    task = get_task(task_name)
    name = slug(algo, task_name, replicate, papers)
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

    # `-m` rebuilds the model list from the command line with the provider's
    # default URL, so the base URL is passed on the command line as well.
    base = {"api_base": bedrock_base_url() if os.environ.get("PAN_BEDROCK_KEYS")
            else "https://api.openai.com/v1"}
    config = {
        # Twice the cap: an iteration whose generation fails evaluates nothing,
        # so `cap` iterations could end short of the budget. The shim enforces it.
        "max_iterations": 2 * cap,
        "llm": {"models": [{"name": model, "weight": 1.0}], **base},
        "search": {"type": ALGOS[algo]},
        "prompt": {"system_message": task.description[:6000] + (
            "\n\n## Research papers\nMethods from papers selected for this task. Draw "
            "on them where they help.\n\n" + paper_context(task_name, papers)
            if papers else "")},
        "evaluator": {"timeout": 3600, "cascade_evaluation": False},
    }
    import yaml
    (inpt / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    command = [SKY_RUN, str(program), str(evaluator), "-c", str(inpt / "config.yaml"),
               "-s", ALGOS[algo], "-m", model, "-i", str(2 * cap), "-o", str(out),
           "--api-base", base["api_base"]]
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
    parser.add_argument("--papers", type=int, default=0,
                        help="put this many of the task's selected papers in the prompt")
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()

    command, log_path = build(args.algo, args.task, args.max_evaluations, args.model,
                              args.replicate, args.papers)
    print("built:", " ".join(command))
    if args.build_only:
        return
    if os.environ.get("PAN_BEDROCK_KEYS"):
        from pan.orchestration.agent import bedrock_base_url, bedrock_token

        # OpenEvolve reads OPENAI_BASE_URL ahead of the config's api_base.
        api = {"OPENAI_API_KEY": bedrock_token(os.environ["PAN_BEDROCK_KEYS"]),
               "OPENAI_BASE_URL": bedrock_base_url(),
               "PYTHONPATH": str(log_path.parent / "bedrock_patch"),
               "PAN_TOKEN_LOG": str(log_path.with_suffix(".tokens.jsonl"))}
        (log_path.parent / "bedrock_patch").mkdir(exist_ok=True)
        (log_path.parent / "bedrock_patch" / "sitecustomize.py").write_text(REASONING_PARAMS)
    else:
        api = {"OPENAI_API_KEY": (REPO / "api_key" / ".api-key.txt").read_text().strip()}
    process = subprocess.Popen(command, cwd=str(log_path.parent), env={**os.environ, **api})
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
