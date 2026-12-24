"""Run CodeEvolve on a PAN task, scored by our evaluator at our budget.

The second baseline, alongside `shinka_bridge.py`. CodeEvolve (arXiv 2510.14150,
Apache-2.0) reports beating both OpenEvolve and ShinkaEvolve on 6 of 9 AlphaEvolve
problems, so it is the stronger comparison — and its own benchmark overlaps our
AdaEvolve maths suite directly.

Budget parity is the whole point and is enforced twice. CodeEvolve's own runs use
5-10 islands x 100-900 epochs, hundreds of times our cap, so `num_epochs` is set
to `cap / islands`; and because that arithmetic depends on internals we do not
control, the evaluator shim also *counts* invocations and refuses past the cap.
Whatever the framework does internally, the reported score is the best of the
first `cap` evaluations.

CodeEvolve needs Python >= 3.13.5 and PAN's evaluators need PAN's interpreter, so
the two never share a process: the shim shells out to `PAN_PY`.

One line of CodeEvolve is patched in its checkout
(`lm/openai.py`): sampling params left null are omitted from the request rather
than sent as None. `gpt-5.6-luna` rejects `top_p` outright and any `temperature`
but 1, and CodeEvolve counts a 400 as a failed generation — unpatched, every
child failed and the run early-stopped having scored only the seed. It changes
the API call, not the search, and costs the framework its exploration /
exploitation temperature split (0.9 vs 0.7) — a fidelity limit of this model.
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

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from pan import DATA  # noqa: E402
from pan.experiments.tasks import get_task, use_data_scratch  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parent.parent
PAN_PY = sys.executable           # this interpreter scores candidates
# CodeEvolve's own interpreter (Python >= 3.13.5).
CODEEVOLVE_PY = os.environ.get("PAN_CODEEVOLVE_PYTHON", "python3.13")
ROOT = DATA / "baselines" / "codeevolve"
API_BASE = "https://api.openai.com/v1"

LANGUAGES = {".py": "python", ".c": "cpp", ".cc": "cpp", ".cpp": "cpp",
             ".h": "cpp", ".hpp": "cpp", ".cu": "cuda", ".rs": "rust",
             ".go": "go", ".jl": "julia", ".json": "json", ".txt": "text"}

SHIM = '''"""Score one candidate with PAN's evaluator, in CodeEvolve's protocol.

CodeEvolve calls `evaluate.py <program> <results_json>`; PAN's evaluator prints
`__PAN_SCORE__=`. This translates between them and enforces the evaluation cap.
"""
import json
import pathlib
import re
import shutil
import subprocess
import sys
import time

TASK_DIR = pathlib.Path({task_dir!r})
ARTIFACT = {artifact!r}
CAP = {cap}
PAN_PY = {pan_py!r}
# Absolute, because CodeEvolve copies the input directory into a fresh temp dir
# for every evaluation: a path relative to this file is thrown away with it, and
# the cap has to count across all islands rather than within one throwaway copy.
LOG = pathlib.Path({log_path!r})


def spent() -> int:
    return sum(1 for _ in LOG.open()) if LOG.is_file() else 0


def main() -> None:
    program, results = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    if spent() >= CAP:
        # Past the shared budget: report a floor so nothing beyond the cap can
        # win, rather than letting the framework keep spending.
        results.write_text(json.dumps({{"score": 0.0, "eval_time": 0.0}}))
        return

    started = time.time()
    # The program's own path, never a copy into TASK_DIR: CodeEvolve's islands
    # evaluate concurrently, and a shared TASK_DIR/ARTIFACT let one island
    # overwrite another's program before its evaluator read it, recording a
    # score against the wrong code. Every PAN evaluator resolves its argument.
    done = subprocess.run([PAN_PY, "evaluate.py", str(program.resolve())], cwd=TASK_DIR,
                          capture_output=True, text=True, timeout=3600)
    found = re.findall(r"__PAN_SCORE__=([-\\d.eE+]+)", done.stdout)
    score = float(found[-1]) if found else 0.0
    elapsed = time.time() - started

    with LOG.open("a") as handle:
        handle.write(json.dumps({{"n": spent() + 1, "score": score,
                                  "eval_time": elapsed}}) + "\\n")
    results.write_text(json.dumps({{"score": score, "eval_time": elapsed}}))


if __name__ == "__main__":
    main()
'''

CONFIG = """SYS_MSG: |
  # PROMPT-BLOCK-START

  SETTING:
  You are an expert software developer iteratively optimizing a codebase to
  maximize a score.

  {description}

  PERFORMANCE METRICS:
  1. **score**: fitness of the solution (higher is better)
  2. **eval_time**: execution time in seconds (keep reasonable)

  # PROMPT-BLOCK-END

CODEBASE_PATH: 'src/'
INIT_FILE_DATA: {{filename: '{artifact}', language: '{language}'}}
EVAL_FILE_NAME: 'evaluate.py'

BUDGET_CONFIG: {{eval_timeout: {eval_timeout}, max_mem_bytes: 8000000000,
                resource_check_interval_s: 0.1}}

EVOLVE_CONFIG: {{fitness_key: 'score',
                num_epochs: {epochs}, ckpt: 5, max_size: null, init_pop: 2,
                exploration_rate: 0.2,
                selection: {{policy: 'roulette', kwargs: {{roulette_by_rank: True}}}},
                early_stopping_rounds: {epochs},
                num_islands: {islands},
                migration: {{topology: 'ring', interval: 5, rate: 0.1}},
                meta_prompting: True, use_map_elites: True,
                num_inspirations: 3,
                max_chat_depth: 5,
                markers: {{mp_start_marker: "# PROMPT-BLOCK-START", mp_end_marker: "# PROMPT-BLOCK-END", evolve_start_marker: "{start}", evolve_end_marker: "{end}"}},
                }}

MAP_ELITES: {{elite_map_type: 'grid',
             features: [
              {{name: 'eval_time', min_val: 0, max_val: 60, num_bins: 20}},
             ]
}}

EXPLORATION_ENSEMBLE: [{{model_name: '{model}', temp: {temp}, top_p: null, retries: 3, weight: 1}}]

EXPLOITATION_ENSEMBLE: [{{model_name: '{model}', temp: {temp}, top_p: null, retries: 3, weight: 1}}]

SAMPLER_AUX_LM: {{model_name: '{model}', temp: {temp}, top_p: null, retries: 3, weight: 1}}
"""


def comment_for(seed: pathlib.Path, language: str) -> str:
    """The comment token for the EVOLVE-BLOCK markers.

    A programming language fixes its own. Only data formats need the seed read:
    `autolab_fredkin`'s circuit.txt comments with ";" and `autolab_splay`'s
    accesses.txt with "#", and splay scored 0.0 on every candidate while one
    extension-keyed map served both. Reading the seed for code as well was
    wrong in the other direction: C, C++ and CUDA seeds open with `#include`, so
    the marker became `# EVOLVE-BLOCK-START` — a preprocessor error — and every
    candidate failed to compile (`autolab_msm` replicate 1, 20 of 20 zero).
    """
    if language in ("python", "julia"):
        return "#"
    if language in ("cpp", "cuda", "rust", "go"):
        return "//"
    for line in seed.read_text().splitlines():
        stripped = line.strip()
        for token in ("//", "#", ";", "--", "%"):
            if stripped.startswith(token):
                return token
        if stripped:
            break
    return "#"


def slug(task_name: str, replicate: int) -> str:
    """Replicates must not share a directory, or the second wipes the first."""
    return task_name if replicate == 1 else f"{task_name}__r{replicate}"


def build(task_name: str, cap: int, islands: int, model: str,
          replicate: int = 1) -> tuple[pathlib.Path, pathlib.Path]:
    task = get_task(task_name)
    name = slug(task_name, replicate)
    task_dir = ROOT / "tasks" / name
    inpt = ROOT / "input" / name
    for path in (task_dir, inpt):
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True)

    # The task's own harness and evaluator, exactly as a PAN run would get them.
    task.setup(task_dir)
    artifact = task.seed_artifact
    seed = task_dir / artifact
    if not artifact or not seed.is_file():
        raise SystemExit(f"{task_name} has no seed artifact to evolve")

    suffix = pathlib.PurePath(artifact).suffix
    language = LANGUAGES.get(suffix, "python")
    comment = comment_for(seed, language)
    start, end = f"{comment} EVOLVE-BLOCK-START", f"{comment} EVOLVE-BLOCK-END"

    (inpt / "src").mkdir()
    (inpt / "src" / artifact).write_text(
        f"{start}\n{seed.read_text()}\n{end}\n")
    log_path = ROOT / "logs" / f"{name}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.unlink(missing_ok=True)
    (inpt / "evaluate.py").write_text(SHIM.format(
        task_dir=str(task_dir), artifact=artifact, cap=cap, pan_py=PAN_PY,
        log_path=str(log_path)))

    # Headroom, not a bigger budget: an epoch that fails to generate a valid
    # child produces no evaluation, so `cap / islands` epochs can exhaust the
    # framework before it reaches the evaluation cap — `autolab_huffman` spent 21
    # epochs to buy 5 evaluations of its 20 and stopped, which handicaps the
    # baseline. Parity is enforced by the evaluation counter in the shim, so the
    # epoch count only has to be generous enough for the cap to be reachable.
    epochs = max(2, 3 * -(-cap // islands))
    # The description goes inside a YAML block scalar, so every line of it needs
    # the block's indentation or the document ends at the first flush-left line.
    brief = task.description.split("## Scoring")[0].strip()[:1500]
    (inpt / "config.yaml").write_text(CONFIG.format(
        description="\n  ".join(brief.splitlines()),
        artifact=artifact, language=language, epochs=epochs, islands=islands,
        # gpt-5.6-luna rejects any temperature but 1 with a 400, and CodeEvolve
        # treats that as a failed generation: a first run produced no children at
        # all and early-stopped with only the seed evaluated. This costs the
        # framework its exploration/exploitation temperature split (0.9 vs 0.7),
        # which is a fidelity limit of running it on this model, not a bug.
        eval_timeout=3600, model=model, temp=1, start=start, end=end))
    return inpt, task_dir


def extend(task_name: str, cap: int, islands: int, replicate: int = 1) -> pathlib.Path:
    """Raise an existing run's cap in place, for continuing it.

    Neither the input directory nor the evaluation log is rebuilt: the log is
    what makes the cap global and cumulative, so keeping it is what turns a
    second invocation into evaluations 31-50 rather than a fresh 1-20.
    """
    inpt = ROOT / "input" / slug(task_name, replicate)
    if not (inpt / "config.yaml").is_file():
        raise SystemExit(f"no run to continue for {task_name}")
    shim = inpt / "evaluate.py"
    shim.write_text(re.sub(r"^CAP = \d+$", f"CAP = {cap}", shim.read_text(), flags=re.M))
    config = inpt / "config.yaml"
    # The same headroom `build` gives: without it an extension could exhaust its
    # epochs before reaching the new cap.
    epochs = max(2, 3 * -(-cap // islands))
    text = re.sub(r"num_epochs: \d+", f"num_epochs: {epochs}", config.read_text())
    text = re.sub(r"early_stopping_rounds: \d+", f"early_stopping_rounds: {epochs}", text)
    config.write_text(text)
    return inpt


def report(inpt: pathlib.Path, cap: int) -> None:
    log = ROOT / "logs" / f"{inpt.name}.jsonl"
    if not log.is_file():
        print("no evaluations recorded")
        return
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    within = [r for r in rows[:cap] if r.get("score") is not None]
    best = max((r["score"] for r in within), default=None)
    print(f"evaluations {len(rows)} (cap {cap}) | best within cap: {best}")


def main() -> None:
    use_data_scratch()
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--max-evaluations", type=int, required=True)
    parser.add_argument("--islands", type=int, default=3)
    parser.add_argument("--model", default="gpt-5.6-luna")
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--replicate", type=int, default=1)
    parser.add_argument("--resume", action="store_true",
                        help="continue an existing run from its latest checkpoint, "
                             "keeping its cumulative evaluation count")
    args = parser.parse_args()

    if args.resume:
        inpt = extend(args.task, args.max_evaluations, args.islands, args.replicate)
        print(f"continuing {inpt} to {args.max_evaluations} evaluations")
    else:
        inpt, task_dir = build(args.task, args.max_evaluations, args.islands,
                               args.model, args.replicate)
        print(f"built {inpt} (task harness in {task_dir})")
    if args.build_only:
        return

    out = ROOT / "runs" / slug(args.task, args.replicate)
    if out.exists() and not args.resume:
        shutil.rmtree(out)
    import os
    if os.environ.get("PAN_BEDROCK_KEYS"):
        # Pass the Bedrock model id as --model (e.g. us.openai.gpt-5.6-luna).
        from pan.orchestration.agent import bedrock_base_url, bedrock_token
        api = {"API_KEY": bedrock_token(os.environ["PAN_BEDROCK_KEYS"]), "API_BASE": bedrock_base_url()}
    else:
        api = {"API_KEY": (REPO / "api_key" / ".api-key.txt").read_text().strip(), "API_BASE": API_BASE}
    subprocess.run(
        [CODEEVOLVE_PY, "-m", "codeevolve.cli", "--y",
         f"--inpt_dir={inpt}/", f"--cfg_path={inpt}/config.yaml", f"--out_dir={out}/",
         # -1 loads the latest per-island checkpoint; 0 starts fresh.
         f"--load_ckpt={-1 if args.resume else 0}"],
        cwd=str(inpt),
        env={**os.environ, **api},
        # CodeEvolve asks "Do you wish to continue?" on stdin before starting.
        input="y\n", text=True, check=False,
    )
    report(inpt, args.max_evaluations)


if __name__ == "__main__":
    main()
