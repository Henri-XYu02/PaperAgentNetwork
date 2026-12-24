#!/usr/bin/env python
"""Run ShinkaEvolve on a PAN task, scored by PAN's own evaluator.

The baseline and PAN must be compared on **one** evaluator, not two. That is not
pedantry: ShinkaEvolve's own circle-packing run reported a best score of
3.3860721375, and AdaEvolve's evaluator rejects that program outright as an
invalid packing. Comparing self-reported numbers would have compared validators.

So this builds a Shinka example directory whose `evaluate.py` shells out to the
task's PAN evaluator and writes `metrics.json` / `correct.json` in the format
Shinka reads back. Everything else — the archive, islands, novelty rejection,
UCB model selection — is Shinka's own.

Usage:
    python scripts/shinka_bridge.py --task ada_heilbronn_convex \
        --generations 10 --model gpt-5.6-luna
"""
from __future__ import annotations

import argparse
import pathlib
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pan import DATA  # noqa: E402
from pan.experiments.tasks import get_task, use_data_scratch

BASELINE_ROOT = DATA / "baselines"

# Shinka validates every patched file with a language-appropriate compiler, so
# the declared language must match the artifact. Declaring "python" for
# everything ran `solve.c` and `solve.cpp` through `python -m py_compile`: every
# patch failed validation, proposal retries were exhausted, and three baseline
# runs ended after their seed program with "completed=1, target=20".

LANGUAGES = {".py": "python", ".c": "cpp", ".cc": "cpp", ".cpp": "cpp",
             ".h": "cpp", ".hpp": "cpp", ".cu": "cuda", ".rs": "rust",
             ".go": "go", ".jl": "julia", ".json": "json"}

# Shinka calls `evaluate.py <program> <results_dir>`; the program is whatever it
# evolved from `initial.py`, and every PAN evaluator takes its path as given.
# It is never copied to a shared name first: Shinka runs two evaluations at
# once, and a shared `TASK_DIR/ARTIFACT` let one overwrite the other's program
# before its evaluator read it — `codeevolve_bridge.py` had the same bug.
EVALUATOR = '''"""Scores a Shinka-evolved program with the PAN task evaluator."""
import json, os, subprocess, sys

TASK_DIR = os.path.dirname(os.path.abspath(__file__))
HIGHER_IS_BETTER = {higher!r}


def main(program_path, results_dir):
    os.makedirs(results_dir, exist_ok=True)
    done = subprocess.run(
        [sys.executable, "evaluate.py", os.path.abspath(program_path)],
        cwd=TASK_DIR, capture_output=True, text=True, timeout=3600)
    lines = [l for l in done.stdout.strip().splitlines() if l.strip()]
    score, error = None, None
    for line in reversed(lines):
        try:
            score = float(line.strip())
            break
        except ValueError:
            continue
    if score is None:
        score, error = 0.0, "no score parsed:\\n" + (done.stdout + done.stderr)[-800:]
    elif "REJECTED" in done.stderr:
        error = done.stderr.strip()[:400]

    # Shinka maximises `combined_score`; flip for minimising tasks so its
    # archive ranking means the same thing the task means.
    combined = score if HIGHER_IS_BETTER else -score
    metrics = {{"combined_score": combined, "raw_score": score,
                "public": {{"raw_score": score}}, "stderr": done.stderr[-400:]}}
    with open(os.path.join(results_dir, "metrics.json"), "w") as handle:
        json.dump(metrics, handle, indent=2)
    with open(os.path.join(results_dir, "correct.json"), "w") as handle:
        json.dump({{"correct": error is None, "error": error}}, handle, indent=2)
    print("raw_score", score, "combined_score", combined)


if __name__ == "__main__":
    # Shinka invokes this with named flags, not positional arguments:
    # `evaluate.py --program_path X --results_dir Y`.
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--program_path", required=True)
    ap.add_argument("--results_dir", required=True)
    known, _ = ap.parse_known_args()
    main(known.program_path, known.results_dir)
'''


def comment_for(seed: pathlib.Path, language: str) -> str:
    """The comment token for the EVOLVE-BLOCK markers.

    A programming language fixes its own; only data formats need the seed read
    (`autolab_fredkin`'s circuit.txt comments with ";", `autolab_splay`'s
    accesses.txt with "#"). Reading it off code too turned a C seed's
    `#include` into `# EVOLVE-BLOCK-START`, a preprocessor error: all 20
    replicate-3 `autolab_levenshtein` programs failed to build. CodeEvolve's
    bridge had the same bug on `autolab_msm`.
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
    return "#" if language in ("python", "julia") else "//"


def slug(task_name: str, replicate: int) -> str:
    """Replicates must not share a results directory, or the second wipes the
    first — and both have to survive to be extended later."""
    return task_name if replicate == 1 else f"{task_name}__r{replicate}"


def build(task_name: str, generations: int, model: str, resume: bool = False,
          replicate: int = 1) -> Path:
    task = get_task(task_name)
    name = slug(task_name, replicate)
    workdir = BASELINE_ROOT / "shinka_tasks" / name
    if workdir.exists() and not resume:
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    # Shinka resumes from whatever is already in `results_dir`, counting those
    # programs against `num_generations`. After a failed run left 11 zero-scored
    # programs behind, the relaunch reported "Total Programs 11/10", spent one
    # second and $0.04, and evolved nothing. A rebuild starts clean.
    results = BASELINE_ROOT / "runs" / f"shinka_{name}"
    # `--resume` keeps it deliberately: that same counting is how a finished run
    # is extended, e.g. 30 programs already present and `--generations 50` buys
    # 20 more rather than starting over.
    if results.exists() and not resume:
        shutil.rmtree(results)

    # The task's own harness and evaluator, exactly as a PAN run would get them.
    task.setup(workdir)
    artifact = task.seed_artifact
    seed = workdir / artifact if artifact else None
    if not artifact:
        # KernelBench hands the agent a reference implementation and asks for a
        # faster one, with no starting file to edit. Shinka needs something to
        # evolve, so it starts from the same reference PAN's agents are given.
        reference = workdir / "reference_model.py"
        if not reference.is_file():
            raise SystemExit(f"{task_name} has no seed artifact and no reference")
        artifact, seed = "candidate.py", reference

    (workdir / "shinka_evaluate.py").write_text(EVALUATOR.format(
        higher=task.higher_is_better))
    # Shinka only edits regions marked EVOLVE-BLOCK, and refuses a patch with
    # "No EVOLVE-BLOCK regions found in original content". Copying the raw seed
    # left it nothing it was allowed to change: every baseline run ended after
    # its seed program with "completed=1", which read as ShinkaEvolve failing
    # when it was the bridge withholding the file.
    language = LANGUAGES.get(pathlib.PurePath(artifact).suffix, "python")
    # The marker has to be a comment in the *artifact's own* syntax, which is
    # not always the language Shinka is told to patch in. `autolab_fredkin`
    # evolves a circuit listing that comments with ";", so a "#" marker made
    # every one of 20 programs die on `unknown gate '#'` — a baseline of 0.0
    # that measured our wrapper, not ShinkaEvolve.
    comment = comment_for(seed, language)
    (workdir / "initial.py").write_text(
        f"{comment} EVOLVE-BLOCK-START\n{seed.read_text()}\n"
        f"{comment} EVOLVE-BLOCK-END\n")

    config = {
        "max_evaluation_jobs": 2, "max_proposal_jobs": 2, "max_db_workers": 2,
        "db_config": {"num_islands": 2, "archive_size": 40,
                      "elite_selection_ratio": 0.3,
                      "num_archive_inspirations": 1,
                      "num_top_k_inspirations": 1, "migration_interval": 10,
                      "migration_rate": 0.1, "island_elitism": True,
                      "enforce_island_separation": True,
                      "parent_selection_strategy": "weighted",
                      "parent_selection_lambda": 10,
                      "archive_selection_strategy": "crowding",
                      "island_selection_strategy": "equal"},
        "evo_config": {
            "patch_types": ["diff", "full", "cross"],
            "patch_type_probs": [0.6, 0.3, 0.1],
            "num_generations": generations,
            "max_api_costs": 40.0,
            "max_patch_resamples": 3, "max_patch_attempts": 1,
            "job_type": "local", "language": LANGUAGES.get(
                pathlib.PurePath(artifact).suffix, "python"),
            "llm_models": [model], "meta_llm_models": [model],
            "novelty_llm_models": [model],
            "llm_kwargs": {"temperatures": [0.0, 0.5, 1.0],
                           "reasoning_efforts": ["low", "medium", "high"],
                           "max_tokens": 32768},
            "meta_llm_kwargs": {"temperatures": [0.0], "max_tokens": 16384},
            "novelty_llm_kwargs": {"temperatures": [0.0]},
            "embedding_model": "text-embedding-3-small",
            "code_embed_sim_threshold": 0.99,
            "init_program_path": "initial.py",
            # The replicate slug, never the bare task name: with `task_name`
            # here, replicate 2's 30->50 extensions resumed into replicate 1's
            # directory while replicate 1's own extension was running, and the
            # two processes rewrote it together (2026-09-10).
            "results_dir": str(results),
            "task_sys_msg": task.description[:6000],
        },
    }
    import yaml

    (workdir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (workdir / "run_evo.py").write_text('''import yaml
from shinka.core import ShinkaEvolveRunner, EvolutionConfig
from shinka.database import DatabaseConfig
from shinka.launch import LocalJobConfig

config = yaml.safe_load(open("config.yaml"))
runner = ShinkaEvolveRunner(
    evo_config=EvolutionConfig(**config["evo_config"]),
    job_config=LocalJobConfig(eval_program_path="shinka_evaluate.py"),
    db_config=DatabaseConfig(**config["db_config"]),
)
runner.run()
''')
    return workdir


# Loaded by run_evo.py when PAN_BEDROCK_KEYS is set. Shinka resolves providers and
# prices by model name, so the config keeps the OpenAI name and requests are renamed
# to Bedrock's id here. Bedrock serves no OpenAI embedding model, so the novelty
# filter's embeddings come from Titan Text Embeddings v2.
BEDROCK_PATCH = '''import asyncio, csv, json, os
import boto3
import openai.resources.responses as _responses
from shinka.embed import embedding as _embedding

_MODEL = os.environ["PAN_BEDROCK_MODEL"]


def _rename(kw):
    if not str(kw.get("model", "")).startswith("us."):
        kw["model"] = _MODEL
    return kw


_sync = _responses.Responses.create
_responses.Responses.create = lambda self, *a, **kw: _sync(self, *a, **_rename(kw))
_async = _responses.AsyncResponses.create


async def _acreate(self, *a, **kw):
    return await _async(self, *a, **_rename(kw))


_responses.AsyncResponses.create = _acreate

_row = next(csv.DictReader(open(os.environ["PAN_BEDROCK_KEYS"], encoding="utf-8-sig")))
_titan = boto3.client(
    "bedrock-runtime", region_name=os.environ.get("PAN_BEDROCK_REGION", "us-east-1"),
    aws_access_key_id=next(v for k, v in _row.items() if "Access key ID" in k),
    aws_secret_access_key=next(v for k, v in _row.items() if "Secret" in k))


def get_embedding(self, code):
    single = isinstance(code, str)
    vectors = [json.loads(_titan.invoke_model(
        modelId="amazon.titan-embed-text-v2:0",
        body=json.dumps({"inputText": text[:40000] or " "}))["body"].read())["embedding"]
        for text in ([code] if single else code)]
    return (vectors[0] if single else vectors), 0.0


async def embed_async(self, code):
    return await asyncio.to_thread(get_embedding, self, code)


_embedding.EmbeddingClient.get_embedding = get_embedding
_embedding.AsyncEmbeddingClient.get_embedding = get_embedding
_embedding.AsyncEmbeddingClient.embed_async = embed_async
'''


def main() -> int:
    use_data_scratch()
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--model", default="gpt-5.6-luna")
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--replicate", type=int, default=1)
    parser.add_argument("--resume", action="store_true",
                        help="continue an existing run: keep its program database "
                             "and count what is there toward --generations")
    args = parser.parse_args()

    workdir = build(args.task, args.generations, args.model, args.resume,
                    args.replicate)
    print(f"built {workdir}")
    if args.build_only:
        return 0
    import os
    if os.environ.get("PAN_BEDROCK_KEYS"):
        from pan.orchestration.agent import bedrock_base_url, bedrock_token
        (workdir / "bedrock_patch.py").write_text(BEDROCK_PATCH)
        evo = workdir / "run_evo.py"
        if not evo.read_text().startswith("import bedrock_patch"):
            evo.write_text("import bedrock_patch  # noqa: F401\n" + evo.read_text())
        api = {"OPENAI_API_KEY": bedrock_token(os.environ["PAN_BEDROCK_KEYS"]),
               "OPENAI_BASE_URL": bedrock_base_url(), "PAN_BEDROCK_MODEL": f"us.openai.{args.model}"}
    else:
        api = {"OPENAI_API_KEY": (Path(__file__).resolve().parent.parent / "api_key"
                                  / ".api-key.txt").read_text().strip()}
    done = subprocess.run([sys.executable, "run_evo.py"], cwd=workdir, env={**os.environ, **api})
    return done.returncode


if __name__ == "__main__":
    raise SystemExit(main())
