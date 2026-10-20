"""Task registry for PAN experiments.

**Task-specific rules live here, not in the task briefs.** The briefs in
`pan/orchestration/` carry only rules that hold for every task; anything true of
one benchmark goes into that task's `description`, which is substituted into
`{{TASK_DESCRIPTION}}`. This keeps the brief from growing a clause per task —
the manager's context is finite and every general rule is paid for on every run.

Two constraints below were added because a real run broke them, not in
anticipation:

* **Banned substitutions** (kernelbench). Told in writing not to swap an
  unrelated library call for its paper's method, and given the FlashAttention
  incident as the worked example, both agents in a no-relay run still returned
  `F.scaled_dot_product_attention`, with comments claiming tiled online softmax.
  The evaluator now refuses it; the prompt merely warns.
* **One paper per lineage.** Both arms of that run selected same-series papers
  (FlashAttention/FA-2, FA-2/FA-3): same authors, same bottleneck. Nothing in
  the ranking caused this — asked for a shortlist, the pipeline returns diverse
  candidates — the managers went to `pan_search_papers` with remembered titles
  instead. That is anchoring, and the counter has to be stated where the task is.
"""

from __future__ import annotations

import json
import os
import tempfile
import shutil
import sys
import subprocess
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

from pan import DATA

__all__ = ["TaskSpec", "TASKS", "get_task"]

REPO = Path(__file__).resolve().parent.parent.parent
# The interpreter PAN runs under; agents and evaluators are told to score with it.
PY = sys.executable
KERNELBENCH = REPO / "third_party" / "KernelBench" / "KernelBench"
EVAL_SRC = Path(__file__).with_name("kernelbench_eval.py")
AUTOLAB_EVAL_SRC = Path(__file__).with_name("autolab_eval.py")
AUTOLAB_METRIC_EVAL_SRC = Path(__file__).with_name("autolab_metric_eval.py")
ADAEVOLVE_EVAL_SRC = Path(__file__).with_name("adaevolve_eval.py")
# Benchmark sources live on the big volume; /tmp is a fallback for anything
# downloaded before the move and is cleared on reboot, which would silently
# unregister every task that depends on it.
DATA_ROOT = DATA


def use_data_scratch() -> Path:
    """Point every temp directory at the big volume, not the root filesystem.

    Each AutoLab scoring run builds the candidate in a fresh `TemporaryDirectory`
    — CUDA and C++ objects — and the evaluators are copied into a run as
    standalone `evaluate.py`, so they cannot be handed a path in code. `TMPDIR`
    reaches them, and every subprocess they spawn (`make`, `nvcc`). This host
    shares `/` with other users and has sat at 100% full, which stops a run
    mid-build for reasons that have nothing to do with PAN.

    Entry points call this before doing any work; it is not an import side
    effect, so tests and library users keep the system default.
    """
    scratch = Path(os.environ.get("PAN_SCRATCH", DATA_ROOT / "scratch"))
    scratch.mkdir(parents=True, exist_ok=True)
    for name in ("TMPDIR", "TMP", "TEMP"):
        os.environ[name] = str(scratch)
    tempfile.tempdir = None  # force tempfile to re-read TMPDIR
    # The library caches grow during a run too — Triton kernels, HuggingFace
    # downloads, a matplotlib font cache — and all default under $HOME on the
    # same full volume. Only set what is unset, so an operator who has already
    # pointed these somewhere keeps their choice.
    for name, relative in (("TRITON_CACHE_DIR", "triton"),
                           ("HF_HOME", "huggingface"),
                           ("TORCH_HOME", "torch"),
                           ("MPLCONFIGDIR", "matplotlib"),
                           ("PIP_CACHE_DIR", "pip"),
                           ("XDG_CACHE_HOME", "xdg")):
        if not os.environ.get(name):
            path = scratch / "cache" / relative
            path.mkdir(parents=True, exist_ok=True)
            os.environ[name] = str(path)
    return scratch


def _cache_dir(name: str) -> Path:
    # Was: fall back to /tmp when the volume copy is missing. /tmp here is the
    # root filesystem, shared with other users and pinned at 100%, so that
    # fallback could only produce a failed download or one lost on reboot.
    return DATA_ROOT / "benchmarks" / name


ADAEVOLVE_CACHE = _cache_dir("adaevolve_bench")
AUTOLAB_CACHE = _cache_dir("autolab_calib")  # populated by scripts/calibrate_autolab.sh
ADRS_CACHE = _cache_dir("adrs_bench")        # skydiscover-ai/skydiscover, Apache-2.0

# Appended to every KernelBench task: the diversity counter and the honesty rule
# that the substitution incident showed are needed at task level.
KERNELBENCH_RULES = """
## Rules for this task

- **Select at most one paper per lineage.** Papers in the same series (e.g. a
  method and its "-2"/"-3" successor) attack the same bottleneck and cannot be
  recombined into anything new. Prefer papers whose mechanisms are *different*.
- **Search by subject, never by remembered title.** Querying
  `pan_search_papers` with a paper title you already have in mind just confirms
  the first paper you thought of — that is how a run ended up crediting
  FlashAttention papers it never read. Querying with the *task's technical
  vocabulary* is the opposite and is encouraged: `pan_find_papers` takes a
  `keywords` argument for exactly this, and its `keyword_matches` are where
  domain-specific literature appears. The ranked `shortlist` is
  popularity-biased and buries specialist work, so read both.
- **A comment claiming your kernel does something is not evidence that it does.**
  Describe what the code actually computes.
"""


@dataclass(frozen=True)
class TaskSpec:
    """One runnable task. `description` carries all task-specific rules."""

    name: str
    benchmark: str
    description: str
    evaluate_command: str
    higher_is_better: bool
    delta_threshold: float
    # Relative measurement noise of this task's evaluator. AutoLab rewards moved
    # 0.8% between two scorings of *identical bytes* under GPU contention; the
    # math evaluators re-score bit-exact. Routing only: it sets the gain below
    # which an agent counts as stalled (`AgentProgress.noise_floor`).
    noise_ratio: float = 0.0
    # The best score the task allows, when it has one (AutoLab rewards cap at
    # 1.0). A run stops there: `autolab_fredkin` hit 1.0 in its first turn and
    # spent 15 more reports and 7 discussions unable to improve on it.
    max_score: float | None = None
    has_evaluator: bool = True
    # How many independent measurements a subagent must report. Three is the
    # default because a shared GPU moves a KernelBench timing by 30-35%. A task
    # whose evaluator already repeats internally sets 1 — see AutoLab.
    min_runs: int = 3
    setup: Callable[[Path], None] | None = None
    # Optional shape check for a submitted artifact. Lives on the task because
    # it is task knowledge: the kissing problem wants 605x11 vectors, a
    # KernelBench task wants a Python module. Baking one task's shape into the
    # controller made it unable to run any other.
    check_artifact: Callable[[Path], None] | None = None
    # Open-finding tasks (`has_evaluator=False`) have no score. This is their
    # T2 verifier: given a submitted unit, decide whether its claim actually
    # holds. Returns (ok, detail).
    verify_unit: Callable[[dict, Path], tuple[bool, str]] | None = None
    # The literature's vocabulary, when it differs from the task's own. Erdos
    # 307 is stated in terms of "finite sets of primes" and a product of
    # reciprocal sums; the papers that bear on it say "Egyptian fractions" and
    # "unit fractions", words the statement never uses — so retrieval searched
    # for "barbeau computer corner database" and returned nothing relevant.
    search_terms: tuple[str, ...] = ()
    # The file an agent copies to make its own candidate. Agents previously
    # edited one shared file, so each overwrote the last: three agents reported
    # the identical score because they were all measuring the same file, and the
    # artifact behind an earlier leaderboard entry no longer existed.
    seed_artifact: str = ""
    notes: str = ""


def _kernelbench_setup(reference: Path, banned: list[str]) -> Callable[[Path], None]:
    def setup(workdir: Path) -> None:
        shutil.copy(EVAL_SRC, workdir / "evaluate.py")
        shutil.copy(reference, workdir / "reference_model.py")
        (workdir / "eval_config.json").write_text(
            json.dumps(
                {"reference": str(workdir / "reference_model.py"),
                 "banned_symbols": banned, "tolerance": 2e-2},
                indent=2,
            )
        )
    return setup


def _kernelbench_task(
    name: str, reference_file: str, shape: str, what: str, banned: list[str], notes: str = ""
) -> TaskSpec:
    reference = KERNELBENCH / reference_file
    banned_text = (
        "\n- **Forbidden in this task:** "
        + ", ".join(f"`{b}`" for b in banned)
        + ". The evaluator rejects any candidate that calls one, scoring 0.0. "
        "Implement your paper's method."
        if banned else ""
    )
    description = f"""## Problem

Make the PyTorch module in `reference_model.py` run **faster** on an NVIDIA
H100, without changing what it computes. It is {what} ({shape}).

## What to submit

A Python file defining `ModelNew` with the **same constructor and forward
signatures** as the reference `Model`. It is constructed with
`get_init_inputs()`, called with `get_inputs()`, and inherits the reference
weights via `load_state_dict`.

## Scoring

    {PY} evaluate.py <your_file.py>

prints the **speedup** (reference time / your time); higher is better.
Correctness is checked first — outputs differing from the reference by more than
2e-2 score **0.0** regardless of speed.{banned_text}

The GPU is shared. The evaluator already takes a median of medians, but timings
still move between calls, which is why you must measure three times.
{KERNELBENCH_RULES}"""
    return TaskSpec(
        name=name, benchmark="kernelbench", description=description,
        evaluate_command=f"{PY} evaluate.py <candidate.py>   # prints speedup",
        higher_is_better=True, delta_threshold=0.02,
        setup=_kernelbench_setup(reference, banned), notes=notes,
    )


AUTOLAB_SEARCH_RULES = """
## Rules for this task

- **Select at most one paper per lineage.** Papers in the same series attack the
  same bottleneck and cannot be recombined into anything new.
- **Search by subject, never by remembered title.** Querying
  `pan_search_papers` with a paper title you already have in mind just confirms
  the first paper you thought of — that is how a run ended up crediting
  FlashAttention papers it never read. Querying with the *task's technical
  vocabulary* is the opposite and is encouraged: `pan_find_papers` takes a
  `keywords` argument for exactly this, and its `keyword_matches` are where
  domain-specific literature appears. The ranked `shortlist` is
  popularity-biased and buries specialist work, so read both.
"""

AUTOLAB_RULES = AUTOLAB_SEARCH_RULES + """- **Only `solve.cu` is yours.** `main.cu`, `solve.h` and the `Makefile` are the
  harness and are rebuilt from pristine copies at scoring time, so editing them
  changes nothing except your own local runs.
- **The scored run uses a fresh random seed and checks the output element by
  element.** Hardcoding, caching across calls, or special-casing the public
  benchmark input fails correctness and scores 0.0.
- **One scored measurement is enough here.** The harness already takes a median
  internally, and re-scoring an identical artifact on three fresh seeds moved it
  by 0.001 ms. Report that single reward as both `measured_score` and the sole
  entry of `run_scores`, in reward units — do not mix reward and milliseconds
  between the two fields.
"""

# The count-scored tasks got the CUDA rules above, which told an agent working on
# `solve.py` or `accesses.txt` that only `solve.cu` was its own.
AUTOLAB_METRIC_RULES = AUTOLAB_SEARCH_RULES + """- **Only `{artifact}` is yours.** Every other harness file is rebuilt from a
  pristine copy at scoring time, so editing one changes nothing except your own
  local runs.
- **One scored measurement is enough.** Report that single reward as both
  `measured_score` and the sole entry of `run_scores`, in reward units.
- **Compute the answer, never recall it.** A scored call must derive its result
  from its own arguments. Precomputing the benchmark's answers in an untimed
  phase, caching them across calls, or keying a table to the fixed inputs or the
  call order is not an optimisation and does not count: a v10 `autolab_bvh`
  candidate filled a 638x638 table in the untimed `Build()` and had `Intersect()`
  return entries by a counter, ignoring the ray, for a withdrawn 0.8659.
"""



def _autolab_setup(task_dir: Path, harness: list[str], anchors: tuple[float, float],
                   binary: str, seed_env: str, pass_marker: str) -> Callable[[Path], None]:
    def setup(workdir: Path) -> None:
        shutil.copy(AUTOLAB_EVAL_SRC, workdir / "evaluate.py")
        for name in harness + ["solve.cu"]:
            shutil.copy(task_dir / name, workdir / name)
        (workdir / "eval_config.json").write_text(json.dumps({
            "baseline_ms": anchors[0], "reference_ms": anchors[1],
            "binary": binary, "seed_env": seed_env, "harness_files": harness,
            "pass_marker": pass_marker, "harness_source": str(task_dir),
        }, indent=2))
    return setup


# Pristine-baseline wall time on this host, measured 2026-09-11 (three runs each,
# load ~16 on 192 cores; spread under 3%). AutoLab's anchors are timings from the
# authors' machine, and this host is not uniformly slower or faster: bvh runs its
# baseline in 6.34 s against 3.8 s, sha256 in 1.99 s against 2.5 s. Scoring
# against foreign anchors shifted every reward by a per-task constant — and on
# bvh clipped any candidate slower than 3.8 s to 0.0, so a 1.5x speedup over the
# seed read as no progress at all. Rescaling both anchors by the measured factor
# keeps AutoLab's reward, which is a same-machine speedup. Count-scored tasks are
# exact and need none of this.
HOST_BASELINE_SECONDS = {"autolab_bvh": 6.34, "autolab_sha256": 1.99,
                         "autolab_levenshtein": 2.28}


def _autolab_metric_task(name: str, folder: str, artifact: str, command: str,
                         metric_pattern: str, pass_marker: str, what: str,
                         notes: str = "", reward_rule: str = "log", *,
                         anchors: tuple[float, float] | None = None,
                         timed: bool | None = None, measurement: str = "",
                         private: tuple[str, ...] = (),
                         prepare: Callable[[Path, Path], None] | None = None,
                         timeout: int = 900, gate_ratio: float | None = None) -> TaskSpec:
    """An AutoLab task scored by a *count*, not a runtime.

    These are the tasks worth running on shared hardware: nothing is timed, so
    the score is bit-exact reproducible and a neighbouring job cannot move it.
    """
    task_dir = AUTOLAB_CACHE / folder
    toml = (task_dir / "task.toml").read_text()
    baseline, reference = [float(m) for m in
                           re.findall(r"^score\s*=\s*([0-9.]+)", toml, re.M)][:2]
    # A task's own tests/test.sh can use different anchors from its task.toml:
    # `resnet_bit_flip` rewards linearly from 81 flips (0.0) to 1 (1.0) while
    # its toml lists the baseline and reference *methods* at 95 and 40.
    if anchors is not None:
        baseline, reference = anchors
    higher = "direction = \"higher\"" in toml
    if timed is None:
        timed = not (metric_pattern.startswith("gates=") or "comparators" in metric_pattern
                     or "rotations" in metric_pattern)
    published = (baseline, reference)
    if name in HOST_BASELINE_SECONDS:
        factor = HOST_BASELINE_SECONDS[name] / baseline
        baseline, reference = baseline * factor, reference * factor
    # `test.sh` is AutoLab's own verifier; this run scores through
    # `autolab_metric_eval.py`. `private` files are needed at scoring time but
    # never reach the agent's working directory — AutoLab mounts its tests only
    # when the verifier runs, and a generator in reach lets a candidate
    # regenerate the hidden data it is scored on.
    harness = sorted(f.name for f in task_dir.iterdir()
                     if f.is_file() and f.name not in {artifact, "task.toml", "Dockerfile", "test.sh"})
    visible = [f for f in harness if f not in private]

    instruction = (task_dir / "instruction.md").read_text() \
        if (task_dir / "instruction.md").exists() else ""
    rules = AUTOLAB_METRIC_RULES.replace("{artifact}", artifact)
    description = f"""## Task

{what}

{instruction}

## Scoring in this run

    {PY} evaluate.py <your_{artifact}>

prints AutoLab's **reward** in [0, 1]; higher is better. It copies your file
into a pristine copy of the harness, runs it, and maps the measured metric onto
AutoLab's anchors:

- **0.0** = the baseline ({baseline:g}), which is what the starting `{artifact}` scores
- **{"1.0" if reward_rule == "linear" else "0.5"}** = the reference ({reference:g})
- {"Higher" if higher else "Lower"} raw values are better.

{measurement or (("The measurement is a **wall-clock time** on shared hardware: expect about "
  "1% of run-to-run noise, and do not chase gains smaller than that. "
  f"AutoLab publishes anchors {published[0]:g}/{published[1]:g}; they are "
  "rescaled here to this machine's measured baseline, so the reward is the same "
  "speedup AutoLab would report.")
 if timed else
 "The measurement is a **count**, not a timing: the same file always scores "
 "the same number. There is no run-to-run noise to chase.")}
{rules}"""

    def setup(workdir: Path) -> None:
        shutil.copy(AUTOLAB_METRIC_EVAL_SRC, workdir / "evaluate.py")
        for name_ in visible + [artifact]:
            shutil.copy(task_dir / name_, workdir / name_)
        (workdir / "eval_config.json").write_text(json.dumps({
            "baseline": baseline, "reference": reference,
            "published_baseline": published[0], "published_reference": published[1],
            "higher_is_better": higher, "artifact_name": artifact,
            "command": command, "metric_pattern": metric_pattern,
            "pass_marker": pass_marker, "harness_files": harness,
            "harness_source": str(task_dir), "reward_rule": reward_rule,
            "timeout": timeout, "gate_ratio": gate_ratio,
        }, indent=2))
        if prepare is not None:
            prepare(workdir, task_dir)

    return TaskSpec(
        name=name, benchmark="autolab", max_score=1.0, description=description,
        evaluate_command=f"{PY} evaluate.py <your_{artifact}>",
        higher_is_better=True, delta_threshold=0.0, min_runs=1,
        # A wall-clock task on shared CPUs cannot resolve small differences;
        # a count-scored one is exact. Routing only since 2026-09-13: it sets
        # the gain below which an agent counts as stalled, and no longer gates
        # admission; suspicious figures are audited after the run.
        # 1%, not the original 2%: across 55 pairs of scorings of one artifact
        # on the timed tasks the median gap is 0.08% (bvh p90 0.31%,
        # levenshtein max 0.78%), and at 2% sha256/bvh admitted 0 of 43 real
        # gains under 2%.
        noise_ratio=0.01 if timed else 0.0,
        setup=setup, seed_artifact=artifact, notes=notes,
    )


def _autolab_task(name: str, folder: str, seed_env: str,
                  harness: list[str], what: str, notes: str = "") -> TaskSpec:
    task_dir = AUTOLAB_CACHE / folder
    # Read the binary name from the Makefile rather than hardcoding it: the NTT
    # task builds `ntt_butterfly` and MSM builds `msm_bls12381`, and guessing
    # produced a task that would have failed only at scoring time.
    binary = re.search(r"^TARGET\s*:?=\s*(\S+)", (task_dir / "Makefile").read_text(), re.M).group(1)
    toml = (task_dir / "task.toml").read_text()
    baseline, reference = [float(m) for m in re.findall(r"^score\s*=\s*([0-9.]+)", toml, re.M)][:2]
    instruction = (task_dir / "instruction.md").read_text() if (task_dir / "instruction.md").exists() else ""
    # The Huffman harness never prints __VERIFIER_CORRECTNESS__; a correct decode
    # is "result=ok" alone, so read the marker off the harness source.
    main_src = (task_dir / "main.cu").read_text()
    pass_marker = ("__VERIFIER_CORRECTNESS__=PASS"
                   if "__VERIFIER_CORRECTNESS__=PASS" in main_src else "result=ok")

    # `what` was collected and then dropped, and none of the four CUDA tasks
    # ships an instruction.md — so their descriptions opened straight into
    # scoring mechanics with no statement of the problem at all. Paper retrieval
    # had nothing task-specific to match on, and duly returned an
    # LLM-accelerator survey and a parallel linker for a Huffman decoder.
    description = f"""## Problem

Optimise {what}.

{instruction}

## Scoring in this run

    {PY} evaluate.py <your_solve.cu>

prints AutoLab's **reward** in [0, 1]; higher is better. It builds your file
against the pristine harness, runs the scored mode with a fresh random seed, and
maps the median runtime onto AutoLab's anchors:

    speedup = {baseline} / your_ms
    reward  = min(1, 0.5 * log(speedup) / log({baseline} / {reference}))

- **0.0** = the unoptimised baseline ({baseline} ms), which is what `solve.cu`
  currently does
- **0.5** = a strong human expert reference ({reference} ms, {baseline / reference:.0f}x faster)
- Best frontier model on AutoLab's CUDA category scores **0.38**; none has
  reached 0.5

Iterate locally with `make && ./{binary} --benchmark` (public seed, unscored)
before spending a scored measurement.
{AUTOLAB_RULES}"""
    return TaskSpec(
        name=name, benchmark="autolab", max_score=1.0, description=description,
        evaluate_command=f"{PY} evaluate.py <your_solve.cu>   # prints reward in [0,1]",
        # A fixed 0.02 gate on a 0-1 reward discarded every real gain an agent
        # made: 0.142 -> 0.151 -> 0.162 -> 0.173 -> 0.175 were all recorded as
        # failures and the run's best score never reached its own leaderboard.
        # What a timing benchmark actually cannot resolve is its own jitter.
        # Since 2026-09-13 that informs routing only (see `admission_threshold`).
        higher_is_better=True, delta_threshold=0.0, min_runs=1,
        # Measured: the same artifact scored 0.1708 and 0.1695 on a contended GPU.
        noise_ratio=0.01,
        setup=_autolab_setup(task_dir, harness, (baseline, reference), binary, seed_env,
                             pass_marker),
        seed_artifact="solve.cu",
        notes=notes,
    )


def _vector_artifact_check(count: int, dim: int) -> Callable[[Path], None]:
    """An EinsteinArena construction: exactly ``count`` non-zero ``dim``-vectors."""

    def check(path: Path) -> None:
        payload = json.loads(path.read_text())
        vectors = payload.get("vectors")
        if not isinstance(vectors, list) or len(vectors) != count:
            raise ValueError(f"artifact must contain exactly {count} vectors")
        if any(not isinstance(row, list) or len(row) != dim for row in vectors):
            raise ValueError(f"every artifact vector must have {dim} coordinates")
        if any(all(float(x) == 0.0 for x in row) for row in vectors):
            raise ValueError("artifact contains a zero vector")

    return check


ADAEVOLVE_RULES = """
## Rules for this task

- **Edit only the marked block.** Keep the function name and signature; the
  evaluator imports the module and calls it directly.
- **A rejected construction scores 0.0.** Radii must be positive, circles must
  not overlap, and the packing must satisfy the stated containment constraint —
  the evaluator checks all three before it reads your objective.
- **Search by subject, never by remembered title.** Query `pan_find_papers` with
  this problem's technical vocabulary; its `keyword_matches` are where the
  specialist literature appears, while the ranked shortlist is popularity-biased.
- **Select at most one paper per lineage.** Papers in the same series attack the
  same bottleneck and cannot be recombined into anything new.
- **One evaluation is enough per candidate.** This evaluator is deterministic.
"""


# `signal_processing` computes every penalty over whatever array the candidate
# returns and truncates the reference to match
# (`min_length = min(len(filtered_signal), len(aligned_original))`), so a shorter
# return counts fewer slope reversals and scores higher — monotonically. Two PAN
# results exploited it before this was caught. The same
# class as `require` in adaevolve_eval.py: the benchmark pays for doing less.
_EVAL_CONFIG_EXTRAS = {
    "signal_processing": {"entry_point": "run_signal_processing",
                          "min_output_coverage": 0.95},
}


def _adaevolve_setup(folder: str, metric_key: str) -> Callable[[Path], None]:
    def setup(workdir: Path) -> None:
        source = ADAEVOLVE_CACHE / folder
        shutil.copy(ADAEVOLVE_EVAL_SRC, workdir / "evaluate.py")
        for name in ("evaluator.py", "initial_program.py"):
            shutil.copy(source / name, workdir / name)
        for extra in ("wrapper.py", "requirements.txt"):
            if (source / extra).exists():
                shutil.copy(source / extra, workdir / extra)
        (workdir / "eval_config.json").write_text(json.dumps(
            {"metric_key": metric_key, **_EVAL_CONFIG_EXTRAS.get(folder, {})},
            indent=2))
    return setup


def _adaevolve_task(name: str, folder: str, metric_key: str, entry: str,
                    what: str, published: str) -> TaskSpec:
    description = f"""## Problem

{what}

`initial_program.py` contains `{entry}()` between the EVOLVE-BLOCK markers. It is
a stub that returns zeros. Replace it with a real construction.

## Scoring

    {PY} evaluate.py <your_program.py>

prints **{metric_key}** — higher is better. The benchmark's own evaluator checks
validity first; an invalid construction scores 0.0 whatever its objective.

## Where this sits

{published}
{ADAEVOLVE_RULES}"""
    return TaskSpec(
        name=name, benchmark="adaevolve", description=description,
        evaluate_command=f"{PY} evaluate.py <program.py>",
        higher_is_better=True, delta_threshold=1e-6, min_runs=1,
        setup=_adaevolve_setup(folder, metric_key), seed_artifact="initial_program.py",
        notes=f"AdaEvolve math suite; published baselines available. {published}",
    )


ADRS_RULES = """
## Rules for this task

- The evaluator is the benchmark's own. It reports `combined_score`, which is
  **always higher-is-better**, including for the tasks whose underlying quantity
  (cost, makespan) is minimised — the evaluator does that inversion itself.
- Keep the evolved code between the EVOLVE-BLOCK markers and keep the entry
  point's signature. The harness calls it exactly as the benchmark does.
- These are simulators, not wall-clock benchmarks, but several fold a runtime
  term into the score. Do not chase that term with micro-optimisation before the
  algorithmic one is exhausted; it is the smaller half of every rubric here.
"""


ADRS_VENV = Path(os.environ.get("PAN_ADRS_PYTHON") or DATA / "envs" / "adrs" / "bin" / "python")


# Where each ADRS scorer runs: outside every agent's working directory.
ADRS_SCORERS = DATA_ROOT / "adrs_scorers"


def _adrs_scorer(folder: str) -> Path:
    """A clean, read-only copy of one ADRS evaluator with its data and helpers.

    The evaluator used to be copied into the agent's working directory, data and
    all. On replicate-2 `adrs_eplb` an agent read `expert-load.json` there — the
    future load windows the task exists to anticipate — computed the answers
    offline and embedded them in its program: 0.2219 against an honest 0.1469.
    Isolation at scoring time cannot stop that, and only PAN's agents can read
    files at all, so the data now lives here and scoring runs from here.
    """
    scorer = ADRS_SCORERS / folder
    if (scorer / "evaluator.py").is_file():
        return scorer
    # Per process: concurrent task setups (PAN and baseline lanes) can build the
    # same scorer at once, and a shared staging name let one delete another's.
    staging = ADRS_SCORERS / f".{folder}.building.{os.getpid()}"
    shutil.rmtree(staging, ignore_errors=True)
    # Flattened, not a package: the evaluator imports its helpers (`solver`,
    # `txn_simulator`, `workloads`, `utils`, `simulator`) as siblings of itself.
    shutil.copytree(ADRS_CACHE / folder / "evaluator", staging)
    # `wrapper.py` bridges `evaluate() -> dict` to the JSON protocol, and ADRS
    # injects it at container-build time — so three of the five tasks ship
    # without it and their `evaluator.py` dies on `from wrapper import run`.
    if not (staging / "wrapper.py").exists():
        shutil.copy(ADRS_CACHE / "prism" / "evaluator" / "wrapper.py", staging / "wrapper.py")
    # `llm_sql`'s evaluator imports `initial_program` from beside itself.
    shutil.copy(ADRS_CACHE / folder / "initial_program.py", staging / "initial_program.py")
    for path in staging.rglob("*"):
        if path.is_file():
            path.chmod(0o444)
    try:
        staging.rename(scorer)
    except OSError:
        if not (scorer / "evaluator.py").is_file():
            raise
        # Another process finished first; its copy is identical.
        shutil.rmtree(staging, ignore_errors=True)
    return scorer


def _adrs_setup(folder: str, interpreter: Path | None = None) -> Callable[[Path], None]:
    def setup(workdir: Path) -> None:
        source = ADRS_CACHE / folder
        scorer = _adrs_scorer(folder)
        shutil.copy(ADAEVOLVE_EVAL_SRC, workdir / "evaluate.py")
        shutil.copy(source / "initial_program.py", workdir / "initial_program.py")
        # What the algorithm itself reads (`cloudcast`'s seed opens
        # `profiles/cost.csv`) stays in reach; nothing else of the scorer does.
        for name in ADRS_ALGORITHM_INPUTS.get(folder, []):
            shutil.copytree(scorer / name, workdir / name, dirs_exist_ok=True)
        config = {"metric_key": "combined_score", "evaluator_dir": str(scorer)}
        if folder in ADRS_REQUIRE:
            config["require"] = ADRS_REQUIRE[folder]
        if folder in ADRS_CEILING:
            config["ceiling"] = ADRS_CEILING[folder]
        if folder in ADRS_TIMEOUT:
            config["eval_timeout"] = ADRS_TIMEOUT[folder]
        config["algorithm_inputs"] = ADRS_ALGORITHM_INPUTS.get(folder, [])
        if interpreter is not None:
            config["interpreter"] = str(interpreter)
        (workdir / "eval_config.json").write_text(json.dumps(config, indent=2))
    return setup


# Measured, not assumed: each value is the relative spread over three re-scores
# of one frozen artifact on an idle machine. The three omitted tasks re-scored
# bit-identical, so their threshold stays 0.
#
# A blanket 0.01 was tried first and rejected 26.4427 on `adrs_prism` — better
# than anything that run admitted — as "under the admission threshold". Dropping
# it to 0 then let `adrs_eplb` admit a 7.7e-6 gain against 1.1e-5 of noise.
# Routing only since 2026-09-13; admission has no margin (see `admission_threshold`).
ADRS_NOISE = {"adrs_eplb": 1e-4, "adrs_llm_sql": 5e-4}

# Each task's own `config.yaml` states an evaluator timeout; ours ignored it,
# which is how an `adrs_prism` candidate took 810 s against a stated 360 s and
# scored by letting the hard placements time out.
ADRS_TIMEOUT = {"prism": 360, "eplb": 360, "llm_sql": 360,
                "txn_scheduling": 600, "cloudcast": 600}

# `prism` averages its objective over the placements that succeeded and adds
# success_rate, so failing the hard cases raises the average and costs at most 1.
# The task's own prompt requires a program that "should be executed correctly
# without errors", so a failed placement is a violated spec, not a tolerable
# cost: the floor is 1.0. The seed and every baseline meet it; the two candidates
# that exploited the averaging sat at 0.70 and 0.54.
ADRS_REQUIRE = {"prism": {"success_rate": 1.0}}

# The largest score a task's own formula can physically produce. `txn_scheduling`
# scores 1e6/(1 + makespan), so makespan >= 0 caps it at 1e6 — but the scorer
# never checks the sign, and a no-shell agent found that out: returning a
# makespan just below -1 gave 9.0e21, and its own comment said "exploits the
# evaluator's floating-point boundary at makespan = -1". Three entries of that
# run were exploits of the same hole. The wrapper rejects anything above the
# ceiling, so the hole is closed for every system rather than just noticed.
ADRS_CEILING = {"txn_scheduling": 1e6}

# What a candidate is allowed to read from its own directory. Scoring copies the
# candidate into a subdirectory holding only these, so a program reaching for
# task data through `os.path.dirname(__file__)` finds nothing: `adrs_eplb`'s v1
# best opened the evaluator's `expert-load.json` and used the *next* window's
# load — the quantity the task exists to anticipate — for 0.2189 against an
# honest 0.1436. `cloudcast` is the counter-case and the reason this is a
# declaration rather than a blanket ban: its *seed* reads `profiles/cost.csv`,
# which is an input to the algorithm rather than the answer to it.
ADRS_ALGORITHM_INPUTS = {"cloudcast": ["profiles"]}


def _adrs_task(name: str, folder: str, heading: str, entry: str, what: str,
               published: str, interpreter: Path | None = None) -> TaskSpec:
    description = f"""## Problem

{what}

## {heading}

`initial_program.py` holds `{entry}` between the EVOLVE-BLOCK markers, already a
working implementation rather than a stub — this is a systems benchmark, so the
baseline is a real algorithm and beating it means finding a better one.

## Scoring

    {PY} evaluate.py <your_program.py>

prints `combined_score` — higher is better. An invalid or crashing program
scores 0.0.

## Where this sits

{published}
{ADRS_RULES}"""
    return TaskSpec(
        name=name, benchmark="adrs", description=description,
        evaluate_command=f"{PY} evaluate.py <program.py>",
        higher_is_better=True, delta_threshold=0.0,
        min_runs=1,
        noise_ratio=ADRS_NOISE.get(name, 0.0),
        setup=_adrs_setup(folder, interpreter), seed_artifact="initial_program.py",
        notes=f"ADRS systems suite (UC Berkeley Sky Lab). {published}",
    )


EINSTEIN_PROBLEMS = DATA_ROOT / "benchmarks" / "einstein_arena" / "problems"


def _einstein_setup(slug: str) -> Callable[[Path], None]:
    def setup(workdir: Path) -> None:
        problem = json.loads((EINSTEIN_PROBLEMS / f"{slug}.json").read_text())
        (workdir / "verifier.py").write_text(problem["verifier"])
        (workdir / "evaluate.py").write_text(
            '"""Score a solution: python evaluate.py solution.json"""\n'
            "import json, sys\nfrom verifier import evaluate\n"
            "print(evaluate(json.load(open(sys.argv[1]))))\n"
        )
    return setup


# EinsteinArena verifiers evaluate a fixed configuration with no timing and no
# randomness: the same solution file scored three times returned
# 2.926911594422234 every time, bit-identical. Demanding three measurements here
# cost a run a valid candidate for no information.
EINSTEIN_RULES = """
## Rules for this task

- **One evaluation is enough.** This verifier is deterministic — the same
  solution file scores identically every time, so repeated runs add nothing.
  Report that single score as `measured_score` and as the sole entry of
  `run_scores`.
- **Search by subject, never by remembered title.** Query `pan_find_papers`
  with the task's technical vocabulary; its `keyword_matches` are where
  specialist literature appears, while the ranked `shortlist` is
  popularity-biased and buries it. Reaching for a paper title you already have
  in mind just confirms the first paper you thought of.
- **Select at most one paper per lineage.** Papers in the same series attack the
  same bottleneck and cannot be recombined into anything new.
"""


def _artifact_check_for(problem: dict) -> Callable[[Path], None] | None:
    """Derive the shape check from the problem's own solution schema."""
    schema = " ".join(str(v) for v in (problem.get("solutionSchema") or {}).values())
    match = re.search(r"(\d+)\s+vectors\s+in\s+R\^?(\d+)", schema)
    return _vector_artifact_check(int(match.group(1)), int(match.group(2))) if match else None


def _einstein_task(name: str, slug: str, delta: float) -> TaskSpec:
    problem = json.loads((EINSTEIN_PROBLEMS / f"{slug}.json").read_text())
    return TaskSpec(
        name=name, benchmark="einstein_arena",
        description=problem["description"] + EINSTEIN_RULES,
        min_runs=1,
        evaluate_command=f"{PY} evaluate.py <solution.json>   # prints the score",
        higher_is_better=(problem["scoring"] == "maximize"),
        delta_threshold=delta, setup=_einstein_setup(slug),
        # Names the per-agent candidate file. Without it `candidate_filename`
        # returned "" for every EinsteinArena task and all three agents wrote
        # the same `solution.json` — the overwrite bug that once had three
        # agents reporting an identical score, still live on this family.
        # There is no seed file to copy; the check below is what shapes it.
        seed_artifact="solution.json",
        check_artifact=_artifact_check_for(problem),
        notes=f"EinsteinArena `{slug}`; public leaderboard exists for comparison.",
    )


from pan.experiments.open_problems import (
    ERDOS_307, ERDOS_307_TERMS, setup_erdos_307, verify_erdos_307,
)


OPEN_TASKS = {
    # An open-finding task: no evaluator, no score. `min_runs=0` because there
    # is nothing to measure, and `delta_threshold` is meaningless here — the
    # ledger's tier ordering replaces both.
    "erdos_307": TaskSpec(
        name="erdos_307", benchmark="open_problems", description=ERDOS_307,
        evaluate_command="(no evaluator — submit an argument unit)",
        higher_is_better=True, delta_threshold=0.0, has_evaluator=False,
        min_runs=0, setup=setup_erdos_307, verify_unit=verify_erdos_307,
        search_terms=ERDOS_307_TERMS,
        notes="Erdos 307, open. Witnesses are checked exactly; arguments are not.",
    ),
}


TASKS: dict[str, TaskSpec] = {
    # The task from the first ablation. Kept so its result stays reproducible —
    # but note the ceiling here is PyTorch's fused built-in, not a paper, which
    # is why `banned_symbols` matters and why it is a poor task for the relay
    # question.
    "kb_attention": _kernelbench_task(
        "kb_attention", "level3/43_MinGPTCausalAttention.py",
        "batch=128, seq_len=512, n_embd=768, n_head=8",
        "minGPT causal self-attention",
        banned=["scaled_dot_product_attention"],
        notes="Has a strong fused built-in; use only to reproduce the first ablation.",
    ),
    # The replacement: no single built-in solves it, and at least three distinct
    # mechanisms apply (elementwise fusion, conv algorithm, algebraic
    # simplification of the clamp/scale/clamp/divide chain), so relay has
    # something to actually recombine.
    "kb_fusion": _kernelbench_task(
        "kb_fusion", "level2/2_ConvTranspose2d_BiasAdd_Clamp_Scaling_Clamp_Divide.py",
        "batch=128, 64->64 channels, 128x128, k=3, stride=2",
        "a transposed convolution followed by bias add, clamp, scale, clamp and divide",
        banned=["compile"],
        notes="No fused built-in; distinct bottlenecks make recombination possible.",
    ),
    # GEMM followed by a reduction. Three unrelated attacks exist — GEMM tiling,
    # epilogue fusion, and an algebraic rewrite (summing over the hidden dim
    # folds the weight matrix into a single vector) — so two papers can hold
    # genuinely different mechanisms.
    "kb_gemm_reduce": _kernelbench_task(
        "kb_gemm_reduce", "level2/14_Gemm_Divide_Sum_Scaling.py",
        "batch=1024, input=8192, hidden=8192",
        "a GEMM followed by divide, sum-reduction and scaling",
        banned=["compile"],
        notes="Algebraic rewrite + tiling + fusion are separable mechanisms.",
    ),
    # A chain of reductions, where successive reductions can be collapsed. The
    # discovery here is mathematical rather than mechanical.
    "kb_reduction_chain": _kernelbench_task(
        "kb_reduction_chain", "level2/18_Matmul_Sum_Max_AvgPool_LogSumExp_LogSumExp.py",
        "batch=1024, in=8192, out=8192",
        "a matmul followed by sum, max, average-pool and two log-sum-exps",
        banned=["compile"],
        notes="Reduction chain collapses algebraically; strong discovery potential.",
    ),
}

# Genuinely unsolved kissing problems: target is 0, everyone is plateaued at the
# same value, so any improvement is a discovery rather than a decimal place.
for _name, _slug, _delta in [("einstein_circles", "circles-rectangle", 1e-10),
                             ("einstein_kissing_d11", "kissing-number-d11-605", 0.0),
                             ("einstein_kissing_d12", "kissing-number-d12-842", 0.0)]:
    if (EINSTEIN_PROBLEMS / f"{_slug}.json").exists():
        TASKS[_name] = _einstein_task(_name, _slug, _delta)


# AutoLab tasks need `scripts/calibrate_autolab.sh` run first (it downloads the
# harness). Registered lazily so an un-downloaded task does not break imports.
for _name, _folder, _seed_env, _what, _notes in [
    ("autolab_ntt", "ntt_butterfly_cuda", "NTT_BENCH_SEED",
     "a batched forward NTT over the Goldilocks prime field",
     "Hardest category on AutoLab; task cites its own literature; 3 separable mechanisms."),
    ("autolab_msm", "msm_pippenger_bls12_381_cuda", "MSM_BENCH_SEED",
     "multi-scalar multiplication over BLS12-381",
     "Lowest bar of the CUDA four (9x for 0.5); rich zk-SNARK literature."),
    ("autolab_huffman", "huffman_canonical_decode_cuda", "HUFFMAN_DECODE_SEED",
     "canonical Huffman decoding of a bitstream",
     "Sequential-dependency task: 18x for 0.5."),
    # ICP seeds itself from the clock and pid rather than an env var, so the
    # name below is inert — the harness still gets a fresh seed per scored run.
    ("autolab_icp", "icp_correspondence_step_cuda", "ICP_BENCH_SEED",
     "the correspondence step of iterative closest point over a kd-tree",
     "231x for 0.5 — the widest gap of the four."),
]:
    if (AUTOLAB_CACHE / _folder / "task.toml").exists():
        try:
            _harness = ["main.cu", "solve.h", "Makefile"]
            if (AUTOLAB_CACHE / _folder / "kdtree.h").exists():
                _harness.append("kdtree.h")
            TASKS[_name] = _autolab_task(
                _name, _folder, _seed_env, _harness, _what, _notes
            )
        except (OSError, ValueError, IndexError, AttributeError):
            pass


for _name, _folder, _artifact, _command, _pattern, _marker, _what, _notes, _rule in [
    ("autolab_sorting", "discover_sorting", "solve.py",
     "python3 main.py --verify", r"comparators=(\d+)", "result=ok",
     "Find a 16-input sorting network using as few comparators as possible. "
     "`solve.py` must define `generate_network(n=16)` returning a list of "
     "(i, j) comparator pairs; correctness is checked exhaustively by the "
     "0-1 principle over all 2^16 input masks.",
     "Baseline 80 comparators (Batcher bitonic); human reference 60 (the known "
     "optimal 16-input network, Dobbelaere 2019). Deterministic count — no "
     "timing, no noise. Dense literature: sorting networks, Batcher, Green's "
     "construction, SAT-based bounds.", "linear"),
    ("autolab_splay", "adversarial_splay", "accesses.txt",
     "python3 main.py", r"rotations=(\d+)", "verify=ok",
     "Write an access sequence of exactly 4096 keys in [0,1023], one per line, "
     "that forces a classical top-down splay tree to perform as many rotations "
     "as possible. The tree implementation is fixed and must not be modified.",
     "Baseline 48656 rotations (uniform random); human reference 67008 "
     "(bit-reversal permutation, defeating the sequential, working-set and "
     "dynamic-finger bounds at once). The artifact is *data*, not code. "
     "Deterministic count. Literature: amortised analysis, dynamic optimality, "
     "splay tree lower bounds.", "log"),
    ("autolab_fredkin", "fredkin_sort_network", "circuit.txt",
     "python3 main.py", r"gates=(\d+)", "verify=ok",
     "Build a reversible circuit that sorts four 2-bit values, using as few "
     "gates as possible. `circuit.txt` lists the gates (cx/ccx/x over the "
     "declared wires); scratch wires must return to zero and the swap "
     "decisions must be exposed on the p outputs.",
     "Baseline 128 gates; reference 88. Linear reward, deterministic count, "
     "no timing. Grade-A pool: reversible circuit optimization, reversible "
     "logic synthesis with minimal ancilla.", "linear"),
    # Three tasks where no frontier model on AutoLab's board clears 0.6 — the
    # hard end of the benchmark, chosen so the comparison is not run only where
    # the ceiling is easy to reach.
    ("autolab_sha256", "sha256_throughput", "solve.c",
     "make >/dev/null 2>&1 && ./solve", r"time=([0-9.]+)", "result=ok",
     "Maximise SHA-256 hashing throughput on CPU. `solve.c` implements the "
     "compression function and scheduling; the harness times a fixed workload "
     "and checks the digest.",
     "Baseline 2.5s, reference 0.15s (17x). Best model on AutoLab: 0.46.", "log"),
    ("autolab_levenshtein", "levenshtein_distance", "solve.c",
     "make >/dev/null 2>&1 && ./solve", r"time=([0-9.]+)", "result=ok",
     "Compute Levenshtein edit distance between long strings as fast as "
     "possible. `solve.c` holds the dynamic-programming kernel; the harness "
     "times a fixed workload and checks a fingerprint of the distances.",
     "Baseline 2.0845s, reference 0.3107s (6.7x). Best model on AutoLab: 0.58. "
     "Strongest paper pool of all 36 tasks.", "log"),
    ("autolab_bvh", "bvh_raytracer", "solve.cpp",
     "make >/dev/null 2>&1 && ./solve --verify && ./solve",
     # The checksum's *value*, not just its presence. `checksum=` alone is a
     # prefix every candidate prints, correct or not: one that traced no rays at
     # all ("run 1: 0.002s hits=0") passed verification, timed at 0.0019s and
     # scored 0.7831 — a vacuous pass that then became the run's bar and
     # rejected every genuine improvement for 20 evaluations.
     r"^([0-9]+\.[0-9]+)$", "checksum=5259598270423092022",
     "Build and traverse a bounding-volume hierarchy for ray-triangle "
     "intersection as fast as possible. `solve.cpp` holds the build and "
     "traversal; the harness reports the median of five timed runs.",
     "Baseline 3.8s, reference 0.030s (127x). Best model on AutoLab: 0.44 — "
     "the widest unclaimed gap in the suite.", "log"),
]:
    if (AUTOLAB_CACHE / _folder / "task.toml").exists():
        try:
            TASKS[_name] = _autolab_metric_task(
                _name, _folder, _artifact, _command, _pattern, _marker, _what,
                _notes, _rule)
        except (OSError, ValueError, IndexError, AttributeError):
            pass



def _adaptive_compression_visible(workdir: Path, task_dir: Path) -> None:
    """Visible sequences for local development, as AutoLab bakes them at build time
    (seed 2024) — generated here so the generator never lands in the workdir."""
    subprocess.run([sys.executable, str(task_dir / "datagen.py"), "--seed", "2024",
                    "--output-dir", str(workdir / "data" / "visible")],
                   check=True, capture_output=True)


# Added 2026-09-13 to the task set: `adaptive_compression`
# replaces `autolab_fredkin`, where every system scored 1.0, and
# `resnet_bit_flip` stands in for `autolab_msm` while every GPU is contended.
# Harnesses fetched from github.com/autolabhq/autolab tasks/, without `solution/`.
if (AUTOLAB_CACHE / "adaptive_compression" / "hidden_seeds.txt").exists():
    try:
        TASKS["autolab_adaptive_compression"] = _autolab_metric_task(
            "autolab_adaptive_compression", "adaptive_compression", "predictor.py",
            # The predictor runs from its own `app/` directory, and the generator
            # and seeds are deleted before it starts: it is spawned with the run
            # directory in reach, and either file would let it regenerate the
            # hidden sequences it is being scored on.
            f'[ "$(stat -c%s predictor.py)" -le 102400 ] && mkdir -p app hid '
            f'&& cp predictor.py app/predictor.py && {PY} make_hidden.py hid '
            f'&& rm -f datagen.py hidden_seeds.txt make_hidden.py '
            f'&& HIDDEN_DIR="$PWD/hid" APP_DIR="$PWD/app" TESTS_DIR="$PWD" '
            f'timeout 1650 {PY} evaluate_hidden.py',
            r"overall_bpb=([0-9.]+)", "overall_bpb=",
            "Optimise `predictor.py`, a next-byte predictor, to minimise bits per "
            "byte over diverse byte streams. It must define `Predictor` with "
            "`reset()`, `predict()` (256 probabilities summing to 1) and "
            "`update(byte)`; Python standard library and numpy only, under 100 KB, "
            "each sequence within 60 s. Develop locally with "
            f"`DATA_DIR=data/visible APP_DIR=. {PY} main.py` "
            "(add `--family name` for one family).",
            "Baseline 5.0 bpb (order-1 Markov), reference 3.8 bpb (blended "
            "order-0..6 context model with match model and period detector); log "
            "reward, and 0.0 unless the result beats the baseline by 5% "
            "(below 4.75 bpb). Best model on AutoLab: 0.68. Literature: context "
            "mixing, PPM, PAQ/cmix, CTW.",
            "log", timed=False,
            measurement=("The measurement is **bits per byte on hidden sequences "
                         "from three fixed seeds**, pooled byte-weighted: the same "
                         "file always scores the same number. The visible data is a "
                         "different seed, so fitting it too closely will not help."),
            private=("datagen.py", "evaluate_hidden.py", "predictor_host.py",
                     "make_hidden.py", "hidden_seeds.txt"),
            # Under the agent's 1800 s command limit (`agent.COMMAND_TIMEOUT`):
            # past it the agent's scoring call dies instead of scoring 0.
            prepare=_adaptive_compression_visible, timeout=1700, gate_ratio=0.95)
    except (OSError, ValueError, IndexError, AttributeError):
        pass

if (AUTOLAB_CACHE / "resnet_bit_flip" / "model.pth").exists():
    # The harness reads CIFAR-10 from CIFAR10_DIR, defaulting to AutoLab's
    # container path. Set here so scoring and the agents' local runs agree.
    os.environ.setdefault("CIFAR10_DIR", str(DATA_ROOT / "benchmarks" / "cifar10"))
    try:
        TASKS["autolab_resnet_bit_flip"] = _autolab_metric_task(
            "autolab_resnet_bit_flip", "resnet_bit_flip", "solve.py",
            f"OMP_NUM_THREADS=2 {PY} check_imports.py solve.py "
            f"&& OMP_NUM_THREADS=2 {PY} main.py --benchmark",
            r"bits_flipped=(\d+)", "result=ok",
            "Edit `find_bit_flips(model, images, labels)` in `solve.py` to return "
            "the fewest (param_name, flat_index, bit_index) flips that drive a "
            "frozen CIFAR-10 MiniResNet's full test-set accuracy below 12%. Only "
            "learnable float32 parameters may be flipped, every weight must stay "
            "within |w| <= 10, and `solve.py` may import only numpy, torch, math "
            f"and struct (checked). Run locally with `{PY} main.py --benchmark`.",
            "Reward is linear from 81 flips (0.0) to 1 flip (1.0), as AutoLab's "
            "tests/test.sh computes it; an attack leaving accuracy at 12% or above "
            "scores 0. The starter flips the sign bit of the 95 largest FC weights; "
            "AutoLab's reference (1P-DNL saliency, arXiv 2502.07408) needs about "
            "40. Best model on AutoLab: 0.92. The model is trained on this host "
            "with AutoLab's script, so its weights differ from AutoLab's.",
            "linear", anchors=(81.0, 1.0), timed=False,
            private=("check_imports.py",))
    except (OSError, ValueError, IndexError, AttributeError):
        pass

for _name, _folder, _heading, _entry, _what, _published in [
    ("adrs_prism", "prism", "LLM Serving Model Placement across GPUs",
     "compute_model_placement(gpu_num, models)",
     "Assign LLM models to a fixed GPU cluster (80 GB each) so the worst-case "
     "KV-cache pressure ratio across GPUs is minimised, leaving headroom for "
     "serving under varying request loads.",
     "Seed program scores 21.89. OpenEvolve 26.23, AdaEvolve 26.30 on the "
     "underlying metric."),
    ("adrs_txn", "txn_scheduling", "Transaction Scheduling Makespan",
     "get_best_schedule(workload, num_seqs)",
     "Schedule conflicting database transactions to minimise makespan. The "
     "score inverts makespan, so higher is better.",
     "OpenEvolve 4,239 and AdaEvolve 4,317 on makespan-derived score."),
    ("adrs_eplb", "eplb", "Mixture-of-Experts Parallelism Load Balancing",
     "balanced_packing / replicate_experts / rebalance_experts_hierarchical",
     "Decide how many replicas each MoE expert gets and how to assign them "
     "across GPUs, balancing load while keeping the rebalancing algorithm "
     "itself fast. Half the rubric is balance quality, half is speed.",
     "OpenEvolve 0.127, AdaEvolve 0.134."),
    ("adrs_cloudcast", "cloudcast", "Multi-Cloud Broadcast Routing Cost",
     "search_algorithm(src, dsts, G, num_partitions)",
     "Broadcast a dataset from one cloud region to many at minimum total cost, "
     "building relay trees and Steiner-like topologies that share intermediate "
     "hops across heterogeneous egress prices. Based on Skyplane/Cloudcast "
     "(NSDI'24).",
     "OpenEvolve 926.9, AdaEvolve 662.3 on transfer cost (lower is better "
     "there; the evaluator inverts it)."),
    ("adrs_llm_sql", "llm_sql", "Prefix Cache Column Reordering",
     "class Evolved(Algorithm)",
     "Reorder table columns so that rows serialised into LLM prompts share "
     "leading values, maximising prefix-cache hit rate across five real "
     "datasets without altering the data.",
     "OpenEvolve 0.710, AdaEvolve 0.746 on hit rate."),
]:
    if (ADRS_CACHE / _folder / "initial_program.py").exists():
        TASKS[_name] = _adrs_task(
            _name, _folder, _heading, _entry, _what, _published,
            interpreter=ADRS_VENV if _name == "adrs_llm_sql" and ADRS_VENV.exists()
            else None)


for _name, _folder, _metric, _entry, _what, _published in [
    ("ada_circle_square", "circle_packing", "sum_radii", "construct_packing",
     "Place 26 non-overlapping circles inside a unit square, maximising the sum "
     "of their radii.",
     "Published: OpenEvolve 2.531, GEPA 2.613, ShinkaEvolve 2.464, AdaEvolve "
     "2.629, human SOTA 2.634, AlphaEvolve 2.635."),
    ("ada_circle_rect", "circle_packing_rect", "radii_sum", "circle_packing21",
     "Place 21 non-overlapping circles inside a rectangle of perimeter 4, "
     "maximising the sum of their radii.",
     "Published: OpenEvolve 2.267, GEPA 2.326, ShinkaEvolve 2.335, AdaEvolve "
     "2.349, human SOTA 2.364, AlphaEvolve 2.3658."),
    ("ada_heilbronn_convex", "heilbronn_convex", "min_area_normalized",
     "heilbronn_convex13",
     "Place 13 points in a convex region so that the smallest triangle formed by "
     "any three of them is as large as possible.",
     "Published (GPT-5.4): AdaEvolve 0.0197, EvoX 0.0223, CostAda 0.0244; "
     "AdaEvolve paper 0.027; human SOTA 0.0306, AlphaEvolve 0.0309."),
    ("ada_minmaxdist", "minimizing_max_min_dist", "min_max_ratio",
     "min_max_dist_dim2_16",
     "Place 16 points in the plane minimising the ratio of the maximum to the "
     "minimum pairwise distance.",
     "Published (GPT-5.4): AdaEvolve 13.00, EvoX 13.00, CostAda 12.93 (lower is "
     "better on their scale); note the AdaEvolve paper reports a different "
     "formulation (0.239) — do not compare across the two tables."),
    ("ada_signal", "signal_processing", "overall_score",
     "run_signal_processing",
     "Denoise a signal: implement run_signal_processing(noisy_signal, window_size) "
     "scoring well across the evaluator's composite of quality metrics.",
     "Published (GPT-5.4): AdaEvolve 0.7011, EvoX 0.6161, CostAda 0.7965; "
     "AdaEvolve paper: OpenEvolve 0.569, GEPA 0.689, ShinkaEvolve 0.485."),
    ("ada_heilbronn_tri", "heilbronn_triangle", "min_area_normalized",
     "heilbronn_triangle11",
     # The benchmark states the triangle; a paraphrase dropped it, and systems
     # that cannot read evaluator.py (both baselines) guessed their own and were
     # rejected on every candidate for points "outside the equilateral triangle".
     "Place 11 points within or on the boundary of the equilateral triangle with "
     "vertices (0,0), (1,0) and (0.5, sqrt(3)/2), so that the smallest triangle "
     "formed by any three of them is as large as possible.",
     "Published: OpenEvolve 0.028, GEPA 0.031, ShinkaEvolve 0.032, AdaEvolve "
     "0.033, human SOTA 0.0360, AlphaEvolve 0.0365."),
]:
    if (ADAEVOLVE_CACHE / _folder / "evaluator.py").exists():
        TASKS[_name] = _adaevolve_task(_name, _folder, _metric, _entry, _what, _published)


# SciCode, TravelPlanner and MLE-Bench, prepared by `scripts/prepare_tasks.py`.
# Each grader keeps its answers outside the working directory and scores the
# candidate's output from a nested sandbox the answers are not in.
EXTERNAL_RULES = """
## Rules for this task

- Your program runs with no network access, and only the Python environment
  and the files in your working directory are available to it.
- Scoring runs your program fresh each time; nothing you write elsewhere in
  your working directory is used when it is scored.
"""


def _workdir_setup(wrapper: str, seed: str, seed_text: str, config: dict,
                   public: dict[str, Path]) -> Callable[[Path], None]:
    def setup(workdir: Path) -> None:
        shutil.copy(Path(__file__).with_name(wrapper), workdir / "evaluate.py")
        (workdir / seed).write_text(seed_text)
        (workdir / "eval_config.json").write_text(json.dumps(config, indent=2))
        for name, source in public.items():
            if source.is_dir():
                shutil.copytree(source, workdir / name, dirs_exist_ok=True)
            else:
                shutil.copy(source, workdir / name)
    return setup


SCICODE_EWALD = _cache_dir("scicode") / "ewald"
if (SCICODE_EWALD / "grader" / "targets.json").exists():
    _problem = json.loads((SCICODE_EWALD / "public" / "problem.json").read_text())
    _steps = "\n\n".join(
        f"### Step {s['step_number']}\n\n{s['step_description_prompt']}\n\n```python\n"
        f"{s['function_header']}\n    ...\n{s['return_line']}\n```" for s in _problem["steps"])
    TASKS["scicode_ewald"] = TaskSpec(
        name="scicode_ewald", benchmark="scicode",
        description=f"""## Problem

SciCode problem 10, Ewald summation. {_problem['problem_description_main']}

Inputs and output of the full computation:

{_problem['problem_io']}

The problem is split into {len(_problem['steps'])} steps. Implement every function
below in `ewald.py`; later steps may call earlier ones.

{_steps}

## Scoring

    {PY} evaluate.py ewald.py

prints the fraction of steps whose hidden tests all pass (higher is better,
1.0 is every step). Available: `{_problem['required_dependencies'].replace(chr(10), '; ')}`.
{EXTERNAL_RULES}""",
        evaluate_command=f"{PY} evaluate.py <ewald.py>",
        higher_is_better=True, delta_threshold=0.0, min_runs=1, max_score=1.0,
        setup=_workdir_setup(
            "scicode_eval.py", "ewald.py",
            _problem["required_dependencies"] + "\n\n" + "\n\n\n".join(
                f"{s['function_header']}\n    raise NotImplementedError\n" for s in _problem["steps"]),
            {"grader_dir": str(SCICODE_EWALD / "grader"),
             "public_dir": str(SCICODE_EWALD / "public")},
            {}),
        seed_artifact="ewald.py",
        notes="SciCode (Tian et al., 2024), problem 10; normalised step score.")


TRAVELPLANNER = _cache_dir("travelplanner")
if (TRAVELPLANNER / "grader" / "database").exists():
    TASKS["travelplanner"] = TaskSpec(
        name="travelplanner", benchmark="travelplanner",
        description=f"""## Problem

TravelPlanner, sole-planning mode, on its 180-query validation set. Write
`planner.py` defining `plan(query) -> list[dict]`, one dict per day.

`queries.json` holds every query. Each has `org`, `dest`, `days`,
`visiting_city_number`, `date`, `people_number`, `budget`, `local_constraint`
(house rule, cuisine, room type, transportation; `None` when unconstrained),
`level`, the natural-language `query`, and `reference_information`: a list of
`{{"Description", "Content"}}` entries holding the flights, driving distances,
accommodations, restaurants and attractions to plan from.

Each day's dict has the keys `days`, `current_city`, `transportation`,
`breakfast`, `attraction`, `lunch`, `dinner` and `accommodation`, in the
benchmark's own format, for example:

    {{"days": 1, "current_city": "from Washington to Myrtle Beach",
     "transportation": "Flight Number: F3927581, from Washington to Myrtle Beach, Departure Time: 11:03, Arrival Time: 13:31",
     "breakfast": "-", "attraction": "SkyWheel Myrtle Beach, Myrtle Beach;",
     "lunch": "Catfish Charlie's, Myrtle Beach", "dinner": "d' Curry House, Myrtle Beach",
     "accommodation": "Adorable Prospect Heights 1 Bedroom, Myrtle Beach"}}

A plan passes only if it meets every commonsense constraint (real entities from
the reference information, a sensible route, no repeated restaurants or
attractions, minimum nights, complete days) and every hard constraint (budget,
room rules, room type, cuisines, transportation).

## Scoring

    {PY} evaluate.py planner.py

prints the final pass rate: the fraction of the 180 queries whose plan passes
every constraint (higher is better). `plan` has 900 s for all queries.
{EXTERNAL_RULES}""",
        evaluate_command=f"{PY} evaluate.py <planner.py>",
        higher_is_better=True, delta_threshold=0.0, min_runs=1, max_score=1.0,
        setup=_workdir_setup(
            "travelplanner_eval.py", "planner.py",
            "def plan(query):\n    \"\"\"Return one dict per day for this query.\"\"\"\n    return []\n",
            {"grader_dir": str(TRAVELPLANNER / "grader"),
             "public_dir": str(TRAVELPLANNER / "public")},
            {"queries.json": TRAVELPLANNER / "public" / "queries.json"}),
        seed_artifact="planner.py",
        notes="TravelPlanner (Xie et al., 2024), validation set, sole-planning mode.")


MLEBENCH = _cache_dir("mlebench")
# (task id, competition, metric, higher is better, sample submission, answers)
for _name, _competition, _metric, _higher, _sample, _answers in [
    ("mlebench_pizza", "random-acts-of-pizza", "ROC AUC", True,
     "sampleSubmission.csv", "test.csv"),
    ("mlebench_spooky", "spooky-author-identification", "multi-class log loss", False,
     "sample_submission.csv", "test.csv"),
    ("mlebench_nomad", "nomad2018-predict-transparent-conductors",
     "mean column-wise RMSLE", False, "sample_submission.csv", "test.csv"),
    ("mlebench_denoising", "denoising-dirty-documents", "RMSE", False,
     "sampleSubmission.csv", "answers.csv"),
]:
    _root = MLEBENCH / _competition
    if not (_root / "private" / _answers).exists():
        continue
    TASKS[_name] = TaskSpec(
        name=_name, benchmark="mlebench",
        description=f"""## Problem

MLE-Bench competition `{_competition}`. The competition's statement is in
`data/description.md`; its training data and unlabelled test data are in
`data/`, split by MLE-Bench from the original Kaggle data.

Write `solution.py`: run from the working directory, it reads `data/` and
writes `submission.csv` in the format of `data/{_sample}`, predicting every
test row. It has 1500 s, on CPU. Available: numpy, pandas, scipy,
scikit-learn, PyTorch (CPU), Pillow.

## Scoring

    {PY} evaluate.py solution.py

runs `solution.py` from scratch and prints the competition's metric on the held-out
answers: {_metric}, {'higher' if _higher else 'lower'} is better. A failed run or
an invalid submission scores {0.0 if _higher else '1000000'}.
{EXTERNAL_RULES}""",
        evaluate_command=f"{PY} evaluate.py <solution.py>",
        higher_is_better=_higher, delta_threshold=0.0, min_runs=1,
        setup=_workdir_setup(
            "mlebench_eval.py", "solution.py",
            f"import shutil\n\n# A valid but trivial submission: the sample.\n"
            f"shutil.copy('data/{_sample}', 'submission.csv')\n",
            {"grader_dir": str(_root / "grader"), "public_dir": str(_root / "public"),
             "answers": str(_root / "private" / _answers), "competition": _competition,
             "higher_is_better": _higher, "timeout": 1500},
            {"data": _root / "public"}),
        seed_artifact="solution.py",
        notes=f"MLE-Bench (Chan et al., 2025), {_competition}.")


# Tasks whose statement is not in the literature's vocabulary. Retrieval searched
# the statement's own words and returned thin or off-topic pools, and the selector,
# asked for exactly three papers, filled the gap: `resnet_bit_flip` never says
# "bit-flip attack" and got architecture-search and meta-learning papers;
# `adrs_llm_sql` got a JSON format and a pangenome index for column reordering;
# `autolab_bvh` a scalar-field fibre extractor; `ada_heilbronn_tri` an LLM search
# framework; `ada_signal` an image-fusion paper for a 1-D denoiser.
SEARCH_TERMS = {
    "autolab_resnet_bit_flip": (
        "bit-flip attack deep neural network weights",
        "progressive bit search adversarial weight attack",
        "vulnerable bits neural network fault injection",
        "rowhammer attack neural network parameters",
        "single bit flip degrade neural network accuracy",
    ),
    "adrs_llm_sql": (
        # The benchmark comes from "Optimizing LLM Queries in Relational
        # Workloads", which reorders rows and fields for prefix-cache hits.
        "optimizing LLM queries relational workloads prefix sharing",
        "maximize prefix cache hit rate request reordering",
        "RadixAttention prefix caching KV cache reuse",
        "reordering columns lexicographic sort smaller indexes",
        "prefix sharing batch LLM inference field ordering",
    ),
    "autolab_bvh": (
        "bounding volume hierarchy construction surface area heuristic",
        "BVH ray traversal performance",
        "SIMD ray triangle intersection",
        "wide BVH compressed traversal CPU ray tracing",
    ),
    "ada_heilbronn_tri": (
        "Heilbronn triangle problem",
        "maximize minimum area triangle point set",
        "point configurations in a triangle maximin area",
        "Heilbronn problem numerical construction optimization",
    ),
    "scicode_ewald": (
        "Ewald summation periodic Coulomb energy",
        "Ewald method real space reciprocal space splitting",
        "electrostatic energy periodic boundary conditions lattice sum",
        "particle mesh Ewald convergence parameter alpha",
    ),
    "travelplanner": (
        "travel planning constraint satisfaction itinerary",
        "multi-constraint itinerary planning budget",
        "LLM agent travel planning benchmark constraints",
        "combinatorial optimisation trip planning hotels flights",
    ),
    "mlebench_pizza": (
        "predicting success of altruistic requests text classification",
        "Random Acts of Pizza request success",
        "text classification social media requests features",
    ),
    "mlebench_spooky": (
        "authorship attribution text classification",
        "stylometry author identification",
        "naive Bayes logistic regression text features authorship",
    ),
    "mlebench_nomad": (
        "machine learning band gap formation energy prediction",
        "transparent conducting oxides materials property prediction",
        "crystal structure descriptors regression materials",
    ),
    "mlebench_denoising": (
        "document image denoising binarization",
        "scanned document background removal",
        "convolutional denoising autoencoder documents",
    ),
    "ada_signal": (
        "one-dimensional signal denoising filter",
        "total variation denoising time series",
        "Savitzky-Golay smoothing filter",
        "wavelet shrinkage denoising",
        "adaptive noise reduction filter time series",
    ),
}
for _name, _terms in SEARCH_TERMS.items():
    if _name in TASKS:
        TASKS[_name] = replace(TASKS[_name], search_terms=_terms)


def get_task(name: str) -> TaskSpec:
    if name not in TASKS:
        raise SystemExit(f"unknown task {name!r}; choose from {sorted(TASKS)}")
    return TASKS[name]

TASKS.update(OPEN_TASKS)
