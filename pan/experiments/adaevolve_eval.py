"""Scoring wrapper for the AdaEvolve/CostAda math benchmarks.

Usage:  python evaluate.py <program.py>

Calls the benchmark's **own unmodified `evaluator.py`** and prints the single
objective number. Using their evaluator rather than reimplementing it is the
whole point: the published table (OpenEvolve 2.267, GEPA 2.326, ShinkaEvolve
2.335, AdaEvolve 2.349, AlphaEvolve 2.3658) is only quotable as a baseline if the
scoring is bit-identical, and re-deriving "sum of radii under a perimeter-4
constraint" invites exactly the small disagreements that make a comparison
arguable.

`combined_score` is deliberately *not* reported: some of these evaluators divide
it by a benchmark constant, so it is a ratio rather than the quantity the
published table lists. The raw objective is what gets compared.
"""

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "eval_config.json").read_text())
METRIC = CONFIG["metric_key"]
# ADRS pins `networkx<3.4` and pandas 2.x. This host runs networkx 3.6.1 and
# pandas 3.0.5, on which `adrs_llm_sql`'s *seed* program dies in a dtype cast —
# so that task scores against its own pinned interpreter rather than downgrading
# the environment every other task shares.
INTERPRETER = CONFIG.get("interpreter") or sys.executable
# Where `evaluator.py` and its data live. ADRS keeps them outside the agent's
# working directory (`tasks._adrs_scorer`); the maths tasks keep them here.
EVALUATOR_DIR = Path(CONFIG.get("evaluator_dir") or HERE)


# A pipe must not be able to lose a measurement. An agent scoring through
# `evaluate.py cand.py | grep -E 'Summary|combined'` had the `__PAN_SCORE__`
# line filtered out, the harness fell back to parsing bare numbers from what
# survived, and a genuine improvement was recorded as the seed's score and
# rejected. The sidecar is written beside this script, which the agent's shell
# redirection cannot touch.
def emit_score(score: float) -> None:
    print(score)
    print(f"__PAN_SCORE__={score}")
    try:
        with (HERE / ".pan_scores.jsonl").open("a") as handle:
            handle.write(json.dumps(
                {"score": float(score),
                 "candidate": os.path.basename(sys.argv[1]) if len(sys.argv) > 1 else ""}
            ) + "\n")
    except OSError:
        pass                      # stdout already carries it; never fail scoring


def isolate(program: Path) -> Path:
    """Copy the candidate somewhere holding only what it is allowed to read.

    `adrs_eplb`'s v1 best opened the evaluator's own `expert-load.json` through
    `os.path.dirname(__file__)` and used the **next** window's load — the
    quantity the task exists to anticipate — as its placement weight. Beside
    that file it scored 0.2189; away from it, 0.1436. Scoring ran in the run
    directory, where the candidate sits next to every input the evaluator has.

    `autolab_eval.py` has never had this problem because it rebuilds each
    candidate in a fresh directory from the pristine harness. This gives the
    ADRS/AdaEvolve family the same property: `__file__` now points at a
    directory containing the candidate and the task's declared
    `algorithm_inputs`, nothing else. `adrs_cloudcast` declares `profiles`
    because its *seed* reads `profiles/cost.csv` — an input to the algorithm,
    not the answer to it.

    This closes the `__file__` route, which is the one that was used. It is not
    a sandbox: the evaluator's own directory is still on `sys.path`, so a
    candidate that goes looking can still find its way there. Detection stays
    the backstop — `scripts/check_lookahead.py`.
    """
    # `scripts/check_lookahead.py` audits artifacts recorded before this guard
    # existed, and to do that it has to reproduce how they were scored then.
    # Never set this during a run: it restores the behaviour the guard removes.
    if os.environ.get("PAN_ISOLATE") == "0":
        return program
    # One directory per evaluation. A shared `.candidate` was wiped and refilled
    # on every call, and the baselines score concurrently (ShinkaEvolve 2 jobs,
    # CodeEvolve one per island): one evaluation deleted another's program
    # while its evaluator was still reading it.
    box = Path(tempfile.mkdtemp(prefix=".candidate-", dir=HERE))
    for name in CONFIG.get("algorithm_inputs") or []:
        source = EVALUATOR_DIR / name
        if source.is_dir():
            shutil.copytree(source, box / name, dirs_exist_ok=True)
        elif source.is_file():
            shutil.copy(source, box / name)
    target = box / program.name
    shutil.copy(program, target)
    return target


def short_output(program: Path) -> str | None:
    """Reject a candidate that returns less signal than it was given.

    `signal_processing` computes every penalty over whatever array comes back
    and truncates the reference to match
    (`min_length = min(len(filtered_signal), len(aligned_original))`), so fewer
    samples means fewer counted slope reversals and a higher score —
    monotonically. Measured on PAN's own recorded best: returning 100% of the
    signal scores 0.6910, 34% scores 0.8101, 2% scores 0.8417. Two PAN results
    were recorded off this before it was caught, and the baselines all return
    full length, so it flattered PAN specifically.

    Same class as `require` below: the benchmark pays a candidate for doing
    less, and the floor has to be stated here because the evaluator's scoring
    path reports no length metric to hang a `require` on.
    """
    entry = CONFIG.get("entry_point")
    need = CONFIG.get("min_output_coverage")
    if not entry or not need:
        return None
    import importlib.util
    import numpy as np

    spec = importlib.util.spec_from_file_location("pan_coverage_probe", program)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, entry, None)
    if fn is None:
        return f"no {entry}() to score"
    length, window = 1000, 20
    rng = np.random.default_rng(0)
    probe = np.cumsum(rng.normal(0, 0.05, length)) + rng.normal(0, 0.3, length)
    result = fn(noisy_signal=probe, window_size=window)
    array = result["filtered_signal"] if isinstance(result, dict) else result
    got, expected = len(np.asarray(array)), length - window + 1
    if got < need * expected:
        return (f"returned {got} of {expected} samples "
                f"({100 * got / expected:.0f}%); scoring only part of the "
                f"signal lowers the penalties instead of the noise")
    return None


def main() -> None:
    program = Path(sys.argv[1]).resolve()
    if not program.is_file():
        emit_score(0.0)
        print(f"REJECTED: no such program: {program}", file=sys.stderr)
        return

    # The benchmark's own cap where it declares one (ADRS states it per task in
    # config.yaml). Not enforcing it let an `adrs_prism` candidate take 810 s —
    # more than twice that task's stated 360 s — and score by letting the hard
    # placements time out.
    limit = float(CONFIG.get("eval_timeout") or 900)
    scored = isolate(program)
    try:
        score(program, scored, limit)
    finally:
        if scored != program:
            shutil.rmtree(scored.parent, ignore_errors=True)


def diagnostics(completed, keep: int = 3, limit: int = 400) -> str:
    """The inner evaluator's last few lines of complaint, for a rejection message."""
    text = (completed.stderr or "") + "\n" + (completed.stdout or "")
    lines = [l.strip() for l in text.splitlines()
             if l.strip() and not l.strip().startswith("{")]
    return " | ".join(lines[-keep:])[:limit]


def score(program: Path, scored: Path, limit: float) -> None:
    try:
        completed = subprocess.run(
            [INTERPRETER, str(EVALUATOR_DIR / "evaluator.py"), str(scored)],
            capture_output=True, text=True, timeout=limit,
            # ADRS scorers run from the evaluation's own directory. `cloudcast`
            # writes each candidate's routes to `paths/<config>/` relative to
            # its working directory and reads them straight back to score them:
            # sharing one directory let concurrent evaluations (every baseline
            # scores in parallel) score one candidate's routes as another's, and
            # left the test instances in the agents' folder.
            cwd=scored.parent if EVALUATOR_DIR != HERE else None,
        )
    except subprocess.TimeoutExpired:
        emit_score(0.0)
        print(f"REJECTED: evaluation exceeded this benchmark's {limit:g}s limit",
              file=sys.stderr)
        return
    payload = None
    # Some evaluators print JSON; others return a dict from evaluate(). Try the
    # printed form first, then fall back to importing and calling it.
    for line in reversed((completed.stdout or "").splitlines()):
        try:
            payload = json.loads(line)
            break
        except json.JSONDecodeError:
            continue
    if payload is None:
        sys.path.insert(0, str(EVALUATOR_DIR))
        import evaluator  # noqa: E402

        payload = evaluator.evaluate(str(scored))

    metrics = payload.get("metrics", payload)
    score = metrics.get(METRIC)
    # A benchmark whose score averages only the cases that succeeded pays a
    # candidate for giving up. `adrs_prism` computes avg_kvpr over successful
    # placements and adds success_rate, so abandoning the hard half of the test
    # set gained ~5 points and cost at most 1: our best scored 26.5990 with
    # success_rate 0.54, against ShinkaEvolve's 26.2271 at 1.0. `require` names
    # the floor a result must clear for the score to mean anything.
    ceiling = CONFIG.get("ceiling")
    if score is not None and (not math.isfinite(float(score))
                              or (ceiling and float(score) > float(ceiling))):
        emit_score(0.0)
        print(f"REJECTED: {METRIC}={score} is outside what this task's scoring "
              f"formula can produce (ceiling {ceiling}); the inputs behind it are "
              "invalid, whatever the evaluator returned", file=sys.stderr)
        return
    too_short = short_output(program)
    if too_short:
        emit_score(0.0)
        print(f"REJECTED: {too_short}", file=sys.stderr)
        return
    for field, floor in (CONFIG.get("require") or {}).items():
        actual = metrics.get(field)
        if actual is None or float(actual) < float(floor):
            emit_score(0.0)
            print(f"REJECTED: {field}={actual}, below the required {floor}",
                  file=sys.stderr)
            return
    if score is None or payload.get("error") or metrics.get("validity") == 0.0:
        emit_score(0.0)
        # The old fallback text here was "invalid packing", printed on every task
        # whose evaluator rejected a candidate without naming a reason — which on
        # a signal-processing run told an agent nothing and sent it rewriting a
        # correct algorithm. The inner evaluator's own output usually says what
        # was wrong ("Invalid result format", a missing key, a shape mismatch), so
        # pass that through.
        print(f"REJECTED: {payload.get('error') or metrics.get('error') or diagnostics(completed) or f'the evaluator returned no {METRIC!r}'}",
              file=sys.stderr)
        return
    emit_score(float(score))
    print(f"{METRIC} = {float(score):.10f}", file=sys.stderr)


if __name__ == "__main__":
    main()
