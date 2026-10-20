"""KernelBench scorer, copied into a run's working directory.

Usage:  python evaluate.py candidate.py

The candidate must define ``ModelNew`` with the reference ``Model``'s constructor
and forward signatures. Correctness is checked before speed: a wrong kernel
scores 0.0 however fast it is.

**Banned substitutions.** A task may forbid specific symbols. This exists
because prompting alone demonstrably fails: told in writing not to substitute an
unrelated library call for its paper's method, and given the FlashAttention
incident as a worked example, *both* agents in a no-relay run still returned
`F.scaled_dot_product_attention` — one artifact was even named
`flashattention_sdpa_...`. Two different papers produced 1.6132x and 1.6136x, a
result about PyTorch's built-in rather than about either paper. The evaluator is
the only layer that can actually refuse it.
"""

import ast
import importlib.util
import json
import os
import math
import statistics
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "eval_config.json").read_text())
REFERENCE = CONFIG["reference"]
BANNED = CONFIG.get("banned_symbols", [])
TOL = CONFIG.get("tolerance", 2e-2)
WARMUP, ITERS, TRIALS = 10, 30, 5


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


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def banned_symbol_used(path: str) -> str | None:
    """Reject a banned call by parsing, so a comment or string cannot trip it.

    Matches on the attribute/function name actually being *called*, which
    catches `F.scaled_dot_product_attention(...)`, a bare imported
    `scaled_dot_product_attention(...)`, and an aliased import alike.
    """
    tree = ast.parse(Path(path).read_text())
    aliases = {b: {b} for b in BANNED}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in aliases:
                    aliases[alias.name].add(alias.asname or alias.name)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        for banned, names in aliases.items():
            if name in names:
                return banned
    return None


def timed(model, inputs):
    """Median of TRIALS medians — resists a contention spike on a shared GPU."""
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    for _ in range(WARMUP):
        model(*inputs)
    torch.cuda.synchronize()
    trials = []
    for _ in range(TRIALS):
        torch.cuda.synchronize()
        start.record()
        for _ in range(ITERS):
            model(*inputs)
        end.record()
        torch.cuda.synchronize()
        trials.append(start.elapsed_time(end) / ITERS)
    return statistics.median(trials)


def main() -> None:
    candidate_path = sys.argv[1]
    banned = banned_symbol_used(candidate_path)
    if banned:
        emit_score(0.0)
        print(
            f"REJECTED: this task forbids `{banned}`. Implement the method from "
            f"your paper instead of calling a fused built-in.",
            file=sys.stderr,
        )
        return

    device = torch.device("cuda")
    ref = load(REFERENCE, "ref")
    cand = load(candidate_path, "cand")

    torch.manual_seed(0)
    init = ref.get_init_inputs()
    inputs = [t.to(device) if torch.is_tensor(t) else t for t in ref.get_inputs()]

    torch.manual_seed(0)
    baseline = ref.Model(*init).to(device).eval()
    torch.manual_seed(0)
    new = cand.ModelNew(*init).to(device).eval()
    new.load_state_dict(baseline.state_dict(), strict=False)

    want, got = baseline(*inputs), new(*inputs)
    if want.shape != got.shape:
        emit_score(0.0)
        print(f"REJECTED: shape {tuple(got.shape)} != {tuple(want.shape)}", file=sys.stderr)
        return
    err = (want - got).abs().max().item()
    if not math.isfinite(err) or err > TOL:
        emit_score(0.0)
        print(f"REJECTED: max abs error {err:.3g} exceeds {TOL:g}", file=sys.stderr)
        return

    speedup = timed(baseline, inputs) / timed(new, inputs)
    emit_score(speedup)


if __name__ == "__main__":
    with torch.no_grad():
        main()
