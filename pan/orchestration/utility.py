"""Cost-calibrated utility for routing decisions.

Adapted from **CostAda** (Zhang et al., 2026, *Budget-Aware LLM Discovery via
Cost-Calibrated Frontier Utility*, https://github.com/Forrest-Stone/CostAda),
which puts realised token cost and remaining budget inside the control loop
rather than treating them as an external stop condition. Four of its ideas
address blind spots we have measured in our own runs:

1. **Local gain, not just global.** Our delta-gate only sees improvements over
   the global bar, so an agent making real progress looks identical to one making
   none. In the kissing run an agent went 1.8791 -> 1.7128 — a large gain — while
   still sitting under the 1.710 bar, and the policy could not tell it apart from
   an agent that had stalled. CostAda scores both, and mixes them.

2. **The mix shifts with budget.** ``lambda = 1 - rho`` (rho = fraction of budget
   left): early on, credit an agent for beating *its own* best (explore); late,
   only credit beating the *global* best (exploit).

3. **Cost in the denominator.** ``d = 1 + lambda_cost * log1p(cost/ref_cost)``.
   An agent that gained a little cheaply can outrank one that gained slightly
   more for three times the tokens — and the penalty *strengthens* as budget
   runs down. Our per-agent token usage already exists, and was unused.

4. **Patience should not be constant.** Ours is fixed at 5. CostAda scales it by
   ``1 - rho``: with plenty of budget be impatient (trying another direction is
   cheap), and near the end recover full patience (switching is not affordable).
   An evidence floor of ``2 x agents`` stops it giving up before every agent has
   had a couple of turns.

Gains are normalised by ``max(|new|, |best|, 1)`` so the same numbers work across
an AutoLab reward in [0,1], a KernelBench speedup near 1.6, and a kissing score
near 1.71 — which is exactly the range PAN spans.
"""

from __future__ import annotations

import math

__all__ = [
    "normalised_gain",
    "budget_mix",
    "cost_denominator",
    "utility",
    "adaptive_patience",
    "affordable_with_reserve",
    "ema",
]


def normalised_gain(new_score: float, previous_best: float, higher_is_better: bool) -> float:
    """Improvement over ``previous_best``, scale-free and never negative.

    Dividing by ``max(|new|, |best|, 1)`` keeps a reward of 0.31 and a speedup of
    1.61 on the same footing; clamping at zero means a regression scores 0 rather
    than dragging the utility negative.
    """
    # An agent's first report has no previous best; `update_progress` seeds it
    # with +/-inf, and inf/inf is NaN. That NaN then made `stalled` False for
    # every agent forever (nan <= 0 is False), so the router read every agent as
    # "still improving" and never escalated — the whole cost-calibrated policy
    # was inert across three runs. There is no gain to credit on a first report.
    if not math.isfinite(previous_best):
        return 0.0
    delta = (new_score - previous_best) if higher_is_better else (previous_best - new_score)
    denominator = max(abs(new_score), abs(previous_best), 1.0)
    gain = delta / denominator
    return max(gain, 0.0) if math.isfinite(gain) else 0.0


def budget_mix(remaining_ratio: float) -> float:
    """``lambda = 1 - rho``: weight on *global* gain, rising as budget depletes."""
    return max(0.0, min(1.0, 1.0 - remaining_ratio))


def cost_denominator(cost: float, reference_cost: float, remaining_ratio: float) -> float:
    """``1 + lambda_cost * log1p(cost / ref)`` — log so an expensive step is
    penalised without being excluded outright."""
    normalised = max(cost, 0.0) / max(reference_cost, 1e-8)
    return 1.0 + budget_mix(remaining_ratio) * math.log1p(normalised)


def utility(
    *,
    local_gain: float,
    global_gain: float,
    cost: float,
    reference_cost: float,
    remaining_ratio: float,
) -> float:
    """``u = (lambda * global + (1 - lambda) * local) / cost_denominator``."""
    weight = budget_mix(remaining_ratio)
    numerator = weight * global_gain + (1.0 - weight) * local_gain
    return numerator / cost_denominator(cost, reference_cost, remaining_ratio)


def adaptive_patience(base: int, remaining_ratio: float, agent_count: int) -> int:
    """Patience that tightens when budget is plentiful and relaxes when it is not.

    Counter-intuitive until you price it: with most of the budget left, giving up
    on a stalled direction is cheap because another can be tried; with little
    left, switching costs more than persevering. The ``2 x agents`` floor stops
    the run ending before each agent has had two turns to show anything.
    """
    scaled = math.ceil(max(base, 1) * (1.0 - max(0.0, min(1.0, remaining_ratio))))
    return max(int(scaled), 2 * max(agent_count, 1), 1)


def affordable_with_reserve(
    remaining_ratio: float, total_budget: float, action_cost: float, reference_cost: float
) -> bool:
    """Can we take this action *and* still afford one ordinary step afterwards?

    Guards the expensive move — spawning an agent that must read a paper from
    scratch — against being taken with just enough budget to start it and none to
    use what it produces.
    """
    remaining = max(0.0, total_budget * max(0.0, min(1.0, remaining_ratio)))
    return remaining >= max(action_cost, 0.0) + max(reference_cost, 1e-8)


def ema(previous: float, value: float, alpha: float = 0.9) -> float:
    """Smoothed per-agent quality signal; one lucky round should not decide."""
    return alpha * previous + (1.0 - alpha) * value
