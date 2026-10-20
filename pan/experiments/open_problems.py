"""Open-finding tasks: no evaluator, no score (spec §3.4).

The first is Erdős 307, chosen because it is genuinely open *and* a claim about
it is mechanically checkable: a witness is two finite prime sets, and exact
rational arithmetic settles whether their reciprocal sums multiply to one. That
gives the harness a real T2 tier without a proof assistant, which is what makes
this runnable today.
"""
from __future__ import annotations

import re
from fractions import Fraction
from pathlib import Path

# What this problem is called in the literature. The statement's own words
# ("finite sets of primes", "reciprocal sums") do not appear in the papers that
# bear on it, so retrieval has to be told where to look.
ERDOS_307_TERMS = (
    "Egyptian fractions unit fractions",
    "reciprocal sums of primes",
    "sums of reciprocals of primes rational",
    "unit fraction representations of one",
    "Znam problem Sylvester sequence odd greedy",
)

ERDOS_307 = r"""## Problem — Erdős 307 (open)

Are there two finite sets of primes $P$ and $Q$ such that

$$1 = \left(\sum_{p \in P} \frac{1}{p}\right)\left(\sum_{q \in Q} \frac{1}{q}\right)?$$

Asked by Barbeau (1976), *Computer challenge corner: Problem 477*. It is listed
as **open** in the Erdős Problems Database and formalised, unproved, in
DeepMind's `formal-conjectures`. A weakened variant, where $1 \notin P \cup Q$
and each of $P, Q$ is pairwise coprime with $|P|, |Q| > 1$, has **no known
examples** either.

## What counts as a result

There is **no evaluator and no score**. You submit an *argument unit*:

- `counterexample` — explicit $P$ and $Q$. This settles the question, and the
  harness checks it exactly in rational arithmetic. State them as
  `P = [2, 3, ...]` and `Q = [...]` on their own lines so the checker can read
  them.
- `case` — the question settled under a stated restriction (a bound on
  $\max P$, on $|P|$, on the shape of the primes), with the argument for the
  restriction.
- `lemma` — a proved structural fact that constrains where a solution could
  live: a congruence obstruction, a bound forcing $2 \in P$, a denominator
  argument.
- `reduction` — the question reduced to another problem, with the reduction
  argued.
- `negative` — a route excluded, **with the reason**. An exhausted search range
  belongs here: say exactly what was searched and what the exclusion argument
  is. A negative unit is a result, not a failure.

## Rules

- **Exhaustive search alone is not an answer.** Barbeau posed this as a computer
  challenge in 1976; the naive ranges are long gone. If you search, say what you
  searched and why that range is meaningful, and submit it as `negative`.
- **Cite your paper.** State which part of it the mechanism comes from. If your
  paper does not bear on this problem, say so plainly — that is a useful
  negative, and inventing a connection is the failure this harness most needs to
  avoid.
- **Claim only what you argued.** A unit whose claim outruns its argument will
  be admitted at the weakest tier and is worth less than a smaller honest one.
"""


def _read_primes(text: str, name: str) -> list[int] | None:
    match = re.search(rf"{name}\s*=\s*[\[\{{]([0-9,\s]+)[\]\}}]", text)
    if not match:
        return None
    return [int(x) for x in re.findall(r"\d+", match.group(1))]


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    for d in range(2, int(n ** 0.5) + 1):
        if n % d == 0:
            return False
    return True


def verify_erdos_307(unit: dict, workdir: Path) -> tuple[bool, str]:
    """T2 check: does this unit's claimed witness actually satisfy the equation?

    Only a `counterexample` can be checked mechanically. Everything else is an
    argument, and saying so honestly is the point of the tier system — a lemma
    admitted at T0 is not a lemma the harness believes, it is one nobody
    checked.
    """
    if unit["kind"] != "counterexample":
        return False, f"{unit['kind']} units carry an argument, not a checkable witness"

    text = f"{unit['claim']}\n{unit['argument']}"
    P, Q = _read_primes(text, "P"), _read_primes(text, "Q")
    if not P or not Q:
        return False, "no witness found: state `P = [...]` and `Q = [...]`"

    for name, primes in (("P", P), ("Q", Q)):
        bad = [p for p in primes if not _is_prime(p)]
        if bad:
            return False, f"{name} contains non-primes: {bad}"
        if len(set(primes)) != len(primes):
            return False, f"{name} repeats an element; P and Q are sets"

    left = sum(Fraction(1, p) for p in set(P))
    right = sum(Fraction(1, q) for q in set(Q))
    product = left * right
    if product == 1:
        return True, (f"VERIFIED: ({left}) * ({right}) = 1 exactly, "
                      f"|P|={len(set(P))}, |Q|={len(set(Q))}")
    return False, (f"({left}) * ({right}) = {product} != 1 "
                   f"[{float(product):.10f}]")


def setup_erdos_307(workdir: Path) -> None:
    """Give the agents the statement and a checker they can run themselves."""
    (workdir / "PROBLEM.md").write_text(ERDOS_307)
    (workdir / "check_witness.py").write_text(
        '#!/usr/bin/env python\n'
        '"""Check a candidate witness: python check_witness.py "P=[2,3]" "Q=[...]"."""\n'
        "import sys\n"
        "from fractions import Fraction\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, %r)\n"
        "from pan.experiments.open_problems import verify_erdos_307\n\n"
        "unit = {'kind': 'counterexample', 'claim': ' '.join(sys.argv[1:]),\n"
        "        'argument': ''}\n"
        "ok, detail = verify_erdos_307(unit, Path('.'))\n"
        "print(('OK: ' if ok else 'NO: ') + detail)\n"
        % str(Path(__file__).resolve().parent.parent.parent))

