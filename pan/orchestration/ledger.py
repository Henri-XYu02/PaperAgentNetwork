"""The open-finding ledger: argument units instead of scores.

A task with `has_evaluator = False` has
no number that can go up, so the leaderboard's delta-gate has nothing to compare.
What replaces it is a **tier**: how strongly a unit's claim has been established,
from machine-checked down to merely argued. The tier ordering is the ranking, and
"raised a tier" is what `is_progress` means for these tasks.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

# Ordered weakest to strongest. Only T3 and T2 are independent of a model's
# judgement, which is why the summary of a run reports tier counts and never a
# single "solved".
# Dot-prefixed and never named in a task description: the run directory is also
# the agents' working directory, and an agent that finds a file called
# `ledger.json` will write to it. One did, with no tier and its own id scheme,
# and the next registration died on the malformed entry.
LEDGER_FILE = ".ledger.json"

TIERS = ("T0", "T1", "T2", "T3")
KINDS = ("lemma", "case", "counterexample", "reduction", "negative")
LABELS = ("complete", "complete-unverified", "partial", "refuted", "dead-end")


@dataclass
class Unit:
    """One argument unit — the open-finding analogue of a measured report."""

    unit_id: str
    paper_id: str
    kind: str
    claim: str
    argument: str
    provenance: str
    depends_on: tuple[str, ...] = ()
    tier: str = "T0"
    label: str = "complete-unverified"
    verification: str = ""
    retracted: str = ""
    # A route that ends at a lemma as hard as the original problem is not close
    # to completion. Recording such a reduction as progress is the characteristic
    # self-deception of open-ended search, so the unit says so and the router
    # reads it: a blocked route is not reopened without a new mechanism.
    theorem_strength_gap: bool = False
    blocked: str = ""
    # Sub-statements this unit needs but does not prove. Each is a *gap*: the
    # narrowest well-formed target the run has, and the only query narrow enough
    # for retrieval to work on a hard problem — searching the whole of Erdos 307
    # returns "The Prime Clockwork"; searching one lemma does not.
    gaps: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown unit kind {self.kind!r}")
        if self.tier not in TIERS:
            raise ValueError(f"unknown tier {self.tier!r}")
        if self.label not in LABELS:
            raise ValueError(f"unknown label {self.label!r}")
        if not self.claim.strip() or not self.argument.strip():
            raise ValueError("a unit needs both a claim and an argument")


def read_ledger(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"units": [], "retracted": []}
    return json.loads(path.read_text())


def write_ledger(path: Path, ledger: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(ledger, indent=2) + "\n")
    temporary.replace(path)


def tier_counts(ledger: dict[str, Any]) -> dict[str, int]:
    counts = {tier: 0 for tier in TIERS}
    for unit in ledger["units"]:
        if not unit.get("retracted"):
            counts[unit["tier"]] += 1
    return counts


def assembly_tier(claimed: str, ledger: dict[str, Any], depends_on) -> str:
    """A unit is never stronger than the weakest thing it rests on.

    Strength does not propagate upward from a part to the whole: a T3 lemma used
    inside an argued assembly yields an argued assembly.
    """
    by_id = {u["unit_id"]: u for u in ledger["units"]}
    tiers = [claimed] + [by_id[d]["tier"] for d in depends_on if d in by_id]
    return min(tiers, key=TIERS.index)


def verify(unit: Unit, task: Any, workdir: Path) -> tuple[str, str]:
    """Establish the highest tier this unit can actually reach.

    T3 needs a proof assistant, T2 a checker the task supplies. Neither is a
    matter of opinion; below them the tier records that nothing checked it.
    """
    checker: Callable | None = getattr(task, "verify_unit", None)
    if checker is None:
        return "T0", "no checker for this task; argument unreviewed"
    try:
        ok, detail = checker(asdict(unit), workdir)
    except Exception as exc:                     # a broken checker is not a proof
        return "T0", f"checker raised {type(exc).__name__}: {exc}"
    return ("T2", detail) if ok else ("T0", detail)


def register_unit(path: Path, unit: Unit, task: Any, workdir: Path) -> tuple[bool, bool]:
    """Admit a unit at the highest tier it establishes.

    Returns `(admitted, raised_tier)` — the open-finding counterpart of
    `register_report`'s `(admitted, progressed)`, and what the router reads.
    """
    ledger = read_ledger(path)
    missing = [d for d in unit.depends_on
               if d not in {u["unit_id"] for u in ledger["units"]}]
    if missing:
        raise ValueError(f"unit depends on unknown units: {missing}")

    if unit.theorem_strength_gap:
        # Admitted, because knowing a route is blocked is worth recording, but
        # never counted as progress and never reopened by restating it.
        unit.blocked = ("reduces to a statement as hard as the original; "
                        "reopen only with a materially new mechanism")
        unit.label = "dead-end"

    tier, detail = verify(unit, task, workdir)
    unit.tier = assembly_tier(tier, ledger, unit.depends_on)
    unit.verification = detail

    # Same claim, already held at least this strongly: nothing was learned.
    previous = next((u for u in ledger["units"]
                     if u["claim"].strip() == unit.claim.strip()
                     and not u.get("retracted")), None)
    if previous is not None:
        if TIERS.index(unit.tier) <= TIERS.index(previous["tier"]):
            return False, False
        previous.update(tier=unit.tier, verification=unit.verification,
                        argument=unit.argument, paper_id=unit.paper_id)
        write_ledger(path, ledger)
        return True, True

    ledger["units"].append(asdict(unit))
    write_ledger(path, ledger)
    # A blocked route is recorded, not celebrated: it must not reset patience.
    return True, not unit.blocked


def apply_audit(path: Path, unit_id: str, *, flaw: str, auditor: str) -> tuple[bool, bool]:
    """Record an adversarial reading of a unit.

    A clean audit by an agent that was trying to break the argument is what
    raises T0 to T1 — the tier means "two readers, one of them hostile", not
    "nobody objected". A flaw retracts the unit and everything resting on it.
    """
    if flaw.strip():
        retract(path, unit_id, f"audit by {auditor}: {flaw.strip()[:200]}")
        return False, True

    ledger = read_ledger(path)
    unit = next((u for u in ledger["units"] if u["unit_id"] == unit_id), None)
    if unit is None:
        raise KeyError(unit_id)
    if unit.get("retracted") or TIERS.index(unit["tier"]) >= TIERS.index("T1"):
        return False, False              # already retracted, or already checked
    unit["tier"] = "T1"
    unit["verification"] = f"survived adversarial audit by {auditor}"
    write_ledger(path, ledger)
    return True, False


def audit_target(ledger: dict[str, Any], auditor: str) -> str:
    """The unit most worth attacking: unchecked, not the auditor's own."""
    candidates = [u for u in ledger["units"]
                  if not u.get("retracted") and u["tier"] == "T0"
                  and u["paper_id"] != auditor and not u.get("blocked")]
    return candidates[-1]["unit_id"] if candidates else ""


def retract(path: Path, unit_id: str, reason: str) -> list[str]:
    """Retract a unit and everything whose dependency closure contains it.

    Transitive by design: a wrong lemma invalidates every assembly built on it,
    and without this the ledger would keep reporting results it no longer holds.
    """
    ledger = read_ledger(path)
    by_id = {u["unit_id"]: u for u in ledger["units"]}
    if unit_id not in by_id:
        raise KeyError(unit_id)

    doomed, frontier = {unit_id}, [unit_id]
    while frontier:
        current = frontier.pop()
        for unit in ledger["units"]:
            if current in unit.get("depends_on", ()) and unit["unit_id"] not in doomed:
                doomed.add(unit["unit_id"])
                frontier.append(unit["unit_id"])

    for unit in ledger["units"]:
        if unit["unit_id"] in doomed and not unit.get("retracted"):
            unit["retracted"] = (reason if unit["unit_id"] == unit_id
                                 else f"depends on retracted {unit_id}")
    ledger["retracted"] = sorted(set(ledger.get("retracted", [])) | doomed)
    write_ledger(path, ledger)
    return sorted(doomed)


def set_gaps(path: Path, gaps: list[dict[str, Any]]) -> None:
    """Record the manager's canonical decomposition.

    The manager proposes structure; it never disposes of results. This writes
    only the gap list — units, tiers and retractions are untouched, so a bad
    decomposition costs a retrieval cycle and cannot invalidate anything that
    was proved.
    """
    ledger = read_ledger(path)
    ledger["gaps"] = gaps
    write_ledger(path, ledger)


def open_gaps(ledger: dict[str, Any], closed_threshold: float = 0.5) -> list[tuple[str, int]]:
    """Unclosed sub-statements, most-blocking first.

    The manager's canonical list when it has produced one, otherwise the raw
    gaps agents declared. Agents name what their own argument needed, which is
    grounded but local: three agents hitting one obstacle from different angles
    declare three differently-worded gaps, and only the manager sees that they
    are the same gap.

    A gap is closed when some live unit's claim is close enough to it to count
    as addressing it. The blocking count is what orders the work: a run should
    take the gap holding up the most units, not the most recent one.
    """
    canonical = ledger.get("gaps") or []
    if canonical:
        import difflib

        live_claims = [u["claim"].strip().lower() for u in ledger["units"]
                       if not u.get("retracted")]
        remaining = []
        for gap in canonical:
            if gap.get("status") in ("closed", "dead"):
                continue
            text = gap["text"].strip()
            if any(difflib.SequenceMatcher(None, text.lower(), claim).ratio()
                   > closed_threshold for claim in live_claims):
                continue
            remaining.append((text, int(gap.get("blocking", 1))))
        return sorted(remaining, key=lambda pair: -pair[1])

    import difflib

    live = [u for u in ledger["units"] if not u.get("retracted")]
    claims = [u["claim"].strip().lower() for u in live]

    def closed(gap: str) -> bool:
        text = gap.strip().lower()
        return any(difflib.SequenceMatcher(None, text, claim).ratio() > closed_threshold
                   for claim in claims)

    counts: dict[str, int] = {}
    for unit in live:
        for gap in unit.get("gaps", ()):
            if gap.strip() and not closed(gap):
                counts[gap.strip()] = counts.get(gap.strip(), 0) + 1
    return sorted(counts.items(), key=lambda pair: -pair[1])


def summarise(ledger: dict[str, Any]) -> str:
    """What a run reports. Never "solved" unless something checked says so."""
    counts = tier_counts(ledger)
    live = [u for u in ledger["units"] if not u.get("retracted")]
    labels: dict[str, int] = {}
    for unit in live:
        labels[unit["label"]] = labels.get(unit["label"], 0) + 1
    parts = [f"{n} {tier}" for tier, n in counts.items() if n]
    kinds = ", ".join(f"{k}={v}" for k, v in sorted(labels.items()))
    return (f"{len(live)} units ({', '.join(parts) or 'none'}); {kinds or 'no labels'}"
            + (f"; {len(ledger.get('retracted', []))} retracted"
               if ledger.get("retracted") else ""))
