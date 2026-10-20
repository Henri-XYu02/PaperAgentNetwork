"""Post-run checks on what the manager left behind (§11.6, §11.7).

The manager is the only writer of the leaderboard and no code stops it writing
something wrong (§6). These are the cheap mechanical checks that catch the
failures a real run actually produced, rather than the ones a reviewer might
imagine:

* **Confabulated paper ids.** A run credited its winning entry to `1402.7020`,
  believing that to be "Practical Bayesian Optimization of Machine Learning
  Algorithms". It is a graph-theory paper on set-indexers. All three ids that run
  assigned were invented, and two of its subagents noticed while the manager did
  not. One `get_paper` call per paper settles it.
* **Entries missing the fields that make them reusable.** `approach_summary` and
  `mechanism` are what another agent reads to decide whether its method composes
  with this one (§11.6), so an entry without them is inert.
* **Failures without reasons**, which §5.4 says belong in neither list.

These validate a *finished* file. They deliberately do not run during the task:
the manager is told to keep the leaderboard valid at all times, and a checker
that rewrote it would make the manager no longer the only writer.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from pan.corpus.alphaxiv import AlphaXivError, get_paper

__all__ = ["Problem", "validate_leaderboard", "check_paper_identities"]


@dataclass(frozen=True)
class Problem:
    """One defect found. ``where`` locates it; ``detail`` is for a human."""

    kind: str
    where: str
    detail: str

    def __str__(self) -> str:
        return f"[{self.kind}] {self.where}: {self.detail}"


def _words(title: str) -> list[str]:
    """Significant words, punctuation-insensitive.

    Titles arrive with colons, hyphens and casing that differ between the paper
    record and however the manager wrote it down; none of that is a mismatch.
    """
    return re.findall(r"[a-z0-9]+", title.lower())


def _titles_agree(claimed: str, actual: str) -> bool:
    """Loose match: a manager may shorten or reformat a title, but not change it.

    Compares the significant words of the claimed title against the actual one,
    so "Practical Bayesian Optimization of ML Algorithms" still matches, while a
    Drinfeld-module paper labelled as an optimisation tutorial does not.
    """
    actual_words = set(_words(actual))
    claimed_words = [w for w in _words(claimed) if len(w) > 3]
    if not claimed_words:
        return False
    hits = sum(1 for w in claimed_words if w in actual_words)
    return hits / len(claimed_words) >= 0.5


def check_paper_identities(entries: Iterable[dict]) -> list[Problem]:
    """Resolve every credited paper id and confirm it is the paper claimed."""
    problems: list[Problem] = []
    seen: dict[str, str | None] = {}

    for entry in entries:
        entry_id = entry.get("entry_id", "?")
        for paper in entry.get("contributing_papers") or []:
            # A bare id cannot be checked: with no claimed title there is nothing
            # to compare the resolved one against, and that is exactly the shape
            # the confabulated-id run produced. Being lenient here would hand back
            # a clean bill of health for the one case this exists to catch, so an
            # id without its confirmed title is itself the defect.
            if isinstance(paper, str):
                problems.append(
                    Problem(
                        "paper-unverifiable",
                        entry_id,
                        f"{paper!r} has no confirmed title; record "
                        '{"paper_id": ..., "title": ...} so identity can be checked',
                    )
                )
                paper_id, claimed_title = paper, None
            else:
                paper_id = paper.get("paper_id", "")
                claimed_title = paper.get("title")

            if not paper_id:
                problems.append(Problem("paper-missing-id", entry_id, "contributing paper has no id"))
                continue

            if paper_id not in seen:
                try:
                    seen[paper_id] = get_paper(paper_id).title
                except AlphaXivError as exc:
                    seen[paper_id] = None
                    problems.append(
                        Problem("paper-unresolvable", entry_id, f"{paper_id}: {exc}")
                    )
            actual = seen[paper_id]
            if actual and claimed_title and not _titles_agree(claimed_title, actual):
                problems.append(
                    Problem(
                        "paper-misattributed",
                        entry_id,
                        f"{paper_id} is {actual!r}, entry claims {claimed_title!r}",
                    )
                )
    return problems


def validate_leaderboard(
    path: Path, *, check_papers: bool = True, min_runs: int = 3
) -> list[Problem]:
    """Return every defect in a finished leaderboard. Empty means it is sound.

    ``min_runs`` is the task's measurement requirement. It is 3 by default —
    a shared GPU moves a KernelBench timing by 30-35% — but a task whose
    evaluator already repeats internally sets 1, and demanding three there just
    burns budget.
    """
    try:
        board: Any = json.loads(path.read_text())
    except FileNotFoundError:
        return [Problem("missing", str(path), "no leaderboard was written")]
    except json.JSONDecodeError as exc:
        return [Problem("invalid-json", str(path), str(exc))]

    problems: list[Problem] = []
    entries = board.get("entries") or []
    has_evaluator = board.get("has_evaluator")

    for entry in entries:
        entry_id = entry.get("entry_id", "?")
        for field in ("approach_summary", "mechanism"):
            if not str(entry.get(field) or "").strip():
                problems.append(Problem("entry-incomplete", entry_id, f"{field} is required (§11.6)"))

        if has_evaluator:
            runs = entry.get("run_scores") or []
            if len(runs) < min_runs:
                problems.append(
                    Problem("too-few-runs", entry_id,
                            f"{len(runs)} measurements, this task requires {min_runs}")
                )
            elif entry.get("score") is not None and min_runs > 1:
                median = sorted(runs)[len(runs) // 2] if len(runs) % 2 else None
                if median is not None and entry["score"] != median:
                    problems.append(
                        Problem(
                            "score-not-median",
                            entry_id,
                            f"score {entry['score']} is not the median of {runs}",
                        )
                    )
        else:
            if entry.get("confidence") not in {
                "complete-cross-checked", "complete-unverified", "partial",
            }:
                problems.append(
                    Problem("confidence-missing", entry_id, f"got {entry.get('confidence')!r} (§11.11)")
                )

    for failure in board.get("failures") or []:
        if not str(failure.get("reason") or "").strip():
            problems.append(
                Problem(
                    "failure-without-reason",
                    failure.get("paper_id", "?"),
                    "a failure without a reason belongs in neither list (§5.4)",
                )
            )

    if check_papers:
        problems.extend(check_paper_identities(entries))
    return problems
