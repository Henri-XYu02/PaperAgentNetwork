#!/usr/bin/env python3
"""Deterministic controller for a PAN run (§1.2, §5).

**Why this exists.** Until now PAN's control flow was emergent: a markdown brief
told a manager agent what to do and the manager decided for itself when to spawn,
wait, relay and admit. The same brief produced a different execution every time —
across seven runs the manager reached 0, 1 or 2 rounds, polled between 12 and 34
times, and consumed 14-31% of the budget on itself. A prompt cannot be debugged;
this module can. Here, **Python owns every branch** — rounds, budget, the
delta-gate, leaderboard writes, retries, stopping — and the model is called only
where judgement is genuinely required.

The model boundary is the ``llm_*`` group below the data models. They raise
``NotImplementedError`` by design: an adapter supplies them, and keeping them
unimplemented here makes the boundary impossible to blur by accident.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import tempfile
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence, TypeVar

from pan import PAPER
from pan.corpus import alphaxiv, corpus_tools, paper_text, scholar
from pan.orchestration import ledger
from pan.orchestration.ledger import LEDGER_FILE
from pan.experiments.tasks import TaskSpec
from pan.orchestration.utility import (
    adaptive_patience, affordable_with_reserve, ema, normalised_gain, utility,
)
from pan.orchestration.validate import _titles_agree


# ---------------------------------------------------------------------------
# Typed records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PaperCandidate:
    paper_id: str
    title: str
    abstract: str
    source: str


@dataclass(frozen=True)
class TopicJudgement:
    added_topics: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class PaperChoice:
    paper_id: str
    title: str
    reason: str
    lineage: str


@dataclass(frozen=True)
class PaperSelection:
    selected: tuple[PaperChoice, ...]
    rejected: tuple[PaperChoice, ...]


@dataclass(frozen=True)
class AgentRequest:
    task_name: str
    task_description: str
    workdir: str
    paper_id: str
    paper_title: str
    current_bar: float
    min_runs: int
    candidate_path: str = ""
    # For an agent joining a run in progress: what has been measured, what was
    # ruled out, the best program, and — after a swap — its predecessor's
    # handover. Empty for the opening agents, who have nothing to inherit.
    briefing: str = ""


@dataclass(frozen=True)
class AgentHandle:
    """Opaque handle owned by the model-call adapter."""

    session_id: str
    paper_id: str


@dataclass(frozen=True)
class WorkerReport:
    assigned_paper_id: str
    resolved_paper_id: str
    paper_title: str
    identity_confirmed: bool
    proposal: str
    mechanism_argument: str
    artifact_path: str
    measured_score: float
    run_scores: tuple[float, ...]
    finding: str | None
    # The file as it was when the evaluator read it, when the harness captured
    # it. Preferred over `artifact_path`, which the agent may have edited since.
    measured_artifact: str = ""
    # Did the harness see this number come out of an evaluator, or is it the
    # model's word? Only the former may reach the leaderboard.
    harness_observed: bool = True
    # Where each part of the change came from: the agent's paper, another
    # agent's program, or new. With discussion off (PENDING_CHANGES §0d) shown
    # programs are the recombination channel, and this is how it is measured.
    provenance: str = ""


@dataclass(frozen=True)
class DiscussionTurn:
    """One agent's own words, verbatim. Never a summary of them."""

    speaker_paper_id: str
    text: str


@dataclass(frozen=True)
class Discussion:
    """A bounded exchange between two paper agents, relayed by this controller."""

    topic: str
    participants: tuple[str, str]
    turns: tuple[DiscussionTurn, ...]

    @property
    def hypothesis(self) -> str:
        """The final speaker's proposal — what the exchange decided to test."""
        return self.turns[-1].text if self.turns else ""

    def transcript(self) -> str:
        return "\n\n".join(f"**{t.speaker_paper_id}:** {t.text}" for t in self.turns)


@dataclass(frozen=True)
class EntryNarrative:
    approach_summary: str
    mechanism: str
    built_on_prior_art: bool


@dataclass(frozen=True)
class Config:
    task_name: str = ""
    first_round_papers: int = 3
    # 0 means "until the budget stops us". A positive value
    # caps rounds, which is only useful for tests.
    max_rounds: int = 0
    # Consecutive measured reports with no admitted improvement before giving
    # up. A plateau is worth reporting; burning the rest of the budget on it is
    # not. Counted in reports, not rounds.
    patience: int = 4
    # Measured over every completed run to 2026-09-13: past five measured reports
    # with no admitted result, 118 discussions were followed by an admitted one
    # twice, while swaps and spawns converted 8-25% and an opening turn 52%. So a
    # long plateau buys a new paper, or ends. See PENDING_CHANGES §0.
    long_plateau: int = 5
    discussion_exchanges: int = 1
    # Off by default since 2026-09-13. Over the §0 run's completed replicates, 10
    # discussions were followed by an admitted result 0 times, and on
    # `adrs_cloudcast` the implementer reached solutions the board already held:
    # post-discussion scores equal earlier entries to 13 digits, from different
    # code (the byte-identical guard refused none) building the same topology.
    discussions: bool = False
    # Smallest scale-free local gain that still counts as climbing. Below this,
    # an agent is tuning noise and the budget is better spent escalating.
    min_significant_gain: float = 1e-3
    # Consecutive retasks of one agent before the router must escalate, whatever
    # the signals say. A guard against the exploit loop eating a whole run.
    max_retask_streak: int = 3
    # Rounds during which agents are told the bar but not each other's
    # mechanisms. Telling everyone the leading approach immediately is a
    # diversity-collapse channel: measured on autolab_splay, mechanism spread
    # fell 0.768 -> 0.118 before recovering only when a new paper was spawned.
    # The bar is cheap coordination an agent needs to aim above; the mechanism
    # is what makes them converge.
    independence_rounds: int = 2
    # An agent is "developed" once it has this many turns. Discussion fires on
    # maturity as well as on stall — two routes worth crossing are two that have
    # been pushed far enough to expose their real strengths, not two that are
    # merely stuck.
    maturity_turns: int = 3
    # Divergence below which two agents count as the same approach family. When
    # one family holds most of the agents, the router redirects an agent out of
    # it rather than deepening the monoculture.
    family_threshold: float = 0.35
    # Turns an agent gets before it can be retired. Below this a plateau is not
    # yet evidence: an agent's first measurement is a bootstrap, not a verdict.
    retirement_turns: int = 4
    # Agents a long plateau may add beyond `first_round_papers` before it starts
    # swapping. PAN V1 grew its team with 0-3 spawns per run and scored better
    # on the search-heavy tasks than the fixed-team, swap-only versions since
    # (2026-09-15 comparison); a newcomer converted 2/2 on v5.
    max_extra_agents: int = 1
    # Read each task's cached candidate pool rather than re-querying. Off
    # re-resolves from the corpus and replaces the cache; the pool is always
    # written, so a run's literature is always recorded.
    reuse_pool: bool = True
    # Query OpenAlex/Semantic Scholar alongside alphaXiv. On by default: the
    # cost is one HTTP call and the coverage gap it closes is measured in
    # orders of magnitude for non-CS work (see pan/corpus/scholar.py).
    scholar_fallback: bool = True
    scholar_limit: int = 8
    # Retrieve papers for the *gap* the run is stuck on rather than for the task
    # as a whole. Off by default and worth it only where the task is hard enough
    # that its own statement is too broad to search: retrieval for all of Erdos
    # 307 returns "The Prime Clockwork", while retrieval for one lemma of it
    # returns the Egyptian-fraction literature. A scored task's bottleneck does
    # not move the same way, so this is not a general improvement.
    per_gap_retrieval: bool = False
    corpus_attempts: int = 3
    # Rough cost of one agent turn, used to price actions against each other and
    # against the remaining budget. The 40k inherited from codex turns was ~4x
    # too low for this loop: gross input tokens per evaluation across the six
    # 2026-08-31 runs were 107k (minmaxdist), 113k (heilbronn_tri), 146k
    # (heilbronn_convex), 214k (signal), 392k (circle_rect), 410k
    # (circle_square). At 40k the affordability guard on discuss and spawn was
    # nearly a no-op and the cost term in `utility` was compressed flat.
    reference_cost: int = 150_000
    # Gross input-token budget for the whole run; 0 disables cost-awareness and
    # makes routing fall back to pure progress ranking.
    total_budget: int = 0
    # Candidate evaluations allowed for the whole run — the unit AdaEvolve,
    # OpenEvolve, ShinkaEvolve and CostAda report as `max_iterations`. Set to
    # 100 to match their published math-benchmark budget. 0 = uncapped.
    max_evaluations: int = 0


# ---------------------------------------------------------------------------
# LLM boundary: production adapters replace only these functions
# ---------------------------------------------------------------------------


def llm_choose_additional_topics(
    task_description: str, suggested_topics: Sequence[str]
) -> TopicJudgement:
    """Judge which missing subject areas should augment a noisy topic mapper.

    Prompt:
        Given the research task and the mapper's topic slugs, return additional
        alphaXiv/arXiv slugs needed for technical coverage. Do not remove mapper
        outputs. Return ``TopicJudgement`` with a short evidence-based reason.

    Returns:
        TopicJudgement. For the recorded run this was
        (``math.MG``, ``math.CO``, ``math.NA``).
    """
    raise NotImplementedError("supply an LLM adapter for topic judgement")


def llm_select_papers(
    task_description: str,
    candidates: Sequence[PaperCandidate],
    count: int,
    *,
    reserve: bool = False,
    context: str = "",
) -> PaperSelection:
    """Judge which papers can contribute and enforce one paper per lineage.

    Prompt:
        Read every candidate title and abstract (the paper's own abstract, not a
        search snippet). Select exactly ``count`` papers that plausibly contribute
        to the concrete task, preferring papers that contribute an implementable
        method; reject surveys, reviews, position papers, benchmarks, empirical
        findings without a method, and bounds-only work. Prefer distinct
        bottlenecks and select at most one paper per lineage. Return selected
        and serious rejected papers with truthful reasons and lineage labels.

    With ``reserve=True`` the model picks *up to* ``count`` further papers to
    hold in reserve, and may pick none: asking for an exact number forced it to
    pad a thin pool, and two runs then swapped in an agent-framework paper and a
    quantum error-correction tool.

    Returns:
        PaperSelection. The controller validates count, candidate membership,
        distinct ids, and distinct non-empty lineage labels.
    """
    raise NotImplementedError("supply an LLM adapter for paper selection")


def llm_start_paper_agent(request: AgentRequest) -> AgentHandle:
    """Start one persistent paper-agent LLM session.

    Prompt:
        Confirm the assigned id/title through the corpus, read and cache the
        paper with page provenance, apply its actual method to the task, create
        an artifact, evaluate it exactly ``min_runs`` times, never write the
        leaderboard, and return exactly ``WorkerReport``. The known 604-vector
        public artifact may be used; benchmark reference solutions may not.

    Returns:
        An opaque AgentHandle immediately; work continues asynchronously.
    """
    raise NotImplementedError("supply an LLM session adapter")


def llm_wait_for_paper_agent(handle: AgentHandle) -> WorkerReport:
    """Wait for a paper-agent session's current LLM turn and decode its report.

    Prompt:
        No new semantic prompt. This is the typed receive boundary for the
        report requested by ``llm_start_paper_agent`` or ``llm_continue_agent``.

    Returns:
        A decoded WorkerReport, or raises TimeoutError / adapter error.
    """
    raise NotImplementedError("supply an LLM session adapter")


def llm_decompose_gaps(problem: str, ledger_state: dict) -> dict:
    """Manager: the canonical decomposition, from everything the run now holds.

    Open-finding tasks only. Agents declare the gaps their own arguments needed,
    which is grounded but local — three agents hitting one obstacle from
    different angles declare three differently-worded gaps, and nobody merges
    them or notices the gap none of them articulated.

    It **proposes and never disposes**: the return value is a gap list. Units,
    tiers and retractions are untouched, so a bad decomposition costs a
    retrieval cycle and cannot invalidate anything that was proved. This is the
    line the removed codex manager crossed.
    """
    raise NotImplementedError("supply an LLM adapter for gap decomposition")


def llm_assemble_units(problem: str, units: list[dict]) -> dict:
    """Manager: propose that several units compose into a stronger result.

    Spec §5.5. The check that matters is not concatenation but compatibility —
    if B uses A's lemma, does B's usage satisfy A's stated hypotheses? Two units
    whose conditions do not meet look like a result if you only read the prose.

    The proposal is registered as an ordinary unit, so `assembly_tier` caps it
    at the weakest tier it rests on and the auditor can attack it. The manager
    cannot grant a tier.
    """
    raise NotImplementedError("supply an LLM adapter for assembly")


def llm_audit_unit(handle: AgentHandle, unit: dict) -> dict:
    """Have an agent try to break another agent's argument (open-finding)."""
    raise NotImplementedError("supply an LLM adapter for adversarial audits")


def llm_wait_for_open_unit(handle: AgentHandle) -> dict:
    """Ask an agent for an argument unit (open-finding tasks, spec §3.4).

    Returns the fields of `ledger.Unit` minus its id and tier: the agent states
    a claim, the ledger's verifier decides how strongly it is established.
    """
    raise NotImplementedError("supply an LLM adapter for open-finding units")


def llm_queue_relay(handle: AgentHandle, relay: str) -> None:
    """Hold cross-paper evidence for the agent's next routed work turn.

    Delivery must not start a turn of its own: a turn the loop does not collect
    spends shared evaluations and loses whatever it measures.
    """
    raise NotImplementedError("supply an LLM session adapter")


def llm_ask_agent(handle: AgentHandle, message: str) -> str:
    """Put ``message`` to a live agent and return its reply verbatim.

    Session mechanics — ``send_input`` followed by ``wait`` on the same handle —
    not a judgement. It is at the boundary only because the reply comes from a
    model. The reply is returned as written: this controller relays agents' own
    words rather than a third party's summary of them, which is what makes the
    exchange a discussion rather than a game of telephone.
    """
    raise NotImplementedError("supply an LLM session adapter")


def llm_continue_agent(handle: AgentHandle, instruction: str) -> None:
    """Start a follow-up LLM turn in an existing warm paper-agent session.

    Prompt:
        Reuse your existing paper, code, and artifact context. Test the supplied
        measured combination hypothesis, evaluate once for this deterministic
        task, and return exactly WorkerReport.

    Returns:
        None after the follow-up turn starts; collect it with
        ``llm_wait_for_paper_agent``.
    """
    raise NotImplementedError("supply an LLM session adapter")


def llm_distil_entry(report: WorkerReport) -> EntryNarrative:
    """Judge concise leaderboard prose for an admitted result.

    Prompt:
        Distil, do not copy, the report into an approach summary and a causal
        mechanism naming the bottleneck attacked. State whether the artifact
        built on the supplied published prior art.

    Returns:
        EntryNarrative with non-empty summary/mechanism and provenance.
    """
    raise NotImplementedError("supply an LLM adapter for entry narration")


# ---------------------------------------------------------------------------
# Mechanical controller
# ---------------------------------------------------------------------------


T = TypeVar("T")


def retry(call: Callable[[], T], attempts: int) -> T:
    """Fixed retry count; no LLM decides whether to retry."""
    if attempts < 1:
        raise ValueError("attempts must be positive")
    last: BaseException | None = None
    for attempt in range(attempts):
        try:
            return call()
        except (alphaxiv.AlphaXivError, TimeoutError, OSError) as exc:
            last = exc
            if attempt + 1 < attempts:
                time.sleep(0.25 * (2**attempt))
    assert last is not None
    raise last


def corpus_tool(name: str, **arguments: Any) -> Any:
    """Call the same in-process functions exposed by the PAN MCP server."""
    function, _schema = corpus_tools.TOOLS[name]
    return function(**arguments)


def task_terms(task: TaskSpec) -> set[str]:
    """The task's own nouns plus the literature's, when the task declares them."""
    declared = " ".join(getattr(task, "search_terms", ()) or ())
    return alphaxiv.problem_terms(task.description) | alphaxiv._terms(declared)


def on_topic(candidates: list[PaperCandidate], task: TaskSpec) -> list[PaperCandidate]:
    """Drop candidates that cannot be about this problem.

    Two gates, both earned by an audit of 85 selections: a paper sharing none of
    the task's distinctive nouns matched on "gpu" and "performance" alone, and a
    discovery-framework paper describes a searcher rather than a mechanism.
    Relaxed whenever they would empty the list — a thin pool beats no pool, and
    the model still adjudicates what it is given.
    """
    nouns = task_terms(task)

    def keep(candidate: PaperCandidate) -> bool:
        text = f"{candidate.title} {candidate.abstract}"
        card = alphaxiv.PaperCard(
            paper_id=candidate.paper_id, title=candidate.title,
            abstract=candidate.abstract, topics=(), published=None, votes=None,
            visits=None, github_stars=None)
        return bool(nouns & alphaxiv._terms(text)) and not alphaxiv.is_search_framework(card)

    kept = [c for c in candidates if keep(c)]
    # Order by how much of the problem each paper actually mentions, so the
    # model reads the most on-topic abstracts first. Retrieval is unstable run
    # to run — the topic feeds are ranked by recent popularity, so the same task
    # drew 130 candidates one minute and 113 the next, with the good sorting
    # papers present only in the first — and ranking is what keeps a thin pool
    # from putting an unrelated paper at the top of the list.
    kept.sort(key=lambda c: -len(nouns & alphaxiv._terms(f"{c.title} {c.abstract}")))
    return kept or candidates


# Where a task's resolved candidate pool is kept. Keyed by task name, so every
# arm of an ablation and every resumed segment reads the same literature.
POOL_CACHE = PAPER / "pools"

# The no-paper arm. Same controller, same budget, same tools, but no agent is
# given a paper to implement: the head-to-head comparison cannot on its own
# separate what the literature contributes from the rest of the architecture.
NO_PAPERS = bool(os.environ.get("PAN_NO_PAPERS"))

# Ablations of the controller. No persistence: every work turn after an agent's
# first starts a fresh session on the same paper, given only the retask brief
# (its attempt history, the bar, where its best program is saved). Uniform:
# turns go round-robin over the opening agents, with no retirement, reserve or
# newcomer — the adaptive allocation removed.
NO_PERSIST = bool(os.environ.get("PAN_NO_PERSIST"))
UNIFORM = bool(os.environ.get("PAN_UNIFORM"))
# Strict one-agent arm: with one opening paper the reserve is empty, so the
# plateau refill is the only way a second agent joins. It did in 18 of 27
# "one agent" runs, so that arm measured fewer agents, not one.
NO_REFILL = bool(os.environ.get("PAN_NO_REFILL"))

# Scholar records for this process, keyed by paper id. A cached pool stores only
# title and abstract, so an agent reading a paper needs the record that carried
# its arXiv id and PDF link — without this, a resumed run can retrieve a paper
# it can no longer read.
RETRIEVED_SCHOLAR: dict[str, Any] = {}

# What the manager had already seen, per run directory. It reasons over the
# whole ledger, so an unchanged ledger yields an unchanged proposal.
MANAGER_SEEN: dict[str, tuple[int, int]] = {}


def pool_path(task_name: str) -> Path:
    return POOL_CACHE / f"{task_name}.json"


def load_pool(task_name: str) -> tuple[list[str], dict[str, Any], list[PaperCandidate]] | None:
    """The pool this task resolved last time, if it was ever resolved.

    alphaXiv's topic feeds rank by recent popularity, so the pool drifts between
    calls minutes apart: four probes of the same six AutoLab tasks drew pools of
    90-188 candidates with different contents, and the canonical sorting-network
    papers appeared in one probe and were gone from the next three. That makes
    paper selection irreproducible — two identical runs get different
    literature, and a relay/no-relay ablation is not a controlled comparison.
    Resolve once, reuse thereafter.
    """
    path = pool_path(task_name)
    if not path.is_file():
        return None
    saved = json.loads(path.read_text())
    for paper_id, record in (saved.get("scholar") or {}).items():
        RETRIEVED_SCHOLAR.setdefault(paper_id, scholar.from_record(record))
    return (saved["topics"], saved["found"],
            [PaperCandidate(**c) for c in saved["candidates"]])


def save_pool(task_name: str, topics: list[str], found: dict[str, Any],
              candidates: list[PaperCandidate]) -> None:
    POOL_CACHE.mkdir(parents=True, exist_ok=True)
    pool_path(task_name).write_text(json.dumps({
        "task": task_name, "resolved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "topics": topics, "found": found,
        "candidates": [asdict(c) for c in candidates],
        # A PaperCandidate holds only title and abstract. Without the record
        # that carried the arXiv id and PDF link, a run reading a cached pool
        # hands an agent a paper it is then told does not exist.
        "scholar": {pid: asdict(paper)
                    for pid, paper in RETRIEVED_SCHOLAR.items()},
    }, indent=2) + "\n")


def abstract_only(paper_id: str) -> bool:
    paper = RETRIEVED_SCHOLAR.get(paper_id)
    return paper is not None and paper.full_text is False


def resolve_full_text(candidates: Sequence[PaperCandidate]) -> bool:
    """Record whether each retrieved paper can be read past its abstract.

    Once per pool, so selection and routing know it up front instead of an agent
    discovering it on its first read. Returns whether anything was resolved, so
    a cached pool written before this existed is saved with the answer.
    """
    changed = False
    for candidate in candidates:
        paper = RETRIEVED_SCHOLAR.get(candidate.paper_id)
        if paper is not None and paper.full_text is None:
            _, how = scholar.fetch_pages(paper)
            RETRIEVED_SCHOLAR[candidate.paper_id] = replace(
                paper, full_text=not how.startswith("ABSTRACT ONLY"))
            changed = True
    return changed


def gather_candidates(config: Config, task: TaskSpec) -> tuple[list[str], dict[str, Any], list[PaperCandidate]]:
    if config.reuse_pool:
        cached = load_pool(task.name)
        if cached is not None:
            if resolve_full_text(cached[2]):
                save_pool(task.name, *cached)
            return cached

    mapper = retry(
        lambda: corpus_tool("pan_closest_topics", text=task.description,
                            queries=task.search_terms),
        config.corpus_attempts,
    )
    topic_judgement = llm_choose_additional_topics(task.description, mapper["topics"])
    topics = list(dict.fromkeys([*mapper["topics"], *topic_judgement.added_topics]))

    found = retry(
        lambda: corpus_tool(
            "pan_find_papers",
            task_description=task.description,
            topics=topics,
            n=12,
            # A task that declares the literature's vocabulary overrides the
            # words derived from its own statement.
            keywords=" ".join(task.search_terms),
        ),
        config.corpus_attempts,
    )
    # The gates in `select_papers` rank the topic shortlist, but the model
    # chooses from shortlist + keyword hits combined — and a probe of the
    # AutoLab tasks showed it picking papers matching *none* of the problem's
    # nouns from that combined list. Apply the same two gates here, where the
    # choice is actually made, relaxing only if they would leave nothing.
    candidates: dict[str, PaperCandidate] = {}
    for source in ("shortlist", "keyword_matches"):
        for item in found[source]:
            candidates[item["paper_id"]] = PaperCandidate(
                paper_id=item["paper_id"],
                title=item["title"],
                abstract=item.get("abstract", ""),
                source=source,
            )

    # arXiv-indexed retrieval misses work that predates it or never went there.
    # Measured: alphaXiv returns ~10 results per maths topic where OpenAlex
    # returns thousands, and for Erdos 307 it found nothing about Egyptian
    # fractions while OpenAlex returns "Dense Egyptian fractions" directly.
    if config.scholar_fallback:
        # One query per declared phrase, not all of them concatenated: OpenAlex
        # runs a full-text search, and a 178-character run-on of every phrase
        # matched nothing at all while each phrase alone returns the literature.
        # Headings first: they name the subject the way a paper title would.
        # The noun query is a run-on of eight problem words, and OpenAlex runs a
        # full-text search on it — for `autolab_huffman` that returned Lane
        # Compression and *Robot Consciousness*, while the task's own heading
        # returns the canonical Huffman decoder literature. Tasks whose headings
        # are all generic ("Problem", "Scoring") fall through unchanged.
        queries = (list(task.search_terms)
                   or corpus_tools.heading_queries(task.description)
                   or [corpus_tools._keywords_from(task.description)])
        per_query = max(2, config.scholar_limit // len(queries))
        for query in queries:
            for paper in scholar.search(query, limit=per_query):
                candidates.setdefault(paper.paper_id, PaperCandidate(
                    paper_id=paper.paper_id, title=paper.title,
                    abstract=paper.abstract, source="scholar"))
                RETRIEVED_SCHOLAR[paper.paper_id] = paper

    resolved = on_topic(list(candidates.values()), task)
    resolve_full_text(resolved)
    # Always write: `reuse_pool` says whether to *read* the cache, so a
    # deliberate refresh re-queries the corpus and then becomes the new
    # reference pool. Skipping the write left --refresh-pool with no cache at
    # all, which is the opposite of what it is for.
    save_pool(task.name, topics, found, resolved)
    return topics, found, resolved


def _repair_typo(choice: PaperChoice, candidates: Sequence[PaperCandidate],
                 allowed: set) -> PaperChoice:
    """Recover an arXiv id the model mistyped but titled correctly.

    `autolab_fredkin` died on all three selection attempts asking for
    `1508.03254` when the pool held `1508.03273` — the same paper, the right
    title, two transposed digits. The id check is the anti-confabulation guard
    and must stay strict, so the repair demands that exactly one pool title
    matches: that is the same identity evidence the guard itself uses, and a
    genuinely invented paper matches nothing.

    Matching runs pool-title first because pooled titles are often truncated
    ("On the advantages of using relative phase Toffolis with an ... - arXiv"),
    and a truncated title's words are a subset of the real one, never the
    reverse.
    """
    if choice.paper_id in allowed or not choice.title.strip():
        return choice
    hits = [c for c in candidates if _titles_agree(c.title, choice.title)]
    if len(hits) != 1:
        return choice
    return replace(choice, paper_id=hits[0].paper_id)


def selection_path(task_name: str) -> Path:
    return POOL_CACHE / f"{task_name}.selection.json"


def load_selection(task_name: str, papers: int) -> tuple[PaperChoice, ...] | None:
    """The papers chosen for this task once, if they were chosen for this many agents."""
    path = selection_path(task_name)
    if not path.is_file():
        return None
    saved = json.loads(path.read_text())
    if saved["papers"] != papers:
        return None
    return tuple(PaperChoice(**c) for c in saved["choices"])


def select_team(task: TaskSpec, candidates: Sequence[PaperCandidate], papers: int,
                reserve_limit: int) -> tuple[PaperChoice, ...]:
    """Choose the agents' papers and the reserve, once per task, and keep the choice.

    Every run used to call the selector again, so two replicates of one version
    could hold different papers and each run paid for the call. The choice is now
    saved beside the pool and reused (`load_selection`); delete the file, or run
    `scripts/select_papers.py --reselect`, to choose again.

    Only papers that can be read past their abstract are offered: an agent given
    an abstract-only paper builds from the model's memory of it, not from the
    paper, which is not the system this project describes.
    """
    readable = [c for c in candidates if not abstract_only(c.paper_id)]
    # A malformed selection is the model's mistake, not the run's. One bad title
    # returned as a paper name killed a 5M-token slot outright, and a paper
    # chosen from outside the pool killed another.
    choices, last_error = (), None
    for attempt in range(3):
        try:
            choices = validate_selection(
                llm_select_papers(task.description, readable, papers), readable, papers)
            break
        except ValueError as exc:
            last_error = exc
            print(f"selection attempt {attempt + 1} rejected: {exc}")
    if not choices:
        raise ValueError(f"no valid selection: {last_error}")
    # Reserves are a separate, optional judgement from the same pool.
    rest = [c for c in readable if c.paper_id not in {x.paper_id for x in choices}]
    choices = tuple(choices) + tuple(validate_reserve(
        llm_select_papers(task.description, rest, reserve_limit, reserve=True),
        rest, choices, reserve_limit))
    selection_path(task.name).write_text(json.dumps({
        "papers": papers, "selected_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "choices": [asdict(c) for c in choices]}, indent=1))
    return choices


def drop_abstract_only(choices: Sequence[PaperChoice]) -> tuple[PaperChoice, ...]:
    """The choices whose text can be read past the abstract; reserves move up.

    `select_team` offers only papers the pool records as readable, but a saved
    choice can still arrive as an abstract: moved to a machine without the PDFs
    added by hand, five of the reported choices did. An agent given an abstract
    builds from the model's memory of the paper, not from the paper.
    """
    kept = []
    for choice in choices:
        try:
            unreadable = paper_text.text(choice.paper_id, RETRIEVED_SCHOLAR).abstract_only
        except Exception as exc:           # network edge: a paper that cannot be fetched
            print(f"dropped {choice.paper_id}: cannot fetch its text ({exc})")
            continue
        if unreadable:
            print(f"dropped {choice.paper_id}: abstract only — {choice.title[:60]}")
            paper = RETRIEVED_SCHOLAR.get(choice.paper_id)
            if paper is not None:          # so `refill_reserve` does not offer it again
                RETRIEVED_SCHOLAR[choice.paper_id] = replace(paper, full_text=False)
            continue
        kept.append(choice)
    return tuple(kept)


def _same_paper(a: str, b: str) -> bool:
    """Two titles for one paper, as alphaXiv and OpenAlex index it: the word sets
    overlap by 0.75 or more for the duplicates seen ("... in Relational
    Workloads" / "... in Relational Data Analytics Workloads") and by 0.33 or less
    for distinct papers on one subject."""
    words = lambda t: set(re.findall(r"[a-z0-9]+", t.lower().replace("'s", "")))
    first, second = words(a), words(b)
    return bool(first | second) and len(first & second) / len(first | second) >= 0.7


def validate_reserve(selection: PaperSelection, candidates: Sequence[PaperCandidate],
                     chosen: Sequence[PaperChoice], limit: int) -> list[PaperChoice]:
    """The usable part of a reserve pick: pool members, not already chosen, one
    per lineage. Unlike agents, a bad reserve pick is dropped, never fatal.

    Not already chosen under another id either: a paper indexed by both alphaXiv
    and OpenAlex appears twice in a pool, and `adrs_llm_sql` and
    `autolab_resnet_bit_flip` each held a reserve that was an agent's own paper.
    `_same_paper`, not `_titles_agree`: the latter is lenient by design and took
    "Splay trees on trees" and "The Group Access Bounds for Binary Search Trees"
    for one paper."""
    pool = {c.paper_id for c in candidates}
    taken = {c.paper_id for c in chosen}
    titles = [c.title for c in chosen]
    lineages = {c.lineage for c in chosen}
    kept: list[PaperChoice] = []
    for c in selection.selected:
        if (c.paper_id in pool and c.paper_id not in taken and c.lineage not in lineages
                and not any(_same_paper(c.title, t) for t in titles)):
            kept.append(c)
            titles.append(c.title)
            taken.add(c.paper_id)
            lineages.add(c.lineage)
    return kept[:limit]


def validate_selection(selection: PaperSelection, candidates: Sequence[PaperCandidate], count: int) -> tuple[PaperChoice, ...]:
    allowed = {candidate.paper_id for candidate in candidates}
    selected = tuple(_repair_typo(choice, candidates, allowed)
                     for choice in selection.selected)
    if len(selected) != count:
        raise ValueError(f"LLM selected {len(selected)} papers; required {count}")
    if len({choice.paper_id for choice in selected}) != count:
        raise ValueError("duplicate selected paper id")
    outside = [choice.paper_id for choice in selected if choice.paper_id not in allowed]
    if outside:
        raise ValueError(
            f"selection contains a paper outside the retrieved pool: {outside}")
    lineages = [choice.lineage.strip().casefold() for choice in selected]
    if any(not lineage for lineage in lineages) or len(set(lineages)) != count:
        raise ValueError("selected papers must have distinct, explicit lineages")

    by_id = {candidate.paper_id: candidate for candidate in candidates}
    confirmed: list[PaperChoice] = []
    for choice in selected:
        if scholar.is_scholar_id(choice.paper_id):
            # A non-arXiv paper cannot be resolved against alphaXiv at all, so
            # identity is checked against the retrieved record instead — same
            # question ("did the model swap in a different paper?"), asked of
            # the source the candidate actually came from.
            retrieved = by_id[choice.paper_id]
            if not _titles_agree(choice.title, retrieved.title):
                raise ValueError(
                    f"paper identity mismatch for {choice.paper_id}: "
                    f"selected {choice.title!r}, retrieved {retrieved.title!r}")
            confirmed.append(choice)
            continue
        paper = retry(lambda p=choice.paper_id: alphaxiv.get_paper(p), 3)
        # Tolerant comparison, not exact: alphaXiv titles carry LaTeX
        # line-break artifacts ("Versal AI Engine for  Multi-scalar", "packing
        # problems in discrete  geometry"), and an exact match rejected a
        # correctly-identified paper over one double space. The check that
        # matters is that the model did not silently swap in a different paper,
        # which `_titles_agree` catches while ignoring formatting.
        if not _titles_agree(choice.title, paper.title):
            # alphaXiv's fast-search index sometimes returns a real paper id
            # carrying a web-snippet title (2608.24153 arrived titled "x86-64
            # ISA-L reaches 8.5\\by and produces about 9% more output."). The
            # model then copies the corrupt title it was shown and fails a check
            # aimed at a swap it did not make, deterministically, on every
            # retry. Agreeing with the pool record is proof of exactly that, so
            # take the authoritative title and carry on.
            if not _titles_agree(choice.title, by_id[choice.paper_id].title):
                raise ValueError(
                    f"paper identity mismatch for {choice.paper_id}: "
                    f"selected {choice.title!r}, API returned {paper.title!r}"
                )
            choice = replace(choice, title=paper.title)
        confirmed.append(choice)
    return tuple(confirmed)


def read_board(path: Path) -> dict[str, Any]:
    board = json.loads(path.read_text())
    if not isinstance(board.get("entries"), list) or not isinstance(board.get("failures"), list):
        raise ValueError("invalid leaderboard shape")
    return board


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    """Single-writer, replace-on-success leaderboard update."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(value, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def append_decision(workdir: Path, message: str) -> None:
    """Append one controller decision; the controller is the sole writer."""
    with (workdir / "decisions.md").open("a") as handle:
        handle.write(message.rstrip() + "\n")


def best_entry(board: dict[str, Any], higher_is_better: bool) -> dict | None:
    """The leading entry itself, not just its score — crossover needs the file."""
    scored = [e for e in board["entries"] if e.get("artifact_path")]
    if not scored:
        return None
    return (max if higher_is_better else min)(scored, key=lambda e: float(e["score"]))


def current_best(board: dict[str, Any], higher_is_better: bool) -> float:
    scores = [float(entry["score"]) for entry in board["entries"]]
    if not scores:
        raise ValueError("seeded run requires at least one public entry")
    return max(scores) if higher_is_better else min(scores)


def raw_improvement(score: float, best: float, task: TaskSpec) -> float:
    """How far ``score`` beats ``best``, in the task's own direction."""
    return score - best if task.higher_is_better else best - score


def admission_threshold(best: float, task: TaskSpec) -> float:
    """How much a result must beat the bar by to earn an entry: the task's own
    fixed gate, and nothing else.

    It used to add `noise_ratio × best`, so a timed task demanded a 2% gain.
    On `autolab_sha256` and `autolab_bvh` that admitted 0 of 43 real gains under
    2% while the median re-score gap across 55 confirmation pairs is 0.08%. There is no
    re-score either: a figure that jumps unreasonably is audited after the run
    `noise_ratio` informs routing only (`AgentProgress.noise_floor`).
    """
    return task.delta_threshold


def strictly_reaches(bar: float, ceiling: float, task: TaskSpec) -> bool:
    return bar >= ceiling if task.higher_is_better else bar <= ceiling


def strictly_passes_delta(score: float, best: float, task: TaskSpec) -> bool:
    """Reproduce the run's interpretation of 'beat': equality never admits."""
    return raw_improvement(score, best, task) > admission_threshold(best, task)


def is_progress(score: float, best: float, task: TaskSpec) -> bool:
    """Did this beat the bar at all, δ aside?

    Admission and progress are different questions and were answered by the same
    threshold. On AutoLab (δ=0.02 of a 0-1 reward) an agent climbed
    0.142 -> 0.151 -> 0.162 -> 0.164 -> 0.173 -> 0.175, a 23% gain; every step
    was under δ, so every step counted as "no improvement", the patience counter
    ran to its limit, and the run stopped on an agent that was plainly working.
    The run's best score never reached its own leaderboard.
    """
    return raw_improvement(score, best, task) > 0.0


def validate_report(report: WorkerReport, task: TaskSpec, workdir: Path | None = None) -> None:
    # A score the harness did not watch an evaluator produce is the model's
    # claim about its own work, and twice now that claim has been a raw metric
    # rather than a reward: `autolab_sorting` admitted 60.0 and then 63.0 — the
    # comparator counts — on a task whose maximum is 1.0, and each stood as an
    # unbeatable bar that rejected every genuine 1.0 the other agents measured.
    # Recorded as a failure, so the run continues and the evidence is kept.
    if not report.harness_observed:
        raise ValueError(
            f"{report.resolved_paper_id}: measured_score "
            f"{report.measured_score} was reported by the model, not observed "
            "by the harness; no evaluator output backs it")
    # `min_runs` is a floor, not an exact count. Requiring equality rejected an
    # agent for reporting *more* than asked: on a deterministic task (min_runs=1)
    # every agent that tried four candidates and listed all four scores was
    # thrown away, losing three otherwise-valid runs.
    if len(report.run_scores) < task.min_runs:
        raise ValueError(
            f"{report.resolved_paper_id}: needs at least {task.min_runs} "
            f"measurement(s), got {len(report.run_scores)}"
        )
    scores = [float(x) for x in report.run_scores]
    if task.min_runs > 1:
        # Repeated measurement of one artifact under noise: the median is the
        # defence against a contention spike (§3.3).
        median = sorted(scores)[len(scores) // 2]
        if float(report.measured_score) != median:
            raise ValueError("measured_score is not the median run score")
    elif float(report.measured_score) not in scores:
        # Deterministic evaluator: run_scores are distinct candidates, so a
        # median across them is meaningless. What must hold is that the score
        # claimed belongs to a candidate actually measured.
        raise ValueError(
            f"measured_score {report.measured_score} is not among the reported "
            f"run_scores {scores}"
        )
    # Agents name their candidate file relative to their working directory —
    # which is the natural thing to report, and what they were told the file is
    # called. Resolving it against this process's CWD instead lost a valid
    # result to "artifact does not exist".
    artifact = Path(report.artifact_path)
    if not artifact.is_absolute() and workdir is not None:
        artifact = workdir / artifact
    if not artifact.is_file():
        raise ValueError(
            f"artifact does not exist: {report.artifact_path!r} "
            f"(looked in {artifact.parent})"
        )
    # Shape is task knowledge, not controller knowledge.
    if task.check_artifact is not None:
        task.check_artifact(artifact)


def snapshot_artifact(workdir: Path, report: WorkerReport, entry_id: str) -> str:
    """Freeze the artifact a score was measured on, under the entry's own name.

    An agent edits its candidate file in place across rounds, so by the end the
    file holds only its latest attempt — which may be worse than its best. A run
    recorded 2.3584, 2.3452 and 2.2189 against the *same path*, and re-scoring
    that path afterwards returned 2.2189: the top two entries were unverifiable
    and the best work had been overwritten by a regression.

    Copying on admission makes every leaderboard number reproducible, which is
    the minimum for a result anyone is asked to believe.
    """
    source = Path(report.measured_artifact or report.artifact_path)
    if not source.is_absolute():
        source = workdir / source
    if not source.is_file():
        return report.artifact_path
    frozen = workdir / "artifacts" / f"{entry_id}{source.suffix}"
    frozen.parent.mkdir(exist_ok=True)
    frozen.write_bytes(source.read_bytes())
    return str(frozen)


def register_report(board_path: Path, report: WorkerReport,
                    task: TaskSpec) -> tuple[bool, bool]:
    """Validate and immediately admit or fail one measured result.

    Returns ``(admitted, progressed)``: whether it earned a leaderboard entry,
    and whether it beat the bar at all. The router needs the second, not the
    first — see :func:`is_progress`.
    """
    validate_report(report, task, workdir=board_path.parent)
    board = read_board(board_path)  # re-read immediately before every write
    best = current_best(board, task.higher_is_better)
    admitted = strictly_passes_delta(report.measured_score, best, task)
    progressed = is_progress(report.measured_score, best, task)
    if admitted:
        narrative = llm_distil_entry(report)
        if not narrative.approach_summary.strip() or not narrative.mechanism.strip():
            raise ValueError("admitted entry narrative is incomplete")
        entry_number = 1 + sum(
            not str(entry.get("entry_id", "")).startswith("public-")
            for entry in board["entries"]
        )
        board["entries"].append(
            {
                "entry_id": f"run-{entry_number}",
                "score": report.measured_score,
                "run_scores": list(report.run_scores),
                "approach_summary": narrative.approach_summary,
                "mechanism": narrative.mechanism,
                "built_on_published_prior_art": narrative.built_on_prior_art,
                # Credit the paper this agent owns, not the id it reported.
                # `assigned_paper_id` is restored by the harness from its own
                # spawn record, so it cannot drift; `resolved_paper_id` comes
                # from the model and was observed naming a *different live
                # agent's* paper, mis-crediting the run's best result.
                "contributing_papers": [
                    {"paper_id": report.assigned_paper_id, "title": report.paper_title}
                ],
                "identity_confirmed": report.identity_confirmed,
                "reported_paper_id": report.resolved_paper_id,
                "provenance": report.provenance,
                "parent_entries": [],
                "artifact_path": snapshot_artifact(
                    board_path.parent, report, f"run-{entry_number}"),
            }
        )
        board["entries"].sort(
            key=lambda entry: float(entry["score"]), reverse=task.higher_is_better
        )
    else:
        board["failures"].append(
            {
                "paper_id": report.resolved_paper_id,
                "reason": (
                    f"Measured score {report.measured_score} beat the current "
                    f"public/run best {best} by "
                    f"{raw_improvement(report.measured_score, best, task):.6g}, "
                    f"under the {admission_threshold(best, task):g} admission "
                    "threshold."
                    if progressed else
                    f"Measured score {report.measured_score} did not beat the "
                    f"current public/run best {best}."
                ),
                "progressed": progressed,
                "notes": report.finding or "",
                "score": report.measured_score,
                "parent_entries": [],
                # Failures keep the reported path as-is: only an admitted entry
                # earns a frozen copy, and `entry_number` does not exist here.
                "artifact_path": report.artifact_path,
            }
        )
    atomic_write_json(board_path, board)
    return admitted, progressed


def discuss(
    handles: dict[str, AgentHandle],
    first: str,
    second: str,
    topic: str,
    *,
    exchanges: int = 2,
    reports: Sequence[WorkerReport] = (),
    workdir: Path | None = None,
) -> Discussion:
    """Run a bounded two-agent discussion, relayed turn by turn through here.

    The platform has no agent-to-agent channel — ``spawn_agent``, ``send_input``,
    ``wait`` and ``close_agent`` are all it offers (§11.9) — so every hop passes
    through this function. That was previously a limitation to apologise for;
    with the loop in code it becomes an advantage, because the relay is now a
    fixed procedure instead of the manager's discretion. An earlier agent-driven
    run relayed nothing after its first result and then relayed to only one of
    two live agents, losing the better mechanism entirely.

    Each hop forwards the other agent's **verbatim** words. Summarising them
    would put a third model between the two participants and is the thing this
    is meant to replace.

    ``exchanges`` bounds the cost: every hop resends the receiving agent's whole
    context (~35k tokens observed), and a discussion runs ``exchanges * 2 + 1``
    hops, so the default costs roughly 105k. It is a fixed, predictable price
    rather than however many turns a manager felt like taking.

    The hop count is **odd** so the closing hypothesis belongs to ``first``, the
    agent that then implements it. At two hops ``second`` closed and ``first``
    built a plan it had never responded to, while ``second`` wrote that plan
    without having seen ``first``'s code.

    **Nothing here reaches the leaderboard** (§1: persuasion proposes,
    measurement disposes). The return value is a transcript whose last turn is a
    hypothesis; admitting anything still requires a measured result through
    ``register_report``.
    """
    if first == second:
        raise ValueError("a discussion needs two distinct agents")
    for paper_id in (first, second):
        if paper_id not in handles:
            raise KeyError(f"no live agent for {paper_id}")
    if exchanges < 1:
        raise ValueError("exchanges must be at least 1")

    evidence = "\n".join(report_summary(r) for r in reports)

    # The other side's actual code, not a description of it — for *both* agents.
    # Only the opening carried it before, so the agent that wrote the closing
    # hypothesis was the one that had never seen the code it was composing with.
    # Sent once per agent, on that agent's first turn: a hop already resends the
    # receiving agent's whole context, so the source stays in it after that.
    sources: dict[str, tuple[float, str]] = {}
    for paper_id in (first, second):
        mine = [r for r in reports if r.assigned_paper_id == paper_id]
        if mine:
            best = max(mine, key=lambda r: r.measured_score)
            source = artifact_source(best, workdir)
            if source:
                sources[paper_id] = (best.measured_score, source)

    def counterpart_for(listener: str) -> str:
        other = second if listener == first else first
        if other not in sources:
            return ""
        score, source = sources[other]
        return (f"\n\nThe agent for paper {other}'s measured artifact (scored "
                f"{score}), in full:\n```\n{source}\n```")

    opening = (
        f"Discussion with the agent for paper {second}. Topic: {topic}\n"
        f"{('Measured so far:' + chr(10) + evidence) if evidence else ''}"
        f"{counterpart_for(first)}\n"
        + ("State concretely what your approach contributes here, and what "
           if NO_PAPERS else
           "State concretely what your paper's mechanism contributes here, and what ")
        + "you would need from the other approach. Be specific and brief."
    )

    # Odd, so the last word belongs to `first` — the agent that implements the
    # hypothesis (see `execute_rounds`). With an even count `second` closed and
    # `first` built a plan it had never responded to.
    hops = exchanges * 2 + 1
    turns: list[DiscussionTurn] = []
    briefed = {first}
    speaker = first
    message = opening
    for hop in range(hops):
        reply = llm_ask_agent(handles[speaker], message)
        turns.append(DiscussionTurn(speaker_paper_id=speaker, text=reply))
        speaker = second if speaker == first else first
        # The instruction has to describe the hop being *sent*, not the one just
        # received: asking for a closing hypothesis after the final reply would
        # compose a message nobody is ever shown.
        next_is_final = hop + 1 == hops - 1
        closing = (
            "\nThis is the final turn: end with ONE concrete, testable change to "
            "try, stated so it could be implemented directly. You are the agent "
            "who will implement it."
            if next_is_final else
            "\nRespond to this specifically: say where you agree, where you do "
            "not, and what you would try."
        )
        code = "" if speaker in briefed else counterpart_for(speaker)
        briefed.add(speaker)
        message = (f"The agent for paper {turns[-1].speaker_paper_id} says, "
                   f"verbatim:\n\n{reply}{code}\n{closing}")

    return Discussion(topic=topic, participants=(first, second), turns=tuple(turns))


def record_discussion(workdir: Path, discussion: Discussion) -> Path:
    """Persist a transcript. §11.7 wants the reasoning behind a decision kept,
    and a discussion that produced a hypothesis is exactly that.

    Numbered, because a pair may discuss more than once: keyed on the pair
    alone, 29 of the 100 discussions in the 2026-09-11 replicate overwrote an
    earlier transcript (`ada_signal` held 5 files for 10 discussions), which is
    the record §11.7 asks for and the evidence any change to `discuss` needs.
    """
    stem = f"discussion_{discussion.participants[0]}_{discussion.participants[1]}"
    stem = stem.replace("/", "_")
    nth = 1
    while (workdir / f"{stem}_{nth}.md").exists():
        nth += 1
    path = workdir / f"{stem}_{nth}.md"
    path.write_text(
        f"# Discussion: {discussion.participants[0]} <-> {discussion.participants[1]}\n\n"
        f"**Topic:** {discussion.topic}\n\n{discussion.transcript()}\n"
    )
    append_decision(
        workdir,
        f"- Discussion between `{discussion.participants[0]}` and "
        f"`{discussion.participants[1]}` on {discussion.topic}; transcript in "
        f"`{path.name}`. Hypothesis to test: {discussion.hypothesis[:200]}",
    )
    return path


def report_summary(report: WorkerReport) -> str:
    """What an attempt scored, how, and what it ruled out.

    The finding was being dropped, so a discussion saw only scores and
    mechanisms — never the dead ends. Two agents at a plateau would then
    re-propose something one of them had already measured and discarded, which
    is the cheapest way for a discussion to produce a confident hypothesis that
    cannot work.
    """
    finding = (report.finding or "").strip()
    return (
        f"{report.resolved_paper_id}: score={report.measured_score}; "
        f"mechanism={report.mechanism_argument}"
        + (f"; already ruled out: {finding[:300]}" if finding else "")
    )


@dataclass
class AgentProgress:
    """What one agent has produced and what it cost — the routing evidence."""

    paper_id: str
    best_score: float
    tokens: int = 0
    turns: int = 0
    signal: float = 0.0          # EMA of recent utility
    last_local_gain: float = 0.0
    # Scores this agent has already reported. Six of eight failures in one run
    # were the same artifact resubmitted at the identical score; each one cost an
    # evaluation and told us nothing.
    seen_scores: list = field(default_factory=list)
    repeats: int = 0
    # Consecutive measured reports without a gain over this agent's own best.
    stall_streak: int = 0

    # An agent needs this many measurements before a stall verdict means
    # anything. CostAda calls the first selection a "bootstrap visit" for the
    # same reason: a first result has no previous best to improve on, so its
    # local gain is necessarily zero and reads as a plateau.
    BOOTSTRAP_TURNS = 2
    # A relative gain this small is not progress worth another exploit turn.
    # ada_signal admitted 14 entries whose consecutive artifacts were 96-100%
    # identical, moving the 5th decimal; each admission reset the patience
    # counter and kept the router on retask, so the escalation branches were
    # never reached at all. Compared against `last_local_gain`, which is already
    # scale-free, so one value works across rewards and packing sums alike.
    noise_floor: float = 0.0

    @property
    def stalled(self) -> bool:
        """No improvement on its own previous best last time it was asked.

        Written as ``not (gain > 0)`` rather than ``gain <= 0`` so a NaN counts
        as stalled — a single NaN once made every agent look like it was climbing
        forever. But the opposite error is just as costly: judging an agent on
        its *first* measurement declared both agents plateaued in round one,
        sent the run straight to `discuss`, and stopped it with 7 of 10
        evaluations unspent.
        """
        if self.turns < self.BOOTSTRAP_TURNS:
            return False
        return not (self.last_local_gain > self.noise_floor)


def best_against(reserve: Sequence[PaperChoice], bottleneck: str) -> PaperChoice:
    """The reserve paper whose stated contribution best matches the bottleneck.

    Word overlap, not a model call: the routing layer stays deterministic, and
    the reserve is small enough that a cheap signal beats none. `reason` is the
    selector's own sentence about why the paper can contribute to the task.
    """
    wanted = {w for w in re.findall(r"[a-z]{4,}", bottleneck.lower())}
    if not wanted:
        return reserve[0]

    def overlap(choice: PaperChoice) -> tuple[int, int]:
        text = f"{choice.title} {choice.reason}".lower()
        return (len(wanted & set(re.findall(r"[a-z]{4,}", text))), -len(text))

    return max(reserve, key=overlap)


RETIREMENT_PROMPT = (
    "You are being retired from this run so the budget can go to a new "
    + ("route. " if NO_PAPERS else "paper. ")
    + "Write a handover for the agents that continue, in their terms, not yours:\n"
    + ("1. The mechanism you worked on and whether it turned out to apply here.\n"
       if NO_PAPERS else
       "1. Your paper's mechanism and whether it turned out to apply here.\n")
    + "2. Every approach you measured, with its score.\n"
      "3. What you ruled out and why — say it plainly so nobody repeats it.\n"
      "4. Anything in your artifact worth keeping, and where it is.\n"
      "Be concrete. This is the only trace of your work that survives."
)


def admitted_bests(board: Mapping[str, Any], task: TaskSpec) -> dict[str, float]:
    """Each agent's best *admitted* score, keyed by the paper it holds.

    Used only to find the run's leader (`run_leaders`), who is never retired or
    swapped out. On v6 `autolab_bvh` a long-plateau swap retired the leader,
    because nothing protected it and another agent's own report was higher.
    """
    best: dict[str, float] = {}
    for entry in board.get("entries", []):
        paper_id = entry.get("reported_paper_id")
        if entry.get("entry_id") == "baseline" or not paper_id:
            continue
        score = float(entry["score"])
        if paper_id not in best or raw_improvement(score, best[paper_id], task) > 0:
            best[paper_id] = score
    return best


def run_leaders(admitted: Mapping[str, float], task: TaskSpec) -> set[str]:
    """The agents whose admitted score is the run's best — never retired or swapped out."""
    if not admitted:
        return set()
    top = (max if task.higher_is_better else min)(admitted.values())
    return {paper_id for paper_id, score in admitted.items() if score == top}


def retirement_candidate(
    progress: dict[str, AgentProgress], bar: float, task: TaskSpec, *,
    min_turns: int, admitted: Mapping[str, float],
) -> str:
    """The live agent worth closing, or "" if none is.

    Producing nothing still costs a share of the budget: one agent returned a
    single entry in 167 turns, another burned 5.4M tokens for nothing, and on the
    §0 run 12 agents with 3+ reports and at most one admission received 38 more.

    The agent holding the run's best is never a candidate. Everyone else is
    judged on their best *valid measured* score: a report the admission gate
    turned down is still a real measurement. Two earlier versions got this wrong.
    Comparing each agent's own best with the bar through `is_progress`, which
    demands strictly beating it, retired the agent that *set* the bar on
    `adrs_cloudcast`, in both v6 replicates. Ranking on admitted scores alone
    then treated every agent without an admission as equal, and on v7
    `autolab_sha256` a swap retired an agent measuring 0.4291 — 0.03% off the
    best — while one at 0.32 stayed.
    """
    if len(progress) < 2:
        return ""                      # never leave the run with no agents
    leaders = run_leaders(admitted, task)
    losers = [
        a for a in progress.values()
        if a.turns >= min_turns and a.paper_id not in leaders
        and raw_improvement(a.best_score, bar, task) < 0
    ]
    if not losers:
        return ""
    return min(losers,
               key=lambda a: a.best_score if task.higher_is_better else -a.best_score,
               ).paper_id


def approach_families(mechanisms: Mapping[str, str], threshold: float) -> list[list[str]]:
    """Group agents by the idea they are using, not by wording.

    Single-link clustering on mechanism divergence. The registry exists so a
    monoculture is visible: when one family holds most of the agents, deepening
    it is the wrong move however well it is scoring, because the run has stopped
    being a portfolio.
    """
    families: list[list[str]] = []
    for paper_id, text in mechanisms.items():
        for family in families:
            if any(divergence(text, mechanisms[other]) < threshold for other in family):
                family.append(paper_id)
                break
        else:
            families.append([paper_id])
    return families


def crowded_family(mechanisms: Mapping[str, str], threshold: float) -> list[str]:
    """The dominant family, when one holds more than half of at least 3 agents."""
    if len(mechanisms) < 3:
        return []
    families = approach_families(mechanisms, threshold)
    largest = max(families, key=len)
    return largest if len(largest) * 2 > len(mechanisms) else []


def without_seed(source: str, seed: str) -> str:
    """What a candidate adds to the seed everyone started from.

    Every agent edits the same seed, so early candidates are 85-100% identical
    line for line. Read whole, that reads as one approach family: on
    `ada_signal` round 1 the router declared a monoculture and redirected work
    to the "outsider", which was its weakest agent.
    """
    if not seed or not source:
        return source
    common = set(seed.splitlines())
    kept = [line for line in source.splitlines() if line.strip() and line not in common]
    return "\n".join(kept) or source


def mechanism_texts(reports: "Sequence[WorkerReport]",
                    workdir: Path | None = None, seed: str = "") -> dict[str, str]:
    """What each agent is actually doing, for the diversity signals.

    The prose argument is what agents *say*; the artifact is what they did. On
    `autolab_levenshtein` two agents both implemented Myers bit-parallel DP and
    `divergence` scored their descriptions 0.974 — near-maximally different —
    because they had chosen different words for the same algorithm. A monoculture
    that reads as a portfolio defeats the point of the signal, so prefer the code
    and fall back to prose only where the artifact cannot be read.
    """
    seed_text = ""
    if seed and workdir is not None and (workdir / seed).is_file():
        seed_text = (workdir / seed).read_text(errors="replace")
    texts: dict[str, str] = {}
    for report in reports:
        source = artifact_source(report, workdir, limit=8000)
        texts[report.assigned_paper_id] = without_seed(source, seed_text) or report.mechanism_argument
    return texts


def divergence(first: str, second: str) -> float:
    """How little two mechanism descriptions share, in [0, 1].

    Pairs were taken in rank order, which pairs the two agents most likely to be
    doing the same thing. The point of a discussion is to cross mechanisms, so
    the pair worth paying for is the one with the least in common.
    """
    a = {w for w in re.findall(r"[a-z]{4,}", first.lower())}
    b = {w for w in re.findall(r"[a-z]{4,}", second.lower())}
    if not a or not b:
        return 1.0
    return 1.0 - len(a & b) / len(a | b)


def discussion_key(first: "AgentProgress", second: "AgentProgress",
                   task: TaskSpec) -> frozenset:
    """Identifies a conversation by its participants *and* what they knew.

    Two agents that spoke at round 3 have genuinely new material by round 20;
    keying on the pair alone forbade the second conversation and left a 2-agent
    run with a one-rung escalation ladder.

    "New material" is a **significantly** changed best score, not another turn
    and not any change at all. Keying on turn counts made every measurement
    re-open the same conversation: on autolab_sorting one pair discussed ten
    times in a row, rounds 4 to 12, each round measuring the identical
    0.4152012432 and then talking about it again — 3.7M tokens spent without the
    run ever reaching the spawn below. Keying on the raw score brought the same
    failure back in a quieter form: on autolab_bvh a best creeping 0.29827 ->
    0.29851 re-opened the same pair at rounds 5 and 6, and across the v2
    replicate 31 of 100 discussions were repeats of a pair already spoken,
    converting at 11% against 19% for a first conversation.

    So the score is bucketed by what this task calls a real move: its admission
    threshold, or the router's relative noise floor, whichever is larger. Both
    are needed — `adrs_txn` declares neither a delta nor a noise ratio, so the
    admission threshold alone is 0 and would quantise nothing.
    """
    def bucket(agent: "AgentProgress") -> float:
        step = max(admission_threshold(agent.best_score, task),
                   agent.noise_floor * abs(agent.best_score))
        return agent.best_score if step <= 0 else agent.best_score // step

    return frozenset(((first.paper_id, bucket(first)),
                      (second.paper_id, bucket(second))))


@dataclass(frozen=True)
class Action:
    """What the controller does next. Chosen by code, never by a model."""

    kind: str  # "discuss" | "retask" | "spawn" | "swap" | "stop"
    agents: tuple[str, ...] = ()
    reason: str = ""


# An outsider far behind the leader is not an alternative worth the budget: on
# v10-shared `autolab_adaptive_compression` the monoculture rule retasked an agent
# at 0.117 three times running, about half the run's evaluations, while the two
# leaders at 0.28-0.29 got nothing after round 1.
OUTSIDER_REACH = 0.7


def within_reach(agent: AgentProgress, leader: AgentProgress, task: TaskSpec) -> bool:
    a, b = agent.best_score, leader.best_score
    if b <= 0:
        return True
    return a >= OUTSIDER_REACH * b if task.higher_is_better else OUTSIDER_REACH * a <= b


def decide_next_action(
    *,
    progress: dict[str, AgentProgress],
    reserve: Sequence[PaperChoice],
    trials_since_improvement: int,
    patience: int,
    discussed: frozenset,
    task: TaskSpec,
    remaining_ratio: float = 1.0,
    total_budget: float = Config.total_budget,
    reference_cost: float = Config.reference_cost,
    discussion_exchanges: int = Config.discussion_exchanges,
    retask_streak: int = 0,
    last_retasked: str = "",
    max_retask_streak: int = Config.max_retask_streak,
    family_threshold: float = Config.family_threshold,
    maturity_turns: int = Config.maturity_turns,
    bottleneck: str = "",
    retire: str = "",
    mechanisms: Mapping[str, str] | None = None,
    max_active: int = 0,
    long_plateau: int = Config.long_plateau,
    reports_since_admission: int = 0,
    newcomer_due: str = "",
    abstract_only: frozenset = frozenset(),
    allow_discussion: bool = True,
    admitted: Mapping[str, float] | None = None,
) -> Action:
    """Pick the next move mechanically. No model is consulted.

    Three actions, in increasing cost:

    * **retask** — one agent turn. Exploits an agent's own trajectory.
    * **discuss** — ``2 x exchanges`` agent turns, each resending a full context.
      Can produce a hypothesis neither agent would reach alone, which is the only
      move that raises the ceiling rather than climbing toward it.
    * **spawn** — a fresh agent that must read its paper before contributing.

    Because discussion costs several times a retask, it is **not** the default:
    pairing every two agents that happen to have measured something spends the
    ceiling-raising move on agents that are still climbing perfectly well on
    their own. It is instead a *stall-breaker* — taken when the agents worth
    exploiting have stopped gaining, which is precisely when more of the same
    will not help. This mirrors CostAda's tactic intervention, triggered on local
    plateau rather than on schedule.

    Ranking uses cost-calibrated utility (:mod:`pan.orchestration.utility`), so an
    agent that gained a little cheaply can outrank one that gained slightly more
    for three times the tokens, and the cost term strengthens as budget runs out.
    """
    mechanisms = mechanisms or {}
    if not progress:
        return Action("stop", reason="no active agents remain")

    # Patience disqualifies *exploitation*, it does not end the run. It used to
    # be the first statement here, which meant the run stopped on exactly the
    # condition that makes the ceiling-raising moves worth taking: across six
    # 50-evaluation runs the router chose retask 38 times, stop twice, and
    # discuss or spawn never once. Escalation is the point of a plateau.
    exhausted = trials_since_improvement >= patience

    # Signal first, then the agent's actual best score. In round one every
    # signal is 0 (there is no history to compute one from), and ranking on that
    # alone broke the tie arbitrarily — a run retasked an agent sitting at 1.7500
    # while ignoring one at 2.2508. Score is the obvious fallback and costs
    # nothing once signals become informative.
    ranked = sorted(
        progress.values(),
        key=lambda a: (a.signal, a.best_score if task.higher_is_better else -a.best_score),
        reverse=True,
    )

    def retask_strongest(why: str, prefer: set | None = None) -> Action:
        ranked_now = ([a for a in ranked if a.paper_id in prefer] or ranked) if prefer else ranked
        pick = ranked_now[0]
        if pick.paper_id == last_retasked and retask_streak >= max_retask_streak:
            # The streak cap takes the router off one agent even when the
            # preferred set holds only that agent.
            rotate = ranked_now if len(ranked_now) > 1 else ranked
            pick = next((a for a in rotate if a.paper_id != last_retasked), pick)
        return Action("retask", (pick.paper_id,), f"{why} — retasking the strongest route")

    # 0. A long plateau. Discussion here converted 2 in 118 and a retask 2 in 15,
    #    against 52% for an agent's opening turn, so the only move worth paying
    #    for is a new paper. It replaces the weakest route — the team keeps its
    #    size — preferring an agent whose paper can only be read as an abstract
    #    when scores tie; with no reserve to draw on, the budget is kept.
    # Counted from the last *admission*, not from `trials_since_improvement`,
    # which also resets on a result that beats the bar under the admission
    # threshold. The 2026-09-13 run wired this to that counter and it never
    # fired: `autolab_bvh` went 9 reports without an admission, but three
    # below-threshold results kept resetting it. Measured on 95 decisions, the
    # admission count reached 5 on 19 of them; the progress count on 6.
    plateau = reports_since_admission >= long_plateau
    if plateau or (newcomer_due and reserve):
        why = (f"no admitted result in {reports_since_admission} consecutive "
               f"measured reports (long plateau {long_plateau})" if plateau else newcomer_due)
        if reserve and affordable_with_reserve(
            remaining_ratio, total_budget, 2 * reference_cost, reference_cost
        ):
            # Never the agent holding the run's best; everyone else ranked on
            # their best valid measured score — see `retirement_candidate`.
            leaders = run_leaders(admitted or {}, task)
            pool = ([a for a in progress.values() if a.paper_id not in leaders]
                    or list(progress.values()))

            def weakness(a):
                return a.best_score if task.higher_is_better else -a.best_score
            worst = min(weakness(a) for a in pool)
            pick = best_against(reserve, bottleneck) if bottleneck else reserve[0]
            if max_active and len(progress) < max_active:
                return Action("spawn", (pick.paper_id,),
                              f"{why}; adding {pick.paper_id} as an extra route "
                              f"({len(progress) + 1} of {max_active} agents)")
            leaving = retire or min(
                (a for a in pool if weakness(a) == worst),
                key=lambda a: a.paper_id not in abstract_only).paper_id
            return Action("swap", (leaving, pick.paper_id),
                          f"{why}; {leaving} is the weakest route — retiring it "
                          f"to fund {pick.paper_id}")
        # No paper left to bring in. Stopping here strands the rest of the
        # evaluation budget, and the reserve is small (2-3 papers on ADRS), so
        # most long plateaus would end the run. A retask is the cheapest move
        # left and converted 2 of 15 at this depth, where discussion converted
        # 2 of 118 — so keep working the strongest route, off the streaker.
        return retask_strongest(f"{why}; no reserve paper to swap in",
                                prefer=run_leaders(admitted or {}, task))

    # 1. Exploit: an agent still improving on its own best is the cheapest gain
    #    available, so keep it going before paying for anything else.
    # An agent resubmitting a score it has already reported is not climbing,
    # whatever its gain arithmetic says.
    mature = [a for a in ranked if a.turns >= maturity_turns]
    if allow_discussion and len(mature) >= 2 and not exhausted:
        # Two developed routes are worth crossing before either stalls: their
        # strengths and gaps are exposed, which is exactly what a stalled pair
        # lacks. Only for pairs that are still genuinely divergent — crossing
        # two agents doing the same thing buys nothing.
        # Both mechanisms must actually be known. `divergence` calls missing
        # text maximally divergent, which is right when choosing between pairs
        # but wrong as evidence: two agents we know nothing about are not known
        # to be taking different routes, and crossing them buys nothing.
        pairs = [(x, y) for i, x in enumerate(mature) for y in mature[i + 1:]
                 if discussion_key(x, y, task) not in discussed
                 and mechanisms.get(x.paper_id) and mechanisms.get(y.paper_id)]
        if pairs:
            first, second = max(pairs, key=lambda pair: divergence(
                mechanisms.get(pair[0].paper_id, ""),
                mechanisms.get(pair[1].paper_id, "")))
            # 0.93, not 0.6: `without_seed` moved this scale. Comparing whole
            # artifacts, the max-divergence pair had median 0.679 and cleared
            # 0.6 in 58% of runs; comparing only what a candidate adds to the
            # seed, the median is 0.951 and 0.6 fires in 97%. `ada_signal` went
            # from 2 discussions in 10 decisions to 10 in 17 and returned its
            # worst score on record. 0.93 restores the original 58% firing rate
            # over the 104 runs on disk.
            if divergence(mechanisms.get(first.paper_id, ""),
                          mechanisms.get(second.paper_id, "")) > 0.93:
                return Action("discuss", (first.paper_id, second.paper_id),
                              f"both routes are developed ({first.turns} and "
                              f"{second.turns} turns) and still divergent; "
                              "crossing them before either stalls")

    climbing = [a for a in ranked if not a.stalled and a.repeats == 0]
    streaked = (retask_streak >= max_retask_streak and climbing
                and climbing[0].paper_id == last_retasked)

    # A crowded approach family is a monoculture. Redirect out of it rather than
    # deepening it — on autolab_splay the mechanism spread fell to 0.118 before
    # a spawn broke it, and on signal_processing fourteen admitted entries were
    # 96-100% line-identical.
    crowded = crowded_family(mechanisms, family_threshold)
    if crowded and climbing:
        top = max(progress.values(), key=lambda a: a.best_score if task.higher_is_better
                  else -a.best_score)
        outsiders = [a for a in climbing
                     if a.paper_id not in crowded and within_reach(a, top, task)]
        if outsiders and not exhausted and not streaked:
            best = outsiders[0]
            return Action("retask", (best.paper_id,),
                          f"{len(crowded)} of {len(mechanisms)} agents share one "
                          f"approach family; working the outsider instead")
    if climbing and not exhausted and not streaked:
        best = climbing[0]
        return Action("retask", (best.paper_id,),
                      f"still improving (signal {best.signal:.3f}, "
                      f"last local gain {best.last_local_gain:.3g})")

    # 2. Everyone has plateaued. Now the expensive, ceiling-raising move is worth
    #    it — but only between agents that have each measured something, and only
    #    if we can still afford to act on whatever it produces.
    # Two developed routes are worth crossing before either stalls: their
    # strengths and gaps are exposed, which is exactly what a stalled pair lacks.
    why = ("no admitted improvement in %d consecutive measured reports "
           "(patience %d)" % (trials_since_improvement, patience) if exhausted
           else "%s has been retasked %d times running" % (last_retasked, retask_streak)
           if streaked else "all agents have plateaued")
    discussion_cost = 2 * discussion_exchanges * reference_cost
    if allow_discussion and affordable_with_reserve(remaining_ratio, total_budget,
                                                    discussion_cost, reference_cost):
        # Keyed by the evidence each side held when they last spoke, not by the
        # pair alone: with two active agents there is exactly one pair, so a
        # permanent key made discussion a once-per-run event even after twenty
        # rounds of new results.
        available = [(first, second)
                     for i, first in enumerate(ranked) for second in ranked[i + 1:]
                     if discussion_key(first, second, task) not in discussed]
        # The streak cap exists to take the router off one agent. A discussion
        # between the *other* two reset the streak and left it top-ranked, so it
        # took 7 of 10 decisions on `ada_signal` while the agent that reached
        # 0.810 in v1 never got a work turn. Keep it in the conversation.
        if streaked:
            with_streaker = [p for p in available
                             if last_retasked in (p[0].paper_id, p[1].paper_id)]
            available = with_streaker or available
        if available:
            first, second = max(available, key=lambda pair: divergence(
                mechanisms.get(pair[0].paper_id, ""),
                mechanisms.get(pair[1].paper_id, "")))
            return Action("discuss", (first.paper_id, second.paper_id),
                          f"{why}; testing whether these two mechanisms compose")

    # 3. Still stuck, and every pair has already compared notes: a new paper is
    #    the only remaining source of a new mechanism.
    # Retiring frees the budget that funds the newcomer, so it is offered as a
    # *swap*: the caller closes one agent and spawns one in the same move.
    if retire and reserve and affordable_with_reserve(
        remaining_ratio, total_budget, 2 * reference_cost, reference_cost
    ):
        pick = best_against(reserve, bottleneck) if bottleneck else reserve[0]
        return Action("swap", (retire, pick.paper_id),
                      f"{why}; {retire} has nothing of its own to show — "
                      f"retiring it to fund {pick.paper_id}")

    # A spawn adds an agent; below `max_active` it fills a vacancy, at it the
    # team would grow, so only a swap (which keeps the count) may bring a paper in.
    if reserve and (not max_active or len(progress) < max_active) and affordable_with_reserve(
        remaining_ratio, total_budget, 2 * reference_cost, reference_cost
    ):
        # Which reserve paper depends on what is actually stuck. The reserve was
        # ranked before any measurement existed, so `reserve[0]` is whatever
        # looked topically relevant an hour earlier rather than whatever
        # addresses the bottleneck the run has since run into.
        pick = best_against(reserve, bottleneck) if bottleneck else reserve[0]
        return Action("spawn", (pick.paper_id,),
                      f"{why} and all pairings exhausted; deploying a reserve paper")

    # Only now is stopping right: exploitation is spent and every escalation is
    # either exhausted or unaffordable.
    # With discussion off, these stops would end the run on any plateau that
    # has no reserve paper, stranding the rest of the evaluation budget — the
    # early stopping the long-plateau rule was changed to avoid. Keep working.
    if exhausted or streaked:
        if not allow_discussion:
            return retask_strongest(f"{why}; no spawn remains")
        return Action("stop", reason=f"{why}; no discussion or spawn remains")
    if climbing:
        best = climbing[0]
        return Action("retask", (best.paper_id,),
                      f"escalation exhausted; still improving (signal {best.signal:.3f})")
    if not allow_discussion:
        return retask_strongest("all agents plateaued and no spawn remains")
    return Action("stop", reason="all agents plateaued, pairings exhausted, "
                                 "no affordable move remains")


def update_progress(
    progress: dict[str, AgentProgress],
    report: WorkerReport,
    *,
    global_best: float,
    task: TaskSpec,
    cost: int,
    remaining_ratio: float,
    reference_cost: float,
    noise_floor: float = 0.0,
    valid: bool = True,
    duplicate: bool = False,
) -> AgentProgress:
    """Fold one measured report into the routing evidence.

    An invalid report — one rejected because no evaluator output backs its score
    — still costs the agent a turn, but moves neither its best nor its gain:
    routing ranks agents on `best_score`, and an unobserved number must not
    outrank a measured one.
    """
    paper_id = report.assigned_paper_id
    worst = float("-inf") if task.higher_is_better else float("inf")
    entry = progress.get(paper_id) or AgentProgress(
        paper_id=paper_id, best_score=worst, noise_floor=noise_floor)

    local = (normalised_gain(report.measured_score, entry.best_score, task.higher_is_better)
             if valid else 0.0)
    overall = normalised_gain(report.measured_score, global_best, task.higher_is_better)
    step = utility(local_gain=local, global_gain=overall, cost=cost,
                   reference_cost=reference_cost, remaining_ratio=remaining_ratio)

    # A rejected report measured nothing, so it resets the signal rather than
    # decaying it. Ranking reads the signal before the score, and at alpha 0.9
    # one early gain outlasts many empty turns: on replicate-2 `autolab_bvh` an
    # agent whose reports were rejected 19 times (12 in a row) stayed top-ranked
    # while the agent holding the bar got one turn in four.
    if not valid:
        entry.signal = 0.0
    else:
        entry.signal = ema(entry.signal, step) if entry.turns else step
    entry.last_local_gain = local
    entry.stall_streak = 0 if (valid and local > entry.noise_floor) else entry.stall_streak + 1
    # `duplicate`: another agent already produced this exact score on a
    # deterministic task — the same solution, so not climbing (PENDING_CHANGES §0d).
    if duplicate or any(abs(report.measured_score - s) < 1e-12 for s in entry.seen_scores):
        entry.repeats += 1
    entry.seen_scores.append(report.measured_score)
    entry.turns += 1
    entry.tokens += cost
    better = valid and ((report.measured_score > entry.best_score) if task.higher_is_better
                        else (report.measured_score < entry.best_score))
    if better:
        entry.best_score = report.measured_score
    progress[paper_id] = entry
    return entry


def execute_rounds(config: Config, task: TaskSpec, choices: Sequence[PaperChoice],
                   workdir: Path, checkpoint: Any = None,
                   evaluations: Any = None, usage_fn: Any = None,
                   start_round: int = 0,
                   restored_progress: Mapping[str, dict] | None = None) -> list[WorkerReport]:
    """Run until the budget stops us, or until nothing is improving.

    The loop is open-ended: the outer budget monitor is the hard bound, and ``config.patience`` is the soft
    one, so a plateau is reported rather than burned through. Every result is
    relayed to every still-active agent as soon as it lands — a recorded run
    relayed nothing after its first report and then relayed to only one of two
    live agents, so the better mechanism reached nobody.
    """
    board_path = workdir / "leaderboard.json"
    # The first `first_round_papers` selections run; the rest are reserves the
    # selector vetted from the task's pool. The reserve is never refilled from a
    # live search: that path had no model judgement, and it swapped a
    # sorting-network agent out for an ASN.1-parser paper.
    reserve = list(choices[config.first_round_papers:])
    opening = [c for c in choices if c not in reserve]
    opening_ids = {c.paper_id for c in opening}

    handles: dict[str, AgentHandle] = {}
    reports: list[WorkerReport] = []
    # Routing state survives a resume, or the ladder restarts from scratch: every
    # agent reads as turns=0 with zero local gain, `stalled` is suppressed by
    # BOOTSTRAP_TURNS, patience restarts, and `maturity_turns` is unreachable. A
    # resumed `adrs_txn` run sat flat for 10 evaluations and never escalated,
    # logging "still improving (last local gain 0)" for an agent that had just
    # spent 20 evaluations not improving.
    progress: dict[str, AgentProgress] = {}
    for paper_id, fields in (restored_progress or {}).items():
        known = {k: v for k, v in fields.items()
                 if k in AgentProgress.__dataclass_fields__}
        try:
            progress[paper_id] = AgentProgress(**known)
        except TypeError:
            continue
    discussed: set[frozenset] = set()
    pending: list[str] = []
    trials_since_improvement = 0
    reports_since_admission = 0
    retask_streak, last_retasked = 0, ""
    refilled = False
    seen_papers = {c.paper_id for c in choices}
    # Continue the numbering across segments. Restarting at 1 put a second
    # "Round 4" in the same decision log, which is the ambiguity the segment
    # headers exist to remove. The -1 sentinel means "finished", not a round.
    rounds = max(0, start_round)
    spent = 0

    def spawn(choice: PaperChoice, briefing: str = "") -> None:
        handles[choice.paper_id] = llm_start_paper_agent(AgentRequest(
            task_name=config.task_name,
            task_description=task.description,
            workdir=str(workdir),
            paper_id=choice.paper_id,
            paper_title=choice.title,
            current_bar=(current_best(read_board(board_path), task.higher_is_better)
                         if task.has_evaluator else 0.0),
            min_runs=task.min_runs,
            candidate_path=candidate_filename(task, choice.paper_id),
            briefing=briefing,
        ))
        seen_papers.add(choice.paper_id)
        pending.append(choice.paper_id)

    for choice in opening:
        spawn(choice)

    def spent_tokens() -> int:
        """Actual gross input tokens, when the caller can report them.

        Falls back to a per-report estimate only if no accounting is wired in.
        The estimate is fine for ranking actions against each other but must not
        be what a budget stop relies on: an unattended run needs to halt on what
        was really spent.
        """
        return usage_fn() if usage_fn is not None else spent

    while pending or handles:
        # A budget stop must not discard work already paid for. Breaking here
        # with `pending` non-empty threw away a whole heilbronn_tri run: both
        # round-1 agents spent the 15-evaluation budget inside their first turn,
        # the next iteration saw it exhausted, and their finished candidates
        # (best 0.0278) never reached the leaderboard — 0 entries, 0 failures.
        # So record the reason, harvest what is outstanding, and stop after.
        stop_reason = None
        if config.total_budget and spent_tokens() >= config.total_budget:
            stop_reason = (f"token budget spent "
                           f"({spent_tokens():,}/{config.total_budget:,})")
        elif evaluations is not None and evaluations.exhausted:
            stop_reason = (f"evaluation budget spent "
                           f"({evaluations.used}/{evaluations.limit} candidates "
                           f"for this segment)")
        elif config.max_rounds and rounds >= config.max_rounds:
            stop_reason = f"reached max_rounds={config.max_rounds}"
        if stop_reason is not None:
            append_decision(workdir, f"- Stopped: {stop_reason}.")
            if not pending:
                break
            append_decision(workdir, f"- Collecting {len(pending)} outstanding "
                                     "report(s) before stopping.")
        rounds += 1

        # Collect everything outstanding, registering and relaying each result
        # the moment it arrives rather than at the end of the round.
        while pending:
            paper_id = pending.pop(0)
            if not task.has_evaluator:
                admitted, progressed = harvest_unit(
                    workdir, handles[paper_id], paper_id, task, rounds)
                trials_since_improvement = 0 if progressed else trials_since_improvement + 1
                reports_since_admission = 0 if admitted else reports_since_admission + 1
                # Routing reads `progress`; the open path never wrote to it, so
                # every run stopped after one round with "no active agents
                # remain" having spent 8% of its budget. A tier raised is this
                # path's local gain — there is no score to compute one from.
                update_open_progress(progress, paper_id,
                                     workdir=workdir, progressed=progressed)
                audit_open_unit(workdir, handles, auditor=paper_id, rounds=rounds)
                relay_open_state(workdir, handles, exclude=paper_id,
                                 independent=rounds <= config.independence_rounds)
                if checkpoint is not None:
                    checkpoint({"rounds": rounds,
                                "evaluations_used": getattr(evaluations, "used", 0),
                                "spent": spent})
                continue

            report = llm_wait_for_paper_agent(handles[paper_id])
            reports.append(report)
            # An agent whose turn ended because *another* agent spent the shared
            # evaluation budget has measured nothing through no fault of its
            # own. Recording that as a failure charged it for the shortage:
            # kb_reduction_chain logged a rejected report and a 0.0 failure for
            # an agent that was never allowed to run the evaluator once.
            if not report.run_scores and evaluations is not None and evaluations.exhausted:
                append_decision(workdir, f"- Round {rounds} `{paper_id}`: no "
                                         "evaluations remained for this agent; "
                                         "report not counted.")
                continue

            valid = True
            try:
                admitted, progressed = register_report(board_path, report, task)
            except ValueError as exc:
                valid = False
                # A malformed report is the agent's mistake, not a reason to end
                # the run. Five runs died this way — on an exact `min_runs`
                # count, a NaN, an unresolvable path, an inconsistent score —
                # each losing every evaluation already paid for. Record it, tell
                # the agent what was wrong, and carry on: this is the same
                # treatment a bad *score* already gets.
                admitted = progressed = False
                board = read_board(board_path)
                board["failures"].append({
                    "paper_id": report.resolved_paper_id,
                    "reason": f"report rejected: {exc}",
                    "notes": report.finding or "",
                    "score": None,
                    "parent_entries": [],
                    "artifact_path": report.artifact_path,
                })
                atomic_write_json(board_path, board)
                append_decision(workdir, f"- Round {rounds} `{paper_id}`: report rejected — {exc}")
                llm_queue_relay(
                    handles[paper_id],
                    f"Your report was rejected: {exc}\n"
                    "Re-report the same work with consistent fields — "
                    "measured_score must be one of the values in run_scores, and "
                    "artifact_path must name a file you actually wrote.",
                )
            # Patience counts *progress*, not admissions: a result under the
            # admission threshold can still be an agent climbing steadily.
            trials_since_improvement = 0 if progressed else trials_since_improvement + 1
            reports_since_admission = 0 if admitted else reports_since_admission + 1

            # Routing evidence: what this agent produced and what it cost.
            step_cost = config.reference_cost
            spent += step_cost
            remaining = (max(0.0, 1.0 - spent_tokens() / config.total_budget)
                         if config.total_budget else 1.0)
            update_progress(
                progress, report,
                global_best=current_best(read_board(board_path), task.higher_is_better),
                task=task, cost=step_cost, remaining_ratio=remaining,
                reference_cost=config.reference_cost,
                # The task's declared noise when larger. `autolab_sha256` and
                # `autolab_bvh` declare 2% timing noise, but routing used 0.1%:
                # a +0.07% blip read as "still improving", and one agent was
                # retasked six times running on gains of 0.06-0.07%.
                noise_floor=max(config.min_significant_gain, task.noise_ratio),
                valid=valid,
                duplicate=task.noise_ratio == 0 and any(
                    abs(r.measured_score - report.measured_score) < 1e-12
                    for r in reports[:-1] if r.assigned_paper_id != paper_id),
            )
            append_decision(
                workdir,
                f"- Round {rounds} `{paper_id}`: score `{report.measured_score}`; "
                + ("admitted." if admitted else
                   "beat the bar but under the admission threshold." if progressed
                   else "recorded as failure.")
            )
            relay_to_active(workdir, handles, exclude=paper_id, reports=reports,
                            bar=current_best(read_board(board_path), task.higher_is_better),
                            independent=rounds <= config.independence_rounds)

            # Save after every measured report, so a run stopped by its budget is
            # resumable from the last thing it actually learned.
            if checkpoint is not None:
                checkpoint({
                    "rounds": rounds,
                    "reports": [asdict(r) for r in reports],
                    "discussed": [sorted(pair) for pair in discussed],
                    "progress": {k: asdict(v) for k, v in progress.items()},
                    "evaluations_used": getattr(evaluations, "used", 0),
                    "spent": spent,
                })

        if stop_reason is not None:
            break

        # Checked after the harvest, before routing: at the top of the loop the
        # router had already spent one more turn on a run that was finished.
        if task.has_evaluator and task.max_score is not None and strictly_reaches(
                current_best(read_board(board_path), task.higher_is_better),
                task.max_score, task):
            append_decision(workdir, f"- Stopped: reached the task's maximum score "
                                     f"({task.max_score}).")
            break

        if not task.has_evaluator:
            run_manager(workdir, task, rounds)
            if config.per_gap_retrieval:
                reserve.extend(papers_for_gap(
                    workdir, task, rounds,
                    exclude=set(handles) | {c.paper_id for c in reserve}))

        if task.has_evaluator and len({r.assigned_paper_id for r in reports}) > 1:
            append_decision(workdir, f"- Round {rounds} mechanism spread: "
                                     f"{mechanism_spread(reports, workdir, task.seed_artifact):.3f}")

        # Refill an empty reserve once, before routing can only retask. See
        # `refill_reserve`: AutoLab reserves were empty in 5 of 6 runs.
        if (task.has_evaluator and not reserve and not refilled and not NO_REFILL
                and reports_since_admission >= config.long_plateau):
            refilled = True
            reserve.extend(refill_reserve(
                task, exclude=seen_papers,
                bottleneck=reports[-1].mechanism_argument if reports else ""))
            append_decision(workdir, f"- Round {rounds} reserve refill: "
                                     f"{[c.paper_id for c in reserve] or 'none chosen'}")

        admitted = admitted_bests(read_board(board_path), task) if task.has_evaluator else {}
        # Deep turns leave a 20-evaluation run only ~7 reports, so the long
        # plateau fires after the budget is gone: on v9/v10
        # `autolab_adaptive_compression` the PPM paper, which scored 0.4500 on
        # its first report in r2, joined with 0-2 evaluations left. Tiny admitted
        # gains kept resetting the plateau count, so the trigger is the budget.
        left = (evaluations.limit - evaluations.used) if evaluations is not None and evaluations.limit else 0
        newcomer_due = (
            f"{left} of {evaluations.limit} evaluations left and no reserve paper has "
            "joined; bringing one in while it can still be measured"
            if (task.has_evaluator and 0 < left <= evaluations.limit * NEWCOMER_SHARE
                and not any(pid not in opening_ids for pid in handles))
            else "")
        remaining = (max(0.0, 1.0 - spent_tokens() / config.total_budget)
                     if config.total_budget else 1.0)
        action = decide_next_action(
            progress={k: v for k, v in progress.items() if k in handles},
            reserve=reserve,
            trials_since_improvement=trials_since_improvement,
            patience=adaptive_patience(config.patience, remaining, len(handles)),
            discussed=frozenset(discussed), task=task,
            remaining_ratio=remaining, total_budget=config.total_budget,
            reference_cost=config.reference_cost,
            discussion_exchanges=config.discussion_exchanges,
            retask_streak=retask_streak, last_retasked=last_retasked,
            max_retask_streak=config.max_retask_streak,
            family_threshold=config.family_threshold,
            maturity_turns=config.maturity_turns,
            bottleneck=reports[-1].mechanism_argument if reports else "",
            mechanisms=mechanism_texts(reports, workdir, task.seed_artifact),
            max_active=config.first_round_papers + config.max_extra_agents,
            long_plateau=config.long_plateau,
            reports_since_admission=reports_since_admission,
            newcomer_due=newcomer_due,
            allow_discussion=config.discussions,
            admitted=admitted,
            abstract_only=frozenset(pid for pid in handles if abstract_only(pid)),
            # Retirement compares an agent against the bar. An open-finding run
            # has no bar, and an agent with no admitted unit is not therefore
            # unproductive — a well-argued negative is a result. So no agent is
            # retired for its score when there is no score.
            retire=retirement_candidate(
                {k: v for k, v in progress.items() if k in handles},
                current_best(read_board(board_path), task.higher_is_better), task,
                min_turns=config.retirement_turns, admitted=admitted)
            if task.has_evaluator else "",
        )
        if UNIFORM and task.has_evaluator:
            order = list(handles)
            after = order.index(last_retasked) + 1 if last_retasked in order else 0
            action = Action("retask", agents=(order[after % len(order)],),
                            reason="round-robin (PAN_UNIFORM)")
        append_decision(workdir, f"- Round {rounds} decision: **{action.kind}** "
                                 f"{list(action.agents)} — {action.reason}")

        if action.kind == "stop":
            break
        if action.kind == "discuss":
            retask_streak, last_retasked = 0, ""
            first, second = action.agents
            discussion = discuss(handles, first, second,
                                 topic="do your mechanisms compose?",
                                 exchanges=config.discussion_exchanges,
                                 reports=reports, workdir=workdir)
            record_discussion(workdir, discussion)
            discussed.add(discussion_key(progress[first], progress[second], task))
            # A discussion produces a hypothesis, never an entry (§1); testing it
            # is a coding turn for `first`. The best program goes in *inline*: a
            # path is a step an agent can skip, and discussions grounded only in
            # prose produced a new best 0/9 times against 47% for plain retasks.
            # Composition is sent here because this is the turn taken after a
            # plateau — the retask brief's copy needs a stalled agent, and the
            # router escalates away from retask exactly when agents stall.
            best = (best_entry(read_board(board_path), task.higher_is_better)
                    if task.has_evaluator else None)
            crossover = ""
            if best and best.get("artifact_path"):
                source = read_source(best["artifact_path"], workdir)
                crossover = (
                    f"\n\nThe best program measured so far scored {best['score']}."
                    + (f" Here it is in full:\n```\n{source}\n```\n" if source
                       else f" It is at `{best['artifact_path']}` — read it.\n")
                    + "Either apply your paper's mechanism to that program or say "
                    "concretely why yours is the better base."
                )
            llm_continue_agent(
                handles[first],
                "Implement and measure this now, then report:\n"
                + discussion.hypothesis + crossover + "\n\n" + COMPOSE_INSTRUCTION
                + "\n\n" + (UNTRIED_MECHANISM_ABSTRACT if abstract_only(first)
                              else UNTRIED_MECHANISM_INSTRUCTION),
            )
            pending.append(first)
        elif action.kind == "spawn":
            retask_streak, last_retasked = 0, ""
            # The newcomer's window, as for a swap: otherwise the very next
            # decision reads the same long plateau and acts again.
            reports_since_admission = 0
            choice = next(c for c in reserve if c.paper_id == action.agents[0])
            reserve.remove(choice)
            spawn(choice, newcomer_brief(reports, board_path, workdir, task))
        elif action.kind == "swap":
            retask_streak, last_retasked = 0, ""
            # The newcomer's window. Left running, the count stayed past the
            # long plateau and the very next decision swapped again, spending
            # the whole reserve before any new paper had a second report.
            reports_since_admission = 0
            leaving, arriving = action.agents
            legacy = retire_agent(workdir, handles, leaving)
            choice = next(c for c in reserve if c.paper_id == arriving)
            reserve.remove(choice)
            # The newcomer inherits the retired agent's handover in its first
            # turn — a queued relay would reach it only on its second — and the
            # agents still working hear it on their next turn.
            spawn(choice, newcomer_brief(reports, board_path, workdir, task, legacy))
            for paper_id, handle in handles.items():
                if paper_id not in (leaving, arriving):
                    llm_queue_relay(handle, legacy)
        elif action.kind == "retask" and not task.has_evaluator:
            target = action.agents[0]
            retask_streak = retask_streak + 1 if target == last_retasked else 1
            last_retasked = target
            state = ledger.read_ledger(workdir / LEDGER_FILE)
            live = [u for u in state["units"] if not u.get("retracted")]
            held = "\n".join(f"[{u['unit_id']} {u['tier']}] {u['claim'][:120]}"
                              for u in live[-6:]) or "nothing yet"
            llm_continue_agent(handles[target], (
                f"The ledger holds:\n{held}\n\n"
                f"Summary: {ledger.summarise(state)}.\n\n"
                "Submit one more argument unit. Prefer raising an existing "
                "unit's tier (make a checkable claim out of an argued one) or "
                "closing a gap the ledger leaves open, over restating what is "
                "already held. Your paper's own angle on the gap is what you "
                "are here for; if it has none, say so as a negative unit."))
            pending.append(target)
        elif action.kind == "retask":
            target = action.agents[0]
            retask_streak = retask_streak + 1 if target == last_retasked else 1
            last_retasked = target
            own = [r for r in reports if r.assigned_paper_id == target]
            others = [r for r in reports if r.assigned_paper_id != target]
            llm_continue_agent(
                handles[target],
                evolution_brief(
                    progress[target], own,
                    bar=current_best(read_board(board_path), task.higher_is_better),
                    task=task, others=others, workdir=workdir,
                    leader=target in run_leaders(admitted, task),
                    spread=mechanism_spread(reports, workdir, task.seed_artifact) if reports else None,
                ),
            )
            pending.append(target)

    return reports


def refill_reserve(task: TaskSpec, *, exclude: set[str], bottleneck: str,
                   limit: int = 3) -> list[PaperChoice]:
    """Ask the selector again for reserve papers, from the task's cached pool.

    AutoLab reserves came back empty in 5 of 6 runs — the selector may choose
    none, and on pools of 16-17 it does — so a long plateau there could only
    retask, and those retasks admitted 0 of 4 while swaps admitted 2 of 2. This
    is the same vetted pool and the same judgement, told what the run is stuck
    on. A failure returns nothing rather than ending the run.
    """
    cached = load_pool(task.name)
    if cached is None:
        return []
    rest = [c for c in cached[2] if c.paper_id not in exclude and not abstract_only(c.paper_id)]
    if not rest:
        return []
    try:
        picked = llm_select_papers(task.description, rest, limit, reserve=True,
                                   context=bottleneck)
    except Exception:
        return []
    return validate_reserve(picked, rest, [], limit)


def newcomer_brief(reports: Sequence[WorkerReport], board_path: Path, workdir: Path,
                   task: TaskSpec, legacy: str = "") -> str:
    """Everything an agent joining mid-run needs so it does not start from zero.

    A newcomer used to get its paper, the task and the bar — nothing the run had
    learned — and the retired agent's handover arrived only on its second turn.
    """
    parts = ["You are joining a run already in progress. Build on what it has "
             "learned; do not repeat what it has ruled out."]
    if reports:
        parts.append("Measured so far (latest last):\n"
                     + "\n".join(report_summary(r) for r in reports[-8:]))
    # Not the leader's program inline: a newcomer handed it copied it (v8 `splay`)
    # and brought nothing of its own paper. Nor a ban on measured families: on
    # v9/v10 `autolab_adaptive_compression` every measured family was context
    # modelling, so the PPM paper was steered off its own method and scored 0.0,
    # where in r2, building its expert into the leading mixer, it scored 0.4500.
    if task.has_evaluator and reports:
        leader = max(reports, key=lambda r: r.measured_score if task.higher_is_better
                     else -r.measured_score)
        parts.append("Approach families this run has already measured:\n"
                     + approaches_measured(reports, task) + "\n\n"
                     + NEWCOMER_INSTRUCTION.format(path=leader.artifact_path))
    if legacy:
        parts.append("Handover from the agent you are replacing:\n" + legacy)
    return "\n\n".join(parts)


NEWCOMER_INSTRUCTION = (
    "Implement your own paper's method; that is what you were brought in for. If it "
    "belongs to a family already measured above, do not rebuild that family from "
    "scratch: add your paper's mechanism to the leading program, `{path}` (you may "
    "read that file), as a new component, and say what it adds. Resubmitting that "
    "program unchanged or only retuned is not a contribution. Score your first "
    "attempt early.")

WORKSPACES = "workspaces"


def agent_workspace(run_dir: Path, paper_id: str) -> Path:
    """Each agent's own working directory inside the run directory.

    Agents shared the run directory, so any agent could read or copy another's
    candidate: v8 `autolab_splay`'s newcomer ran `cp candidate_0902_0133.txt
    candidate_2211_09251.txt` on arrival and three papers ended on one score,
    and replicate-1 `splay` held 28 copy-like commands on other agents' files
    against none in V1. Programs now reach an agent only when the router shares
    them.
    """
    return Path(run_dir) / WORKSPACES / paper_id.replace("/", "_").replace(":", "_")


def approaches_measured(reports: Sequence[WorkerReport], task: TaskSpec, limit: int = 8) -> str:
    """The approach families this run has measured, best first, one line each."""
    best: dict[str, WorkerReport] = {}
    for report in reports:
        held = best.get(report.assigned_paper_id)
        if held is None or raw_improvement(report.measured_score, held.measured_score, task) > 0:
            best[report.assigned_paper_id] = report
    ranked = sorted(best.values(), key=lambda r: r.measured_score, reverse=task.higher_is_better)
    return "\n".join(
        f"- {r.assigned_paper_id} (best {r.measured_score}): "
        f"{' '.join(r.mechanism_argument.split())[:160]}" for r in ranked[:limit])


# PAN V1 found the designs the later versions never reached — bit-reversal access
# passes on `autolab_splay` (0.5795 against 0.49) and a BVH plus uniform grid on
# `autolab_bvh` (0.4747 re-scored against 0.405-0.416) — in agents' first turns,
# while every recent run settled on one family early (a greedy deepest-node
# search; a median-split BVH) and only tuned it.
# v9 asked for two families unconditionally and opening scores fell where a
# standard solution exists (`ada_heilbronn_tri` opened 0.0268 against 0.0365,
# `autolab_resnet_bit_flip` 0.70 against 0.975) — the opening turn's evaluations
# were split across a deliberately weaker second family. It is worth paying only
# when the first attempt has not already cleared the bar.
BREADTH_INSTRUCTION = (
    "Score your first approach early. If it does NOT beat the bar, build and score a "
    "structurally different second approach — a different algorithm family or "
    "construction, not a parameter variant — before refining either, and say which "
    "family each belongs to. If your first approach already beats the bar, keep "
    "refining it instead."
)


def family_change_instruction(reports: Sequence[WorkerReport], task: TaskSpec) -> str:
    families = approaches_measured(reports, task)
    if not families:
        return BREADTH_INSTRUCTION
    return ("Approach families this run has already measured:\n" + families + "\n"
            "Your next attempt must use a structurally different family from every one "
            "above — a different algorithm or construction, not a variant or retuning of "
            "these. " + ("" if NO_PAPERS else "Take it from your paper where you can, ")
            + "score it, and report which family it is.")


def candidate_filename(task: TaskSpec, paper_id: str) -> str:
    """One candidate file per agent.

    Agents share a working directory, so without this they all edit the task's
    seed file and silently overwrite each other — which is how three agents came
    to report the identical score and how a leaderboard entry ended up pointing
    at a file that no longer contained the solution it was scored on.
    """
    if not task.seed_artifact:
        return ""
    stem, _, suffix = task.seed_artifact.rpartition(".")
    safe = paper_id.replace("/", "_").replace(".", "_")
    return f"candidate_{safe}.{suffix}" if stem else f"candidate_{safe}"


def artifact_source(report: "WorkerReport", workdir: Path | None = None,
                    limit: int = 4000) -> str:
    """The code behind a measured score, for agents to build on directly.

    Both the retask brief and the discussion used to carry only *prose about*
    another agent's solution — `mechanism_argument[:200]`, or a verbatim reply.
    Asking two agents to compose mechanisms neither can read is very likely why
    discussion has never produced a measured improvement in this repo, and it is
    the one thing CodeEvolve does differently on the tasks where it beats us: its
    crossover hands the model concrete inspiration *programs* beside the parent.

    Reads the frozen artifact, which is the exact bytes that produced the score.
    """
    return read_source(report.measured_artifact or report.artifact_path, workdir, limit)


def read_source(raw: str, workdir: Path | None = None, limit: int = 4000) -> str:
    """A program's text for a prompt, truncated; empty if it cannot be read."""
    if not raw:
        return ""
    path = Path(raw)
    if not path.is_absolute() and workdir is not None:
        path = workdir / path
    try:
        text = path.read_text()
    except (OSError, UnicodeDecodeError):
        return ""
    return text[:limit] + ("\n... (truncated)" if len(text) > limit else "")


# The move that wins these tasks, and the one "make a targeted change" forbids.
# On `adrs_txn` PAN's best program held a single greedy constructor brute-forced
# over its starts (3906 in 342s); CodeEvolve's held five complementary mechanisms
# — cached partial costs, randomised greedy construction, best-insertion,
# iterated destroy-and-repair, bounded local search — and scored 4292 in 53s.
# Sent on the post-discussion turn beside COMPOSE_INSTRUCTION. The retask brief
# carries the same idea in different words, and that copy was unreachable in
# exactly the runs that needed it: it wants a stalled agent on a retask, and the
# router escalates away from retask when agents stall. Across both v2
# `ada_signal` runs it was delivered **0 times** while the compose instruction
# went out 10, so the run got recombination pressure and no exploration pressure
# through 18 rounds inside a 0.524-0.5367 band. The composition instruction had
# this same defect and was fixed the same way.
#
# Worded for this turn rather than copied: the agent has just been handed a
# hypothesis to implement, so "go back to your paper before you edit anything"
# would contradict the instruction above it.
UNTRIED_MECHANISM_INSTRUCTION = (
    "Before you build it, check that hypothesis against what this run has "
    "already measured. If it is another variation on a mechanism family already "
    "tried here, it will move the score by nothing again — that is what a "
    "plateau means. In that case go to your paper instead: name a mechanism in "
    "it you have NOT tried in this run, cite the page or section it is on, and "
    "build that. Say which of the two you chose and why, measure it, and report "
    "the number. If the paper genuinely has nothing further to offer, say so "
    "plainly — that is useful and it is not a failure."
)

# For an agent whose paper could only be retrieved as an abstract. Asking it for
# a page citation asks for something it cannot have: 5 of 20 deliveries on
# 2026-09-12 were answered "abstract only; no page/section citation". Those
# agents converted about as often as full-text ones, so the idea is still worth
# asking for — at the level the agent can actually ground it.
UNTRIED_MECHANISM_ABSTRACT = (
    "Before you build it, check that hypothesis against what this run has "
    "already measured. If it is another variation on a mechanism family already "
    "tried here, it will move the score by nothing again. In that case take a "
    "mechanism from your paper instead. Your paper is available only as an "
    "abstract, so name a mechanism the abstract states, or the standard technique "
    "this paper is known for, that you have NOT tried in this run, and label it "
    "abstract-level. Say which of the two you chose and why, measure it, and "
    "report the number. If the paper genuinely has nothing further to offer, say "
    "so plainly — that is useful and it is not a failure."
)

# PAN V1's reports carried 2.8 evaluations each; the fixed-team versions since
# carried 1.7, and lost most where V1 searched deepest per report (`autolab_bvh`
# 6.7, `adrs_cloudcast` 4.3-6.0, `adrs_eplb` 3.8-7.5). The per-turn cap was not
# the limit (20 refusals in 814 scorings): the brief asked for one change and one
# number. The report already carries the turn's best measurement.
VARIANTS_PER_TURN = 3
# Share of a capped evaluation budget kept for the first reserve paper.
NEWCOMER_SHARE = 0.35
DEPTH_INSTRUCTION = (
    f"Within this turn, try up to {VARIANTS_PER_TURN} variants of that idea — "
    "different parameters, orderings or implementations of it — scoring each one "
    "with the evaluator, and keep building on the best. Report every score and "
    "which variant produced the best."
)

COMPOSE_INSTRUCTION = (
    "Your artifact has stopped improving, so a targeted tweak is no longer the "
    "move. The strongest programs on tasks like this are not one mechanism tuned "
    "hard — they hold several complementary ones in the same program, each "
    "covering what the others miss. ADD a second mechanism alongside what you "
    "already have rather than replacing it: keep the working path as one "
    + ("component, take another mechanism from the artifact above or a family not "
       "yet tried, and let "
       if NO_PAPERS else
       "component, take another from your paper or from the artifact above, and let ")
    + "the program use both. Say what you combined and why, measure it, and report "
    "the number."
)


# PENDING_CHANGES §0e. The shown programs used to be framed defensively — "for
# reference (not to copy)", "Do not adopt it wholesale" — which guards against
# copying and discourages synthesis, and with discussion off they are the only
# recombination channel. CodeEvolve's inspiration prompt makes this analysis
# mandatory, and its best programs mostly came from steps that carried programs.
# The paper stays the anchor: no free-invention mandate, but a provenance label.
ANALYSE_INSTRUCTION = (
    "Compare the programs above with yours: what does the strongest do that yours "
    "does not, and what does yours do that it lacks? Propose one change that "
    "combines them or goes beyond both, grounded in your paper where you can. In "
    "your report, say which part comes from your paper, which from another "
    "program, and which is new."
)

if NO_PAPERS:
    NEWCOMER_INSTRUCTION = (
        "You are a fresh route on this task. Take a mechanism that is not in any "
        "family measured above; if it belongs to one of them, do not rebuild that "
        "family from scratch: add your mechanism to the leading program, `{path}` "
        "(you may read that file), as a new component, and say what it adds. "
        "Resubmitting that program unchanged or only retuned is not a "
        "contribution. Score your first attempt early.")
    UNTRIED_MECHANISM_INSTRUCTION = (
        "Before you build it, check that hypothesis against what this run has "
        "already measured. If it is another variation on a mechanism family "
        "already tried here, it will move the score by nothing again — that is "
        "what a plateau means. In that case name a mechanism family that has NOT "
        "been tried in this run and build that instead. Say which of the two you "
        "chose and why, measure it, and report the number.")
    UNTRIED_MECHANISM_ABSTRACT = UNTRIED_MECHANISM_INSTRUCTION
    ANALYSE_INSTRUCTION = (
        "Compare the programs above with yours: what does the strongest do that "
        "yours does not, and what does yours do that it lacks? Propose one change "
        "that combines them or goes beyond both. In your report, say which part "
        "comes from another program and which is new.")


# Line similarity at which a shown program counts as a copy of one already shown
# or of the agent's own best — the same bar `AgentTools` reports near-duplicates at.
DISTINCT_PROGRAM_SIMILARITY = 0.95


def distinct_programs(others: Sequence[WorkerReport], own_reports: Sequence[WorkerReport],
                      *, task: TaskSpec, workdir: Path | None, limit: int = 3,
                      ) -> list[tuple[WorkerReport, str]]:
    """Up to `limit` programs to show an agent: each other agent's best, strongest first.

    PENDING_CHANGES §0c. One per agent, so each carries a different paper's
    mechanism; a program nearly identical to one already chosen, or to the
    agent's own best, is skipped. Not simply the 2nd and 3rd best entries: with
    no admission margin a timed task's board fills with near-copies of the best
    program that differ only by timing noise.
    """
    best: dict[str, WorkerReport] = {}
    for report in others:
        held = best.get(report.assigned_paper_id)
        if held is None or raw_improvement(report.measured_score, held.measured_score, task) > 0:
            best[report.assigned_paper_id] = report
    ranked = sorted(best.values(), key=lambda r: r.measured_score,
                    reverse=task.higher_is_better)

    seen: list[list[str]] = []
    if own_reports:
        own_best = (max if task.higher_is_better else min)(
            own_reports, key=lambda r: r.measured_score)
        own_source = artifact_source(own_best, workdir)
        if own_source:
            seen.append(own_source.splitlines())

    chosen: list[tuple[WorkerReport, str]] = []
    for report in ranked:
        source = artifact_source(report, workdir)
        lines = source.splitlines()
        if source and any(difflib.SequenceMatcher(None, lines, other).ratio()
                          >= DISTINCT_PROGRAM_SIMILARITY for other in seen):
            continue
        chosen.append((report, source))
        if source:
            seen.append(lines)
        if len(chosen) == limit:
            break
    return chosen


def evolution_brief(
    entry: AgentProgress,
    own_reports: Sequence[WorkerReport],
    *,
    bar: float,
    task: TaskSpec,
    others: Sequence[WorkerReport] = (),
    workdir: Path | None = None,
    spread: float | None = None,
    leader: bool = False,
) -> str:
    """The self-evolution prompt for a re-tasked agent.

    Borrowed from AlphaEvolve / OpenEvolve's evolution prompt, which supplies
    four things our previous one-line "push your mechanism further" did not:

    * **an attempt history** — what was tried and what it scored. The agent has
      this in its transcript, but a compact table is usable where scrolling back
      through tool output is not;
    * **an explicit trend** — improved / declined / stalled against its own
      previous best. We already compute exactly this for routing
      (``last_local_gain``) and were not telling the agent;
    * **a diverse reference**, not only the leader. OpenEvolve deliberately
      samples "inspiration" programs alongside top ones, because the best
      programs converge and diverse ones break plateaus;
    * **targeted edits over rewrites** — "do not rewrite the entire program".
      A rewrite discards the parts that were working, which is how an agent
      regresses after a good result.
    """
    latest = own_reports[-1].measured_score if own_reports else None
    regressed = latest is not None and (
        latest < entry.best_score if task.higher_is_better else latest > entry.best_score)

    if entry.last_local_gain > 0:
        trend = (f"Your last attempt IMPROVED on your own previous best "
                 f"(normalised gain {entry.last_local_gain:.3g}). The direction is "
                 "working — push it further rather than changing approach.")
    elif regressed:
        # Observed: an agent found 2.6024 twice, then ended at 2.2811 — a 13%
        # regression on its final attempt. Being told to "change something
        # structural" while sitting on a worse artifact invites another
        # destructive rewrite, so point it back at its own best first.
        trend = (
            f"Your last attempt scored {latest}, which is WORSE than your own best "
            f"of {entry.best_score}. Before trying anything new, restore your best "
            "artifact — it is preserved in this run's `artifacts/` directory — and "
            "work forward from that. Do not build on the worse version."
        )
    elif entry.turns > 1:
        # Measured across 40 sessions: agents read their paper twice, at a median
        # 2.7% and 3.5% of the trajectory, and 0 of 40 opened it again after the
        # halfway point. The paper becomes opening framing and then stops being a
        # resource, which is the opposite of what a paper-grounded system claims.
        # A plateau is exactly when the unused half of it is worth re-reading.
        source = ("Your paper is available only as an abstract, so there is no "
                  "page to go back to. Name a mechanism the abstract states, or "
                  "the standard technique this paper is known for, that you have "
                  "NOT yet tried here; label it abstract-level"
                  if abstract_only(entry.paper_id) else
                  "Go back to your paper before you edit anything. Name a "
                  "mechanism in it that you have NOT yet tried here, cite the "
                  "page or section it is on")
        trend = ("Your last attempt did NOT improve on your own previous best. "
                 "Repeating the same idea harder is unlikely to help; change "
                 "something structural about the approach.\n"
                 + source + ", and say why it might apply to this bottleneck. If "
                 "the paper genuinely has nothing further to offer, say so "
                 "plainly — that is useful and it is not a failure.")
    else:
        trend = "This is your first follow-up; there is no trend yet."

    history = "\n".join(
        f"  - attempt {i}: scored {r.measured_score} — {r.proposal[:120]}"
        for i, r in enumerate(own_reports, 1)
    ) or "  (none recorded)"

    # While a direction is working, protect it: an agent once regressed 13% by
    # rewriting a good artifact. Once the agent stalls — or the portfolio does,
    # which no per-agent test sees (on `ada_signal` two agents held
    # byte-identical artifacts while both still posted gains) — "targeted
    # change" forbids the composition that wins these tasks.
    collapsed = spread is not None and spread < 0.05
    stuck = entry.stalled or collapsed

    inspiration = ""
    # Other agents' programs only once this agent is stuck. Shown on every
    # retask, agents converged: on the 2026-09-13/14 replicates mechanism spread
    # fell from V1's 0.88 to 0.79 (0.0 on both `adrs_llm_sql` runs) and
    # `ada_circle_rect` agents' programs went from 0.32 to 0.57-0.79 alike.
    shown = distinct_programs(others, own_reports, task=task, workdir=workdir) if stuck else []
    if shown:
        blocks = []
        for report, source in shown:
            block = (f"{report.assigned_paper_id} scored {report.measured_score} — "
                     f"{report.mechanism_argument[:200]}")
            if source:
                block += f"\n```\n{source}\n```"
            blocks.append(block)
        inspiration = ("\n\nPrograms from other agents in this run, each from a "
                       "different paper:\n\n" + "\n\n".join(blocks)
                       + "\n\n" + ANALYSE_INSTRUCTION)

    switch = stuck and not leader and entry.stall_streak >= 2
    closing = COMPOSE_INSTRUCTION if stuck else (
        "Make a TARGETED change to your best artifact rather than rewriting it — "
        "a rewrite throws away the parts that were already working. Say what you "
        "changed and why, measure it, and report the number.")
    direction = "higher is better" if task.higher_is_better else "lower is better"
    return (
        f"Continue evolving your solution. The bar to beat is {bar} ({direction}).\n\n"
        f"{trend}\n\nYour attempts so far:\n{history}{inspiration}\n\n{closing}"
        # A different family is asked for only from a stuck agent that is not
        # holding the run's best and has stalled twice running: v9 applied it to
        # every stall and 8 of its 10 plateaued runs never beat what they had
        # before the switch (`adrs_txn` 4149 -> 2584, `adrs_prism` 26.21 -> 24.77).
        f"\n\n{family_change_instruction(list(own_reports) + list(others), task) if switch else DEPTH_INSTRUCTION}"
    )


def papers_for_bottleneck(bottleneck: str, task: TaskSpec, *, exclude: set[str],
                          attempts: int = 2) -> list[PaperChoice]:
    """Search the corpus for papers addressing the bottleneck the run has hit.

    The reserve was ranked before any measurement existed, so it answers "what
    looked relevant to this task" rather than "what addresses what we are now
    stuck on". This asks the second question against the live corpus, and is
    what makes the network respond to its own evidence rather than to a list
    fixed an hour earlier.
    """
    if not bottleneck.strip():
        return []
    try:
        hits = retry(
            lambda: corpus_tool("pan_search_papers", query=bottleneck[:300], limit=8),
            attempts,
        )
    except Exception:
        return []            # a search failure must never end a run
    found = [
        PaperCandidate(paper_id=item["paper_id"], title=item.get("title", ""),
                       abstract=item.get("abstract", ""), source="bottleneck-search")
        for item in hits if item.get("paper_id") not in exclude
    ]
    # The same two gates initial selection uses. Without them the mid-run refill
    # was the one path into a run that no filter guarded: an ada_heilbronn_convex
    # run spawned "Continually self-improving AI" and "Harnessing the Collective
    # Intelligence of AI Agents" for a plane-geometry task, and each junk agent
    # created fresh pairings that kept the escalation ladder alive for 20 more
    # evaluations and 5M tokens.
    keep = on_topic(found, task)
    return [
        PaperChoice(paper_id=c.paper_id, title=c.title,
                    reason=f"searched for the current bottleneck: {bottleneck[:120]}",
                    lineage="bottleneck-search")
        for c in keep if c in found            # `on_topic` relaxes; never invent
    ]


SCRATCHPAD = "scratchpad.md"


def note_to_scratchpad(workdir: Path, heading: str, body: str) -> None:
    """Append one durable note to the run's shared notebook.

    ShinkaEvolve keeps an "online meta-scratchpad" that periodically distils
    what recent evaluations taught and appends it to every mutation prompt; they
    credit it, alongside rejection sampling, for their sample efficiency. PAN's
    relay is per-report and evaporates: nothing accumulates across rounds, and a
    retired agent's lessons reached only the agents alive at that moment.

    This file is that accumulation. Agents can read it with their own tools, and
    retirement writes into it rather than into a file nobody opens again.
    """
    with (workdir / SCRATCHPAD).open("a") as handle:
        handle.write(f"\n## {heading}\n\n{body.strip()}\n")


def mechanism_spread(reports: Sequence[WorkerReport],
                     workdir: Path | None = None, seed: str = "") -> float:
    """Mean pairwise divergence of the agents' latest mechanism arguments.

    Multi-agent systems are documented to homogenise: communication pulls agents
    onto a shared distribution ("diversity collapse", arXiv 2604.18005), and a
    relay that makes every agent hear every result is exactly such a channel.
    PAN claims recombination *needs* divergent mechanisms, so the spread is
    worth recording every round rather than assumed.
    """
    # The same code-first view the router uses. Reading this off the prose left
    # the logged spread saying "portfolio" while the artifacts were identical.
    latest = mechanism_texts(reports, workdir, seed)
    texts = [t for t in latest.values() if t]
    if len(texts) < 2:
        return 1.0
    pairs = [divergence(a, b)
             for i, a in enumerate(texts) for b in texts[i + 1:]]
    return sum(pairs) / len(pairs)


def retire_agent(workdir: Path, handles: dict[str, AgentHandle],
                 paper_id: str) -> str:
    """Close one agent, keeping what it learned.

    The handover is written by the agent itself and relayed to the others: a
    retired agent's dead ends are worth exactly as much as its successes, and
    re-deriving them costs the same budget twice.
    """
    handle = handles.pop(paper_id)
    try:
        note = llm_ask_agent(handle, RETIREMENT_PROMPT)
    except Exception as exc:                 # a dying agent must not kill the run
        note = f"(no handover: {type(exc).__name__})"
    note_to_scratchpad(workdir, f"Handover from retired agent {paper_id}", note)
    append_decision(workdir, f"- Retired `{paper_id}`; handover appended to "
                             f"`{SCRATCHPAD}`.")
    return (f"The agent for paper {paper_id} has been retired. Its handover, "
            f"in its own words — do not repeat what it ruled out:\n\n{note}")


def update_open_progress(progress: dict[str, AgentProgress], paper_id: str, *,
                         workdir: Path, progressed: bool) -> AgentProgress:
    """Routing evidence for a task with no score.

    An agent's standing is what its units have established, so `best_score` is
    the strength of its strongest live unit and a raised tier is its local gain.
    Without this the router saw an empty `progress` and stopped immediately.
    """
    entry = progress.get(paper_id) or AgentProgress(paper_id=paper_id, best_score=0.0)
    state = ledger.read_ledger(workdir / LEDGER_FILE)
    mine = [u for u in state["units"]
            if u["paper_id"] == paper_id and not u.get("retracted")]
    entry.best_score = float(max((ledger.TIERS.index(u["tier"]) + 1 for u in mine),
                                 default=0))
    entry.last_local_gain = 1.0 if progressed else 0.0
    entry.turns += 1
    progress[paper_id] = entry
    return entry


def harvest_unit(workdir: Path, handle: AgentHandle, paper_id: str,
                 task: TaskSpec, rounds: int) -> tuple[bool, bool]:
    """Collect one argument unit and register it in the ledger.

    The open-finding counterpart of registering a measured report. A malformed
    unit is the agent's mistake, not the run's — recorded and carried past, the
    same treatment a rejected report already gets.
    """
    fields = llm_wait_for_open_unit(handle)
    path = workdir / LEDGER_FILE
    existing = len(ledger.read_ledger(path)["units"])
    try:
        unit = ledger.Unit(unit_id=f"u{existing + 1}", **fields)
        admitted, raised = ledger.register_unit(path, unit, task, workdir)
    except (ValueError, KeyError, TypeError) as exc:
        append_decision(workdir, f"- Round {rounds} `{paper_id}`: unit rejected — {exc}")
        llm_queue_relay(handle, f"Your unit was rejected: {exc}. Re-submit it with "
                                "the required fields and a claim you actually argued.")
        return False, False

    final = ledger.read_ledger(path)
    current = next(u for u in final["units"] if u["claim"].strip() == unit.claim.strip())
    append_decision(
        workdir,
        f"- Round {rounds} `{paper_id}`: {unit.kind} at {current['tier']} "
        f"({unit.label}) — {current['verification'][:90]}"
        + ("" if admitted else "; already held at least this strongly"))
    return admitted, raised


def run_manager(workdir: Path, task: TaskSpec, rounds: int) -> None:
    """The manager's turn: decompose, then assemble. Open-finding tasks only.

    Both steps propose; neither disposes. The decomposition writes only the gap
    list, and an assembly is registered as an ordinary unit — so `assembly_tier`
    caps it at the weakest tier it rests on, the auditor can attack it, and a
    retraction of any part takes it with them. The manager cannot grant a tier
    or admit a result, which is exactly the authority the removed codex manager
    had and misused.
    """
    path = workdir / LEDGER_FILE
    state = ledger.read_ledger(path)
    live = [u for u in state["units"] if not u.get("retracted")]
    if not live:
        return

    # Nothing new to reason about means nothing new to say. Running every round
    # spent a whole segment re-proposing assemblies the auditor then retracted.
    fingerprint = len(state["units"]), len(state.get("retracted", []))
    if MANAGER_SEEN.get(str(workdir)) == fingerprint:
        return
    MANAGER_SEEN[str(workdir)] = fingerprint

    try:
        proposal = llm_decompose_gaps(task.description, state)
        gaps = [g for g in proposal.get("gaps", []) if g.get("text", "").strip()]
        if gaps:
            ledger.set_gaps(path, gaps)
            dead = sum(1 for g in gaps if g.get("status") == "dead")
            append_decision(workdir, f"- Round {rounds} manager decomposition: "
                                     f"{len(gaps)} gap(s), {dead} dead")
    except Exception as exc:
        append_decision(workdir, f"- Round {rounds} decomposition failed: {exc}")

    if len(live) < 2:
        return
    try:
        assembly = llm_assemble_units(task.description, live)
    except Exception as exc:
        append_decision(workdir, f"- Round {rounds} assembly failed: {exc}")
        return
    if not assembly.get("composes"):
        append_decision(workdir, f"- Round {rounds} manager: units do not "
                                 f"compose — {assembly.get('reason', '')[:110]}")
        return

    # An assembly must rest on units that are live and that its argument
    # actually uses. Filtering only for "this id exists" let the manager cite
    # plausible-looking parents it never used: five of its nine assemblies were
    # retracted by the auditor for exactly that — "claims dependence on units
    # u1 and u4 which are not present", "cites unavailable/stale dependencies".
    live_ids = {u["unit_id"] for u in live}
    argument = assembly.get("argument", "")
    parents = tuple(d for d in assembly.get("depends_on", ())
                    if d in live_ids and d in argument)
    dropped = [d for d in assembly.get("depends_on", ()) if d not in parents]
    if not parents:
        append_decision(workdir, f"- Round {rounds} assembly rejected: cites no "
                                 f"live unit its argument uses (claimed {dropped})")
        return
    if dropped:
        append_decision(workdir, f"- Round {rounds} assembly dropped unused or "
                                 f"retracted parents {dropped}")

    # Re-assembling the same parents produces a bigger near-duplicate each round
    # — the manager's lists grew 6 -> 6 -> 9 while the auditor retracted them.
    for held in live:
        if held["paper_id"] == "manager" and set(held["depends_on"]) == set(parents):
            append_decision(workdir, f"- Round {rounds} assembly skipped: "
                                     f"{held['unit_id']} already holds {sorted(parents)}")
            return
    try:
        unit = ledger.Unit(
            unit_id=f"a{len(state['units']) + 1}", paper_id="manager",
            kind="lemma", claim=assembly["claim"], argument=assembly["argument"],
            provenance=f"assembled from {', '.join(parents) or 'held units'}",
            depends_on=parents, label="complete-unverified")
        admitted, _ = ledger.register_unit(path, unit, task, workdir)
    except (ValueError, KeyError, TypeError) as exc:
        append_decision(workdir, f"- Round {rounds} assembly rejected — {exc}")
        return
    final = ledger.read_ledger(path)
    tier = next((u["tier"] for u in final["units"]
                 if u["claim"].strip() == unit.claim.strip()), "T0")
    append_decision(
        workdir,
        f"- Round {rounds} manager assembled {parents or '()'} at {tier}"
        + ("" if admitted else " (already held)"))


def papers_for_gap(workdir: Path, task: TaskSpec, rounds: int, *,
                   exclude: set[str]) -> list[PaperChoice]:
    """Retrieve literature for the gap blocking the most units.

    The narrowest well-formed target a run has. Searching a whole open problem
    returns whatever is topically adjacent — for Erdos 307 that was a Gemini
    case study and "The Prime Clockwork"; searching one of its lemmas returns
    the Egyptian-fraction literature the problem actually lives in.
    """
    gaps = ledger.open_gaps(ledger.read_ledger(workdir / LEDGER_FILE))
    if not gaps:
        return []
    gap, blocking = gaps[0]
    found = papers_for_bottleneck(gap, task, exclude=exclude)[:1]
    if found:
        append_decision(workdir, f"- Round {rounds} retrieved for the gap "
                                 f"blocking {blocking} unit(s): "
                                 f"`{found[0].paper_id}` — {gap[:70]}")
    return found


def audit_open_unit(workdir: Path, handles: dict[str, AgentHandle], *,
                    auditor: str, rounds: int) -> None:
    """Set one agent on another's unproved claim.

    Every candidate must be checked for gaps, conditionals, handwaving and
    circular use of the statement being proved. Nothing else in an open-finding
    run plays that role: there is no evaluator to disagree with the agent.
    """
    path = workdir / LEDGER_FILE
    state = ledger.read_ledger(path)
    target = ledger.audit_target(state, auditor)
    if not target or auditor not in handles:
        return
    unit = next(u for u in state["units"] if u["unit_id"] == target)
    try:
        verdict = llm_audit_unit(handles[auditor], unit)
    except Exception as exc:
        append_decision(workdir, f"- Round {rounds} audit of {target} failed: {exc}")
        return
    raised, retracted = ledger.apply_audit(
        path, target, flaw=verdict.get("flaw", ""), auditor=auditor)
    append_decision(
        workdir,
        f"- Round {rounds} `{auditor}` audited {target}: "
        + ("RETRACTED — " + verdict["flaw"][:100] if retracted
           else "clean, raised to T1" if raised else "no change"))


def relay_open_state(workdir: Path, handles: dict[str, AgentHandle], *,
                     exclude: str, independent: bool = False) -> None:
    """Tell the other agents what the ledger now holds.

    The scored relay carries a number and a bar; here it carries what is proved,
    what is only argued, and what routes are already excluded — so nobody spends
    the budget re-deriving a dead end.
    """
    state = ledger.read_ledger(workdir / LEDGER_FILE)
    live = [u for u in state["units"] if not u.get("retracted")]
    if not live:
        return
    if independent:
        # Early rounds: what is closed and what is blocked, but not how — the
        # claims themselves are what make agents converge on one route.
        lines = [f"[{u['unit_id']} {u['tier']} {u['kind']}]"
                 + (" BLOCKED" if u.get("blocked") else "") for u in live[-8:]]
    else:
        lines = [f"[{u['unit_id']} {u['tier']} {u['kind']}]"
                 + (" BLOCKED" if u.get("blocked") else "")
                 + f" {u['claim'][:150]}" for u in live[-8:]]
    message = ("Ledger now holds:\n" + "\n".join(lines) +
               "\n\nDo not re-derive what is already held. Build on a unit by "
               "naming its id in `depends_on`, or argue why it is wrong.")
    for paper_id, handle in handles.items():
        if paper_id != exclude:
            llm_queue_relay(handle, message)


# Ablation: with this set, no agent is told another agent's result or the bar,
# separating coordination from mere parallelism.
NO_RELAY = bool(os.environ.get("PAN_NO_RELAY"))


def relay_to_active(
    workdir: Path,
    handles: dict[str, AgentHandle],
    *,
    exclude: str,
    reports: Sequence[WorkerReport],
    bar: float,
    independent: bool = False,
) -> None:
    """Send the newest measured evidence to every other live agent.

    Every agent, every time. An agent that does not know the bar cannot aim
    above it, and one that never hears another's mechanism cannot combine with
    it.
    """
    if not reports:
        return
    latest = reports[-1]
    if NO_RELAY:
        append_decision(workdir, "- Relay disabled (PAN_NO_RELAY); agents work independently.")
        return
    if independent:
        # Early rounds: the bar only. An agent needs the number to aim above it,
        # but hearing the leading *mechanism* is what makes every agent converge
        # on it before its weaknesses are known.
        message = (f"Current bar: {bar}\n"
                   "Another agent has measured something. You are not being told "
                   "its approach yet — develop your own paper's angle first.")
    else:
        message = (
            f"Result from {latest.assigned_paper_id}: {latest.measured_score}\n"
            f"Its mechanism: {latest.mechanism_argument}\n"
            f"Current bar: {bar}\n"
            "Compare it with your approach: take what would strengthen yours, or "
            "say why it would not."
        )
    for paper_id, handle in handles.items():
        if paper_id != exclude:
            llm_queue_relay(handle, message)
    append_decision(
        workdir,
        f"- Relayed `{latest.assigned_paper_id}`'s result to "
        f"{[p for p in handles if p != exclude]}.",
    )
