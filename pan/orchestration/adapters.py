"""Concrete implementations of the pipeline's model boundary — no codex.

:mod:`pan.orchestration.pipeline` owns the control flow and leaves nine
``llm_*`` functions raising ``NotImplementedError``. This supplies them using
:class:`~pan.orchestration.agent.PaperAgent` for the agent sessions and plain
structured calls for the judgement steps, so a PAN run is a Python process
making API calls rather than a `codex exec` subprocess doing whatever it decides.

Two things this buys beyond removing a dependency:

* **The agent's inner loop is ours.** Its tools, step limit, output truncation
  and write sandbox are code we can change, not prompt text we can only ask
  more firmly about.
* **Token accounting comes from the API response**, per agent, rather than
  being reconstructed from codex rollout files on disk.

``install()`` binds these onto the pipeline module. It is a deliberate seam:
tests substitute fakes by calling the pipeline's functions directly, and nothing
is imported at module load, so importing the pipeline never requires a key.
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
from pathlib import Path
from typing import Any, Sequence


from pan.corpus.alphaxiv import AlphaXivError
from pan.corpus import alphaxiv, paper_text, scholar
from pan.cost.resources import TokenUsage
from pan.orchestration import agent as agent_mod, pipeline
from pan.orchestration.agent import (
    DEFAULT_MODEL, AgentTools, EvaluationBudget, PaperAgent,
)

__all__ = ["install", "AdapterState"]


class AdapterState:
    """Live agent sessions and the running token total for one PAN run.

    The two model slots are separate on purpose. Paper agents read papers and
    write code, which is where capability pays for itself. The manager's
    judgement calls — augment topic slugs, pick papers, phrase a relay, distil an
    entry — are short, structured, and measured at only 5-11% of the manager's
    own budget (itself 22-31% of a run), so a cheaper model there costs little
    quality and is the sensible default.

    The larger saving is not a model choice at all: the manager's dominant cost
    was **waiting** (41-71% of its budget, polling ``wait`` with short timeouts),
    and this architecture has no polling — :func:`llm_wait_for_paper_agent` is a
    direct call into a synchronous loop.
    """

    def __init__(self, workdir: Path, model: str = DEFAULT_MODEL,
                 judgement_model: str | None = None,
                 max_evaluations: int = 0, evaluation_marker: str = "evaluate.py"):
        self.workdir = workdir
        self.model = model
        self.judgement_model = judgement_model or DEFAULT_MODEL
        # One counter for the whole run: the comparison is against the system,
        # not against an individual agent.
        self.evaluations = EvaluationBudget(limit=max_evaluations)
        # Evaluations one work turn may spend; 0 = no per-turn cap.
        self.turn_limit = 0
        # The opening turn's allowance. Across every version the round-1 best is
        # 99.7-100% of a run's final best and everything after it adds a median
        # +0.04 to +0.28%, so the opening turn is worth more of the budget.
        self.turn_limit_first = 0
        self.evaluation_marker = evaluation_marker
        self.sessions: dict[str, PaperAgent] = {}
        # Papers retrieved from OpenAlex/S2 this run, so an agent given one can
        # actually read it rather than being told it does not exist.
        self.scholar_papers: dict[str, Any] = {}
        # What the harness told each agent. These are facts it already holds, so
        # they are never taken from the model's report.
        self.assignments: dict[str, Any] = {}
        # Each agent's working directory (its workspace, or the run directory).
        self.workspaces: dict[str, Path] = {}
        self.client = agent_mod.make_client()
        self.judgement_usage = TokenUsage()
        # Sessions closed by the no-persistence ablation still spent their tokens.
        self.closed_usage = TokenUsage()

    def total_usage(self) -> TokenUsage:
        total = self.judgement_usage + self.closed_usage
        for agent in self.sessions.values():
            total = total + agent.usage
        return total

    def ask(self, instructions: str, prompt: str, schema: dict, model: str = "") -> dict:
        """A single structured judgement call — no tools, no session."""
        response = self.client.responses.create(
            model=model or self.judgement_model, instructions=instructions, input=prompt,
            text={"format": {"type": "json_schema", "name": "judgement",
                             "schema": schema, "strict": True}},
        )
        usage = response.usage
        self.judgement_usage = self.judgement_usage + TokenUsage(
            llm_tokens_in=usage.input_tokens or 0,
            llm_tokens_out=usage.output_tokens or 0,
        )
        return json.loads(response.output_text)


# Per candidate in the selector's listing. Abstracts run a median ~1,000
# characters; this bounds a pool of 16-30 without cutting ordinary ones.
ABSTRACT_LIMIT = 2_000


NO_LOCAL_RUN_NOTE = """

This run does not execute programs locally. Running python -- directly, through a
heredoc, with -c, or to compile-check -- will refuse; the scoring command is the
only way to execute your candidate. Reading, editing, searching and inspecting
files all work as usual, and the evaluator tells you what failed when a candidate
is invalid. Budget accordingly: a candidate you cannot try out first still costs
an evaluation when you score it, so reason the edit through before you submit."""

GRADER_NOTE = """

The grader is not readable in this run: `evaluate.py` and the files it uses read
as empty or as a scoring client, and the benchmark's data is out of reach. You
score exactly as described in the task and read the number it prints, and
`initial_program.py` shows the signatures, return types and EVOLVE-BLOCK markers
your submission must keep. Do not spend turns trying to read the grader -- work
from the objective as the task states it, your own reasoning, and what your own
measurements tell you.

Do not look for existing solutions to this task. Never search the filesystem, the
web, other runs or other people's code for published answers, record tables or
best-known constructions to copy: a program built that way is not your result,
even if it scores. The only outside source you may use is the literature you
read through the paper tools. Your commands have no network and see nothing
beyond your working directory, so such a search finds nothing and costs a turn."""

NO_PAPER_INSTRUCTIONS = """You are one independent route on this task: build a program that scores well.

When something will not build, that is the problem to solve, not to route around:
do not substitute an unrelated library call and report it as your method. Measure
before and after. Report honestly, including negative results.

Never re-score a file you have not changed: it is refused, costs a turn, and returns
the number you already have.

Once something works, improve it with `apply_diff` rather than rewriting the file.
A rewrite throws away the parts that were already earning the score, which is the
usual way a good result gets lost. Use `write_file` to create a solution; use
`apply_diff` to evolve one."""


SUBAGENT_INSTRUCTIONS = """You own exactly one paper and must make its method work on the task.

Confirm your paper first with pan_get_paper and compare the title you were given;
if they differ, say so and report the id you actually used. Then call
pan_get_full_text with your paper id: it returns an index of every method the paper
describes, each with the pages it is on. Open the pages of the method you will
implement with pan_get_full_text(paper_id, pages="..."), read them in full, and
build from what they say. Cite the page when you claim the paper says something —
if you are unsure whether it does, say you are unsure rather than inventing it.

Some papers are only available as an abstract. `pan_get_full_text` says which you
got: full text, an open-access PDF, or `ABSTRACT ONLY`. If you have the abstract
alone, say so every time you use the paper, cite it as an abstract-level
reference, and do not describe its proofs, constructions or parameters — you
cannot see them, and inventing them is the failure this instruction exists to
prevent.

When the paper's code will not build, that is the problem to solve, not to route
around: do not substitute an unrelated library call and report it as your paper's
method. Measure before and after. Report honestly, including negative results.

Never re-score a file you have not changed: it is refused, costs a turn, and returns
the number you already have.

Once something works, improve it with `apply_diff` rather than rewriting the file.
A rewrite throws away the parts that were already earning the score, which is the
usual way a good result gets lost. Use `write_file` to create a solution; use
`apply_diff` to evolve one."""


def top_up_measurements(agent, task, min_runs: int, *, maximising: bool) -> None:
    """Re-score the agent's best artifact until it has `min_runs` measurements.

    KernelBench's protocol is "measure the chosen kernel repeatedly and report
    the median", which defends against a contention spike. Agents do not follow
    it — they score several different candidates once each — so no artifact ever
    reaches the count and every report was rejected. Enforcing it here makes the
    protocol structural instead of a request.

    Harness re-scores: they skip the unchanged-file guard (which capped this at
    2 of 3, since the second re-score of the same copy was refused) and are not
    charged, because repeating a measurement produces no new candidate.
    """
    history = list(getattr(agent.tools, "scored_history", []))
    if not history or task is None:
        return
    counts: dict[str, list[float]] = {}
    for digest, score in history:
        counts.setdefault(digest, []).append(float(score))
    best_digest = (max if maximising else min)(
        counts, key=lambda d: sorted(counts[d])[len(counts[d]) // 2])
    frozen = dict(getattr(agent.tools, "scored_artifacts", {}))
    target = frozen.get((max if maximising else min)(counts[best_digest]))
    if target is None:
        return

    command = getattr(task, "evaluate_command", "").split("#")[0].strip()
    parts = [Path(target).name if p.startswith("<") else p for p in command.split()]
    scored = agent.tools.workdir / Path(target).name
    while len(counts[best_digest]) < min_runs:
        if Path(target).resolve() != scored.resolve():
            shutil.copy(target, scored)
        before = len(agent.tools.observed_scores)
        agent.tools.exec_command(" ".join(parts), harness=True)
        if len(agent.tools.observed_scores) == before:
            return                       # the evaluator stopped producing scores
        counts[best_digest].append(float(agent.tools.observed_scores[-1]))


def best_repeated_group(history, *, maximising: bool, minimum: int):
    """The best artifact measured at least `minimum` times, and its median.

    `history` is (digest, score) in measurement order, so runs of the same bytes
    group together however the agent interleaved its work.
    """
    groups: dict[str, list[float]] = {}
    for digest, score in history:
        groups.setdefault(digest, []).append(float(score))
    eligible = [runs for runs in groups.values() if len(runs) >= minimum]
    if not eligible:
        return None
    medians = [(sorted(runs)[len(runs) // 2], runs) for runs in eligible]
    median, runs = (max if maximising else min)(medians, key=lambda pair: pair[0])
    return runs, median


def start_turn(agent, limit: int | None = None) -> None:
    """A new work turn gets a fresh per-turn evaluation allowance."""
    tools = getattr(agent, "tools", None)
    if tools is not None:
        tools.turn_used = 0
        if limit is not None:
            tools.turn_limit = limit


def install(state: AdapterState, task: Any = None) -> None:
    """Bind concrete implementations onto the pipeline's model boundary."""

    def task_is_maximising(handle) -> bool:
        return getattr(task, "higher_is_better", True)

    min_runs = int(getattr(task, "min_runs", 1) or 1)

    def llm_choose_additional_topics(task_description: str, mapper_topics: Sequence[str]):
        result = state.ask(
            "You choose arXiv topic slugs for a literature search.",
            f"Task:\n{task_description}\n\nA topic mapper returned: {list(mapper_topics)}.\n"
            "It reads topics off keyword-search hits, so it can miss specialist "
            "arXiv categories the search did not reach. Add the slugs it missed.",
            {"type": "object", "properties": {
                "added_topics": {"type": "array", "items": {"type": "string"}},
                "reason": {"type": "string"}},
             "required": ["added_topics", "reason"], "additionalProperties": False},
        )
        return pipeline.TopicJudgement(
            added_topics=tuple(result["added_topics"]), reason=result["reason"])

    def llm_select_papers(task_description: str, candidates, count: int, *, reserve=False,
                          context=""):
        def summary(c) -> str:
            try:
                return paper_text.abstract(c.paper_id, state.scholar_papers) or c.abstract
            except Exception:
                return c.abstract          # an unreachable record must not end selection
        listing = "\n".join(
            f"{c.paper_id} [{c.source}{', abstract only' if pipeline.abstract_only(c.paper_id) else ''}] "
            f"{c.title} :: {summary(c)[:ABSTRACT_LIMIT]}" for c in candidates)
        result = state.ask(
            "You select research papers whose methods can bear on a concrete task.",
            f"Task:\n{task_description}\n\nCandidates:\n{listing}\n\n"
            + (f"The run has stalled on this approach: {context}\nPrefer papers "
               "whose mechanism differs from it.\n\n" if context else "")
            + (f"Choose UP TO {count} papers to hold in reserve, to replace an agent "
               "that stops producing. Choose only papers whose method could "
               "plausibly produce a better solution to this task; choose none if "
               "none qualify — an empty reserve is better than a weak one. "
               if reserve else f"Choose exactly {count}. ")
            + "Prefer papers that contribute a method you could implement: an "
            "algorithm, construction, data structure or heuristic stated concretely "
            "enough to build. Reject surveys and reviews, position papers, "
            "benchmarks and datasets, papers whose contribution is an empirical "
            "finding or an analysis with no method to implement, and bounds-only "
            "theory that gives no construction. "
            "Papers marked abstract only cannot be read past their abstract; "
            "when two are comparably relevant, prefer the one that can be read. "
            "Prefer different mechanisms over different "
            "topics, and at most one paper per lineage (a method and its -2/-3 "
            "successor attack the same bottleneck). Reject anything whose method "
            "cannot plausibly apply, however well it matches by topic — including "
            "any paper describing a search, optimisation or agent *framework* "
            "(an AlphaEvolve-like system, an LLM agent harness, a benchmark): it "
            "offers no mechanism for this problem, only another searcher.",
            {"type": "object", "properties": {
                "selected": {"type": "array", "items": {"type": "object", "properties": {
                    "paper_id": {"type": "string"}, "title": {"type": "string"},
                    "reason": {"type": "string"}, "lineage": {"type": "string"}},
                    "required": ["paper_id", "title", "reason", "lineage"],
                    "additionalProperties": False}},
                "rejected": {"type": "array", "items": {"type": "object", "properties": {
                    "paper_id": {"type": "string"}, "title": {"type": "string"},
                    "reason": {"type": "string"}, "lineage": {"type": "string"}},
                    "required": ["paper_id", "title", "reason", "lineage"],
                    "additionalProperties": False}}},
             "required": ["selected", "rejected"], "additionalProperties": False},
            # The agent model, not the judgement model: which papers a run gets is
            # the decision the rest of the run is built on.
            model=state.model,
        )
        make = lambda d: pipeline.PaperChoice(**d)
        return pipeline.PaperSelection(
            selected=tuple(make(d) for d in result["selected"]),
            rejected=tuple(make(d) for d in result["rejected"]))

    def llm_start_paper_agent(request):
        """Start an agent, or pick up one restored from a checkpoint.

        Overwriting a restored session was the resume bug: the transcript was
        loaded off disk and then thrown away by a fresh spawn, so a topped-up run
        spent its remaining evaluations re-reading papers it had already read.
        """
        existing = state.sessions.get(request.paper_id)
        if existing is not None:
            start_turn(existing, state.turn_limit)
            existing.send(
                f"Resuming. The bar is now {request.current_bar}. You already have "
                "your paper and your earlier work in this conversation — do not "
                "start over. Continue from where you left off, measure, and report."
            )
            return pipeline.AgentHandle(session_id=request.paper_id,
                                        paper_id=request.paper_id)

        if not pipeline.NO_PAPERS:
            # The paper's method index, built once per paper and cached across
            # runs. A failure costs the agent its index, not its paper: the pages
            # stay readable. API errors at agent start have ended a run before.
            try:
                paper = paper_text.text(request.paper_id, dict(state.scholar_papers))
                if not paper.abstract_only:
                    paper_text.build_tree(
                        paper, lambda i, p, s: state.ask(i, p, s, model=state.model),
                        state.model)
            except Exception as exc:
                print(f"method index for {request.paper_id} not built: "
                      f"{type(exc).__name__}: {exc}", flush=True)

        run_dir = Path(request.workdir)
        workdir, shared = run_dir, None
        from pan.experiments.tasks import TASKS

        spec = TASKS.get(request.task_name)
        # Ablation of the v9 isolation: back to one shared run directory, to
        # test whether isolation is what costs v9/v10 the tasks where one
        # agent's construction used to spread to the others.
        isolate = not os.environ.get("PAN_SHARED_WORKSPACE")
        if isolate and spec is not None and spec.setup is not None:
            # Its own workspace, built by the task's setup: the harness, data and
            # seed are pristine copies, and no other agent's candidate is in reach.
            workdir, shared = pipeline.agent_workspace(run_dir, request.paper_id), run_dir
            if not (workdir / "evaluate.py").exists():
                workdir.mkdir(parents=True, exist_ok=True)
                spec.setup(workdir)
        instructions = NO_PAPER_INSTRUCTIONS if pipeline.NO_PAPERS else SUBAGENT_INSTRUCTIONS
        if agent_mod.NO_LOCAL_RUN:
            instructions += NO_LOCAL_RUN_NOTE
        # Told up front: an agent that learns it by being refused spends turns on
        # it and may read the harness as broken.
        instructions += GRADER_NOTE
        agent = PaperAgent(
            instructions,
            AgentTools(workdir=workdir,
                       evaluation_marker=state.evaluation_marker,
                       evaluations=state.evaluations,
                       candidate_name=request.candidate_path or "",
                       turn_limit=state.turn_limit_first or state.turn_limit,
                       _scholar_papers=dict(state.scholar_papers),
                       exact_scores=getattr(task, "noise_ratio", None) == 0.0,
                       shared_dir=shared),
            model=state.model,
        )
        state.sessions[request.paper_id] = agent
        state.assignments[request.paper_id] = request
        state.workspaces[request.paper_id] = workdir
        own_file = ""
        if request.candidate_path:
            candidate = workdir / request.candidate_path
            seed = workdir / ((spec.seed_artifact if spec else "") or "_none_")
            if not candidate.exists() and seed.is_file():
                candidate.write_text(seed.read_text())
            own_file = (
                f"\n\n**Your candidate file is `{request.candidate_path}`.** It is "
                "yours alone. This working directory is yours too: other agents work "
                "in their own directories, which are off-limits — do not read or copy "
                "them. Edit and score only your candidate, and never edit "
                "another agent's candidate or the task's seed file."
                if isolate else
                f"\n\n**Your candidate file is `{request.candidate_path}`.** Edit and "
                "score only your candidate, and never edit another agent's candidate "
                "or the task's seed file."
            )
        agent.send(
            (f"Your route id: {request.paper_id}\n" if pipeline.NO_PAPERS else
             f"Your paper: {request.paper_id} — {request.paper_title}\n")
            + f"Working directory: {workdir}\n"
            f"Current bar to beat: {request.current_bar}\n"
            f"Measurements required: {request.min_runs}{own_file}\n\n"
            f"{request.task_description}"
            + (f"\n\n{request.briefing}" if request.briefing else "")
            # A newcomer's briefing carries its own instruction; breadth would
            # spend its few evaluations on a second family.
            + ("" if request.briefing else f"\n\n{pipeline.BREADTH_INSTRUCTION}")
        )
        return pipeline.AgentHandle(session_id=request.paper_id, paper_id=request.paper_id)

    def llm_wait_for_open_unit(handle):
        """Ask for an argument unit — the open-finding counterpart of a report.

        Nothing here is a measurement, so nothing is restored from harness
        state except the paper the agent actually owns. The tier is *not* asked
        for: the agent states its claim and the ledger's verifier decides how
        strongly it is established.
        """
        agent = state.sessions[handle.paper_id]
        answer = agent.send(
            "Submit your argument unit now. State: its kind (lemma, case, "
            "counterexample, reduction, negative); the claim, stated precisely; "
            "the argument for it; where in your paper the mechanism comes from; "
            "and the unit ids you depend on, if any. A negative result with a "
            "clear reason is a real submission — do not inflate a claim you "
            "have not argued. Set theorem_strength_gap when your route ends at "
            "a statement as hard as the original problem: a reduction to an "
            "equally hard lemma is not progress, and saying so is worth more "
            "than presenting it as one. List in `gaps` every sub-statement your "
            "argument needs but does not prove, each stated precisely enough "
            "that someone else could work on it alone — a named gap is how the "
            "run finds literature for it.")
        result = state.ask(
            "You convert an agent's free-text report into the required record.",
            "Agent report:\n" + answer,
            {"type": "object", "properties": {
                "kind": {"type": "string",
                         "enum": ["lemma", "case", "counterexample",
                                  "reduction", "negative"]},
                "claim": {"type": "string"},
                "argument": {"type": "string"},
                "provenance": {"type": "string"},
                "depends_on": {"type": "array", "items": {"type": "string"}},
                "label": {"type": "string",
                          "enum": ["complete", "complete-unverified", "partial",
                                   "refuted", "dead-end"]},
                "theorem_strength_gap": {"type": "boolean"},
                "gaps": {"type": "array", "items": {"type": "string"},
                         "description": "sub-statements this unit needs but "
                                        "does not prove, each stated precisely "
                                        "enough to be worked on alone"}},
             "required": ["kind", "claim", "argument", "provenance",
                          "depends_on", "label", "theorem_strength_gap", "gaps"],
             "additionalProperties": False},
        )
        result["paper_id"] = handle.paper_id
        result["depends_on"] = tuple(result.get("depends_on") or ())
        result["gaps"] = tuple(result.get("gaps") or ())
        return result

    def llm_decompose_gaps(problem: str, ledger_state: dict) -> dict:
        live = [u for u in ledger_state["units"] if not u.get("retracted")]
        held = "\n".join(
            f"[{u['unit_id']} {u['tier']} {u['kind']}"
            + (" BLOCKED" if u.get("blocked") else "") + f"] {u['claim'][:220]}"
            for u in live) or "nothing proved yet"
        declared = sorted({g for u in live for g in (u.get("gaps") or ()) if g.strip()})
        return state.ask(
            "You maintain the decomposition of an open mathematical problem.",
            f"PROBLEM:\n{problem[:3000]}\n\nHELD:\n{held}\n\n"
            f"GAPS THE AGENTS DECLARED:\n" + ("\n".join(declared) or "none") + "\n\n"
            "Produce the canonical gap list. Merge gaps that are the same "
            "statement worded differently. Add any gap the run needs that "
            "nobody has articulated. Mark a gap dead when it is as hard as the "
            "original problem or its route is exhausted — a reduction to an "
            "equally hard lemma is not progress. State each gap precisely "
            "enough that one person could work on it alone, and set `blocking` "
            "to how many held units depend on it.",
            {"type": "object", "properties": {
                "gaps": {"type": "array", "items": {"type": "object", "properties": {
                    "gap_id": {"type": "string"},
                    "text": {"type": "string"},
                    "status": {"type": "string", "enum": ["open", "dead"]},
                    "blocking": {"type": "integer"},
                    "reason": {"type": "string"}},
                    "required": ["gap_id", "text", "status", "blocking", "reason"],
                    "additionalProperties": False}}},
             "required": ["gaps"], "additionalProperties": False},
        )

    def llm_assemble_units(problem: str, units: list[dict]) -> dict:
        listing = "\n\n".join(
            f"[{u['unit_id']} {u['tier']}] CLAIM: {u['claim'][:300]}\n"
            f"ARGUMENT: {u['argument'][:600]}" for u in units)
        return state.ask(
            "You assemble proved fragments into a larger argument, or say they "
            "do not compose.",
            f"PROBLEM:\n{problem[:2000]}\n\nUNITS:\n{listing}\n\n"
            "Do any of these compose into something stronger? The check is "
            "compatibility, not concatenation: if one unit uses another's "
            "lemma, verify its usage satisfies that lemma's stated hypotheses. "
            "If they do not compose, say so — that is the more common answer "
            "and a wrong assembly is worse than none.",
            {"type": "object", "properties": {
                "composes": {"type": "boolean"},
                "claim": {"type": "string"},
                "argument": {"type": "string"},
                "depends_on": {"type": "array", "items": {"type": "string"}},
                "reason": {"type": "string"}},
             "required": ["composes", "claim", "argument", "depends_on", "reason"],
             "additionalProperties": False},
        )

    def llm_audit_unit(handle, unit: dict) -> dict:
        """Ask an agent to break someone else's argument.

        Adversarial by construction: the tier this can raise means "two readers,
        one of them hostile", not "nobody objected".
        """
        answer = state.sessions[handle.paper_id].send(
            "Audit this argument adversarially. Your job is to break it, not to "
            "be agreeable. Look for: an unproved step called routine, a "
            "hypothesis used but never established, a case left out, a circular "
            "use of the statement being proved, or a quantifier that shifts.\n\n"
            f"CLAIM: {unit['claim']}\n\nARGUMENT: {unit['argument']}\n\n"
            "If it holds, say so plainly — a clean audit is a real outcome. If "
            "it does not, state the single most serious flaw concretely.")
        return state.ask(
            "You convert an adversarial audit into a verdict.",
            answer,
            {"type": "object", "properties": {
                "flaw": {"type": "string",
                         "description": "the flaw, or empty if the argument holds"},
                "reasoning": {"type": "string"}},
             "required": ["flaw", "reasoning"], "additionalProperties": False},
        )

    def llm_wait_for_paper_agent(handle):
        """The loop is synchronous, so 'waiting' is asking for the final report.

        Numbers come from the evaluator, not from the model. The harness ran
        every scoring command and captured its stdout, so `observed_scores` is
        ground truth; the extraction call supplies prose only, and is trusted for
        a score solely when no evaluation was observed at all.
        """
        agent = state.sessions[handle.paper_id]
        result = state.ask(
            "You convert an agent's free-text report into the required record.",
            "Agent report:\n" + agent.send(
                "Report your result now in the required fields: your proposal, the "
                "mechanism argument, the artifact path, every measurement, any "
                "finding, and where each part of your change came from — another "
                "agent's program, or new. Leave the paper id fields empty."
                if pipeline.NO_PAPERS else
                "Report your result now in the required fields: assigned and resolved "
                "paper id, whether identity was confirmed, your proposal, the mechanism "
                "argument, the artifact path, every measurement, any finding, and "
                "where each part of your change came from — your paper, another "
                "agent's program, or new."),
            {"type": "object", "properties": {
                "assigned_paper_id": {"type": "string"},
                "resolved_paper_id": {"type": "string"},
                "paper_title": {"type": "string"},
                "identity_confirmed": {"type": "boolean"},
                "proposal": {"type": "string"},
                "mechanism_argument": {"type": "string"},
                "artifact_path": {"type": "string"},
                "measured_score": {"type": "number"},
                "run_scores": {"type": "array", "items": {"type": "number"}},
                "finding": {"type": "string"},
                "provenance": {"type": "string"}},
             "required": ["assigned_paper_id", "resolved_paper_id", "paper_title",
                          "identity_confirmed", "proposal", "mechanism_argument",
                          "artifact_path", "measured_score", "run_scores", "finding",
                          "provenance"],
             "additionalProperties": False},
        )
        # Facts the harness already knows are restored over whatever the model
        # wrote. It was observed returning an id with the paper's title appended
        # — "2602.02570 — \u201cAn Improved Quasi-Physical\u2026\u201d" — in three
        # separate runs, which would mis-key routing and mis-credit an entry.
        request = state.assignments.get(handle.paper_id)
        result["assigned_paper_id"] = handle.paper_id
        if request is not None and request.candidate_path:
            # Absolute: the file lives in the agent's workspace, and the report is
            # validated against the run directory.
            result["artifact_path"] = str(state.workspaces.get(handle.paper_id, Path(request.workdir))
                                          / request.candidate_path)

        # Identity is checkable, so check it rather than believing the claim.
        # The *title* is resolved from the paper this agent was actually given,
        # never from the id it reports: an agent reported another live agent's
        # paper id and the winning entry was credited to a paper whose own agent
        # had scored 0.0 three times.
        resolved = str(result.get("resolved_paper_id") or handle.paper_id).split()[0]
        result["resolved_paper_id"] = resolved
        result["identity_confirmed"] = resolved == handle.paper_id
        try:
            # A non-arXiv paper has no alphaXiv record; the title recorded at
            # assignment is the authority for it.
            result["paper_title"] = (
                getattr(request, "paper_title", "") or result.get("paper_title", "")
                if scholar.is_scholar_id(handle.paper_id)
                else alphaxiv.get_paper(handle.paper_id).title)
        except AlphaXivError:
            pass

        # This turn's measurements only. The session-wide maximum re-reported an
        # agent's old best whenever a turn found nothing better: all 16
        # `ada_heilbronn_tri` "failures" were the same number, and the attempt
        # each turn actually made was never recorded.
        tools = agent.tools
        since = getattr(tools, "reported_upto", 0)
        observed = list(getattr(tools, "observed_scores", []))[since:]
        if observed:
            better = max if task_is_maximising(handle) else min
            runs, score = observed, better(observed)
            if min_runs > 1:
                # A repeated-measurement task reports the median of one
                # artifact's runs (§3.3). Taking the max across everything the
                # agent scored contradicted that rule, so `validate_report`
                # rejected every KernelBench report the harness derived —
                # kb_gemm_reduce and kb_reduction_chain both ended 0 entries.
                #
                # Asking agents to repeat the measurement did not work either:
                # they score several different candidates once each, so no
                # artifact ever reaches `min_runs`. The protocol is the
                # harness's job, so top the best artifact up here.
                top_up_measurements(agent, task, min_runs,
                                    maximising=task_is_maximising(handle))
                observed = list(agent.tools.observed_scores)[since:]
                runs, score = best_repeated_group(
                    agent.tools.scored_history,
                    maximising=task_is_maximising(handle),
                    minimum=min_runs) or (observed, better(observed))
            # No in-run re-score. Admitting on the worse of two draws held PAN's
            # running best to a stricter standard than the baselines' searches,
            # which select on single measurements. Reported figures are single
            # recorded draws for every system; a suspicious one is audited
            # (`scripts/audit_result.py`). `adrs_txn` re-score pairs since 2026-09-11 are
            # nearly all identical — its evaluator is deterministic; the old
            # 3984 -> ~3100 was one program with unseeded random restarts.
            result["run_scores"] = tuple(runs)
            result["measured_score"] = score
            frozen = dict(getattr(agent.tools, "scored_artifacts", {})).get(
                result["measured_score"])
            if frozen:
                result["measured_artifact"] = frozen
        else:
            # Nothing was measured under our eyes. The model's own figure is
            # kept for the failure record, but flagged so it cannot be admitted.
            result["run_scores"] = tuple(result["run_scores"])
            result["harness_observed"] = False
        tools.reported_upto = len(getattr(tools, "observed_scores", []))
        return pipeline.WorkerReport(**result)

    def llm_ask_agent(handle, message: str) -> str:
        """A discussion or retirement turn: prose only, never collected.

        §1 — a discussion produces a hypothesis, never an entry — so scoring is
        refused here rather than measured and lost; the follow-up work turn is
        where the hypothesis is measured, and that turn is collected.
        """
        agent = state.sessions[handle.paper_id]
        tools = getattr(agent, "tools", None)
        if tools is not None:
            tools.refuse_scoring = ("this is a discussion turn, which is not "
                                    "collected as a report. Propose; the next work "
                                    "turn is where you measure.")
        try:
            return agent.send(message)
        finally:
            if tools is not None:
                tools.refuse_scoring = ""

    # Relays wait for the agent's next routed work turn. Sending one ran a full,
    # synchronous turn for every other agent: they measured things, spending
    # the shared budget outside the router's control, and the loop never asked
    # for those results — an `adrs_txn` agent's 3846.15 was measured in a relay
    # turn and lost, and 9 completed runs lost their best measurement this way.
    queued: dict[str, list[str]] = {}

    def llm_queue_relay(handle, relay: str) -> None:
        queued.setdefault(handle.paper_id, []).append(relay)

    def llm_continue_agent(handle, instruction: str) -> None:
        news = queued.pop(handle.paper_id, [])
        if news:
            instruction = ("While you were idle, other agents reported:\n\n"
                           + "\n\n".join(news) + "\n\n---\n\n" + instruction)
        if pipeline.NO_PERSIST:
            old = state.sessions.pop(handle.paper_id)
            state.closed_usage = state.closed_usage + old.usage
            request = state.assignments[handle.paper_id]
            bar = pipeline.current_best(pipeline.read_board(state.workdir / "leaderboard.json"),
                                        task_is_maximising(handle))
            pipeline.llm_start_paper_agent(dataclasses.replace(
                request, current_bar=bar,
                briefing=("You are starting fresh on this run: you have no memory of "
                          "earlier turns. Your own earlier work is summarised below and "
                          "your candidate file holds your latest program.\n\n" + instruction)))
            return
        start_turn(state.sessions[handle.paper_id], state.turn_limit)
        state.sessions[handle.paper_id].send(instruction)

    def llm_distil_entry(report):
        result = state.ask(
            "You write leaderboard entries other agents read to judge composability.",
            f"Report:\n{report.proposal}\n\nMechanism:\n{report.mechanism_argument}\n\n"
            "Distil, do not copy. `mechanism` must name the specific bottleneck "
            "attacked, causally and concretely.",
            {"type": "object", "properties": {
                "approach_summary": {"type": "string"}, "mechanism": {"type": "string"},
                "built_on_prior_art": {"type": "boolean"}},
             "required": ["approach_summary", "mechanism", "built_on_prior_art"],
             "additionalProperties": False},
        )
        return pipeline.EntryNarrative(**result)

    for name, function in locals().items():
        if name.startswith("llm_"):
            setattr(pipeline, name, function)
