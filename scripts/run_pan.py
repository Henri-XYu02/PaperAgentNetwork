#!/usr/bin/env python
"""Run PAN's deterministic pipeline on a task. Resumable.

    python scripts/run_pan.py --task ada_circle_rect --max-evaluations 10 --budget 5000000
    python scripts/run_pan.py --task ada_circle_rect --resume --max-evaluations 30
    python scripts/run_pan.py --task ada_circle_rect --resume 20260918-125214 --max-evaluations 60

Budget is counted in **candidate evaluations** — the unit AdaEvolve, OpenEvolve,
ShinkaEvolve and CostAda report as `max_iterations` — with a token cap as the
outer safety bound. Everything needed to continue is written to
`runs/<task>-relay/<run_id>/` after every measured report, so a run stopped by
either bound can be topped up later without re-paying for the agent contexts.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pan.experiments.tasks import get_task, use_data_scratch
from pan.orchestration import adapters, pipeline, sandbox
from pan.orchestration.agent import AgentTools
from pan.orchestration.checkpoint import RunPaths, latest_run, load_run, restore_agent, save_run


# The most reserves the selector may hold back; it may choose fewer, or none.
RESERVE_PAPERS = 3


def main() -> int:
    sandbox.require_bwrap()
    use_data_scratch()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--max-evaluations", type=int, default=10)
    parser.add_argument("--budget", type=int, default=5_000_000, help="gross input-token cap")
    parser.add_argument("--papers", type=int, default=3)
    parser.add_argument("--model", default="gpt-5")
    parser.add_argument("--judgement-model", default="gpt-5-mini")
    parser.add_argument("--per-gap-retrieval", action="store_true",
                        help="retrieve literature per open gap rather than per "
                             "task; for open problems whose own statement is "
                             "too broad to search usefully")
    parser.add_argument("--refresh-pool", action="store_true",
                        help="re-query the corpus instead of reusing this task's "
                             "cached candidate pool")
    parser.add_argument("--turn-basis", type=int, default=0,
                        help="size agent turns as if the cap were this (default: "
                             "--max-evaluations). A budget sweep keeps the reported "
                             "turn sizes so extra evaluations buy extra rounds, not "
                             "a longer opening turn")
    parser.add_argument("--keep-abstract-only", action="store_true",
                        help="give agents chosen papers that can be read only as an abstract; "
                             "by default they are dropped and reserves move up")
    # A run id, not only the latest: a task's newest run may be another replicate.
    parser.add_argument("--resume", nargs="?", const="latest", default="",
                        help="continue the task's latest run, or the run with this id")
    args = parser.parse_args()

    task = get_task(args.task)
    if args.resume and args.resume != "latest":
        paths = RunPaths(args.task, run_id=args.resume)
        if not (paths.dir / "state.json").is_file():
            raise SystemExit(f"no run to resume at {paths.dir}")
    else:
        paths = (latest_run(args.task) if args.resume else None) or RunPaths(args.task)
    paths.create()
    state, sessions = load_run(paths) if args.resume else ({}, {})

    if not state:
        task.setup(paths.dir)
    if not state and not task.has_evaluator:
        # No score to seed a leaderboard with; the run keeps a ledger of
        # argument units instead.
        from pan.orchestration import ledger as unit_ledger
        from pan.orchestration.ledger import LEDGER_FILE

        unit_ledger.write_ledger(paths.dir / LEDGER_FILE,
                                 {"units": [], "retracted": []})
    elif not state:
        paths.leaderboard.write_text(json.dumps({
            "task_id": args.task, "has_evaluator": True,
            "entries": [{
                "entry_id": "baseline",
                "score": 0.0,
                "run_scores": [0.0],
                "approach_summary": "EXTERNAL — the benchmark's own starting program.",
                "mechanism": "Unmodified initial_program.py.",
                "contributing_papers": [], "parent_entries": [], "artifact_path": "",
            }],
            "failures": [],
        }, indent=2))

    used = int(state.get("evaluations_used", 0))

    # The decision log is appended across resumptions and never truncated, so
    # without a header a reader (or a later analysis) cannot tell which run a
    # line came from — a stop line from a 10-evaluation run sat above the output
    # of a 50-evaluation one and read as if it belonged to it.
    import time as _time
    with paths.decisions.open("a") as log:
        log.write(
            f"\n## Run segment {_time.strftime('%Y-%m-%dT%H:%M:%S')}"
            f" — {'resumed' if args.resume else 'started'}\n"
            f"- caps: {args.max_evaluations} evaluations "
            f"(used {used} before this segment), {args.budget:,} gross input tokens\n"
            f"- models: agents `{args.model}`, judgement `{args.judgement_model}`\n"
        )

    print(f"run {paths.dir}")
    print(f"task {args.task} | evaluations {used}/{args.max_evaluations} "
          f"| token cap {args.budget:,} | model {args.model}")
    # An open-finding task has no evaluations to spend; tokens are its budget.
    if task.has_evaluator and used >= args.max_evaluations:
        print("evaluation budget already spent; raise --max-evaluations to continue")
        return 0

    adapter = adapters.AdapterState(
        paths.dir, model=args.model, judgement_model=args.judgement_model,
        max_evaluations=args.max_evaluations)
    adapter.evaluations.used = used
    # The opening turn decides the run: across every version its best is
    # 99.7-100% of the final best, and all later rounds add a median +0.04-0.28%.
    # It gets a full share of the budget; later turns keep the half share.
    basis = args.turn_basis or args.max_evaluations
    adapter.turn_limit = -(-basis // (2 * args.papers)) if basis else 0
    adapter.turn_limit_first = -(-basis // args.papers) if basis else 0
    adapters.install(adapter, task=task)

    for paper_id, record in sessions.items():
        adapter.sessions[paper_id] = restore_agent(
            record,
            # Everything a fresh spawn sets (`adapters.llm_start_paper_agent`).
            # Without `candidate_name` a resumed agent's scorings were keyed on
            # whatever file the command line named.
            AgentTools(workdir=(pipeline.agent_workspace(paths.dir, paper_id)
                                if pipeline.agent_workspace(paths.dir, paper_id).is_dir() else paths.dir),
                       evaluation_marker=adapter.evaluation_marker,
                       evaluations=adapter.evaluations, turn_limit=adapter.turn_limit,
                       candidate_name=pipeline.candidate_filename(task, paper_id),
                       _scholar_papers=dict(pipeline.RETRIEVED_SCHOLAR),
                       exact_scores=task.noise_ratio == 0.0,
                       shared_dir=(paths.dir if pipeline.agent_workspace(paths.dir, paper_id).is_dir()
                                   else None)),
            client=adapter.client)
    if sessions:
        print(f"restored {len(sessions)} agent session(s): {sorted(sessions)}")

    config = dataclasses.replace(
        pipeline.Config(), task_name=args.task, first_round_papers=args.papers,
        total_budget=args.budget, max_evaluations=args.max_evaluations,
        reuse_pool=not args.refresh_pool,
        per_gap_retrieval=args.per_gap_retrieval,
    )

    saved_choices: list[dict] = []

    # Accumulated, not replaced. `save_run` overwrites state.json wholesale, and
    # the final checkpoint carries only rounds/status/evaluations_used — so the
    # per-agent `progress` written after every report was wiped at the end of
    # every run, and a resume restarted the escalation ladder from zero turns.
    run_state: dict = dict(state)

    def checkpoint(payload: dict) -> None:
        run_state.update(payload)
        save_run(paths, state={**run_state, "task": args.task,
                               "choices": saved_choices,
                               "usage": adapter.total_usage().as_dict()},
                 sessions=adapter.sessions)

    status = "completed"
    try:
        if state.get("choices"):
            # Re-selecting on resume picked *different* papers and spawned fresh
            # agents beside the restored ones, spending the remaining budget on
            # re-reading. The papers were chosen once; keep them.
            choices = tuple(pipeline.PaperChoice(**c) for c in state["choices"])
            saved_choices.extend(state["choices"])
            # The cached pool also carries the OpenAlex/S2 records; without them a
            # resumed agent assigned such a paper is told it does not exist.
            pipeline.load_pool(args.task)
            adapter.scholar_papers.update(pipeline.RETRIEVED_SCHOLAR)
            print("resumed papers:", [(c.paper_id, c.title[:46]) for c in choices])
        else:
            topics, found, candidates = pipeline.gather_candidates(config, task)
            print(f"topics={topics} pool={found['pool_size']} candidates={len(candidates)}")
            # Papers retrieved from OpenAlex/S2 must reach the agent tools, or
            # an agent assigned one is told the paper does not exist.
            adapter.scholar_papers.update(pipeline.RETRIEVED_SCHOLAR)
            # The single-agent ablation asks for one paper, and the saved choice
            # was made for three. Truncate it rather than calling the selector,
            # which would pick different papers and overwrite the frozen
            # selection every other run reads.
            choices = pipeline.load_selection(args.task, args.papers)
            # Random-paper control: another task's saved team, so the agents get
            # papers chosen the same way but for a different problem.
            papers_from = os.environ.get("PAN_PAPERS_FROM")
            if papers_from:
                pipeline.load_pool(papers_from)
                adapter.scholar_papers.update(pipeline.RETRIEVED_SCHOLAR)
                choices = pipeline.load_selection(papers_from, args.papers)
                print(f"random-paper control: papers from {papers_from}")
            if choices is None:
                for papers in (3, 4, 5):
                    saved = pipeline.load_selection(args.task, papers)
                    if saved and args.papers < len(saved):
                        choices = tuple(saved[:args.papers])
                        print(f"reusing the saved choice: first {args.papers} of {len(saved)} papers")
                        break
            choices = choices or pipeline.select_team(task, candidates, args.papers, RESERVE_PAPERS)
            if not args.keep_abstract_only:
                choices = pipeline.drop_abstract_only(choices)
                if not choices:
                    raise SystemExit("no chosen paper can be read in full: add their PDFs "
                                     "(scripts/select_papers.py lists them) or --keep-abstract-only")
                if len(choices) < args.papers:
                    print(f"only {len(choices)} readable papers for {args.papers} agents")
            saved_choices.extend(dataclasses.asdict(c) for c in choices)
            print("agents:", [(c.paper_id, c.title[:46]) for c in choices[:args.papers]])
            print("reserve:", [(c.paper_id, c.title[:46]) for c in choices[args.papers:]])
        pipeline.execute_rounds(
            config, task, choices, paths.dir, checkpoint=checkpoint,
            evaluations=adapter.evaluations,
            usage_fn=lambda: adapter.total_usage().llm_tokens_in,
            start_round=max(0, int(state.get("rounds", 0) or 0)),
            restored_progress=state.get("progress") if args.resume else None)
    except Exception:
        status = "failed"
        traceback.print_exc()
    finally:
        checkpoint({"rounds": -1, "status": status,
                    "evaluations_used": adapter.evaluations.used})

    print(f"\nstatus {status} | evaluations {adapter.evaluations.used}/{args.max_evaluations}")
    print(f"usage {adapter.total_usage().as_dict()}")

    if not task.has_evaluator:
        # An open-finding run reports tier counts, never a single "solved".
        from pan.orchestration import ledger as unit_ledger
        from pan.orchestration.ledger import LEDGER_FILE

        state = unit_ledger.read_ledger(paths.dir / LEDGER_FILE)
        print("ledger:", unit_ledger.summarise(state))
        for unit in state["units"]:
            if not unit.get("retracted"):
                print(f"   [{unit['unit_id']} {unit['tier']} {unit['kind']}] "
                      f"{unit['claim'][:96]}")
        return 0

    board = json.loads(paths.leaderboard.read_text())
    runs = [e for e in board["entries"] if e["entry_id"] != "baseline"]
    print(f"entries {len(runs)} | failures {len(board['failures'])}")
    for entry in sorted(runs, key=lambda e: -e["score"])[:3]:
        print(f"   {entry['entry_id']} {entry['score']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
