#!/usr/bin/env python
"""Choose each task's papers once, check they can be read, and build their trees.

    python scripts/select_papers.py ada_signal adrs_prism          # choose if not yet chosen
    python scripts/select_papers.py --all                          # check every saved choice
    python scripts/select_papers.py adrs_txn --reselect            # choose again

The choice is saved beside the task's pool (`pipeline.select_team`) and every run
reuses it, so replicates hold the same papers and the selector is paid for once.
`--trees` builds and caches the method tree of each agent's paper now; a reserve
paper's tree is built when it joins a run, and cached from then on.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pan.corpus import paper_text, scholar
from pan.experiments.tasks import get_task
from pan.orchestration import adapters, pipeline

RESERVE_PAPERS = 3                      # as in scripts/run_pan.py


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="*")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--papers", type=int, default=3)
    parser.add_argument("--reselect", action="store_true")
    parser.add_argument("--trees", action="store_true")
    parser.add_argument("--model", default="gpt-5.6-luna")
    args = parser.parse_args()
    # `--all` checks the choices already made; it never pays to make new ones.
    tasks = ([p.name.removesuffix(".selection.json")
              for p in sorted(Path(pipeline.POOL_CACHE).glob("*.selection.json"))]
             if args.all else args.tasks)

    state = adapters.AdapterState(Path("."), model=args.model)
    adapters.install(state)
    unreadable = []
    for name in tasks:
        cached = pipeline.load_pool(name)
        if cached is None:
            print(f"{name}: no cached pool")
            continue
        state.scholar_papers.update(pipeline.RETRIEVED_SCHOLAR)
        if args.reselect:
            pipeline.selection_path(name).unlink(missing_ok=True)
        chosen = pipeline.load_selection(name, args.papers)
        fresh = chosen is None
        if fresh:
            chosen = pipeline.select_team(get_task(name), cached[2], args.papers, RESERVE_PAPERS)
        print(f"\n### {name} ({'chosen now' if fresh else 'saved choice'})")
        for n, choice in enumerate(chosen):
            role = "agent  " if n < args.papers else "reserve"
            paper = paper_text.text(choice.paper_id, pipeline.RETRIEVED_SCHOLAR)
            if paper.abstract_only:
                found = pipeline.RETRIEVED_SCHOLAR.get(choice.paper_id)
                pdf = (scholar._doi_file(found.doi) if found and found.doi
                       else scholar.id_file(choice.paper_id))
                unreadable.append((name, choice.paper_id, pdf))
            tree = ""
            if args.trees and n < args.papers and not paper.abstract_only:
                built = paper_text.build_tree(
                    paper, lambda i, p, s: state.ask(i, p, s, model=args.model), args.model)
                tree = f"tree: {len(built['mechanisms'])} methods"
            print(f"  {role} {choice.paper_id:24s} {len(paper.pages):3d} pages "
                  f"{'ABSTRACT ONLY' if paper.abstract_only else 'full text':13s} {tree:17s} "
                  f"{paper.title[:60]}", flush=True)
    if not unreadable:
        print("\nAll chosen papers can be read in full.")
    else:
        print(f"\nABSTRACT ONLY. Save each PDF under {scholar.PAPER_CACHE} as named, then run this again:")
        for name, paper_id, pdf in unreadable:
            print(f"  {name:30s} {paper_id:24s} {pdf}")
    return 0 if not unreadable else 1


if __name__ == "__main__":
    raise SystemExit(main())
