#!/usr/bin/env python
"""Look again for the full text of every abstract-only paper in the task pools.

    python scripts/fetch_papers.py ada_signal adrs_prism ...     # given task pools
    python scripts/fetch_papers.py --all                         # every cached pool

A pool records, once, whether each OpenAlex paper can be read past its abstract.
When `scholar.fetch_pages` gains a source, papers recorded as abstract-only are
never tried again unless something asks; this does. A recovered paper's text is
cached (`paper_text`), its PDF kept under `$PAN_DATA/papers` by DOI, and the pool
updated so selection sees it as readable. What is still abstract-only is listed
with its DOI: a PDF saved as `$PAN_DATA/papers/<doi with / as _>.pdf` is read by
the local-copy tier.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pan.corpus import paper_text, scholar
from pan.orchestration import pipeline


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="*")
    parser.add_argument("--all", action="store_true", help="every cached pool")
    args = parser.parse_args()
    tasks = ([p.stem for p in sorted(Path(pipeline.POOL_CACHE).glob("*.json"))]
             if args.all else args.tasks)

    recovered, remaining = [], []
    for task in tasks:
        cached = pipeline.load_pool(task)
        if cached is None:
            print(f"{task}: no cached pool")
            continue
        topics, found, candidates = cached
        changed = False
        for candidate in candidates:
            paper = pipeline.RETRIEVED_SCHOLAR.get(candidate.paper_id)
            if paper is None or paper.full_text is not False:
                continue
            text = paper_text.text(candidate.paper_id, pipeline.RETRIEVED_SCHOLAR)
            time.sleep(3)                     # arXiv asks for 3 s between queries
            if text.abstract_only:
                remaining.append((task, paper))
                continue
            pipeline.RETRIEVED_SCHOLAR[candidate.paper_id] = replace(paper, full_text=True)
            recovered.append((task, paper, text))
            changed = True
            print(f"recovered {task:28s} {paper.paper_id:24s} {len(text.pages):3d} pages "
                  f"— {text.how[:70]}", flush=True)
        if changed:
            pipeline.save_pool(task, topics, found, candidates)

    print(f"\n{len(recovered)} recovered, {len(remaining)} still abstract-only.")
    if remaining:
        print(f"\nStill abstract-only — save a PDF as {scholar.PAPER_CACHE}/<file> to add it:")
        for task, paper in remaining:
            file = scholar._doi_file(paper.doi) if paper.doi else "(no DOI)"
            print(f"  {task:28s} {paper.published or '':5s} {file:45s} {paper.title[:60]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
