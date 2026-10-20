#!/usr/bin/env python
"""Build and cache method trees for papers, outside a run.

    python scripts/build_paper_trees.py 0902.0133 openalex:W2161628678
    python scripts/build_paper_trees.py --task autolab_splay        # every paper in its pool

Runs build a paper's tree when its agent starts, so this is only needed to check
tree quality by hand or to pay for a task's trees before a batch of runs. Cached
trees are reused, never rebuilt, unless TREE_VERSION changes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pan.corpus import paper_text
from pan.orchestration import adapters, pipeline


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper_ids", nargs="*")
    parser.add_argument("--task", action="append", default=[],
                        help="add every paper in this task's cached pool")
    parser.add_argument("--model", default="gpt-5.6-luna")
    args = parser.parse_args()

    ids = list(args.paper_ids)
    for pool in Path(pipeline.POOL_CACHE).glob("*.json"):
        pipeline.load_pool(pool.stem)          # registers the pools' OpenAlex records
    for task in args.task:
        ids += [c.paper_id for c in pipeline.load_pool(task)[2]]

    state = adapters.AdapterState(Path("."), model=args.model)
    for paper_id in dict.fromkeys(ids):
        try:
            paper = paper_text.text(paper_id, pipeline.RETRIEVED_SCHOLAR)
        except Exception as exc:
            print(f"{paper_id}: no text ({type(exc).__name__}: {exc})")
            continue
        if paper.abstract_only:
            print(f"{paper_id}: abstract only, no tree")
            continue
        cached = paper_text.tree(paper) is not None
        tree = paper_text.build_tree(
            paper, lambda i, p, s: state.ask(i, p, s, model=args.model), args.model)
        print(f"{paper_id}: {len(paper.pages)} pages, {len(tree['mechanisms'])} methods"
              f"{' (cached)' if cached else ''} — {paper.title[:70]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
