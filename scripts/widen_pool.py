#!/usr/bin/env python
"""Widen a task's cached paper pool: its current candidates plus a fresh retrieval.

    python scripts/widen_pool.py adrs_llm_sql                   # retrieve again and merge
    python scripts/widen_pool.py ada_signal --merge old.json    # merge an archived pool back

Retrieving again replaces nothing. alphaXiv's topic feeds drift between calls, so
a rebuilt pool is a different pool: rebuilding `ada_heilbronn_tri` with search
terms added nine candidates and silently dropped seven, among them the
unit-triangle Heilbronn paper its agents had used best. The union keeps what the
pool had and adds what the task's `search_terms` now find. The previous pool is
archived under `pools_archive/` first.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pan.experiments.tasks import get_task
from pan.orchestration import adapters, pipeline


def union(base: dict, extra: dict) -> dict:
    ids = {c["paper_id"] for c in base["candidates"]}
    merged = dict(base)
    merged["candidates"] = base["candidates"] + [c for c in extra["candidates"]
                                                 if c["paper_id"] not in ids]
    merged["scholar"] = {**(extra.get("scholar") or {}), **(base.get("scholar") or {})}
    merged["topics"] = list(dict.fromkeys(base["topics"] + extra["topics"]))
    return merged


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task")
    parser.add_argument("--merge", help="merge this archived pool file instead of retrieving")
    args = parser.parse_args()

    path = pipeline.pool_path(args.task)
    current = json.loads(path.read_text())
    archive = Path(pipeline.POOL_CACHE).parent / "pools_archive"
    archive.mkdir(exist_ok=True)
    shutil.copy(path, archive / f"{args.task}.{time.strftime('%Y%m%d-%H%M%S')}.json")

    if args.merge:
        extra = json.loads(Path(args.merge).read_text())
    else:
        state = adapters.AdapterState(Path("."), model="gpt-5.6-luna")
        adapters.install(state)
        pipeline.gather_candidates(dataclasses.replace(pipeline.Config(), reuse_pool=False),
                                   get_task(args.task))
        extra = json.loads(path.read_text())
    merged = union(current, extra)
    path.write_text(json.dumps(merged, indent=1))
    print(f"{args.task}: {len(current['candidates'])} + {len(extra['candidates'])} "
          f"-> {len(merged['candidates'])} candidates")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
