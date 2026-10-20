"""A paper's text by page, and a tree of the methods it describes.

Agents used to get a paper in one tool call, cut to its first and last 10k
characters: in the v11 runs 83% of reads lost a median 72% of the paper from the
middle, where methods are described, and 13% got the abstract alone. Now an agent is given the tree first — each method the paper contributes,
with the pages that describe it — and opens those pages whole.

Both are cached on disk by paper id: the text so a page read never refetches, the
tree so a paper is parsed once for every run and task that draws it. The tree is
task-independent by construction, which is what makes that cache valid.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from pan import PAPER
from pan.corpus import alphaxiv, scholar

CACHE = PAPER / "cache"
# Bump when the prompt or schema changes: a cached tree built by an older prompt
# is rebuilt rather than served.
TREE_VERSION = 1
# Bump when `scholar.fetch_pages` gains a source: a paper cached as abstract-only
# under an older fetcher is fetched again; one with full text never needs to be.
FETCH_VERSION = 2
# The agent's tool output is cut above 20k characters (`agent.MAX_TOOL_OUTPUT`);
# a page read stays under it so nothing is elided from the middle again.
PAGE_BUDGET = 18_000
# Input bound for the tree call. The longest paper in the v11 runs was ~230k
# characters; this leaves room while stopping a scanned book from filling a prompt.
TREE_INPUT_LIMIT = 400_000


@dataclass(frozen=True)
class PaperText:
    paper_id: str
    title: str
    how: str
    pages: tuple[str, ...]

    @property
    def abstract_only(self) -> bool:
        return self.how.startswith("ABSTRACT ONLY")


def _path(kind: str, paper_id: str) -> Path:
    return CACHE / kind / (re.sub(r"[^A-Za-z0-9._-]", "_", paper_id) + ".json")


def _write(path: Path, payload: str) -> None:
    # Parallel lanes build caches at once, and two tasks can draw the same paper:
    # a reader must never see another lane's half-written file.
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(payload)
    os.replace(temp, path)


def text(paper_id: str, scholar_papers: dict | None = None) -> PaperText:
    path = _path("text", paper_id)
    found = (scholar_papers or {}).get(paper_id) if scholar.is_scholar_id(paper_id) else None
    cached = json.loads(path.read_text()) if path.is_file() else None
    # An abstract-only entry is stale once the fetcher has gained a source or a
    # PDF has been put in `scholar.PAPER_CACHE` for it since.
    stale = cached is not None and cached["how"].startswith("ABSTRACT ONLY") and (
        cached.get("fetch_version", 1) < FETCH_VERSION
        or (found is not None and scholar._local_copy(found) is not None))
    if cached and not stale:
        return PaperText(cached["paper_id"], cached["title"], cached["how"],
                         tuple(cached["pages"]))
    if scholar.is_scholar_id(paper_id):
        if found is None:
            raise LookupError(f"{paper_id}: not in this run's retrieved set; it can "
                              "only be read if it was selected for you.")
        pages, how = scholar.fetch_pages(found)
        paper = PaperText(paper_id, found.title, how, tuple(pages))
    else:
        card = alphaxiv.get_paper(paper_id)
        full = alphaxiv.get_full_text(card.version_id)
        paper = PaperText(paper_id, card.title, "full text via alphaXiv", full.pages)
    _write(path, json.dumps({"paper_id": paper.paper_id, "title": paper.title,
                             "how": paper.how, "pages": list(paper.pages),
                             "fetch_version": FETCH_VERSION}))
    return paper


def abstract(paper_id: str, scholar_papers: dict | None = None) -> str:
    """The paper's own abstract, for the selector.

    A pooled alphaXiv candidate carries a search-result snippet, not its abstract —
    a median 164 characters such as "Jan 6, 2026 • Next, we discuss some possible
    ways to ...", sometimes a sentence about a different paper it cites — and the
    selector chose papers from that and a title.
    """
    if scholar.is_scholar_id(paper_id):
        found = (scholar_papers or {}).get(paper_id)
        return found.abstract if found is not None else ""
    path = _path("abstract", paper_id)
    if path.is_file():
        return json.loads(path.read_text())["abstract"]
    text = alphaxiv.get_paper(paper_id).abstract
    _write(path, json.dumps({"paper_id": paper_id, "abstract": text}))
    return text


TREE_INSTRUCTIONS = """You index a research paper for an engineer who will implement its methods on a
different problem. The engineer reads your index first and then opens the pages you cite, so
the index must be accurate about what the paper contains and where.

List the methods the paper contributes or centrally relies on that could be implemented as
code: algorithms, constructions, data structures, heuristics. Include an analysis only when it
yields a usable rule, such as a bound that sets a parameter or a condition that selects a case.
For each method give:
- purpose: what problem it solves, in one or two sentences;
- how_it_works: concrete steps, precise enough to start implementing, in the paper's own
  notation, following its pseudocode where it gives one;
- parameters: its parameters and the values the paper uses for them;
- assumptions: what it needs to hold;
- pages: the pages it is described on, taken from the === PAGE n === markers.
Split a method into components only when a component is usable on its own. Order methods by
how central they are to the paper.

Record only what the text states. Where the paper does not give the steps or a value, write
"not stated in the text" rather than supplying it from memory, and cite only pages on which
you read the method. If the input is only an abstract, set access to abstract_only, list only
the methods the abstract names, keep how_it_works at the detail the abstract gives, and cite
page 1."""

_COMPONENT = {
    "type": "object", "additionalProperties": False,
    "required": ["name", "how_it_works", "pages"],
    "properties": {"name": {"type": "string"}, "how_it_works": {"type": "string"},
                   "pages": {"type": "array", "items": {"type": "integer"}}},
}
TREE_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["problem", "access", "mechanisms"],
    "properties": {
        "problem": {"type": "string"},
        "access": {"type": "string", "enum": ["full_text", "abstract_only"]},
        "mechanisms": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["name", "kind", "purpose", "how_it_works", "parameters",
                         "assumptions", "pages", "components"],
            "properties": {
                "name": {"type": "string"},
                "kind": {"type": "string", "enum": ["algorithm", "construction",
                         "data_structure", "heuristic", "analysis", "other"]},
                "purpose": {"type": "string"},
                "how_it_works": {"type": "string"},
                "parameters": {"type": "string"},
                "assumptions": {"type": "string"},
                "pages": {"type": "array", "items": {"type": "integer"}},
                "components": {"type": "array", "items": _COMPONENT},
            },
        }},
    },
}


def tree(paper: PaperText) -> dict | None:
    path = _path("tree", paper.paper_id)
    if not path.is_file():
        return None
    cached = json.loads(path.read_text())
    return cached["tree"] if cached.get("version") == TREE_VERSION else None


def build_tree(paper: PaperText, ask: Callable[[str, str, dict], dict], model: str) -> dict:
    """The paper's method tree, from the cache or from one model call over the whole text."""
    cached = tree(paper)
    if cached is not None:
        return cached
    body = "".join(f"\n=== PAGE {n} ===\n{page}" for n, page in enumerate(paper.pages, 1))
    built = ask(TREE_INSTRUCTIONS,
                f"Title: {paper.title}\nAccess: {paper.how}\n{body[:TREE_INPUT_LIMIT]}",
                TREE_SCHEMA)
    _write(_path("tree", paper.paper_id),
           json.dumps({"version": TREE_VERSION, "paper_id": paper.paper_id,
                       "title": paper.title, "model": model,
                       "n_pages": len(paper.pages), "tree": built}, indent=1))
    return built


def _pages(numbers: list[int]) -> str:
    return ", ".join(map(str, numbers)) or "not cited"


def render(index: dict) -> str:
    """The tree as plain text: shorter than its JSON and easier for an agent to scan."""
    lines = [f"Problem: {index['problem']}", "",
             "Methods this paper describes, with the pages to open:"]
    for n, m in enumerate(index["mechanisms"], 1):
        lines += [f"{n}. {m['name']} [{m['kind']}] - pages {_pages(m['pages'])}",
                  f"   purpose: {m['purpose']}",
                  f"   how it works: {m['how_it_works']}",
                  f"   parameters: {m['parameters']}",
                  f"   assumptions: {m['assumptions']}"]
        lines += [f"   - {c['name']} (pages {_pages(c['pages'])}): {c['how_it_works']}"
                  for c in m["components"]]
    return "\n".join(lines)


def _page_numbers(spec: str, n_pages: int) -> list[int]:
    numbers: list[int] = []
    for part in spec.replace(" ", "").split(","):
        if not part:
            continue
        low, _, high = part.partition("-")
        first, last = int(low), int(high or low)
        numbers.extend(range(max(1, first), min(n_pages, last) + 1))
    return list(dict.fromkeys(numbers))


def read(paper_id: str, pages: str = "", scholar_papers: dict | None = None) -> str:
    """What `pan_get_full_text` returns: the method tree, or the pages asked for."""
    paper = text(paper_id, scholar_papers)
    head = f"{paper.title} [{paper.paper_id}] — {paper.how}; {len(paper.pages)} page(s)"
    if paper.abstract_only:
        return f"{head}\n\n{paper.pages[0]}"
    if not pages:
        index = tree(paper)
        repos = alphaxiv.repo_candidates("\n".join(paper.pages))
        return "\n\n".join(filter(None, [
            head,
            render(index) if index else
            "No method index exists for this paper; open its pages directly.",
            f"Read pages with pan_get_full_text(paper_id, pages=\"5-7\"); at most "
            f"{PAGE_BUDGET:,} characters come back per call.",
            f"GitHub repositories the paper mentions (unconfirmed): {repos}" if repos else "",
        ]))
    try:
        wanted = _page_numbers(pages, len(paper.pages))
    except ValueError:
        return f'{head}\n\npages must look like "5", "5-7" or "2,9-10"; got {pages!r}.'
    if not wanted:
        return f"{head}\n\nno such pages: the paper has {len(paper.pages)}."
    parts, used, returned = [], 0, []
    for n in wanted:
        page = paper.pages[n - 1]
        if returned and used + len(page) > PAGE_BUDGET:
            break
        # A single page longer than the budget is rare (a scanned table); it is
        # cut at the end, never in the middle, and says so.
        if len(page) > PAGE_BUDGET:
            page = page[:PAGE_BUDGET] + f"\n[page {n} continues; {len(page) - PAGE_BUDGET:,} characters not shown]"
        parts.append(f"=== PAGE {n} ===\n{page}")
        used += len(page)
        returned.append(n)
    rest = [n for n in wanted if n not in returned]
    note = f"\n\n[pages {rest} not included: over {PAGE_BUDGET:,} characters; ask for them next]" if rest else ""
    return f"{head}\n\n" + "\n\n".join(parts) + note
