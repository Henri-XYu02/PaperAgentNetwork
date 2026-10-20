"""The PAN corpus layer as agent tools (§4, §5.1): name -> (function, schema).

Why tools rather than a module to import: in the first real run the manager
never searched for a paper. It selected three from memory, confabulated all
three arXiv ids, and recorded that the corpus "was not exposed in the available
tool registry". A module an agent must remember to import is not discoverable; a
tool listed in its registry is.

This wraps *our* layer rather than alphaXiv's own MCP server, because the
behaviours that matter were measured and worked around locally and would be lost
by going direct: per-topic fan-out (alphaXiv ORs a multi-topic query and lets the
most popular topic swamp it), relevance-plus-diversity ranking, wrapped-URL repo
extraction (PDF text breaks URLs mid-token), and the rule that
`preview.github_url` is populated but wrong 5 times in 7 and must never be used.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Sequence

from pan.corpus import alphaxiv

__all__ = ["TOOLS", "heading_queries"]


def _search(query: str, limit: int = 10) -> Any:
    return [
        {"paper_id": c.paper_id, "title": c.title, "abstract": c.abstract[:400]}
        for c in alphaxiv.search(query, limit=limit)
    ]


def _get_paper(paper_id: str) -> Any:
    paper = alphaxiv.get_paper(paper_id)
    return {
        "paper_id": paper.paper_id,
        "title": paper.title,
        "abstract": paper.abstract,
        "version_id": paper.version_id,
    }


def _full_text(paper_id: str, pages: str = "") -> Any:
    from pan.corpus import paper_text

    return paper_text.read(paper_id, pages)


def _closest_topics(text: str, queries: Sequence[str] = ()) -> Any:
    queries = list(queries) or heading_queries(text) or [_keywords_from(text)]
    return {
        "topics": alphaxiv.closest_topics(queries),
        "warning": ("Derived from the topic tags of the papers these queries "
                    f"retrieve ({queries}); union it with slugs you choose yourself."),
    }


# Words that carry no subject matter: a heading made only of these describes the
# document, not the problem.
_GENERIC_HEADING = frozenset("""
a an the for this that your our what which where when how to of in on with and or
problem problems task tasks setup files file rules rule scoring score goal goals
reference references notes note background overview summary result results submit
requirements constraints evaluation sits counts section
""".split())


def heading_queries(text: str, limit: int = 3) -> list[str]:
    """Search phrases from the task's own headings.

    The scholar fallback otherwise sends one run-on of eight problem nouns, and
    OpenAlex runs a full-text search: "optimise canonical huffman decoding
    bitstream decode independent bitstreams" returned Lane Compression and
    *Robot Consciousness*, while this task's own heading, "Canonical Huffman
    Decode -- CUDA", returns the canonical Huffman decoder papers directly.

    A heading is kept only if at least two of its words carry subject matter, so
    "Problem", "Your Goal" and "Rules for this task" drop out and a task whose
    headings are all generic falls back to the noun query unchanged.
    """
    phrases: list[str] = []
    for line in re.findall(r"^#{1,3}[ \t]+(.+)$", text, re.M):
        words = [w for w in re.split(r"[^\w+-]+", line) if w]
        useful = [w for w in words if w.lower() not in _GENERIC_HEADING]
        if len(useful) >= 2 and " ".join(useful) not in phrases:
            phrases.append(" ".join(useful))
    return phrases[:limit]


def _keywords_from(text: str) -> str:
    """A search query from the task description: its problem nouns.

    Taking the first distinctive words in document order ran straight into the
    scoring section, so an NTT task searched for "optimise batched forward over
    goldilocks prime field scoring" and a Huffman task for "... scoring home
    <user>" (the interpreter path in its scoring command). `problem_terms` is already scoped to the problem statement and
    strips the optimisation vocabulary every task shares.
    """
    nouns = alphaxiv.problem_terms(text)
    if not nouns:                       # nothing task-specific to search for
        words = [w for w in alphaxiv._WORD_RE.findall(text.lower())
                 if len(w) > 3 and w not in alphaxiv._STOPWORDS]
        nouns = set(words[:8])
    ordered = [w for w in alphaxiv._WORD_RE.findall(text.lower()) if w in nouns]
    seen: list[str] = []
    for word in ordered:
        if word not in seen:
            seen.append(word)
    return " ".join(seen[:8])


def _find_papers(
    task_description: str, topics: list[str], n: int = 8, keywords: str | None = None
) -> Any:
    """The whole §5.1 pipeline in one call: topics -> candidates -> shortlist.

    Runs **two** retrieval paths, because the topic path alone provably misses
    specialist work. Topic feeds are ranked by popularity within a topic, so on
    an NTT task `cs.PF` and `math.NT` returned mainstream ML/HPC papers and the
    manager shipped a kernel credited to a paper on LLM inference; a keyword
    search for the same task surfaces "Accelerating Number Theoretic
    Transformations", "Understanding Performance of Zero-Knowledge Proofs on
    GPUs" and "Towards Closing the Performance Gap for Cryptographic Kernels"
    immediately. The corpus had the right papers; topic ranking buried them.
    """
    candidates = alphaxiv.gather_candidates(topics)
    shortlist = alphaxiv.select_papers(candidates, topics, task_description, n=n)

    query = keywords or _keywords_from(task_description)
    shortlisted = {s.card.paper_id for s in shortlist}
    # The keyword path is where the on-topic work actually is: probing the six
    # AutoLab tasks, every genuinely relevant pick (Recoil's parallel rANS
    # decoding, "The Quest for Optimal Sorting Networks", the pattern-avoiding
    # BST papers) came from here, while the topic feed supplied popular-but-
    # unrelated ML work. So take more of it than of the topic shortlist.
    keyword_hits = [
        {"paper_id": hit.paper_id, "title": hit.title, "abstract": hit.abstract[:300]}
        for hit in alphaxiv.search(query, limit=3 * n)
        if hit.paper_id and hit.paper_id not in shortlisted
    ]

    return {
        "topics_used": topics,
        "pool_size": len(candidates),
        "keyword_query": query,
        # Unranked and topic-less, so they cannot be scored against the task's
        # topics — judge these on title and abstract. This is where
        # domain-specific literature shows up.
        "keyword_matches": keyword_hits,
        "shortlist": [
            {
                "paper_id": s.card.paper_id,
                "title": s.card.title,
                "abstract": s.card.abstract[:300],
                "score": round(s.score, 3),
                "shared_topics": list(s.shared_topics),
                "matched_terms": list(s.matched_terms),
                "found_via": s.card.found_via,
                "published": s.card.published,
                "votes": s.card.votes,
            }
            for s in shortlist
        ],
        "note": (
            "Consider `shortlist` AND `keyword_matches` together. The shortlist "
            "is ranked but popularity-biased, so specialist work sinks; the "
            "keyword matches are unranked but are where domain-specific papers "
            "appear. Ranking is mechanical (topic and word overlap) and "
            "understands nothing about what a paper does — read the abstracts "
            "and drop the ones that cannot bear on this task."
        ),
    }


TOOLS: dict[str, tuple[Callable[..., Any], dict]] = {
    "pan_find_papers": (
        _find_papers,
        {
            "description": (
                "Run the full PAN paper-selection pipeline: fan out over topics one at "
                "a time, merge established and recent work, rank for relevance and "
                "spread, AND run a keyword search for domain-specific literature that "
                "topic ranking buries. Use this to choose papers."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "task_description": {"type": "string"},
                    "topics": {
                        "type": "array", "items": {"type": "string"},
                        "description": "alphaXiv topic slugs, e.g. ['math.MG', 'cs.PF']",
                    },
                    "n": {"type": "integer", "description": "shortlist size (default 8)"},
                    "keywords": {
                        "type": "string",
                        "description": (
                            "Optional search query for the domain-specific half of the "
                            "results. Use the task's own technical vocabulary (e.g. "
                            "'number theoretic transform GPU Goldilocks'). Defaults to "
                            "distinctive words from task_description."
                        ),
                    },
                },
                "required": ["task_description", "topics"],
            },
        },
    ),
    "pan_closest_topics": (
        _closest_topics,
        {
            "description": "Map a task description onto alphaXiv topic slugs. Union the result with slugs you pick yourself.",
            "inputSchema": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        },
    ),
    "pan_search_papers": (
        _search,
        {
            "description": "Keyword search for papers by title or topic. Use to find a specific known paper.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
    ),
    "pan_get_paper": (
        _get_paper,
        {
            "description": (
                "Resolve a paper id to its real title and abstract. Call this before "
                "relying on any paper id: ids that look plausible are frequently wrong."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {"paper_id": {"type": "string"}},
                "required": ["paper_id"],
            },
        },
    ),
    "pan_get_full_text": (
        _full_text,
        {
            "description": (
                "A paper's methods and where they are. Without `pages`: an index of "
                "every method the paper describes, each with the pages to open. With "
                "`pages` (\"5\", \"5-7\", \"2,9-10\"): those pages in full. Cite the "
                "page when claiming the paper says something."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {"paper_id": {"type": "string"},
                               "pages": {"type": "string"}},
                "required": ["paper_id"],
            },
        },
    ),
}
