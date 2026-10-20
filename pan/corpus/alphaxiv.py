"""alphaXiv access layer (§4).

Everything PAN needs from alphaXiv is on its **undocumented REST API**, which
takes no key. The documented product is an MCP server at ``/mcp/v1``; it is a
superset of these endpoints, gated behind an assistant quota, and needs a Bearer
key. We use REST. All of the below was established by probing the live API
rather than assumed — §4.1 asked for exactly that.

Findings that shape this module:

* **Never send the API key here.** ``/search/v2/paper/fast`` answers a keyed
  request with ``{"error": "API keys cannot access this endpoint"}`` — an empty
  result that reads like "no coverage" rather than an auth failure. The key is
  for MCP only.
* **``resources`` is dead.** §4.1 expected it to be a Papers-With-Code-style
  paper→repo index (its shape is ``{provider: {url, stars, ...}}``). It is empty
  for all 39 probed papers, CS and maths alike.
* **``preview.github_url`` is populated but wrong.** It is alphaXiv's real
  paper→repo field, filled for 7/7 probed papers and *correct for 2*. It offered
  a 4-star reimplementation for FlashAttention, lecture notes for Mamba, and a
  Chinese translation of the BERT paper. Star count does not save it — the
  highest-starred wrong answer had 42k. It is deliberately not used here: a
  confidently wrong repo is worse than no repo (§5.2).
* **Repo URLs come from the full text**, which got 7/7. They must be treated as
  *candidates*, not answers — papers cite baselines and tooling alongside their
  own code (§5.2 requires confirming a repo implements *this* paper).
* **Query one topic at a time.** The feed ORs a multi-topic filter and lets the
  most popular topic dominate: a CUDA-kernel task asked as four topics at once
  returns generic LLM papers, while ``cs.PF`` alone returns kernel work.
* **The ``categories`` filter is silently ignored** — it returns the unfiltered
  CS feed instead of erroring. Use ``topics`` with arXiv slugs.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

__all__ = [
    "AlphaXivError",
    "PaperCard",
    "Paper",
    "FullText",
    "Scored",
    "closest_topics",
    "search",
    "feed",
    "get_paper",
    "get_full_text",
    "repo_candidates",
    "gather_candidates",
    "relevance",
    "select_papers",
    "FEED_SORTS",
    "FEED_INTERVALS",
    "GENERIC_REPOS",
]

BASE_URL = "https://api.alphaxiv.org"
# Cloudflare fronts api.alphaxiv.org and 403s the default "Python-urllib/3.x"
# user agent (error 1010, "browser signature banned"). This header is required.
USER_AGENT = "PaperAgentNetwork/0.1 (research prototype; contact via repo)"

FEED_SORTS = ("Hot", "Likes", "GitHub", "Twitter (X)")
FEED_INTERVALS = ("3 Days", "7 Days", "30 Days", "90 Days", "All time")

# Repos papers cite as tooling or baselines rather than as their own
# implementation. Extraction surfaces these constantly; ranking them below
# paper-specific candidates keeps the obvious false positives out of the way.
GENERIC_REPOS = frozenset(
    {
        "pytorch/pytorch",
        "huggingface/transformers",
        "tensorflow/tensorflow",
        "tensorflow/tensor2tensor",
        "nvidia/apex",
        "openai/triton",
        "pytorch/fairseq",
        "facebookresearch/xformers",
        "google-research/long-range-arena",
    }
)

# PDF text extraction wraps long URLs mid-token: the ViT paper's own repo appears
# as "https://github.com/\ngoogle-research/vision_transformer". Without the
# whitespace tolerance, extraction silently reports such papers as having no repo
# at all — this cost 2/7 recall before it was fixed.
_GITHUB_RE = re.compile(
    r"github\.com/\s{0,4}([A-Za-z0-9_.-]+)\s{0,4}/\s{0,4}([A-Za-z0-9_.-]+)", re.I
)
# Trailing punctuation that reliably belongs to the sentence, not the repo name.
_TRAILING = ".,;:)]}'\"<>"

_WORD_RE = re.compile(r"[a-z0-9]+")
# Task descriptions are prose ("optimise a CUDA attention kernel for speed"), so
# the filler carries no signal and inflates the denominator.
_STOPWORDS = frozenset(
    """a an the of for and or to in on with using via is are be we our this that
    from at by as it its can new towards toward some more most based approach
    method methods problem problems study analysis paper""".split()
)


class AlphaXivError(RuntimeError):
    """An alphaXiv request failed or returned a shape we do not understand."""


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


def _get(path: str, **params: Any) -> Any:
    """GET an alphaXiv REST endpoint. Deliberately unauthenticated (see module docstring)."""
    url = f"{BASE_URL}{path}"
    if params:
        url += "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            body = response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        raise AlphaXivError(f"HTTP {exc.code} for {url}") from exc
    except urllib.error.URLError as exc:
        raise AlphaXivError(f"cannot reach {url}: {exc.reason}") from exc
    try:
        payload = json.loads(body)
    except json.JSONDecodeError as exc:
        raise AlphaXivError(f"non-JSON response from {url}: {body[:200]}") from exc
    if isinstance(payload, dict) and "error" in payload:
        raise AlphaXivError(f"{url} -> {payload['error']}")
    return payload


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PaperCard:
    """A feed/search result: enough to rank and filter without fetching the paper."""

    paper_id: str
    title: str
    abstract: str
    topics: tuple[str, ...]
    published: str | None
    votes: int | None
    visits: int | None
    github_stars: int | None
    # Which task topic surfaced this paper. Kept because per-topic fan-out is
    # what makes the candidate set diverse, and because it is the audit trail
    # for §5.1's "selection decisions must carry an explicit reason".
    found_via: str | None = None

    @classmethod
    def from_payload(cls, payload: dict, found_via: str | None = None) -> "PaperCard":
        metrics = payload.get("metrics") or {}
        visits = metrics.get("visits_count") or {}
        return cls(
            paper_id=str(payload.get("universal_paper_id") or payload.get("paperId") or ""),
            title=(payload.get("title") or "").strip(),
            abstract=(payload.get("abstract") or payload.get("snippet") or "").strip(),
            topics=tuple(t for t in (payload.get("topics") or []) if isinstance(t, str)),
            published=payload.get("publication_date"),
            votes=metrics.get("public_total_votes"),
            visits=visits.get("all") if isinstance(visits, dict) else None,
            github_stars=payload.get("github_stars"),
            found_via=found_via,
        )


@dataclass(frozen=True)
class Paper:
    """Paper metadata. ``version_id`` is the key the full-text endpoint needs."""

    paper_id: str
    title: str
    abstract: str
    version_id: str
    group_id: str

    @classmethod
    def from_payload(cls, payload: dict) -> "Paper":
        version_id = payload.get("versionId")
        if not version_id:
            raise AlphaXivError(f"paper record has no versionId: {sorted(payload)}")
        return cls(
            paper_id=str(payload.get("universalId") or ""),
            title=(payload.get("title") or "").strip(),
            abstract=(payload.get("abstract") or "").strip(),
            version_id=str(version_id),
            group_id=str(payload.get("groupId") or ""),
        )


@dataclass(frozen=True)
class FullText:
    """Page-segmented paper text.

    Pages are kept separate rather than concatenated because §4.2 requires a
    subagent to say *where* in the paper a claimed mechanism came from, and the
    page index is the only provenance anchor the API offers.
    """

    version_id: str
    pages: tuple[str, ...]

    @property
    def text(self) -> str:
        return "\n".join(self.pages)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


def paper_topics(paper_id: str) -> list[str]:
    """The topic tags alphaXiv files a paper under. Only the legacy record has them."""
    payload = _get(f"/papers/v3/legacy/{paper_id}")
    topics = (payload.get("paper") or {}).get("paper_group", {}).get("topics") if isinstance(payload, dict) else None
    return [t for t in topics if isinstance(t, str)] if isinstance(topics, list) else []


def closest_topics(queries: Sequence[str], *, hits: int = 15, keep: int = 8) -> list[str]:
    """Map a task onto alphaXiv topic slugs through the papers it retrieves.

    alphaXiv removed its closest-topic endpoint (404 since October 2026). This
    searches each query, reads the topic tags of the top hits, and keeps the
    most frequent, weighting a hit by its rank. Broad fields ("Computer
    Science", "Physics") are dropped: as a feed filter they return everything.
    On the reported tasks it recovers 2-5 of the old endpoint's topics and finds
    math.MG for Heilbronn, which the old endpoint never returned.
    """
    ranks: dict[str, int] = {}
    for query in queries:
        for rank, hit in enumerate(search(query)[:hits]):
            ranks.setdefault(hit.paper_id, rank)
    weight: dict[str, float] = {}
    for paper_id, rank in ranks.items():
        try:
            tags = paper_topics(paper_id)
        except AlphaXivError:
            continue
        for tag in tags:
            if not tag[:1].isupper():
                weight[tag] = weight.get(tag, 0.0) + 1 / (1 + rank)
    return sorted(weight, key=weight.get, reverse=True)[:keep]


def search(query: str, *, limit: int | None = None) -> list[PaperCard]:
    """Keyword search. Results carry no topics, so they cannot be diversity-ranked."""
    payload = _get("/search/v2/paper/fast", q=query, includePrivate="false")
    if not isinstance(payload, list):
        raise AlphaXivError(f"search returned {type(payload).__name__}, expected list")
    cards = [PaperCard.from_payload(hit) for hit in payload if isinstance(hit, dict)]
    return cards[:limit] if limit else cards


def feed(
    topic: str,
    *,
    sort: str = "Likes",
    interval: str = "All time",
    limit: int = 20,
) -> list[PaperCard]:
    """Ranked papers for a single topic.

    One topic per call, by design: the API ORs a multi-topic filter and lets the
    most popular member dominate, which turns a specific query into a generic one.

    ``sort`` and ``interval`` are independent axes, so "important" and "recent"
    are two queries to merge, not a trade-off to resolve: ``Likes``/``All time``
    yields canonical work, ``Hot``/``90 Days`` the current frontier.
    """
    if sort not in FEED_SORTS:
        raise ValueError(f"sort must be one of {FEED_SORTS}, got {sort!r}")
    if interval not in FEED_INTERVALS:
        raise ValueError(f"interval must be one of {FEED_INTERVALS}, got {interval!r}")
    payload = _get(
        "/papers/v3/feed",
        pageNum=0,
        pageSize=limit,
        sort=sort,
        interval=interval,
        topics=json.dumps([topic]),
    )
    papers = payload.get("papers") if isinstance(payload, dict) else payload
    if not isinstance(papers, list):
        raise AlphaXivError(f"feed returned no paper list for topic {topic!r}")
    return [PaperCard.from_payload(p, found_via=topic) for p in papers if isinstance(p, dict)]


def get_paper(paper_id: str) -> Paper:
    """Metadata for an arXiv id. Needed mainly for the ``version_id`` full text keys on."""
    payload = _get(f"/papers/v3/{paper_id}")
    if not isinstance(payload, dict):
        raise AlphaXivError(f"paper {paper_id} returned {type(payload).__name__}")
    return Paper.from_payload(payload)


def get_full_text(version_id: str) -> FullText:
    """Full text for a *version* id — note this is not the arXiv id (see ``get_paper``)."""
    payload = _get(f"/papers/v3/{version_id}/full-text")
    pages = payload.get("pages") if isinstance(payload, dict) else None
    if not isinstance(pages, list):
        raise AlphaXivError(f"no pages for version {version_id}")
    return FullText(
        version_id=version_id,
        pages=tuple(p.get("text", "") for p in pages if isinstance(p, dict)),
    )


def repo_candidates(text: str) -> list[str]:
    """GitHub repos mentioned in a paper, as ``owner/repo``, best guess first.

    **Candidates, not an answer.** Papers cite baselines and tooling next to
    their own code: FlashAttention also names ``google-research/long-range-arena``,
    Mamba also names ``deepsound-project/samplernn-pytorch``. §5.2 requires the
    subagent to confirm a repo actually implements *its* paper before building on
    it. Returning nothing is a normal outcome — most maths papers have no repo,
    and implementing from the paper's pseudocode is the expected fallback.

    Ordering puts paper-specific repos ahead of the generic ones, which is a
    ranking convenience only; it does not decide anything.
    """
    slugs = [
        f"{owner.strip()}/{repo.strip().rstrip(_TRAILING)}".lower()
        for owner, repo in _GITHUB_RE.findall(text)
    ]
    # dict.fromkeys dedupes while preserving first-mention order; the sort is
    # stable, so generic repos sink without disturbing order among peers.
    return sorted(dict.fromkeys(slugs), key=lambda slug: slug in GENERIC_REPOS)


# ---------------------------------------------------------------------------
# Candidate gathering and selection (§5.1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Scored:
    """A candidate with the evidence behind its ranking.

    Every signal is kept rather than collapsed into the final number, because
    §5.1 requires selection decisions to carry an explicit reason and "0.42" is
    not one. ``shared_topics`` and ``matched_terms`` are that reason.
    """

    card: PaperCard
    score: float
    topic_score: float
    term_score: float
    shared_topics: tuple[str, ...]
    matched_terms: tuple[str, ...]
    # Task-specific nouns this paper actually mentions, and whether the paper is
    # about a discovery framework rather than about a problem.
    problem_terms: tuple[str, ...] = ()
    is_framework: bool = False


def gather_candidates(
    topics: Iterable[str],
    *,
    per_topic: int = 10,
    recent_interval: str = "90 Days",
) -> list[PaperCard]:
    """Fan out over topics, collecting both established and recent work.

    Each topic is queried separately (see ``feed``) and under both rankings, so
    the candidate pool spans bottlenecks *and* eras. Deduped by paper id, keeping
    the first sighting so ``found_via`` records which topic earned the paper.
    """
    by_id: dict[str, PaperCard] = {}
    for topic in topics:
        for sort, interval in (("Likes", "All time"), ("Hot", recent_interval)):
            for card in feed(topic, sort=sort, interval=interval, limit=per_topic):
                if card.paper_id and card.paper_id not in by_id:
                    by_id[card.paper_id] = card
    return list(by_id.values())


# Vocabulary shared by every optimisation task, so matching on it says nothing
# about whether a paper is about *this* problem. Everything outside it in a task
# description is a problem noun: huffman, comparator, splay, heilbronn, butterfly.
GENERIC_TERMS = frozenset("""
algorithm algorithms approach baseline benchmark best better code coding compute
computation cost data design efficient efficiency evaluate evaluation evaluator
example fast faster function implement implementation improve improvement input
iteration kernel large learning machine measure measured method methods metric
model models neural number optimal optimisation optimization optimize output
parallel performance point points problem program programs python reference
result results reward run running runtime score scoring search size solution
solutions solve solver speed speedup strategy task technique test time value
values write written gpu cuda memory thread threads block blocks
""".split()) | frozenset("""
between checked classical contains correctness define down evolve exactly
exhaustively find fixed forces generate given initial line list many markers
modified must over perform possible real replace returns stub them using
another argued argument asked belongs case challenge checker checks could each
either examples excluded exclusion explicit fact failure harness here known
left lemma lines listed live negative open proved question range reason route
searched settled settles shape state stated submit such their there under unit
what where which while
""".split())
# The second group is instructional English rather than domain vocabulary. Left
# in, it let a splay-tree task match "Causal Attention with Lookahead Keys" on
# "keys" and "classical", and put "exactly", "line" and "down" into the search
# query ahead of "splay".

# Papers about automated discovery *systems* rather than about a problem. They
# match every optimisation task on topic and vocabulary — 27% of all selections
# across 30 runs — while offering an agent no mechanism for the task at hand:
# they describe a searcher like PAN itself. Deliberately narrow so that a real
# domain paper mentioning an LLM in passing is not caught.
_FRAMEWORK_RE = re.compile(r"""
    llm[- ]guided\s+evolution | evolutionary\s+framework | framework\s+powered\s+by
  | algorithm\s+discovery | scientific\s+discovery | exploration\s+and\s+discovery
  | discovery\s+at\s+scale | self[- ]evolving | evolutionary\s+computation
  | agentic\s+(discovery|framework|harness) | harness\s+evolution
  | (can|do)\s+(frontier\s+)?(llms|models)\s+ | prompt\s+(evolution|optimization)
  | long[- ]horizon\s+(auto\s+)?research
  | (llm|language\s+model)[- ]driven\s+(search|evolution|discovery)
  | (code|program)\s+evolution\s+framework
  # Pool titles are stored truncated ("GigaEvo: An Open Source Optimization
  # Framework Powered ... - arXiv"), which cut the phrases above mid-match: four
  # such papers reached one `ada_heilbronn_tri` run, one as an agent and three as
  # reserves, and a swap retired its certified-optimal Heilbronn paper for
  # GigaEvo. These match what survives truncation.
  | open\s+source\s+\w*\s*(optimization|evolutionary|coding)
  | evolutionary\s+coding\s+agent | self[- ]referential\s+optimization
  | collective\s+intelligence\s+of\s+(ai\s+)?agents
  | reasoning[- ]driven\s+search | optimizer\s+is\s+the\s+agent
""", re.I | re.X)


def is_search_framework(card: "PaperCard") -> bool:
    """Is this a paper about automated discovery rather than about a problem?"""
    return bool(_FRAMEWORK_RE.search(f"{card.title} {card.abstract}"))


def problem_terms(task_text: str) -> set[str]:
    """The task's distinctive nouns — what the paper must actually be about.

    Retrieval on the AutoLab CUDA tasks selected an LLM-accelerator survey, an
    MoE memory paper and a parallel *linker* for a Huffman decoding task: every
    one matched on "gpu", "kernel", "performance" and nothing else.

    Two narrowings make the term meaningful. Only the **problem statement**
    counts — everything from the first scoring or rules heading onward is
    harness boilerplate ("anchors", "artifact", "leaderboard") that every task
    shares. And generic optimisation vocabulary is removed, since matching on it
    says nothing about *which* problem a paper addresses.
    """
    # Only the first section. Enumerating the headings to cut at kept failing:
    # an open-finding task's "## What counts as a result" is not on any list, so
    # its harness prose — checker, submit, unit, counterexample — became the
    # task's vocabulary and the search query came out as
    # "open there finite sets primes such left frac".
    sections = re.split(r"(?m)^\s*#{2,}\s+", task_text.lstrip())
    statement = sections[1] if task_text.lstrip().startswith("#") else sections[0]
    # LaTeX markup is not vocabulary: \frac and \left are not what a paper is
    # about, and they outranked the mathematics in the query.
    statement = re.sub(r"\\[a-zA-Z]+|\$+|[{}_^]", " ", statement)
    return {t for t in _terms(statement) - GENERIC_TERMS
            if len(t) > 3 and not t[0].isdigit()}


def _terms(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if len(w) > 2 and w not in _STOPWORDS}


def relevance(card: PaperCard, task_topics: Iterable[str], task_text: str = "") -> Scored:
    """Score how plausibly this paper can contribute to the task.

    Two signals, because each covers the other's blind spot — both measured
    against the live API before being chosen:

    * **topic overlap**, normalised by the smaller of the two topic sets. A raw
      count cannot be used: CS papers carry a median of 9 topics and maths
      papers 3, so any absolute threshold silently excludes maths — the very
      field §11.10 insists is first-class. Normalising still slightly favours
      sparsely-tagged papers, which is why it is not used alone.
    * **term overlap** between the task description and title+abstract. This is
      what rescues maths, where the topic vocabulary is far too coarse
      (``math.MG`` covers all of metric geometry): for a kissing-number task it
      surfaces the semidefinite-programming packing hierarchy, which topic
      overlap buries. It is literal-minded in the other direction, matching on
      shared wording rather than shared meaning.

    The two are averaged. Taking the maximum was tried and is worse: it lets a
    paper through on topic overlap alone, which readmits exactly the
    off-topic-but-same-category papers this is meant to catch.

    **This score ranks; it does not adjudicate.** Neither signal understands
    what a paper *does*, so the contribute/does-not-contribute call belongs to
    the manager reading the abstract (§5.1). What the pipeline guarantees
    structurally is weaker and more reliable: every candidate was retrieved via
    one of the task's own topics, so a number-theory paper can only appear if
    the task itself is tagged into number theory.
    """
    wanted = {t for t in task_topics}
    shared = tuple(sorted(wanted & set(card.topics)))
    topic_score = (
        len(shared) / min(len(wanted), len(card.topics))
        if wanted and card.topics
        else 0.0
    )

    query = _terms(task_text)
    paper_words = _terms(f"{card.title} {card.abstract}")
    matched = tuple(sorted(query & paper_words))
    term_score = len(matched) / len(query) if query else 0.0
    specific = tuple(sorted(problem_terms(task_text) & paper_words))

    # Without a task description there is only one usable signal; averaging in a
    # structural zero would halve every score for no reason.
    score = (topic_score + term_score) / 2 if query else topic_score
    return Scored(
        card=card,
        problem_terms=specific,
        is_framework=is_search_framework(card),
        score=score,
        topic_score=topic_score,
        term_score=term_score,
        shared_topics=shared,
        matched_terms=matched,
    )


def _topic_similarity(a: PaperCard, b: PaperCard) -> float:
    """Jaccard over topic sets — the diversity signal §5.1 asks for."""
    left, right = set(a.topics), set(b.topics)
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def select_papers(
    candidates: Iterable[PaperCard],
    task_topics: Iterable[str],
    task_text: str = "",
    *,
    n: int = 8,
    min_score: float = 0.0,
    diversity_weight: float = 0.5,
    require_problem_terms: bool = True,
    exclude_frameworks: bool = True,
) -> list[Scored]:
    """Shortlist a diverse set of plausibly-contributing papers (§5.1).

    Relevance gates, diversity only ranks — diversity bought with papers that
    cannot contribute is worthless, so a paper sharing none of the task's topics
    is dropped outright rather than down-weighted. That gate is deliberately the
    only hard one: see ``relevance`` for why a stricter mechanical threshold
    cannot be set without excluding maths papers wholesale. Narrowing the
    shortlist to papers that genuinely bear on the task is the manager's job,
    done by reading abstracts, and this function exists to hand it a small,
    varied, already-on-topic pool to do that with.

    ``min_score`` exists because of an observed failure rather than in
    anticipation of one: a broad, generic task topic such as
    ``optimization-methods`` drags LLM-training papers into a sphere-packing
    shortlist. They rank last, so raising the floor above ~0.2 drops them; the
    default of 0 keeps every on-topic candidate and leaves the call to the
    manager.

    Ordering is maximal marginal relevance: each pick maximises
    ``score - diversity_weight * (closest topic similarity to an already-picked
    paper)``, spreading the shortlist across bottlenecks instead of returning
    five papers attacking the same one. ``diversity_weight=0`` gives plain
    relevance order.
    """
    wanted = list(task_topics)
    scored = [
        s for s in (relevance(card, wanted, task_text) for card in candidates)
        if s.shared_topics and s.score >= min_score
        # Two gates added after auditing 85 selections across 30 runs. A paper
        # that shares none of the task's distinctive nouns matched on "gpu" and
        # "performance" alone; a discovery-framework paper describes a searcher,
        # not a mechanism. Both are relaxed if they would empty the shortlist —
        # a thin pool beats no pool, and the manager still adjudicates.
        and (s.problem_terms or not require_problem_terms)
        and not (s.is_framework and exclude_frameworks)
    ]
    if not scored:
        scored = [
            s for s in (relevance(card, wanted, task_text) for card in candidates)
            if s.shared_topics and s.score >= min_score
        ]
    scored.sort(key=lambda s: (-s.score, -(s.card.votes or 0), s.card.paper_id))

    selected: list[Scored] = []
    pool = list(scored)
    while pool and len(selected) < n:
        if not selected:
            best = pool[0]
        else:
            best = max(
                pool,
                key=lambda s: s.score
                - diversity_weight
                * max(_topic_similarity(s.card, p.card) for p in selected),
            )
        pool.remove(best)
        selected.append(best)
    return selected
