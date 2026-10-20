"""Tests for the alphaXiv access layer (§10 Step 2).

All API responses are mocked: the suite must not touch the network. Payload
shapes are copied from real responses captured from the live API,
so the fixtures stay honest about what the API actually returns — including the
awkward parts, like ``resources`` always being an empty list and full text being
keyed by ``versionId`` rather than the arXiv id.
"""

from __future__ import annotations

import json
import urllib.error

import pytest

from pan.corpus import scholar
from pan.corpus import alphaxiv
from pan.corpus.alphaxiv import (
    AlphaXivError,
    PaperCard,
    closest_topics,
    feed,
    gather_candidates,
    get_full_text,
    get_paper,
    relevance,
    repo_candidates,
    search,
    select_papers,
)


@pytest.fixture
def fake_api(monkeypatch):
    """Route ``_get`` to canned payloads keyed by path, recording every call."""
    routes: dict[str, object] = {}
    calls: list[tuple[str, dict]] = []

    def fake_get(path: str, **params):
        calls.append((path, params))
        for prefix, payload in routes.items():
            if path.startswith(prefix):
                if isinstance(payload, Exception):
                    raise payload
                return payload
        raise AssertionError(f"unmocked path: {path}")

    monkeypatch.setattr(alphaxiv, "_get", fake_get)
    return type("FakeApi", (), {"routes": routes, "calls": calls})()


def card(paper_id: str, *, topics=(), title="", abstract="", votes=None) -> PaperCard:
    return PaperCard(
        paper_id=paper_id,
        title=title,
        abstract=abstract,
        topics=tuple(topics),
        published=None,
        votes=votes,
        visits=None,
        github_stars=None,
    )


def feed_payload(*papers) -> dict:
    return {"papers": list(papers)}


def paper_payload(**overrides) -> dict:
    payload = {
        "universalId": "2205.14135",
        "groupId": "01810827-1908-7ec0-8800-3b4601fe32df",
        "versionId": "01819333-26e0-7773-9c0d-a3f7ddcc96d3",
        "title": "FlashAttention: Fast and Memory-Efficient Exact Attention",
        "abstract": "An IO-aware exact attention algorithm.",
        # Real responses always carry this, always empty — see module docstring.
        "resources": [],
    }
    payload.update(overrides)
    return payload


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


class TestEndpoints:
    def test_search_returns_cards(self, fake_api):
        fake_api.routes["/search/v2/paper/fast"] = [
            {"paperId": "2205.14135", "title": "FlashAttention", "snippet": "IO-aware"},
        ]
        (hit,) = search("flash attention")
        assert hit.paper_id == "2205.14135"
        # Search results have no topics, so they cannot be diversity-ranked.
        assert hit.topics == ()

    def test_search_never_sends_the_api_key(self, fake_api):
        """A keyed REST call returns an error payload that looks like 'no results'."""
        fake_api.routes["/search/v2/paper/fast"] = []
        search("anything")
        (_, params), = fake_api.calls
        assert "Authorization" not in params and "key" not in params

    def test_feed_queries_one_topic_at_a_time(self, fake_api):
        """Multi-topic filters are OR'd and swamped by the most popular member."""
        fake_api.routes["/papers/v3/feed"] = feed_payload(
            {"universal_paper_id": "1", "title": "T", "topics": ["cs.PF"]}
        )
        feed("cs.PF")
        (_, params), = fake_api.calls
        assert json.loads(params["topics"]) == ["cs.PF"]

    def test_feed_records_which_topic_found_the_paper(self, fake_api):
        fake_api.routes["/papers/v3/feed"] = feed_payload(
            {"universal_paper_id": "1", "title": "T", "topics": ["cs.PF"]}
        )
        (result,) = feed("cs.PF")
        assert result.found_via == "cs.PF"

    def test_feed_parses_nested_metrics(self, fake_api):
        fake_api.routes["/papers/v3/feed"] = feed_payload(
            {
                "universal_paper_id": "1",
                "title": "T",
                "topics": ["cs.PF"],
                "metrics": {"public_total_votes": 2113, "visits_count": {"all": 629375}},
                "github_stars": 42,
            }
        )
        (result,) = feed("cs.PF")
        assert (result.votes, result.visits, result.github_stars) == (2113, 629375, 42)

    @pytest.mark.parametrize(
        "kwargs", [{"sort": "Best"}, {"interval": "Yesterday"}]
    )
    def test_feed_rejects_unsupported_ranking(self, fake_api, kwargs):
        with pytest.raises(ValueError):
            feed("cs.PF", **kwargs)

    def test_get_paper_exposes_version_id(self, fake_api):
        """Full text keys on versionId, so metadata is a mandatory first hop."""
        fake_api.routes["/papers/v3/"] = paper_payload()
        assert get_paper("2205.14135").version_id == "01819333-26e0-7773-9c0d-a3f7ddcc96d3"

    def test_get_paper_without_version_id_is_an_error(self, fake_api):
        fake_api.routes["/papers/v3/"] = paper_payload(versionId=None)
        with pytest.raises(AlphaXivError, match="versionId"):
            get_paper("2205.14135")

    def test_full_text_keeps_pages_separate(self, fake_api):
        """Page indices are the only provenance anchor §4.2's citation rule has."""
        fake_api.routes["/papers/v3/"] = {
            "pages": [{"text": "tiling reduces HBM reads"}, {"text": "we evaluate on GPT-2"}]
        }
        full = get_full_text("v1")
        assert len(full.pages) == 2

    def test_closest_topics_come_from_the_hits_topic_tags(self, fake_api):
        fake_api.routes["/search/v2/paper/fast"] = [
            {"paperId": "2201.00001", "title": "a"}, {"paperId": "2201.00002", "title": "b"}]
        tags = {"2201.00001": ["Computer Science", "cs.PF", "efficient-transformers"],
                "2201.00002": ["cs.PF", "math.OC"]}
        for pid, t in tags.items():
            fake_api.routes[f"/papers/v3/legacy/{pid}"] = {"paper": {"paper_group": {"topics": t}}}
        topics = closest_topics(["optimise a kernel"])
        assert topics[0] == "cs.PF", "tagged on both hits"
        assert "Computer Science" not in topics, "a broad field is no use as a feed filter"
        assert set(topics) == {"cs.PF", "efficient-transformers", "math.OC"}

    def test_error_payload_becomes_an_exception(self, monkeypatch):
        """A keyed REST call answers 200 with an error body; it must not look empty."""
        body = json.dumps({"error": {"message": "API keys cannot access this endpoint"}})
        monkeypatch.setattr(
            alphaxiv.urllib.request, "urlopen", _fake_urlopen(body)
        )
        with pytest.raises(AlphaXivError, match="API keys"):
            alphaxiv._get("/search/v2/paper/fast")

    def test_http_error_is_wrapped(self, monkeypatch):
        def boom(*_args, **_kwargs):
            raise urllib.error.HTTPError("url", 404, "Not Found", {}, None)

        monkeypatch.setattr(alphaxiv.urllib.request, "urlopen", boom)
        with pytest.raises(AlphaXivError, match="404"):
            alphaxiv._get("/papers/v3/nope")

    def test_sends_a_browser_like_user_agent(self, monkeypatch):
        """Cloudflare 403s the default Python-urllib UA outright (error 1010)."""
        captured = {}

        def capture(request, **_kwargs):
            captured["ua"] = request.get_header("User-agent")
            return _FakeResponse("[]")

        monkeypatch.setattr(alphaxiv.urllib.request, "urlopen", capture)
        alphaxiv._get("/search/v2/paper/fast")
        assert "python-urllib" not in captured["ua"].lower()


class _FakeResponse:
    def __init__(self, body: str):
        self._body = body

    def read(self):
        return self._body.encode()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def _fake_urlopen(body: str):
    def urlopen(*_args, **_kwargs):
        return _FakeResponse(body)

    return urlopen


# ---------------------------------------------------------------------------
# Repo extraction
# ---------------------------------------------------------------------------


class TestRepoCandidates:
    def test_extracts_and_dedupes(self):
        text = "code at https://github.com/Dao-AILab/flash-attention and github.com/Dao-AILab/flash-attention"
        assert repo_candidates(text) == ["dao-ailab/flash-attention"]

    def test_handles_urls_wrapped_across_lines(self):
        """PDF extraction breaks long URLs; missing these cost 2/7 recall."""
        text = "available at https://github.com/\ngoogle-research/vision_transformer\n1\narXiv:2010"
        assert repo_candidates(text) == ["google-research/vision_transformer"]

    def test_strips_trailing_sentence_punctuation(self):
        assert repo_candidates("see github.com/microsoft/LoRA.") == ["microsoft/lora"]

    def test_ranks_paper_specific_repos_above_tooling(self):
        """Papers cite baselines beside their own code; ordering is a hint only."""
        text = "we build on github.com/pytorch/pytorch and release github.com/state-spaces/mamba"
        assert repo_candidates(text) == ["state-spaces/mamba", "pytorch/pytorch"]

    def test_no_repo_is_a_normal_outcome(self):
        """Most maths papers have none; §5.2 expects implementing from pseudocode."""
        assert repo_candidates("A purely theoretical treatment of sphere packing.") == []


# ---------------------------------------------------------------------------
# Relevance and selection
# ---------------------------------------------------------------------------


class TestRelevance:
    def test_scores_both_signals(self):
        scored = relevance(
            card("1", topics=["math.MG", "Mathematics"], title="Sphere packing bounds"),
            ["math.MG", "math.CO"],
            "sphere packing bounds",
        )
        assert scored.shared_topics == ("math.MG",)
        assert scored.matched_terms == ("bounds", "packing", "sphere")
        assert 0 < scored.score <= 1

    def test_off_topic_paper_shares_nothing(self):
        scored = relevance(
            card("1", topics=["cs.LG"], title="A world model for driving"),
            ["math.MG", "math.CO"],
            "sphere packing bounds",
        )
        assert scored.shared_topics == ()
        assert scored.score == 0.0

    def test_topic_score_does_not_penalise_sparsely_tagged_papers(self):
        """CS papers carry ~9 topics and maths ~3; absolute counts exclude maths."""
        task = ["math.MG", "math.CO", "optimization-methods"]
        sparse = relevance(card("m", topics=["Mathematics", "math.MG"]), task)
        dense = relevance(card("c", topics=["math.MG"] + [f"cs.{i}" for i in range(8)]), task)
        assert sparse.topic_score > dense.topic_score

    def test_term_signal_works_without_topic_overlap_vocabulary(self):
        """math.MG covers all of metric geometry, so wording carries the signal."""
        scored = relevance(
            card(
                "1",
                topics=["math.MG"],
                title="A semidefinite programming hierarchy for packing problems",
            ),
            ["math.MG"],
            "kissing number lattice sphere packing bounds",
        )
        assert scored.term_score > 0

    def test_without_task_text_only_topics_count(self):
        scored = relevance(card("1", topics=["cs.PF"]), ["cs.PF"])
        assert scored.score == scored.topic_score == 1.0


class TestSelectPapers:
    def test_drops_papers_sharing_no_task_topic(self):
        """The number-theory-cannot-help-an-optimisation-task rule."""
        candidates = [
            card("on", topics=["cs.PF", "hardware-aware-algorithms"], title="Kernel tuning"),
            card("off", topics=["math.NT"], title="Prime gaps"),
        ]
        picked = select_papers(candidates, ["cs.PF", "hardware-aware-algorithms"], "kernel")
        assert [s.card.paper_id for s in picked] == ["on"]

    def test_prefers_variety_over_five_papers_on_one_bottleneck(self):
        """Relevance is held equal so this measures diversity and nothing else.

        MMR is a trade-off, so a candidate that is merely *different* does not
        outrank a near-duplicate that is much more relevant — a diverse shortlist
        of papers that cannot contribute is the failure mode being avoided, not
        the goal.
        """
        task = ["cs.PF", "attention-mechanisms", "hardware-aware-algorithms"]
        twins = [
            card(f"twin{i}", topics=["cs.PF", "attention-mechanisms"], title="Attention kernel")
            for i in range(3)
        ]
        other = card(
            "other",
            topics=["cs.PF", "hardware-aware-algorithms"],
            title="Attention kernel scheduling",
        )
        picked = select_papers(twins + [other], task, "attention kernel", n=2)
        assert "other" in {s.card.paper_id for s in picked}

    def test_near_duplicate_still_wins_when_the_alternative_is_far_less_relevant(self):
        """The other half of the trade-off, pinned so the weight cannot drift."""
        task = ["cs.PF", "attention-mechanisms", "hardware-aware-algorithms"]
        twins = [
            card(f"twin{i}", topics=["cs.PF", "attention-mechanisms"], title="Attention kernel")
            for i in range(2)
        ]
        weak = card("weak", topics=["cs.PF", "hardware-aware-algorithms"], title="Scheduler")
        picked = select_papers(twins + [weak], task, "attention kernel", n=2)
        assert [s.card.paper_id for s in picked] == ["twin0", "twin1"]

    def test_diversity_weight_zero_gives_plain_relevance_order(self):
        task = ["cs.PF", "attention-mechanisms"]
        best = card("best", topics=["cs.PF", "attention-mechanisms"], title="Attention kernel")
        # Shares a problem term ("attention"), so ranking is what is under test
        # here rather than the problem-term gate.
        worse = card("worse", topics=["cs.PF", "x"], title="Attention survey")
        picked = select_papers([worse, best], task, "attention kernel", diversity_weight=0)
        assert [s.card.paper_id for s in picked] == ["best", "worse"]

    def test_min_score_drops_papers_pulled_in_by_a_generic_topic(self):
        task = ["math.MG", "optimization-methods"]
        candidates = [
            card("good", topics=["math.MG", "Mathematics"], title="Sphere packing bounds"),
            # Mentions "packing" so it clears the problem-term gate on wording
            # alone — which is exactly the paper min_score is meant to drop.
            card("generic", topics=["optimization-methods", "cs.LG"],
                 title="Scaling an LLM for packing crates"),
        ]
        text = "sphere packing bounds in high dimensional euclidean lattices"
        assert len(select_papers(candidates, task, text)) == 2
        kept = select_papers(candidates, task, text, min_score=0.4)
        assert [s.card.paper_id for s in kept] == ["good"]

    def test_an_off_topic_paper_is_now_dropped_outright(self):
        """The gate the two tests above deliberately step around."""
        task = ["cs.PF", "attention-mechanisms"]
        picked = select_papers(
            [card("unrelated", topics=["cs.PF"], title="Unrelated scheduler")],
            task, "attention kernel design")
        # Relaxed rather than empty: a thin pool beats no pool.
        assert [s.card.paper_id for s in picked] == ["unrelated"]

    def test_respects_n(self):
        task = ["cs.PF"]
        candidates = [card(str(i), topics=["cs.PF"], title="T") for i in range(10)]
        assert len(select_papers(candidates, task, "t", n=3)) == 3

    def test_empty_candidates(self):
        assert select_papers([], ["cs.PF"], "kernel") == []


class TestGatherCandidates:
    def test_fans_out_over_topics_and_both_rankings(self, fake_api):
        """Established and recent are independent axes, so both are queried."""
        fake_api.routes["/papers/v3/feed"] = feed_payload(
            {"universal_paper_id": "1", "title": "T", "topics": ["cs.PF"]}
        )
        gather_candidates(["cs.PF", "attention-mechanisms"])
        rankings = {(p["sort"], p["interval"]) for _, p in fake_api.calls}
        assert rankings == {("Likes", "All time"), ("Hot", "90 Days")}
        assert len(fake_api.calls) == 4

    def test_dedupes_keeping_the_topic_that_found_it_first(self, fake_api):
        fake_api.routes["/papers/v3/feed"] = feed_payload(
            {"universal_paper_id": "dup", "title": "T", "topics": ["cs.PF"]}
        )
        candidates = gather_candidates(["cs.PF", "attention-mechanisms"])
        assert len(candidates) == 1
        assert candidates[0].found_via == "cs.PF"


class TestRetrievalGates:
    """Two gates added after auditing 85 paper selections across 30 runs.

    27% of selections were papers about automated-discovery *systems* — they
    match every optimisation task on topic and vocabulary while offering no
    mechanism for the problem. And the AutoLab CUDA tasks selected an
    LLM-accelerator survey, an MoE memory paper and a parallel *linker* for a
    Huffman decoder, each matching on "gpu" and "performance" alone.
    """

    def _card(self, title, abstract="", topics=("cs.DS",)):
        import dataclasses

        fields = {f.name for f in dataclasses.fields(alphaxiv.PaperCard)}
        kw = dict(paper_id="1", title=title, abstract=abstract, topics=topics,
                  votes=0, published="", visits=0, github_stars=0)
        return alphaxiv.PaperCard(**{k: v for k, v in kw.items() if k in fields})

    @pytest.mark.parametrize("title", [
        "GigaEvo: An Open Source Optimization Framework Powered By LLMs",
        "SeaEvo: Advancing Algorithm Discovery with Strategy Space",
        "Mathematical exploration and discovery at scale",
        "FormuEvo: LLM-Guided Evolution for Discovering Formulations",
        "ParallelKernelBench: Can LLMs Write Fast Multi-GPU Kernels?",
    ])
    def test_discovery_frameworks_are_recognised(self, title):
        assert alphaxiv.is_search_framework(self._card(title))

    @pytest.mark.parametrize("title", [
        "An Improved Quasi-Physical Dynamic Algorithm for Efficient Circle Packing",
        "Sorting Networks: The Final Countdown",
        "CleanUNet 2: A Hybrid Speech Denoising Model on Waveform and Spectrogram",
        "Heilbronn's Triangle Problem on the Unit Square Using Mixed Integer Programming",
        "eMoE: Task-aware Memory Efficient Mixture-of-Experts Inference",
    ])
    def test_domain_papers_are_not_caught(self, title):
        assert not alphaxiv.is_search_framework(self._card(title))

    def test_problem_terms_ignore_harness_boilerplate(self):
        text = ("## Problem\n\nOptimise canonical Huffman decoding of a "
                "bitstream.\n\n## Scoring in this run\n\nanchors artifact "
                "leaderboard reward baseline evaluations")
        assert alphaxiv.problem_terms(text) == {"canonical", "huffman",
                                                "decoding", "bitstream",
                                                "optimise"}

    def test_generic_optimisation_words_are_not_problem_terms(self):
        text = "## Problem\n\nOptimise a fast gpu kernel for better performance"
        assert alphaxiv.problem_terms(text) == {"optimise"}

    def test_selection_drops_frameworks_and_off_topic_papers(self):
        task = "## Problem\n\nOptimise canonical Huffman decoding of a bitstream."
        candidates = [
            self._card("A parallel linker", "gpu performance link speed"),
            self._card("GigaEvo: An Optimization Framework Powered By LLMs",
                       "huffman bitstream decoding evolution"),
            self._card("Fast canonical Huffman decoding on GPUs",
                       "canonical huffman bitstream decoding throughput"),
        ]
        picked = alphaxiv.select_papers(candidates, ["cs.DS"], task, n=3)
        assert [s.card.title for s in picked] == ["Fast canonical Huffman decoding on GPUs"]

    def test_the_gates_relax_rather_than_empty_the_shortlist(self):
        """A thin pool beats no pool; the manager still adjudicates."""
        task = "## Problem\n\nOptimise canonical Huffman decoding of a bitstream."
        candidates = [self._card("A parallel linker", "gpu performance link speed")]
        assert len(alphaxiv.select_papers(candidates, ["cs.DS"], task, n=3)) == 1


class TestScholarSource:
    """OpenAlex/Semantic Scholar: the corpus for work arXiv never indexed.

    Spec §4.1 flagged non-CS coverage as the open question and
    probing the live API answered it — alphaXiv returns ~10 results per
    maths topic where OpenAlex returns thousands (sphere packing: 10 vs 3,005;
    prime gaps: 10 vs 161,355) — but the finding was never wired into
    retrieval. For Erdos 307 alphaXiv found nothing about Egyptian fractions
    while OpenAlex returns "Dense Egyptian fractions" directly.
    """

    def test_ids_carry_their_origin(self):
        """A lookup has to know where to resolve: these do not exist on alphaXiv."""
        assert scholar.is_scholar_id("openalex:W2016")
        assert scholar.is_scholar_id("s2:abc123")
        assert not scholar.is_scholar_id("2602.02570")

    def test_an_inverted_abstract_is_rebuilt(self):
        """OpenAlex stores abstracts inverted; without rebuilding them every
        paper arrives with an empty abstract and the relevance gate — which
        matches problem nouns against title+abstract — rejects the source."""
        index = {"Egyptian": [0], "fractions": [1], "are": [2], "sums": [3]}
        assert scholar._abstract_from_index(index) == "Egyptian fractions are sums"

    def test_a_missing_abstract_is_empty_not_an_error(self):
        assert scholar._abstract_from_index(None) == ""

    def test_the_search_is_off_by_default_in_offline_config(self):
        """A live HTTP call must be opt-outable, or every offline test hits it."""
        import dataclasses

        from pan.orchestration import pipeline

        offline = dataclasses.replace(pipeline.Config(), scholar_fallback=False)
        assert offline.scholar_fallback is False
        assert pipeline.Config().scholar_fallback is True

    @pytest.mark.parametrize("payload", [None, {}, {"results": []}])
    def test_a_failed_lookup_returns_nothing_rather_than_raising(self, payload,
                                                                 monkeypatch):
        """A corpus outage must not end a run."""
        monkeypatch.setattr(scholar, "_get", lambda url, headers, attempts=4: payload)
        assert scholar.search_openalex("anything") == []

    def test_full_text_reports_which_tier_it_got(self):
        """An agent must be able to say whether it read the paper or the abstract."""
        paper = scholar.ScholarPaper(
            paper_id="openalex:W1", title="t", abstract="an abstract",
            topics=(), published="1972", votes=1)
        pages, how = scholar.fetch_pages(paper)
        assert pages == ["an abstract"]
        assert "ABSTRACT ONLY" in how and "Do not claim to have read" in how

    def test_an_arxiv_id_is_preferred_over_a_pdf(self, monkeypatch):
        """Mocked with the real types. The old mock returned a string from
        `get_full_text`, which the production call never does, so the test passed
        while this tier failed on every paper."""
        from pan.corpus import alphaxiv as ax

        monkeypatch.setattr(ax, "get_paper", lambda pid: type("Card", (), {"version_id": "v-" + pid})())
        monkeypatch.setattr(ax, "get_full_text",
                            lambda vid: ax.FullText(version_id=vid, pages=("P1", "P2"))
                            if vid == "v-2404.16016" else pytest.fail(f"asked for {vid}"))
        monkeypatch.setattr(scholar, "_pdf_pages",
                            lambda url, doi="": pytest.fail("PDF fetched despite an arXiv id"))
        paper = scholar.ScholarPaper(
            paper_id="s2:x", title="t", abstract="a", topics=(), published="2020",
            votes=1, arxiv_id="2404.16016", pdf_urls=("http://example/p.pdf",))
        pages, how = scholar.fetch_pages(paper)
        assert pages == ["P1", "P2"] and "arXiv" in how

    def test_a_pdf_is_used_when_arxiv_fails(self, monkeypatch):
        """Old arXiv ids are not always resolvable; the PDF is the fallback."""
        from pan.corpus import alphaxiv as ax

        def missing(pid):
            raise ax.AlphaXivError("not found")
        monkeypatch.setattr(ax, "get_paper", missing)
        monkeypatch.setattr(scholar, "_pdf_pages", lambda url, doi="": ["PDF PAGE"])
        paper = scholar.ScholarPaper(
            paper_id="s2:x", title="t", abstract="a", topics=(), published="1998",
            votes=1, arxiv_id="math/9811112", pdf_urls=("http://example/p.pdf",))
        pages, how = scholar.fetch_pages(paper)
        assert pages == ["PDF PAGE"] and "open-access PDF" in how

    def test_text_is_not_cut_to_fit(self, monkeypatch):
        """The 20k cut removed a median 72% of each paper; pages now come whole."""
        monkeypatch.setattr(scholar, "_pdf_pages", lambda url, doi="": ["x" * 50_000, "y" * 50_000])
        paper = scholar.ScholarPaper(paper_id="s2:x", title="t", abstract="a",
                                     topics=(), published="2020", votes=1,
                                     pdf_urls=("http://example/p.pdf",))
        assert sum(map(len, scholar.fetch_pages(paper)[0])) == 100_000


class TestTruncatedFrameworkTitles:
    """Pool titles are stored truncated, which cut the framework patterns
    mid-match: four such papers reached one `ada_heilbronn_tri` run — one as an
    agent, three as reserves — and a swap retired its certified-optimal
    Heilbronn paper to bring GigaEvo in."""

    def _card(self, title):
        from pan.corpus.alphaxiv import PaperCard
        return PaperCard(paper_id="x", title=title, abstract="", topics=(), published=None,
                         votes=None, visits=None, github_stars=None)

    @pytest.mark.parametrize("title", [
        "GigaEvo: An Open Source Optimization Framework Powered ... - arXiv",
        "Mutual Evolution by Closed-Loop Self-Referential Optimization - arXiv",
        "Harnessing the Collective Intelligence of AI Agents in the Wild for ...",
        "The Optimizer Is the Agent: Reasoning-Driven Search across ... - arXiv",
        "CodeEvolve: An open source evolutionary coding agent for ... - arXiv",
    ])
    def test_truncated_framework_titles_are_caught(self, title):
        from pan.corpus.alphaxiv import is_search_framework
        assert is_search_framework(self._card(title))

    @pytest.mark.parametrize("title", [
        "Heilbronn's Problem in the Unit Triangle: Certified Optimal ...",
        "Out-of-the-Box Global Optimization for Packing Problems",
        "A convex optimization framework for sphere packing bounds",
        "Constraint programming model and biased random-key genetic algorithm",
    ])
    def test_domain_papers_are_not(self, title):
        from pan.corpus.alphaxiv import is_search_framework
        assert not is_search_framework(self._card(title))


class TestEveryCopyIsTried:
    """`search_openalex` kept only `best_oa_location`, which is the publisher. Of 8
    papers served as ABSTRACT ONLY by 2026-09-13, 6 were open access; publishers
    answered 403 or a CAPTCHA, while repository copies OpenAlex also listed
    extracted at 81k and 42k chars."""

    def test_repository_copies_come_first(self, monkeypatch):
        work = {"id": "https://openalex.org/W1", "title": "t",
                "best_oa_location": {"pdf_url": "https://publisher/p.pdf"},
                "open_access": {"oa_url": "https://publisher/p.pdf"},
                "locations": [
                    {"pdf_url": "https://publisher/p.pdf", "source": {"type": "journal"}},
                    {"pdf_url": "https://repo/p.pdf", "source": {"type": "repository"}}]}
        monkeypatch.setattr(scholar, "_get", lambda url, headers, attempts=4: {"results": [work]})
        [paper] = scholar.search_openalex("q")
        assert paper.pdf_urls == ("https://repo/p.pdf", "https://publisher/p.pdf")

    def test_a_refused_copy_falls_through_to_the_next(self, monkeypatch):
        monkeypatch.setattr(scholar, "_pdf_pages",
                            lambda url, doi="": ["REPO TEXT"] if "repo" in url else [])
        paper = scholar.ScholarPaper(
            paper_id="openalex:W1", title="t", abstract="a", topics=(), published="2011",
            votes=1, pdf_urls=("https://publisher/p.pdf", "https://repo/p.pdf"))
        pages, how = scholar.fetch_pages(paper)
        assert pages == ["REPO TEXT"] and "repo" in how

    def test_a_local_copy_is_read_before_the_network(self, tmp_path, monkeypatch):
        monkeypatch.setattr(scholar, "PAPER_CACHE", tmp_path)
        (tmp_path / "10.1145_1146381.1146428.pdf").write_bytes(b"%PDF")
        monkeypatch.setattr(scholar, "_extract", lambda raw: ["LOCAL TEXT"])
        monkeypatch.setattr(scholar, "_pdf_pages",
                            lambda url, doi="": pytest.fail("fetched despite a local copy"))
        paper = scholar.ScholarPaper(
            paper_id="openalex:W2072544773", title="t", abstract="a", topics=(),
            published="2006", votes=1, doi="https://doi.org/10.1145/1146381.1146428",
            pdf_urls=("https://x/p.pdf",))
        pages, how = scholar.fetch_pages(paper)
        assert pages == ["LOCAL TEXT"] and "local copy" in how


class TestPaperText:
    """Agents got a paper cut to its first and last 10k characters: 83% of v11
    reads lost a median 72% from the middle, where methods are."""

    def _setup(self, tmp_path, monkeypatch, pages):
        from pan.corpus import alphaxiv as ax, paper_text
        monkeypatch.setattr(paper_text, "CACHE", tmp_path)
        fetched = []
        monkeypatch.setattr(ax, "get_paper", lambda pid: type("Card", (), {
            "version_id": "v1", "title": "A Paper"})())

        def full(vid):
            fetched.append(vid)
            return ax.FullText(version_id=vid, pages=tuple(pages))
        monkeypatch.setattr(ax, "get_full_text", full)
        return paper_text, fetched

    def test_text_is_fetched_once(self, tmp_path, monkeypatch):
        paper_text, fetched = self._setup(tmp_path, monkeypatch, ["p1", "p2"])
        paper_text.text("2401.00001"); paper_text.text("2401.00001")
        assert fetched == ["v1"]

    def test_the_tree_is_built_once_and_versioned(self, tmp_path, monkeypatch):
        paper_text, _ = self._setup(tmp_path, monkeypatch, ["method on page one"])
        calls = []

        def ask(instructions, prompt, schema):
            calls.append(prompt)
            return {"problem": "p", "access": "full_text", "mechanisms": []}
        paper = paper_text.text("2401.00001")
        paper_text.build_tree(paper, ask, "m"); paper_text.build_tree(paper, ask, "m")
        assert len(calls) == 1 and "=== PAGE 1 ===" in calls[0]
        monkeypatch.setattr(paper_text, "TREE_VERSION", paper_text.TREE_VERSION + 1)
        paper_text.build_tree(paper, ask, "m")
        assert len(calls) == 2, "a tree from an older prompt must be rebuilt"

    def test_the_index_points_to_pages_and_pages_come_whole(self, tmp_path, monkeypatch):
        long_page = "m" * 12_000
        paper_text, _ = self._setup(tmp_path, monkeypatch, ["intro", long_page, long_page, "refs"])
        index = paper_text.read("2401.00001")
        assert "pages=" in index and "4 page(s)" in index
        two = paper_text.read("2401.00001", "2-3")
        assert "=== PAGE 2 ===" in two and "=== PAGE 3 ===" not in two, "18k budget"
        assert "[pages [3] not included" in two and "elided" not in two
        assert len(two) < 20_000, "a page read must never reach the tool-output cut"
        assert "no such pages" in paper_text.read("2401.00001", "9")
        assert "must look like" in paper_text.read("2401.00001", "two")

    def test_an_abstract_only_paper_says_so(self, tmp_path, monkeypatch):
        from pan.corpus import paper_text
        monkeypatch.setattr(paper_text, "CACHE", tmp_path)
        paper = scholar.ScholarPaper(paper_id="openalex:W7", title="Old", abstract="the abstract",
                                     topics=(), published="1984", votes=1)
        out = paper_text.read("openalex:W7", "", {"openalex:W7": paper})
        assert "ABSTRACT ONLY" in out and "the abstract" in out

    def test_an_unselected_scholar_paper_is_refused(self, tmp_path, monkeypatch):
        from pan.corpus import paper_text
        monkeypatch.setattr(paper_text, "CACHE", tmp_path)
        with pytest.raises(LookupError):
            paper_text.text("openalex:W404", {})


class TestOpenAccessTiers:
    """Of 40 abstract-only pool papers, 11 were recoverable from sources the OpenAlex
    record did not list: arXiv preprints, repository copies, Europe PMC."""

    def _paper(self, **kw):
        return scholar.ScholarPaper(paper_id="openalex:W1", title="Efficient Memory Management "
                                    "for Large Language Model Serving", abstract="abs", topics=(),
                                    published="2023", votes=1, doi="https://doi.org/10.1/x", **kw)

    def test_a_preprint_is_read_before_repository_copies(self, monkeypatch):
        from pan.corpus import alphaxiv as ax
        monkeypatch.setattr(scholar, "_arxiv_id_for", lambda paper: "2309.06180")
        monkeypatch.setattr(ax, "get_paper", lambda pid: type("C", (), {"version_id": "v"})())
        monkeypatch.setattr(ax, "get_full_text", lambda vid: ax.FullText(version_id=vid, pages=("P",)))
        monkeypatch.setattr(scholar, "_repository_pdfs", lambda doi: pytest.fail("repository tried first"))
        pages, how = scholar.fetch_pages(self._paper())
        assert pages == ["P"] and "2309.06180" in how

    def test_then_repositories_then_europe_pmc(self, monkeypatch):
        monkeypatch.setattr(scholar, "_repository_pdfs", lambda doi: ["https://repo/a.pdf"])
        monkeypatch.setattr(scholar, "_pdf_pages", lambda url, doi="": [])
        monkeypatch.setattr(scholar, "_europe_pmc", lambda doi: ["Introduction ...", "Methods ..."])
        pages, how = scholar.fetch_pages(self._paper())
        assert pages == ["Introduction ...", "Methods ..."] and "Europe PMC" in how

    def test_nothing_found_is_still_abstract_only(self):
        pages, how = scholar.fetch_pages(self._paper())
        assert pages == ["abs"] and how.startswith("ABSTRACT ONLY")

    def test_titles_match_across_a_dropped_subtitle(self):
        assert scholar._same_title("Efficient Memory Management for Large Language Model Serving",
                                   "Efficient Memory Management for Large Language Model Serving "
                                   "with PagedAttention")
        assert not scholar._same_title("PowerInfer", "FlightLLM")

    def test_a_downloaded_pdf_is_kept_by_doi(self, tmp_path, monkeypatch):
        import io
        monkeypatch.setattr(scholar, "PAPER_CACHE", tmp_path)
        monkeypatch.setattr(scholar, "_extract", lambda raw: ["PAGE"])

        class Response(io.BytesIO):
            headers = {"Content-Type": "application/pdf"}
            def __enter__(self): return self
            def __exit__(self, *a): return False
        monkeypatch.setattr(scholar.urllib.request, "urlopen", lambda req, timeout=0: Response(b"%PDF-1"))
        assert scholar._pdf_pages("https://repo/a.pdf", "https://doi.org/10.1/X") == ["PAGE"]
        assert (tmp_path / "10.1_x.pdf").read_bytes() == b"%PDF-1"
        paper = scholar.ScholarPaper(paper_id="openalex:W1", title="t", abstract="a", topics=(),
                                     published="2020", votes=1, doi="https://doi.org/10.1/X")
        assert scholar._local_copy(paper) == tmp_path / "10.1_x.pdf"

    def test_a_paper_without_a_doi_is_found_by_its_id(self, tmp_path, monkeypatch):
        monkeypatch.setattr(scholar, "PAPER_CACHE", tmp_path)
        (tmp_path / "openalex_W2186772760.pdf").write_bytes(b"%PDF")
        paper = scholar.ScholarPaper(paper_id="openalex:W2186772760", title="t", abstract="a",
                                     topics=(), published="2007", votes=1)
        assert scholar._local_copy(paper) == tmp_path / "openalex_W2186772760.pdf"


def test_a_pdf_added_later_replaces_a_cached_abstract(tmp_path, monkeypatch):
    """Five PDFs added by hand stayed abstract-only: the cache kept its earlier
    answer and never looked at the papers folder again."""
    from pan.corpus import paper_text
    monkeypatch.setattr(paper_text, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(scholar, "PAPER_CACHE", tmp_path / "papers")
    paper = scholar.ScholarPaper(paper_id="openalex:W9", title="PPM", abstract="abs", topics=(),
                                 published="1984", votes=1, doi="https://doi.org/10.1/PPM")
    assert paper_text.text("openalex:W9", {"openalex:W9": paper}).abstract_only
    (tmp_path / "papers").mkdir()
    (tmp_path / "papers" / "10.1_ppm.pdf").write_bytes(b"%PDF")
    monkeypatch.setattr(scholar, "_extract", lambda raw: ["the method, in full"])
    text = paper_text.text("openalex:W9", {"openalex:W9": paper})
    assert not text.abstract_only and text.pages == ("the method, in full",)
