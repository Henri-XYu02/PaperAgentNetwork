"""OpenAlex and Semantic Scholar: the corpus for work arXiv never indexed.

Spec §4.1 flagged this as the open question for non-CS tasks, and
probing the live API (2026-08) answered it — alphaXiv returns about ten results per
maths topic where OpenAlex returns thousands:

    sphere packing kissing number        alphaXiv 10   OpenAlex 3,005   S2 2,042
    additive combinatorics sumset        alphaXiv 10   OpenAlex 1,477
    Erdos discrepancy problem            alphaXiv  9   OpenAlex 2,039   S2 53,047
    analytic number theory prime gaps    alphaXiv 10   OpenAlex 161,355 S2 2,494

and OpenAlex's top hit for the first is *Sphere Packings, Lattices and Groups*,
which arXiv does not contain. The finding was never turned into a retrieval
path; this module is that path.

**Full text is available for some of these, not all.** `fetch_pages` tries
an arXiv id, a local copy, then every open-access PDF it knows of, and falls
back to the abstract — returning *which* tier it got. An agent must be able to say whether it read the
paper or only its abstract: claiming to have read a proof it could not see is
exactly the §4.2 hallucination, and a source with patchy coverage makes that
easier, not more excusable.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

from pan import PAPER

OPENALEX_URL = "https://api.openalex.org"
S2_URL = "https://api.semanticscholar.org/graph/v1"
# OpenAlex serves a faster pool to requests that give a contact address, and
# Unpaywall answers only those: set PAN_MAILTO to your own.
MAILTO = os.environ.get("PAN_MAILTO", "")
USER_AGENT = "pan/0.1"
S2_KEY_FILE = Path(__file__).resolve().parent.parent.parent / "api_key" / ".semantic-scholar-key.txt"

# Ids carry their origin so the rest of the pipeline can route a lookup: an
# alphaXiv id resolves against alphaXiv, these do not exist there at all.
OPENALEX_PREFIX = "openalex:"
S2_PREFIX = "s2:"

# PDFs fetched by hand, named by DOI (`10.1145_1146381.1146428.pdf`). Publishers
# refuse scripted downloads even of open-access papers — Wiley, ACM, Taylor &
# Francis and the Royal Society answered 403 and IOP a CAPTCHA page on
# 2026-09-13 — so a paper that keeps being selected can only be read this way.
PAPER_CACHE = PAPER / "pdf"


@dataclass(frozen=True)
class ScholarPaper:
    """A paper from outside arXiv. Shaped like `alphaxiv.PaperCard` on purpose."""

    paper_id: str
    title: str
    abstract: str
    topics: tuple[str, ...]
    published: str | None
    votes: int | None
    venue: str = ""
    pdf_urls: tuple[str, ...] = ()
    arxiv_id: str = ""
    doi: str = ""
    # Whether `fetch_pages` reached more than the abstract, resolved once
    # when the pool is built. None until then.
    full_text: bool | None = None


def from_record(record: dict) -> ScholarPaper:
    """A saved record, including pools written while a paper held one `pdf_url`."""
    record = dict(record)
    legacy = record.pop("pdf_url", "")
    record["pdf_urls"] = tuple(record.get("pdf_urls") or ([legacy] if legacy else []))
    return ScholarPaper(**record)


def _get(url: str, headers: dict[str, str], attempts: int = 4):
    for attempt in range(attempts):
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **headers})
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.loads(response.read().decode())
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503):
                return None
            time.sleep(2 * (attempt + 1))       # S2 throttles hard and recovers
        except Exception:
            return None
    return None


def _abstract_from_index(index: dict | None) -> str:
    """OpenAlex stores abstracts as an inverted index; rebuild the text.

    Without this every OpenAlex paper arrives with an empty abstract, and the
    relevance gate — which matches problem nouns against title+abstract — would
    reject the whole source.
    """
    if not index:
        return ""
    positions: list[tuple[int, str]] = []
    for word, spots in index.items():
        positions.extend((spot, word) for spot in spots)
    return " ".join(word for _, word in sorted(positions))


def search_openalex(query: str, limit: int = 12) -> list[ScholarPaper]:
    url = (f"{OPENALEX_URL}/works?search={urllib.parse.quote(query)}"
           f"&per-page={limit}&mailto={MAILTO}")
    payload = _get(url, {})
    if not payload or "results" not in payload:
        return []
    papers = []
    for work in payload["results"]:
        identifier = (work.get("id") or "").rsplit("/", 1)[-1]
        if not identifier:
            continue
        venue = ((work.get("primary_location") or {}).get("source") or {}).get(
            "display_name") or ""
        access = work.get("open_access") or {}
        best = work.get("best_oa_location") or {}
        doi = (work.get("ids") or {}).get("doi") or ""
        # Every copy, repositories first. `best_oa_location` alone is the
        # publisher: of 8 papers served as ABSTRACT ONLY by 2026-09-13, 6 were
        # open access, every publisher link refused the download, and the
        # repository copies OpenAlex also lists extracted at 81k and 42k chars.
        located = sorted(work.get("locations") or [],
                         key=lambda loc: ((loc.get("source") or {}).get("type") != "repository"))
        urls = [loc.get("pdf_url") for loc in located] + [best.get("pdf_url"), access.get("oa_url")]
        papers.append(ScholarPaper(
            paper_id=f"{OPENALEX_PREFIX}{identifier}",
            title=work.get("title") or work.get("display_name") or "",
            abstract=_abstract_from_index(work.get("abstract_inverted_index")),
            topics=tuple(c.get("display_name", "") for c in (work.get("concepts") or [])[:6]),
            published=str(work.get("publication_year") or ""),
            votes=work.get("cited_by_count"),
            venue=venue,
            pdf_urls=tuple(dict.fromkeys(url for url in urls if url)),
            doi=doi,
        ))
    return [p for p in papers if p.title]


def search_semantic_scholar(query: str, limit: int = 12) -> list[ScholarPaper]:
    key = S2_KEY_FILE.read_text().strip() if S2_KEY_FILE.is_file() else ""
    fields = ("title,abstract,year,citationCount,venue,fieldsOfStudy,"
              "openAccessPdf,externalIds")
    url = (f"{S2_URL}/paper/search?query={urllib.parse.quote(query)}"
           f"&limit={limit}&fields={fields}")
    payload = _get(url, {"x-api-key": key} if key else {})
    if not payload or "data" not in payload:
        return []
    return [
        ScholarPaper(
            paper_id=f"{S2_PREFIX}{paper['paperId']}",
            title=paper.get("title") or "",
            abstract=paper.get("abstract") or "",
            topics=tuple(paper.get("fieldsOfStudy") or ()),
            published=str(paper.get("year") or ""),
            votes=paper.get("citationCount"),
            venue=paper.get("venue") or "",
            pdf_urls=tuple(url for url in [(paper.get("openAccessPdf") or {}).get("url")] if url),
            arxiv_id=(paper.get("externalIds") or {}).get("ArXiv") or "",
            doi=(paper.get("externalIds") or {}).get("DOI") or "",
        )
        for paper in payload["data"] if paper.get("paperId") and paper.get("title")
    ]


def search(query: str, limit: int = 12) -> list[ScholarPaper]:
    """OpenAlex first, Semantic Scholar to fill the gap.

    OpenAlex needs no key and its maths coverage measured strictly better in the
    probe; S2 is queried only for what OpenAlex did not supply, because its
    per-key budget is roughly one request per second.
    """
    found = search_openalex(query, limit)
    if len(found) >= limit:
        return found[:limit]
    seen = {p.title.lower() for p in found}
    for paper in search_semantic_scholar(query, limit - len(found)):
        if paper.title.lower() not in seen:
            found.append(paper)
    return found[:limit]


def is_scholar_id(paper_id: str) -> bool:
    return paper_id.startswith((OPENALEX_PREFIX, S2_PREFIX))


# Pages read from one PDF. A bound on a pathological download, not on reading:
# agents open pages on demand (`paper_text`), so nothing is cut to fit a prompt.
MAX_PAGES = 80


def fetch_pages(paper: ScholarPaper) -> tuple[list[str], str]:
    """The paper's text page by page, and how it was obtained.

    Tiers, strongest first. The tier is returned because an agent must be
    able to say which one it had: claiming to have read a proof it could only
    see the abstract of is exactly the hallucination §4.2 forbids.

    1. an arXiv id — through alphaXiv's full text;
    2. a copy in `PAPER_CACHE`, for papers whose publisher refuses downloads;
    3. each open-access PDF in turn — a refused one is not the end of the list;
    4. none of these — the abstract, and the agent is told that is all there is.
    """
    if paper.arxiv_id:
        try:
            from pan.corpus import alphaxiv

            # alphaXiv serves full text by *version* id. This tier used to pass the
            # arXiv id and slice the result as a string; both failed into a bare
            # except, so no OpenAlex paper with an arXiv id was ever read here.
            version = alphaxiv.get_paper(paper.arxiv_id).version_id
            pages = list(alphaxiv.get_full_text(version).pages)
            if any(page.strip() for page in pages):
                return pages, "full text via arXiv"
        except Exception:
            pass

    local = _local_copy(paper)
    if local is not None:
        pages = _extract(local.read_bytes())
        if pages:
            return pages, f"full text from a local copy ({local.name})"

    for url in paper.pdf_urls:
        pages = _pdf_pages(url, paper.doi)
        if pages:
            return pages, f"full text from open-access PDF ({url})"

    # Legal open-access copies the OpenAlex record does not list. Of the 40
    # abstract-only candidates in the 17 task pools on 2026-09-18, these recovered
    # 11: five preprints OpenAlex had not linked (vLLM, PowerInfer, FlightLLM,
    # MoESys, PLINK 2), two repository copies, four from Europe PMC. Publisher
    # copies answer 403 to any client, so they are not retried here.
    arxiv_id = _arxiv_id_for(paper)
    if arxiv_id:
        try:
            from pan.corpus import alphaxiv

            pages = list(alphaxiv.get_full_text(alphaxiv.get_paper(arxiv_id).version_id).pages)
        except Exception:
            pages = _pdf_pages(f"https://arxiv.org/pdf/{arxiv_id}", paper.doi)
        if any(page.strip() for page in pages):
            return pages, f"full text via arXiv ({arxiv_id}, found by title or DOI)"
    for url in _repository_pdfs(paper.doi):
        pages = _pdf_pages(url, paper.doi)
        if pages:
            return pages, f"full text from a repository copy ({url})"
    pages = _europe_pmc(paper.doi)
    if pages:
        return pages, "full text from Europe PMC (sections, not pages)"

    return [paper.abstract], ("ABSTRACT ONLY — no open-access full text. Do not "
                              "claim to have read this paper's proofs; cite it as "
                              "an abstract-level reference or say it is unavailable.")


def id_file(paper_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", paper_id) + ".pdf"


def _local_copy(paper: ScholarPaper) -> Path | None:
    """A PDF put in `PAPER_CACHE` by hand or kept from a download: named by DOI, or
    by paper id for a paper with none (a 2007 GraphiCon paper has no DOI)."""
    names = ([_doi_file(paper.doi)] if paper.doi else []) + [id_file(paper.paper_id)]
    return next((PAPER_CACHE / n for n in names if (PAPER_CACHE / n).is_file()), None)


def _pdf_pages(url: str, doi: str = "") -> list[str]:
    """A PDF's pages. A readable download is kept under `PAPER_CACHE` by DOI, so the
    local-copy tier serves it from then on."""
    try:
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=60) as response:
            if "pdf" not in (response.headers.get("Content-Type") or "").lower():
                return []
            raw = response.read(25_000_000)
    except Exception:
        return []
    pages = _extract(raw)
    if pages and doi:
        PAPER_CACHE.mkdir(parents=True, exist_ok=True)
        (PAPER_CACHE / _doi_file(doi)).write_bytes(raw)
    return pages


def _doi_file(doi: str) -> str:
    return doi.lower().removeprefix("https://doi.org/").replace("/", "_") + ".pdf"


def _bare_doi(doi: str) -> str:
    return doi.lower().removeprefix("https://doi.org/")


def _same_title(a: str, b: str) -> bool:
    # arXiv titles often carry a subtitle the published version drops
    # ("... Model Serving" vs "... Model Serving with PagedAttention").
    a, b = (re.sub(r"[^a-z0-9]", "", x.lower()) for x in (a, b))
    return bool(a and b) and (a.startswith(b) or b.startswith(a))


def _arxiv_id_for(paper: ScholarPaper) -> str:
    """A preprint of the paper: Semantic Scholar's cross-reference by DOI, else an
    arXiv title search whose hit must match the title."""
    if paper.doi:
        key = S2_KEY_FILE.read_text().strip() if S2_KEY_FILE.is_file() else ""
        found = _get(f"{S2_URL}/paper/DOI:{urllib.parse.quote(_bare_doi(paper.doi))}"
                     "?fields=externalIds", {"x-api-key": key} if key else {})
        arxiv = ((found or {}).get("externalIds") or {}).get("ArXiv")
        if arxiv:
            return arxiv
    query = urllib.parse.quote(f'ti:"{re.sub(r"[^A-Za-z0-9 ]", " ", paper.title)[:150]}"')
    try:
        request = urllib.request.Request(
            f"https://export.arxiv.org/api/query?search_query={query}&max_results=5",
            headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=30) as response:
            feed = response.read().decode()
    except Exception:
        return ""
    for entry in re.findall(r"<entry>(.*?)</entry>", feed, re.S):
        title = re.search(r"<title>(.*?)</title>", entry, re.S)
        ident = re.search(r"arxiv\.org/abs/([^<]+?)(?:v\d+)?</id>", entry)
        if title and ident and _same_title(" ".join(title.group(1).split()), paper.title):
            return ident.group(1)
    return ""


def _repository_pdfs(doi: str) -> list[str]:
    """Open-access PDF links Unpaywall and Semantic Scholar know for a DOI."""
    if not doi:
        return []
    urls: list[str] = []
    unpaywall = _get(f"https://api.unpaywall.org/v2/{urllib.parse.quote(_bare_doi(doi))}"
                     f"?email={urllib.parse.quote(MAILTO)}", {})
    for location in (unpaywall or {}).get("oa_locations") or []:
        if location.get("url_for_pdf"):
            urls.append(location["url_for_pdf"])
    key = S2_KEY_FILE.read_text().strip() if S2_KEY_FILE.is_file() else ""
    s2 = _get(f"{S2_URL}/paper/DOI:{urllib.parse.quote(_bare_doi(doi))}?fields=openAccessPdf",
              {"x-api-key": key} if key else {})
    if ((s2 or {}).get("openAccessPdf") or {}).get("url"):
        urls.append(s2["openAccessPdf"]["url"])
    return list(dict.fromkeys(urls))


def _europe_pmc(doi: str) -> list[str]:
    """An open-access article's body from Europe PMC, one section per page.

    PMC answers a plain PDF request with an HTML page, and the publishers behind
    these copies with 403; Europe PMC's full-text service is the route it offers
    for programmatic reading."""
    if not doi:
        return []
    found = _get("https://www.ebi.ac.uk/europepmc/webservices/rest/search?query="
                 f"DOI:%22{urllib.parse.quote(_bare_doi(doi))}%22&resultType=core&format=json", {})
    pmcid = next((r["pmcid"] for r in ((found or {}).get("resultList") or {}).get("result", [])
                  if r.get("pmcid") and r.get("isOpenAccess") == "Y"), "")
    if not pmcid:
        return []
    try:
        request = urllib.request.Request(
            f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML",
            headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=60) as response:
            root = ElementTree.fromstring(response.read())
    except Exception:
        return []
    body = root.find(".//body")
    if body is None:
        return []
    sections = body.findall("sec") or [body]
    return [text for text in (" ".join("".join(sec.itertext()).split()) for sec in sections) if text]


def _extract(raw: bytes) -> list[str]:
    try:
        import io

        import pypdf

        reader = pypdf.PdfReader(io.BytesIO(raw))
        pages = [page.extract_text() or "" for page in reader.pages[:MAX_PAGES]]
    except Exception:
        return []
    return pages if any(page.strip() for page in pages) else []
