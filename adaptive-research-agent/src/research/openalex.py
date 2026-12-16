import logging
import os
import re
import time

from dotenv import load_dotenv
import httpx

load_dotenv()

log = logging.getLogger("openalex")

OPENALEX_WORKS_URL = "https://api.openalex.org/works"
SEMANTIC_SCHOLAR_SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
ARXIV_SOURCE_ID = "S4306400194"
_USER_AGENT = "LocalAdaptiveResearchAgent/1.0 (mailto:research-agent@localhost)"

_OPENALEX_CACHE: dict[tuple[str, int], list[dict]] = {}
_LAST_REQUEST_TS: float = 0.0
_MIN_REQUEST_INTERVAL: float = 0.30
_CONSECUTIVE_429: int = 0
_CIRCUIT_OPEN_UNTIL: float = 0.0


def reconstruct_abstract(inverted_index: dict | None) -> str:
    """Reconstruct plain-text abstract from OpenAlex inverted index format."""
    if not inverted_index or not isinstance(inverted_index, dict):
        return ""
    pos_to_word: dict[int, str] = {}
    for word, positions in inverted_index.items():
        if not isinstance(positions, list):
            continue
        for pos in positions:
            if isinstance(pos, int):
                pos_to_word[pos] = word
    if not pos_to_word:
        return ""
    return " ".join(pos_to_word[i] for i in sorted(pos_to_word))


def extract_arxiv_id_from_work(work: dict) -> str:
    """Extract canonical arXiv ID (without version suffix) from OpenAlex work metadata."""
    candidates: list[str] = []

    doi = work.get("doi") or ""
    if doi:
        candidates.append(str(doi))

    primary_loc = work.get("primary_location") or {}
    for key in ("landing_page_url", "pdf_url"):
        val = primary_loc.get(key)
        if val:
            candidates.append(str(val))

    for loc in work.get("locations") or []:
        for key in ("landing_page_url", "pdf_url"):
            val = loc.get(key)
            if val:
                candidates.append(str(val))

    url_pattern = re.compile(
        r"arxiv\.org/(?:abs|pdf)/([0-9]{4}\.[0-9]{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/[0-9]{7})(?:v\d+)?",
        re.IGNORECASE,
    )
    doi_pattern = re.compile(
        r"10\.48550/arxiv\.([0-9]{4}\.[0-9]{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/[0-9]{7})(?:v\d+)?",
        re.IGNORECASE,
    )

    for text in candidates:
        m = url_pattern.search(text)
        if m:
            return m.group(1)
        m2 = doi_pattern.search(text)
        if m2:
            return m2.group(1)

    return ""


def _sanitize_filter_term(term: str) -> str:
    cleaned = term.replace("_", " ").replace('"', " ").replace(",", " ").replace(":", " ")
    cleaned = re.sub(r"[^\w\s\-]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def infer_arxiv_publication_date(arxiv_id: str, raw_date: str = "") -> str:
    """
    Derive consistent initial submission YYYY-MM from standard arXiv IDs (YYMM.NNNNN)
    so revision dates and placeholder '-01-01' dates do not drift across sources.
    """
    m = re.match(r"^(\d{2})(0[1-9]|1[0-2])\.\d{4,5}(?:v\d+)?$", str(arxiv_id or "").strip())
    if m:
        year = 2000 + int(m.group(1))
        month = m.group(2)
        return f"{year}-{month}"

    cleaned = str(raw_date or "").strip()
    if cleaned.endswith("-01-01") and len(cleaned) == 10:
        return cleaned[:4]
    return cleaned


def _work_to_paper(work: dict) -> dict | None:
    arxiv_id = extract_arxiv_id_from_work(work)
    if not arxiv_id:
        return None

    title = (work.get("title") or work.get("display_name") or "").replace("\n", " ").strip()
    if not title:
        return None

    abstract = reconstruct_abstract(work.get("abstract_inverted_index"))
    authors = []
    for auth in work.get("authorships") or []:
        author_obj = auth.get("author") or {}
        name = author_obj.get("display_name")
        if name:
            authors.append(name)

    raw_pub_date = work.get("publication_date") or (
        str(work.get("publication_year")) if work.get("publication_year") else ""
    )
    pub_date = infer_arxiv_publication_date(arxiv_id, raw_pub_date)
    concepts = [c.get("display_name", "") for c in (work.get("concepts") or [])[:4] if c.get("display_name")]
    cited_by_count = int(work.get("cited_by_count") or 0)

    return {
        "arxiv_id": arxiv_id,
        "title": title,
        "authors": authors,
        "abstract": abstract,
        "url": f"https://arxiv.org/abs/{arxiv_id}",
        "published": pub_date,
        "categories": concepts,
        "cited_by_count": cited_by_count,
        "source": "openalex",
    }


def _query_openalex(filter_expr: str, per_page: int, sort: str = "cited_by_count:desc", timeout: float = 10.0) -> list[dict]:
    """Query OpenAlex Works API with polite rate-limiting and a 120s 429 circuit breaker."""
    global _LAST_REQUEST_TS, _CONSECUTIVE_429, _CIRCUIT_OPEN_UNTIL

    now = time.monotonic()
    if now < _CIRCUIT_OPEN_UNTIL:
        return []

    params: dict[str, str | int] = {
        "filter": filter_expr,
        "per-page": per_page,
        "sort": sort,
        "mailto": os.getenv("OPENALEX_MAILTO", "research-agent@example.com"),
    }
    api_key = os.getenv("OPENALEX_API_KEY")
    if api_key:
        params["api_key"] = api_key

    headers = {"User-Agent": _USER_AGENT}

    for _ in range(2):
        elapsed = time.monotonic() - _LAST_REQUEST_TS
        if elapsed < _MIN_REQUEST_INTERVAL:
            time.sleep(_MIN_REQUEST_INTERVAL - elapsed)
        try:
            with httpx.Client(timeout=timeout, follow_redirects=True) as client:
                _LAST_REQUEST_TS = time.monotonic()
                resp = client.get(OPENALEX_WORKS_URL, params=params, headers=headers)
                if resp.status_code == 429:
                    _CONSECUTIVE_429 += 1
                    if _CONSECUTIVE_429 >= 2:
                        _CIRCUIT_OPEN_UNTIL = time.monotonic() + 120.0
                        log.warning("OpenAlex rate-limited (429) -> circuit breaker open for 120s.")
                        return []
                    time.sleep(1.0)
                    continue
                if resp.status_code != 200:
                    log.warning("OpenAlex HTTP %s for filter '%s'", resp.status_code, filter_expr)
                    return []
                _CONSECUTIVE_429 = 0
                return resp.json().get("results", []) or []
        except Exception as e:
            log.warning("OpenAlex request failed ('%s'): %s", filter_expr, e)
            return []
    return []


def _query_semantic_scholar_arxiv(term: str, max_results: int = 8, timeout: float = 10.0) -> list[dict]:
    """Fallback citation-aware search via Semantic Scholar Graph API filtered to arXiv works."""
    params = {
        "query": term,
        "limit": min(20, max_results * 2),
        "fields": "title,abstract,authors,year,citationCount,externalIds,publicationDate",
    }
    headers = {"User-Agent": _USER_AGENT}
    s2_key = os.getenv("SEMANTIC_SCHOLAR_API_KEY")
    if s2_key:
        headers["x-api-key"] = s2_key

    try:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            resp = client.get(SEMANTIC_SCHOLAR_SEARCH_URL, params=params, headers=headers)
            if resp.status_code != 200:
                return []
            items = resp.json().get("data", []) or []
    except Exception:
        return []

    papers: list[dict] = []
    for item in items:
        ext = item.get("externalIds") or {}
        raw_aid = ext.get("ArXiv") or ext.get("arXiv") or ""
        if not raw_aid:
            continue
        aid = re.sub(r"v\d+$", "", str(raw_aid).strip())
        title = (item.get("title") or "").replace("\n", " ").strip()
        if not title:
            continue
        papers.append({
            "arxiv_id": aid,
            "title": title,
            "authors": [a.get("name", "") for a in (item.get("authors") or []) if a.get("name")],
            "abstract": (item.get("abstract") or "").replace("\n", " ").strip(),
            "url": f"https://arxiv.org/abs/{aid}",
            "published": infer_arxiv_publication_date(
                aid,
                item.get("publicationDate") or (str(item.get("year")) if item.get("year") else ""),
            ),
            "categories": [],
            "cited_by_count": int(item.get("citationCount") or 0),
            "source": "semantic_scholar",
        })

    papers.sort(key=lambda x: x.get("cited_by_count", 0), reverse=True)
    return papers[:max_results]


def search_openalex_arxiv(
    term: str,
    max_results: int = 8,
    timeout: float = 10.0,
) -> list[dict]:
    """Search foundational arXiv papers sorted by citation count (OpenAlex -> Semantic Scholar)."""
    clean_t = _sanitize_filter_term(term)
    if not clean_t or len(clean_t) < 2:
        return []

    cache_key = (clean_t.lower(), max_results)
    if cache_key in _OPENALEX_CACHE:
        return [dict(p) for p in _OPENALEX_CACHE[cache_key]]

    papers_by_id: dict[str, dict] = {}

    title_filter = f"title.search:{clean_t},locations.source.id:{ARXIV_SOURCE_ID}"
    raw_works = _query_openalex(title_filter, per_page=max_results, sort="cited_by_count:desc", timeout=timeout)
    for w in raw_works:
        paper = _work_to_paper(w)
        if paper:
            papers_by_id.setdefault(paper["arxiv_id"], paper)

    top_cites = max((p["cited_by_count"] for p in papers_by_id.values()), default=0)

    if (len(papers_by_id) < 3 or top_cites < 200) and time.monotonic() >= _CIRCUIT_OPEN_UNTIL:
        abs_filter = f"abstract.search:{clean_t},locations.source.id:{ARXIV_SOURCE_ID}"
        abs_works = _query_openalex(abs_filter, per_page=max_results, sort="cited_by_count:desc", timeout=timeout)
        for w in abs_works:
            paper = _work_to_paper(w)
            if paper and paper["arxiv_id"] not in papers_by_id:
                papers_by_id[paper["arxiv_id"]] = paper

    if not papers_by_id:
        for paper in _query_semantic_scholar_arxiv(clean_t, max_results=max_results, timeout=timeout):
            papers_by_id.setdefault(paper["arxiv_id"], paper)

    results = sorted(papers_by_id.values(), key=lambda x: x.get("cited_by_count", 0), reverse=True)[:max_results]
    if results:
        _OPENALEX_CACHE[cache_key] = [dict(p) for p in results]
    return results
