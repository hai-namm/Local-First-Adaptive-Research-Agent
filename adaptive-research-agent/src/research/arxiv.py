import logging
import math
import re
import time

import arxiv
import numpy as np

from src.research.openalex import infer_arxiv_publication_date, search_openalex_arxiv
from src.retrieval.embeddings import embed_documents, embed_query

log = logging.getLogger("searcher")

_CLIENT = arxiv.Client(
    page_size=25,
    delay_seconds=3.0,
    num_retries=3,
)

CITATION_BOOST_WEIGHT = 0.08


def extract_arxiv_id(url_or_id: str) -> str:
    """Extract canonical arXiv ID without version suffix (e.g. '2106.09685')."""
    clean = url_or_id.rstrip("/").split("/")[-1]
    return re.sub(r"v\d+$", "", clean)


def clean_query_string(query: str) -> str:
    cleaned = query.replace("_", " ")
    cleaned = re.sub(r"[^\w\s\-]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def sanitize(term: str) -> str:
    """Strip special punctuation before wrapping terms in arXiv ti:/abs:/au: operators."""
    t = term.replace("_", " ").replace('"', " ")
    t = re.sub(r"[^\w\s\-]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def cosine_similarity(v1: list[float], v2: list[float]) -> float:
    dot = sum(a * b for a, b in zip(v1, v2))
    norm1 = sum(a * a for a in v1) ** 0.5
    norm2 = sum(b * b for b in v2) ** 0.5
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot / (norm1 * norm2)


def compute_rank_score(similarity: float, cited_by_count: int = 0) -> float:
    """Combine semantic similarity with a bounded log-citation boost."""
    cites = max(0, int(cited_by_count or 0))
    cite_norm = min(1.0, math.log10(1 + cites) / 4.0) if cites > 0 else 0.0
    return similarity + CITATION_BOOST_WEIGHT * cite_norm


def query_ladder(term: str) -> list[str]:
    """Build strict-to-relaxed arXiv queries: exact title -> author -> all title words -> abstract."""
    t = sanitize(term)
    if not t:
        return []

    author_match = re.search(r"^(.*?)\s+et\s+al\.?$", term, flags=re.IGNORECASE)
    if author_match:
        author_name = sanitize(author_match.group(1))
        if author_name:
            return [f'au:"{author_name}"', f'ti:"{author_name}"', f'abs:"{author_name}"']

    toks = [w for w in t.split() if len(w) > 2]
    ladder = [f'ti:"{t}"']
    if len(toks) > 1:
        ladder.append(" AND ".join(f"ti:{w}" for w in toks))
    ladder.append(f'abs:"{t}"')
    return ladder


def _fetch(query: str, max_results: int) -> list:
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    for attempt in range(3):
        try:
            return list(_CLIENT.results(search))
        except arxiv.HTTPError as e:
            wait = 4 * (attempt + 1)
            log.warning("arXiv HTTP %s for '%s', retrying in %ss", e.status, query, wait)
            time.sleep(wait)
        except Exception as e:
            log.warning("arXiv search error for '%s': %s", query, e)
            return []
    return []


def _arxiv_result_to_paper(p: arxiv.Result) -> dict:
    aid = extract_arxiv_id(p.entry_id)
    return {
        "arxiv_id": aid,
        "title": p.title.replace("\n", " ").strip(),
        "authors": [a.name for a in p.authors],
        "abstract": p.summary.replace("\n", " ").strip(),
        "url": p.entry_id,
        "published": infer_arxiv_publication_date(aid, p.published.strftime("%Y-%m-%d")),
        "categories": list(p.categories),
        "cited_by_count": 0,
        "source": "arxiv",
    }


def _merge_paper(pool: dict[str, dict], paper: dict) -> None:
    aid = paper["arxiv_id"]
    if aid not in pool:
        pool[aid] = paper
        return

    existing = pool[aid]
    if paper.get("cited_by_count", 0) > existing.get("cited_by_count", 0):
        existing["cited_by_count"] = paper["cited_by_count"]
    if len(paper.get("abstract", "")) > len(existing.get("abstract", "")):
        existing["abstract"] = paper["abstract"]
    if not existing.get("authors") and paper.get("authors"):
        existing["authors"] = paper["authors"]
    existing["published"] = infer_arxiv_publication_date(aid, existing.get("published", "") or paper.get("published", ""))


def search_papers(
    key_terms: list[str] | str,
    reference_question: str = "",
    fallback_queries: list[str] | None = None,
    per_query: int = 15,
    top_k: int = 5,
    min_sim: float = 0.32,
    use_openalex: bool = True,
) -> tuple[list[dict], dict]:
    """
    Retrieve candidate arXiv papers via OpenAlex citation-aware search and arXiv query ladders,
    then filter by abstract embedding similarity and rerank with log-citation priors.
    """
    if isinstance(key_terms, str):
        key_terms = [key_terms]

    pool: dict[str, dict] = {}
    trace: list[dict] = []
    openalex_hits = 0
    arxiv_hits = 0

    for term in key_terms:
        oa_papers: list[dict] = []
        if use_openalex:
            oa_papers = search_openalex_arxiv(term, max_results=min(8, per_query))
            trace.append({"source": "openalex", "query": term, "raw": len(oa_papers)})
            openalex_hits += len(oa_papers)
            for paper in oa_papers:
                _merge_paper(pool, paper)

        # Skip redundant arXiv API calls when OpenAlex already found strong cited papers
        oa_top_cites = max((p.get("cited_by_count", 0) for p in oa_papers), default=0)
        if len(oa_papers) >= 3 and oa_top_cites >= 50:
            continue

        for q in query_ladder(term):
            raw = _fetch(q, per_query)
            trace.append({"source": "arxiv", "query": q, "raw": len(raw)})
            if raw:
                arxiv_hits += len(raw)
                for p in raw:
                    _merge_paper(pool, _arxiv_result_to_paper(p))
                break

    if not pool and fallback_queries:
        for q in fallback_queries:
            clean_q = sanitize(q)
            if not clean_q:
                continue
            if use_openalex:
                oa_fb = search_openalex_arxiv(clean_q, max_results=min(6, per_query))
                trace.append({"source": "openalex_fallback", "query": clean_q, "raw": len(oa_fb)})
                openalex_hits += len(oa_fb)
                for paper in oa_fb:
                    _merge_paper(pool, paper)
            raw = _fetch(clean_q, per_query)
            trace.append({"source": "arxiv_fallback", "query": clean_q, "raw": len(raw)})
            arxiv_hits += len(raw)
            for p in raw:
                _merge_paper(pool, _arxiv_result_to_paper(p))

    diag = {
        "trace": trace,
        "openalex_hits": openalex_hits,
        "arxiv_hits": arxiv_hits,
        "raw_unique": len(pool),
        "kept": 0,
    }

    if not pool:
        log.info("search: raw=0 kept=0 trace=%s", trace)
        return [], diag

    ids = list(pool.keys())
    texts = [f"{pool[i]['title']}: {pool[i].get('abstract', '')[:600]}" for i in ids]

    try:
        doc_vecs = np.asarray(embed_documents(texts), dtype=float)
        norms = np.linalg.norm(doc_vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1e-9
        doc_vecs /= norms

        ref_text = reference_question or " ".join(key_terms)
        q_vec = np.asarray(embed_query(ref_text), dtype=float)
        q_norm = np.linalg.norm(q_vec) or 1e-9
        q_vec /= q_norm

        sims = [float(s) for s in (doc_vecs @ q_vec)]
    except Exception as e:
        log.warning("Embedding similarity failed in search_papers: %s", e)
        sims = [1.0] * len(ids)

    scored_candidates: list[tuple[float, float, dict]] = []
    best_fallback: tuple[float, dict] | None = None

    for aid, sim_val in zip(ids, sims):
        paper = dict(pool[aid])
        paper["abstract_similarity"] = round(sim_val, 3)

        if best_fallback is None or sim_val > best_fallback[0]:
            best_fallback = (sim_val, paper)

        if sim_val >= min_sim:
            rank_score = compute_rank_score(sim_val, paper.get("cited_by_count", 0))
            paper["rank_score"] = round(rank_score, 3)
            scored_candidates.append((rank_score, sim_val, paper))

    scored_candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    results = [item[2] for item in scored_candidates[:top_k]]

    if not results and best_fallback is not None and best_fallback[0] >= 0.28:
        fb_paper = best_fallback[1]
        fb_paper["rank_score"] = round(
            compute_rank_score(best_fallback[0], fb_paper.get("cited_by_count", 0)), 3
        )
        results.append(fb_paper)

    diag["kept"] = len(results)
    log.info("search: raw=%d kept=%d (openalex=%d, arxiv=%d)", diag["raw_unique"], diag["kept"], openalex_hits, arxiv_hits)
    return results, diag
