import math
import os
import re
from collections import Counter

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue

from src.retrieval.embeddings import embed_query
from src.retrieval.qdrant import COLLECTION_NAME, get_qdrant_client

# nomic-embed-text frequently scores valid technical chunks in the 0.30-0.34 range.
DEFAULT_SCORE_THRESHOLD = 0.30

_METHOD_SECTION_CUES = re.compile(
    r"\b(?:method(?:ology)?|architecture|approach|algorithm|formulation|"
    r"mechanism|framework|design|proposed|procedure|definition|equation|"
    r"section\s+[234]|overview\s+of\s+our)\b",
    re.IGNORECASE,
)
_REFERENCES_CUES = re.compile(r"(?:^|\n)\s*references\b|(?:\[\d+\][^\n]{10,80}\(\d{4}\))", re.IGNORECASE)
_BM25_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "in", "on", "at", "to", "for", "with", "by", "from", "as", "that",
    "this", "these", "those", "it", "its", "and", "or", "but", "not", "can",
    "how", "what", "why", "does", "do", "did", "which", "when", "where",
    "compare", "contrast", "describe", "explain", "summarize", "paper",
    "model", "models", "method", "methods", "approach", "system", "using",
}


def _resolve_score_threshold(score_threshold: float | None) -> float:
    if score_threshold is not None:
        return score_threshold
    raw = os.getenv("RETRIEVAL_SCORE_THRESHOLD")
    if raw is None:
        return DEFAULT_SCORE_THRESHOLD
    try:
        return float(raw)
    except ValueError:
        return DEFAULT_SCORE_THRESHOLD


def _light_stem_bm25(tok: str) -> str:
    if len(tok) <= 4:
        return tok
    if tok.endswith("ies") and len(tok) > 5:
        return tok[:-3] + "y"
    if tok.endswith("es") and len(tok) > 4:
        return tok[:-2]
    if tok.endswith("s") and not tok.endswith("ss") and len(tok) > 4:
        return tok[:-1]
    return tok


def _tokenize_bm25(text: str) -> list[str]:
    """Tokenize text for BM25 with light stemming and hyphen-part expansion."""
    raw = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", (text or "").lower())
    tokens: list[str] = []
    for tok in raw:
        if len(tok) <= 1 or tok in _BM25_STOPWORDS:
            continue
        tokens.append(_light_stem_bm25(tok))
        if "-" in tok:
            for part in tok.split("-"):
                if len(part) >= 1 and part not in _BM25_STOPWORDS:
                    tokens.append(_light_stem_bm25(part))
    return tokens


def compute_bm25_scores(query: str, documents: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Compute Okapi BM25 scores over candidate chunk texts."""
    if not documents:
        return []
    q_tokens = _tokenize_bm25(query)
    if not q_tokens:
        return [0.0] * len(documents)

    doc_tokens_list = [_tokenize_bm25(d) for d in documents]
    n_docs = len(doc_tokens_list)
    avgdl = sum(len(dt) for dt in doc_tokens_list) / max(1, n_docs)

    df: Counter[str] = Counter()
    for dt in doc_tokens_list:
        for tok in set(dt):
            df[tok] += 1

    scores: list[float] = []
    for dt in doc_tokens_list:
        dl = len(dt)
        if dl == 0:
            scores.append(0.0)
            continue
        tf = Counter(dt)
        score = 0.0
        for qt in set(q_tokens):
            freq = tf.get(qt, 0)
            if freq == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / max(1.0, avgdl)))
            score += idf * ((freq * (k1 + 1.0)) / denom)
        scores.append(score)
    return scores


def _structural_section_adjustment(chunk: dict) -> float:
    """Promote method/architecture body pages and demote bibliography pages."""
    text = chunk.get("text") or ""
    page = int(chunk.get("page", 1) or 1)

    ref_hits = len(re.findall(r"\[\d+\]", text))
    if _REFERENCES_CUES.search(text) and ref_hits >= 4:
        return -0.15

    if page >= 2 and (_METHOD_SECTION_CUES.search(text) or ("=" in text and len(re.findall(r"[=∑∈∀]", text)) >= 2)):
        return 0.04
    return 0.0


def _identify_strong_top_two(candidates: list[dict], paper_priors: dict[str, dict]) -> set[str]:
    """
    Identify top-2 papers present in candidates that both meet a strong abstract similarity
    floor (>= 0.62), so comparative queries do not get monopolized by a single paper.
    """
    if not paper_priors:
        return set()
    candidate_aids = {str(c.get("arxiv_id") or "") for c in candidates if c.get("arxiv_id")}
    ranked = []
    for aid in candidate_aids:
        info = paper_priors.get(aid) or {}
        abs_sim = float(info.get("abstract_similarity", 0.0) or 0.0)
        if abs_sim < 0.62:
            continue
        cites = max(0, int(info.get("cited_by_count", 0) or 0))
        cite_norm = min(1.0, math.log10(1 + cites) / 4.0) if cites > 0 else 0.0
        ranked.append((abs_sim + 0.08 * cite_norm, aid))
    ranked.sort(reverse=True)
    if len(ranked) < 2:
        return set()
    return {ranked[0][1], ranked[1][1]}


def rerank_hybrid_mmr(
    candidates: list[dict],
    query: str,
    top_k: int = 12,
    paper_priors: dict[str, dict] | None = None,
    rrf_k: int = 60,
    lambda_mmr: float = 0.80,
    same_page_penalty: float = 0.08,
) -> list[dict]:
    """
    Rerank chunk candidates using RRF (Dense + BM25), foundational paper prior,
    strong-paper comparative balance, and page-diversity MMR.
    """
    if not candidates:
        return []
    top_k = min(top_k, len(candidates))

    bm25_raw = compute_bm25_scores(query, [c.get("text", "") for c in candidates])

    dense_order = sorted(range(len(candidates)), key=lambda i: float(candidates[i].get("score", 0.0) or 0.0), reverse=True)
    bm25_order = sorted(range(len(candidates)), key=lambda i: bm25_raw[i], reverse=True)

    dense_rank = {idx: rank for rank, idx in enumerate(dense_order, 1)}
    bm25_rank = {idx: rank for rank, idx in enumerate(bm25_order, 1)}

    rrf_raw = [
        (1.0 / (rrf_k + dense_rank[i])) + (1.0 / (rrf_k + bm25_rank[i]))
        for i in range(len(candidates))
    ]
    max_rrf = max(rrf_raw) if rrf_raw else 1.0

    priors = paper_priors or {}
    strong_top_two = _identify_strong_top_two(candidates, priors)

    scored: list[dict] = []
    token_sets: list[set[str]] = []

    for i, (c, b_score) in enumerate(zip(candidates, bm25_raw)):
        rrf_norm = rrf_raw[i] / max(max_rrf, 1e-9)
        aid = str(c.get("arxiv_id") or "")
        p_info = priors.get(aid) or {}
        cites = max(0, int(p_info.get("cited_by_count", 0) or 0))
        cite_prior = min(1.0, math.log10(1 + cites) / 4.0) if cites > 0 else 0.0
        abs_sim = float(p_info.get("abstract_similarity", 0.5) or 0.5)

        hybrid = (
            0.64 * rrf_norm
            + 0.24 * cite_prior
            + 0.12 * abs_sim
            + _structural_section_adjustment(c)
        )
        item = dict(c)
        item["bm25_score"] = round(b_score, 4)
        item["rrf_score"] = round(rrf_norm, 4)
        item["hybrid_score"] = round(hybrid, 4)
        scored.append(item)
        token_sets.append(set(_tokenize_bm25(c.get("text", ""))))

    selected_indices: list[int] = []
    remaining = set(range(len(scored)))
    page_counts: Counter[tuple[str, int]] = Counter()
    paper_counts: Counter[str] = Counter()

    while remaining and len(selected_indices) < top_k:
        best_idx = None
        best_mmr = -1e9
        max_strong_count = max((paper_counts[s] for s in strong_top_two), default=0)

        for idx in remaining:
            rel = scored[idx]["hybrid_score"]
            aid = str(scored[idx].get("arxiv_id") or "")
            page = int(scored[idx].get("page", 1) or 1)

            max_sim = 0.0
            if selected_indices and token_sets[idx]:
                for s_idx in selected_indices:
                    if not token_sets[s_idx]:
                        continue
                    inter = len(token_sets[idx] & token_sets[s_idx])
                    union = len(token_sets[idx] | token_sets[s_idx])
                    if union > 0:
                        sim = inter / union
                        if sim > max_sim:
                            max_sim = sim

            page_pen = same_page_penalty * page_counts[(aid, page)]

            balance_boost = 0.0
            if aid in strong_top_two and paper_counts[aid] < 2 and max_strong_count >= 3:
                balance_boost = 0.08

            mmr_score = lambda_mmr * rel - (1.0 - lambda_mmr) * max_sim - page_pen + balance_boost
            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_idx = idx

        if best_idx is None:
            break
        selected_indices.append(best_idx)
        remaining.remove(best_idx)
        aid = str(scored[best_idx].get("arxiv_id") or "")
        page = int(scored[best_idx].get("page", 1) or 1)
        page_counts[(aid, page)] += 1
        paper_counts[aid] += 1

    return [scored[i] for i in selected_indices]


def retrieve_evidence(
    query: str,
    top_k: int = 4,
    score_threshold: float | None = None,
    allowed_arxiv_ids: list[str] | None = None,
    run_id: str | None = None,
    client: QdrantClient | None = None,
    collection_name: str = COLLECTION_NAME,
    use_hybrid_mmr: bool = True,
    paper_priors: dict[str, dict] | None = None,
) -> list[dict]:
    """Query Qdrant for relevant chunks scoped to the active run and allowed arXiv IDs."""
    if client is None:
        client = get_qdrant_client(persistent=True)
    score_threshold = _resolve_score_threshold(score_threshold)

    try:
        count = client.count(collection_name=collection_name).count
        if count == 0:
            return []
    except Exception:
        return []

    query_vector = embed_query(query)

    must_conditions = []
    if allowed_arxiv_ids:
        must_conditions.append(
            FieldCondition(
                key="arxiv_id",
                match=MatchAny(any=allowed_arxiv_ids),
            )
        )
    if run_id:
        must_conditions.append(
            FieldCondition(
                key="run_id",
                match=MatchValue(value=run_id),
            )
        )

    query_filter = Filter(must=must_conditions) if must_conditions else None
    fetch_limit = max(top_k * 3, 12) if use_hybrid_mmr else top_k

    response = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        query_filter=query_filter,
        limit=fetch_limit,
        score_threshold=score_threshold,
    )
    search_results = response.points

    evidences = []
    for hit in search_results:
        evidences.append({
            "chunk_id": hit.payload.get("chunk_id", ""),
            "arxiv_id": hit.payload.get("arxiv_id", hit.payload.get("paper_id", "")),
            "paper_id": hit.payload.get("paper_id", ""),
            "title": hit.payload.get("title", ""),
            "url": hit.payload.get("url", ""),
            "page": hit.payload.get("page", 1),
            "text": hit.payload.get("text", ""),
            "score": round(hit.score, 4),
        })

    if use_hybrid_mmr and len(evidences) > top_k:
        return rerank_hybrid_mmr(evidences, query=query, top_k=top_k, paper_priors=paper_priors)

    return evidences[:top_k]


def retrieve_multi_query_evidence(
    queries: list[str],
    top_k_per_query: int = 3,
    score_threshold: float | None = None,
    allowed_arxiv_ids: list[str] | None = None,
    run_id: str | None = None,
    client: QdrantClient | None = None,
    max_total_chunks: int = 12,
    paper_priors: dict[str, dict] | None = None,
) -> list[dict]:
    """Gather candidate chunks across multiple queries and rerank with RRF + MMR."""
    pool_by_id: dict[str, dict] = {}

    for q in queries:
        results = retrieve_evidence(
            q,
            top_k=max(top_k_per_query, 4),
            score_threshold=score_threshold,
            allowed_arxiv_ids=allowed_arxiv_ids,
            run_id=run_id,
            client=client,
            use_hybrid_mmr=False,
        )
        for ev in results:
            cid = ev["chunk_id"]
            if cid not in pool_by_id or ev["score"] > pool_by_id[cid]["score"]:
                pool_by_id[cid] = ev

    candidates = list(pool_by_id.values())
    if not candidates:
        return []

    combined_query = " ".join(q.strip() for q in queries[:4] if q and q.strip())
    return rerank_hybrid_mmr(
        candidates,
        query=combined_query,
        top_k=max_total_chunks,
        paper_priors=paper_priors,
    )
