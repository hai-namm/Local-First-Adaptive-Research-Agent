import logging
import math
import re
import time
import arxiv
import numpy as np
from src.research.openalex import infer_arxiv_publication_date, search_openalex_arxiv
from src.retrieval.embeddings import embed_documents, embed_query

log = logging.getLogger("searcher")

# Singleton client với delay_seconds và số lần retry tự động tuân thủ arXiv API policy
_CLIENT = arxiv.Client(
    page_size=25,
    delay_seconds=3.0,
    num_retries=3,
)

# Trọng số thưởng trích dẫn (log-scaled) khi xếp hạng các paper đã vượt ngưỡng ngữ nghĩa
CITATION_BOOST_WEIGHT = 0.08


def extract_arxiv_id(url_or_id: str) -> str:
    """Trích xuất mã định danh chuẩn arXiv ID (ví dụ: '2106.09685')."""
    clean = url_or_id.rstrip("/").split("/")[-1]
    # Bỏ hậu tố phiên bản như v1, v2 nếu có để làm ID gốc
    return re.sub(r"v\d+$", "", clean)


def clean_query_string(query: str) -> str:
    """Dọn dẹp query đơn giản (hỗ trợ backward compatibility)."""
    cleaned = query.replace("_", " ")
    cleaned = re.sub(r"[^\w\s\-]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def sanitize(term: str) -> str:
    """Làm sạch cụm từ nhưng KHÔNG đụng tới cú pháp ti:/abs:/au: (được thêm sau)."""
    t = term.replace("_", " ").replace('"', " ")
    t = re.sub(r"[^\w\s\-]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def cosine_similarity(v1: list[float], v2: list[float]) -> float:
    """Tính cosine similarity giữa 2 vectors (hỗ trợ backward compatibility)."""
    dot = sum(a * b for a, b in zip(v1, v2))
    norm1 = sum(a * a for a in v1) ** 0.5
    norm2 = sum(b * b for b in v2) ** 0.5
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot / (norm1 * norm2)


def compute_rank_score(similarity: float, cited_by_count: int = 0) -> float:
    """
    Tính điểm xếp hạng tổng hợp kết hợp Semantic Similarity và Log-Citation Boost.
    - Bài nền tảng (ví dụ >= 10,000 trích dẫn) nhận tối đa +CITATION_BOOST_WEIGHT.
    - Chỉ áp dụng cho các bài ĐÃ vượt ngưỡng min_sim để không kéo bài lạc đề vào.
    """
    cites = max(0, int(cited_by_count or 0))
    cite_norm = min(1.0, math.log10(1 + cites) / 4.0) if cites > 0 else 0.0
    return similarity + CITATION_BOOST_WEIGHT * cite_norm


def query_ladder(term: str) -> list[str]:
    """
    Xây dựng bậc thang truy vấn từ chặt đến lỏng (Multi-strategy Ladder):
    1. Cụm chính xác trong tiêu đề (Exact Title): ti:"..."
    2. Nếu có tên tác giả (et al.): au:"..."
    3. Mọi từ khóa trong tiêu đề (All Title words): ti:w1 AND ti:w2
    4. Cụm chính xác trong abstract (Exact Abstract): abs:"..."
    """
    t = sanitize(term)
    if not t:
        return []

    # Nhận diện nếu term có dạng tác giả 'Author et al.'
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
    """Truy vấn arXiv với cơ chế backoff khi gặp lỗi mạng/rate limit."""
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
            log.warning("arXiv HTTP %s cho '%s', chờ %ss...", e.status, query, wait)
            time.sleep(wait)
        except Exception as e:
            log.warning("Lỗi tìm kiếm arXiv '%s': %s", query, e)
            return []
    return []


def _arxiv_result_to_paper(p: arxiv.Result) -> dict:
    """Chuyển đối tượng arxiv.Result thành dict chuẩn."""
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
    """Gộp paper vào pool theo arxiv_id, ưu tiên giữ cited_by_count cao hơn và abstract đầy đủ hơn."""
    aid = paper["arxiv_id"]
    if aid not in pool:
        pool[aid] = paper
        return

    existing = pool[aid]
    # Cập nhật số trích dẫn nếu nguồn mới có thông tin trích dẫn cao hơn
    if paper.get("cited_by_count", 0) > existing.get("cited_by_count", 0):
        existing["cited_by_count"] = paper["cited_by_count"]
    # Cập nhật abstract nếu bản cũ trống hoặc ngắn hơn đáng kể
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
    Hybrid Multi-Source Search (100% Domain-Agnostic):
    1. OpenAlex Citation-Aware Search: tìm các bài báo nền tảng có bản arXiv theo trích dẫn
       (khắc phục tình trạng bài phái sinh mới lấn át bài gốc trên arXiv API).
    2. arXiv Query Ladder: bổ sung các bài mới hoặc khi OpenAlex chưa index kịp.
    3. Fallback sang query phân rã của Planner nếu pool vẫn rỗng.
    4. Relevance Filtering (Batch Vector Embeddings) + Log-Citation Reranking.
    5. Trả về (results, diagnostics) để phân biệt RETRIEVAL_EMPTY vs RETRIEVAL_OFFTOPIC.
    """
    if isinstance(key_terms, str):
        key_terms = [key_terms]

    pool: dict[str, dict] = {}
    trace: list[dict] = []
    openalex_hits = 0
    arxiv_hits = 0

    # 1. OpenAlex Citation-Aware Search + arXiv Query Ladder fallback cho từng key_term
    for term in key_terms:
        oa_papers: list[dict] = []
        if use_openalex:
            oa_papers = search_openalex_arxiv(term, max_results=min(8, per_query))
            trace.append({"source": "openalex", "query": term, "raw": len(oa_papers)})
            openalex_hits += len(oa_papers)
            for paper in oa_papers:
                _merge_paper(pool, paper)

        # Chỉ gọi arXiv API khi OpenAlex không đủ kết quả mạnh (< 3 bài hoặc chưa có bài có citation)
        # Giúp tăng tốc 3-5x và tránh lỗi arXiv HTTP 429 rate-limit.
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

    # 3. Nếu chưa term nào tìm được: dùng các query mô tả của Planner làm fallback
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
        log.info("search: raw=0 kept=0 (RETRIEVAL_EMPTY) trace=%s", trace)
        return [], diag

    # 4. Relevance Filtering bằng Batch Vector Embeddings + Log-Citation Reranking
    ids = list(pool.keys())
    texts = [f"{pool[i]['title']}: {pool[i].get('abstract', '')[:600]}" for i in ids]

    try:
        doc_vecs = np.asarray(embed_documents(texts), dtype=float)
        norms = np.linalg.norm(doc_vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1e-9
        doc_vecs /= norms

        ref_text = reference_question or " ".join(key_terms)
        q_vec = np.asarray(embed_query(ref_text), dtype=float)
        q_norm = np.linalg.norm(q_vec)
        if q_norm == 0:
            q_norm = 1e-9
        q_vec /= q_norm

        sims = [float(s) for s in (doc_vecs @ q_vec)]
    except Exception as e:
        log.warning("Lỗi tính embedding similarity trong Searcher: %s. Giữ nguyên thứ tự gốc.", e)
        sims = [1.0] * len(ids)

    # Chỉ giữ bài đạt ngưỡng ngữ nghĩa trước, rồi mới xếp hạng theo (similarity + log-citation boost)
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

    # Ngưỡng an toàn: nếu không bài nào đạt min_sim nhưng bài cao nhất >= 0.28 thì giữ 1 bài
    if not results and best_fallback is not None and best_fallback[0] >= 0.28:
        fb_paper = best_fallback[1]
        fb_paper["rank_score"] = round(
            compute_rank_score(best_fallback[0], fb_paper.get("cited_by_count", 0)), 3
        )
        results.append(fb_paper)

    diag["kept"] = len(results)
    log.info(
        "search: raw=%d kept=%d (openalex=%d, arxiv=%d)",
        diag["raw_unique"],
        diag["kept"],
        openalex_hits,
        arxiv_hits,
    )
    return results, diag


if __name__ == "__main__":
    res, diag = search_papers(
        key_terms=["Direct Preference Optimization"],
        reference_question="How does Direct Preference Optimization align a language model without reinforcement learning?",
        top_k=4,
    )
    print(f"Diagnostics: {diag}")
    for p in res:
        print(
            f"[{p['arxiv_id']}] {p['title']} "
            f"(Sim: {p['abstract_similarity']}, Cites: {p.get('cited_by_count', 0)}, Rank: {p.get('rank_score', 0)})"
        )
