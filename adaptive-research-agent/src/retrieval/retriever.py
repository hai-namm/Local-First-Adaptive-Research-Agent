from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue

from src.retrieval.embeddings import embed_query
from src.retrieval.qdrant import COLLECTION_NAME, get_qdrant_client


def retrieve_evidence(
    query: str,
    top_k: int = 4,
    score_threshold: float = 0.35,
    allowed_arxiv_ids: list[str] | None = None,
    run_id: str | None = None,
    client: QdrantClient | None = None,
    collection_name: str = COLLECTION_NAME,
) -> list[dict]:
    """
    Truy vấn Qdrant để lấy các chunks có độ liên quan cao nhất với câu hỏi.
    Có bộ lọc chặt chẽ: Chỉ lấy chunks thuộc allowed_arxiv_ids hoặc run_id của phiên hiện tại.
    """
    if client is None:
        client = get_qdrant_client(persistent=True)

    try:
        count = client.count(collection_name=collection_name).count
        if count == 0:
            return []
    except Exception:
        return []

    # Tạo embedding vector cho query
    query_vector = embed_query(query)

    # Xây dựng bộ lọc Qdrant Filter để cô lập run / paper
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

    # Tìm kiếm theo cosine similarity
    response = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        query_filter=query_filter,
        limit=top_k,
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

    return evidences


def retrieve_multi_query_evidence(
    queries: list[str],
    top_k_per_query: int = 3,
    allowed_arxiv_ids: list[str] | None = None,
    run_id: str | None = None,
    client: QdrantClient | None = None,
) -> list[dict]:
    """Tìm kiếm bằng chứng cho nhiều câu hỏi con và loại bỏ trùng lặp."""
    all_evidences = []
    seen_chunk_ids = set()

    for q in queries:
        results = retrieve_evidence(
            q,
            top_k=top_k_per_query,
            allowed_arxiv_ids=allowed_arxiv_ids,
            run_id=run_id,
            client=client,
        )
        for ev in results:
            if ev["chunk_id"] not in seen_chunk_ids:
                seen_chunk_ids.add(ev["chunk_id"])
                all_evidences.append(ev)

    return all_evidences
