from datetime import datetime
import uuid
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from src.retrieval.embeddings import embed_query
from src.retrieval.qdrant import get_qdrant_client

CACHE_COLLECTION_NAME = "semantic_research_cache"
VECTOR_DIM = 768
DEFAULT_SIMILARITY_THRESHOLD = 0.88


def init_cache_collection(client: QdrantClient, recreate: bool = False) -> None:
    """Khởi tạo collection Semantic Cache trong Qdrant nếu chưa có."""
    collections = [c.name for c in client.get_collections().collections]
    if recreate and CACHE_COLLECTION_NAME in collections:
        client.delete_collection(CACHE_COLLECTION_NAME)
        collections.remove(CACHE_COLLECTION_NAME)

    if CACHE_COLLECTION_NAME not in collections:
        client.create_collection(
            collection_name=CACHE_COLLECTION_NAME,
            vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
        )
        try:
            print(f"[SemanticCache] Da tao collection '{CACHE_COLLECTION_NAME}' (dim={VECTOR_DIM}).")
        except Exception:
            pass


def lookup_semantic_cache(
    question: str,
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    client: QdrantClient | None = None,
) -> dict[str, Any] | None:
    """
    Tra cứu câu hỏi trong Semantic Cache:
    - Vectorize câu hỏi đầu vào bằng nomic-embed-text.
    - Tìm vector gần nhất trong Qdrant collection với ngưỡng tương đồng Cosine >= threshold.
    - Trả về payload (kèm điểm similarity) nếu HIT, hoặc None nếu MISS.
    """
    if client is None:
        client = get_qdrant_client(persistent=True)

    collections = [c.name for c in client.get_collections().collections]
    if CACHE_COLLECTION_NAME not in collections:
        return None

    query_vector = embed_query(question)

    results = client.query_points(
        collection_name=CACHE_COLLECTION_NAME,
        query=query_vector,
        limit=1,
        score_threshold=threshold,
    ).points

    if not results:
        return None

    best_match = results[0]
    payload = dict(best_match.payload or {})
    similarity = float(best_match.score)

    # Cập nhật số lần hit
    new_hit_count = payload.get("hit_count", 0) + 1
    payload["hit_count"] = new_hit_count
    payload["cached_id"] = str(best_match.id)
    payload["similarity"] = similarity

    # Cập nhật lại payload trong Qdrant
    try:
        client.set_payload(
            collection_name=CACHE_COLLECTION_NAME,
            payload={"hit_count": new_hit_count, "last_hit_at": datetime.now().isoformat()},
            points=[best_match.id],
        )
    except Exception as e:
        print(f"[SemanticCache] Cảnh báo cập nhật hit_count: {e}")

    return payload


def save_semantic_cache(
    question: str,
    report: str,
    claims: list[dict] | None = None,
    sources: list[dict] | None = None,
    model_tier: str = "LOCAL",
    client: QdrantClient | None = None,
) -> str:
    """
    Lưu câu hỏi và báo cáo hoàn chỉnh vào Semantic Cache.
    Sử dụng deterministic uuid từ question để ghi đè (upsert) nếu cùng câu hỏi.
    """
    if client is None:
        client = get_qdrant_client(persistent=True)

    init_cache_collection(client, recreate=False)

    vector = embed_query(question)
    point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, question.strip().lower()))

    payload = {
        "question": question.strip(),
        "report": report,
        "claims": claims or [],
        "sources": sources or [],
        "model_tier": model_tier,
        "created_at": datetime.now().isoformat(),
        "hit_count": 0,
    }

    client.upsert(
        collection_name=CACHE_COLLECTION_NAME,
        points=[
            PointStruct(
                id=point_id,
                vector=vector,
                payload=payload,
            )
        ],
    )
    print(f"[SemanticCache] Đã lưu câu hỏi vào cache (ID: {point_id[:8]}...).")
    return point_id


def list_cached_queries(client: QdrantClient | None = None) -> list[dict]:
    """Liệt kê danh sách tất cả các câu hỏi đang có trong cache."""
    if client is None:
        client = get_qdrant_client(persistent=True)

    collections = [c.name for c in client.get_collections().collections]
    if CACHE_COLLECTION_NAME not in collections:
        return []

    points, _ = client.scroll(
        collection_name=CACHE_COLLECTION_NAME,
        limit=50,
        with_payload=True,
        with_vectors=False,
    )

    return [
        {
            "id": str(p.id),
            "question": p.payload.get("question"),
            "model_tier": p.payload.get("model_tier"),
            "hit_count": p.payload.get("hit_count", 0),
            "created_at": p.payload.get("created_at"),
        }
        for p in points
    ]


def clear_semantic_cache(client: QdrantClient | None = None) -> bool:
    """Xóa sạch toàn bộ Semantic Cache trong Qdrant."""
    if client is None:
        client = get_qdrant_client(persistent=True)

    from qdrant_client.models import FilterSelector, Filter

    collections = [c.name for c in client.get_collections().collections]
    if CACHE_COLLECTION_NAME in collections:
        # Xóa tất cả points hiện có trong cache
        try:
            client.delete(
                collection_name=CACHE_COLLECTION_NAME,
                points_selector=FilterSelector(filter=Filter()),
            )
        except Exception:
            pass
        # Xóa và tạo mới lại collection
        try:
            client.delete_collection(CACHE_COLLECTION_NAME)
        except Exception:
            pass

    init_cache_collection(client, recreate=False)
    print(f"[SemanticCache] Đã làm sạch toàn bộ collection '{CACHE_COLLECTION_NAME}'.")
    return True


