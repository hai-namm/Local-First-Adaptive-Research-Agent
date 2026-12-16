from datetime import datetime
from typing import Any
import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, Filter, FilterSelector, PointStruct, VectorParams

from src.retrieval.embeddings import embed_query
from src.retrieval.qdrant import get_qdrant_client

CACHE_COLLECTION_NAME = "semantic_research_cache"
VECTOR_DIM = 768
DEFAULT_SIMILARITY_THRESHOLD = 0.88


def init_cache_collection(client: QdrantClient, recreate: bool = False) -> None:
    """Create the Qdrant semantic cache collection if missing (or recreate if requested)."""
    collections = [c.name for c in client.get_collections().collections]
    if recreate and CACHE_COLLECTION_NAME in collections:
        client.delete_collection(CACHE_COLLECTION_NAME)
        collections.remove(CACHE_COLLECTION_NAME)

    if CACHE_COLLECTION_NAME not in collections:
        client.create_collection(
            collection_name=CACHE_COLLECTION_NAME,
            vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
        )


def lookup_semantic_cache(
    question: str,
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    client: QdrantClient | None = None,
) -> dict[str, Any] | None:
    """Return cached report payload if cosine similarity meets threshold, else None."""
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
    new_hit_count = payload.get("hit_count", 0) + 1
    payload["hit_count"] = new_hit_count
    payload["cached_id"] = str(best_match.id)
    payload["similarity"] = float(best_match.score)

    try:
        client.set_payload(
            collection_name=CACHE_COLLECTION_NAME,
            payload={"hit_count": new_hit_count, "last_hit_at": datetime.now().isoformat()},
            points=[best_match.id],
        )
    except Exception as e:
        print(f"[SemanticCache] Failed updating hit_count: {e}")

    return payload


def save_semantic_cache(
    question: str,
    report: str,
    claims: list[dict] | None = None,
    sources: list[dict] | None = None,
    model_tier: str = "LOCAL",
    client: QdrantClient | None = None,
) -> str:
    """Store a verified report keyed deterministically by normalized question text."""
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
        points=[PointStruct(id=point_id, vector=vector, payload=payload)],
    )
    print(f"[SemanticCache] Cached report (ID: {point_id[:8]}...).")
    return point_id


def list_cached_queries(client: QdrantClient | None = None) -> list[dict]:
    """List up to 50 cached query entries with metadata."""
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
    """Clear all entries and recreate the semantic cache collection."""
    if client is None:
        client = get_qdrant_client(persistent=True)

    collections = [c.name for c in client.get_collections().collections]
    if CACHE_COLLECTION_NAME in collections:
        try:
            client.delete(
                collection_name=CACHE_COLLECTION_NAME,
                points_selector=FilterSelector(filter=Filter()),
            )
        except Exception:
            pass
        try:
            client.delete_collection(CACHE_COLLECTION_NAME)
        except Exception:
            pass

    init_cache_collection(client, recreate=False)
    print(f"[SemanticCache] Cleared collection '{CACHE_COLLECTION_NAME}'.")
    return True
