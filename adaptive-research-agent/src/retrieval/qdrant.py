from pathlib import Path
import uuid
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

from src.retrieval.embeddings import embed_documents

QDRANT_STORAGE_PATH = Path(__file__).resolve().parents[2] / "data" / "qdrant"
QDRANT_STORAGE_PATH.mkdir(parents=True, exist_ok=True)

COLLECTION_NAME = "research_papers"
VECTOR_DIM = 768

_CLIENT_INSTANCE = None


def get_qdrant_client(persistent: bool = True) -> QdrantClient:
    """Tạo client Qdrant local trên ổ cứng hoặc in-memory (singleton để tránh file lock)."""
    global _CLIENT_INSTANCE
    if persistent:
        if _CLIENT_INSTANCE is None:
            _CLIENT_INSTANCE = QdrantClient(path=str(QDRANT_STORAGE_PATH))
        return _CLIENT_INSTANCE
    return QdrantClient(":memory:")


def init_collection(client: QdrantClient, collection_name: str = COLLECTION_NAME, recreate: bool = False) -> None:
    """Tạo mới hoặc tái tạo collection vector."""
    collections = [c.name for c in client.get_collections().collections]
    if recreate and collection_name in collections:
        client.delete_collection(collection_name)
        collections.remove(collection_name)

    if collection_name not in collections:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
        )
        print(f"[Qdrant] Đã khởi tạo collection '{collection_name}' (dim={VECTOR_DIM}).")


def index_chunks(
    client: QdrantClient,
    chunks: list[dict],
    run_id: str = "",
    collection_name: str = COLLECTION_NAME,
    batch_size: int = 32,
) -> int:
    """Vectorize các chunks và lưu vào Qdrant kèm metadata (có run_id và arxiv_id)."""
    if not chunks:
        return 0

    init_collection(client, collection_name=collection_name, recreate=False)

    texts = [c["text"] for c in chunks]
    print(f"[Qdrant] Đang embedding {len(texts)} chunks...")

    # Embed theo batch để tiết kiệm VRAM
    vectors = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        vectors.extend(embed_documents(batch))

    points = []
    for chunk, vector in zip(chunks, vectors):
        chunk_run_id = chunk.get("run_id") or run_id
        # Point ID sinh từ chunk_id + run_id
        unique_key = f"{chunk['chunk_id']}_{chunk_run_id}" if chunk_run_id else chunk["chunk_id"]
        point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, unique_key))
        points.append(
            PointStruct(
                id=point_id,
                vector=vector,
                payload={
                    "chunk_id": chunk["chunk_id"],
                    "arxiv_id": chunk.get("arxiv_id", chunk.get("paper_id", "")),
                    "paper_id": chunk.get("paper_id", ""),
                    "run_id": chunk_run_id,
                    "title": chunk["title"],
                    "url": chunk["url"],
                    "page": chunk["page"],
                    "text": chunk["text"],
                },
            )
        )

    # Upsert vào Qdrant
    for i in range(0, len(points), batch_size):
        client.upsert(
            collection_name=collection_name,
            points=points[i : i + batch_size],
        )

    print(f"[Qdrant] Đã nạp thành công {len(points)} chunks vào collection '{collection_name}'.")
    return len(points)
