import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.qdrant import get_qdrant_client
from src.cache.semantic_cache import CACHE_COLLECTION_NAME
from src.retrieval.qdrant import COLLECTION_NAME


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    client = get_qdrant_client(persistent=True)
    existing = [c.name for c in client.get_collections().collections]
    print("Collections hien tai:", existing)

    for col in [CACHE_COLLECTION_NAME, COLLECTION_NAME]:
        if col in existing:
            client.delete_collection(col)
            print(f"Da xoa collection: {col}")

    print("Toan bo cache va data cu da duoc xoa sach!")


if __name__ == "__main__":
    main()
