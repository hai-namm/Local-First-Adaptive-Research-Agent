import time
from langchain_ollama import OllamaEmbeddings

EMBEDDING_MODEL_NAME = "nomic-embed-text"

# Singleton embedding client để tái sử dụng HTTP connection pool,
# tránh rò rỉ socket TIME_WAIT gây cạn ephemeral ports trên Windows.
_EMBEDDING_MODEL: OllamaEmbeddings | None = None


def get_embedding_model() -> OllamaEmbeddings:
    """Khởi tạo hoặc tái sử dụng mô hình embedding local nomic-embed-text (dim=768)."""
    global _EMBEDDING_MODEL
    if _EMBEDDING_MODEL is None:
        _EMBEDDING_MODEL = OllamaEmbeddings(model=EMBEDDING_MODEL_NAME)
    return _EMBEDDING_MODEL


def _sanitize_utf8(text: str) -> str:
    """Loại bỏ lone UTF-16 surrogates (ví dụ \\ud835 từ font toán học PDF) để tránh lỗi encode JSON."""
    return (text or "").encode("utf-8", errors="ignore").decode("utf-8")


def embed_query(query: str) -> list[float]:
    """Tạo vector cho 1 câu truy vấn (có retry nhẹ khi Ollama quá tải tạm thời)."""
    model = get_embedding_model()
    clean = _sanitize_utf8(query)
    for attempt in range(3):
        try:
            return model.embed_query(clean)
        except Exception:
            if attempt == 2:
                raise
            time.sleep(1.5 * (attempt + 1))
    return []


def embed_documents(texts: list[str]) -> list[list[float]]:
    """Tạo vector cho danh sách nhiều văn bản/chunks (có retry nhẹ khi Ollama quá tải)."""
    if not texts:
        return []
    model = get_embedding_model()
    clean_texts = [_sanitize_utf8(t) for t in texts]
    for attempt in range(3):
        try:
            return model.embed_documents(clean_texts)
        except Exception:
            if attempt == 2:
                raise
            time.sleep(1.5 * (attempt + 1))
    return []


if __name__ == "__main__":
    vec = embed_query("What is LoRA?")
    print(f"[Embeddings] Model '{EMBEDDING_MODEL_NAME}' sinh vector độ dài: {len(vec)}")
