import time

from langchain_ollama import OllamaEmbeddings

EMBEDDING_MODEL_NAME = "nomic-embed-text"

# Reuse one Ollama client to avoid leaking Windows TIME_WAIT sockets during benchmarks
_EMBEDDING_MODEL: OllamaEmbeddings | None = None


def get_embedding_model() -> OllamaEmbeddings:
    global _EMBEDDING_MODEL
    if _EMBEDDING_MODEL is None:
        _EMBEDDING_MODEL = OllamaEmbeddings(model=EMBEDDING_MODEL_NAME)
    return _EMBEDDING_MODEL


def _sanitize_utf8(text: str) -> str:
    """Strip lone UTF-16 surrogates from math PDFs before JSON serialization."""
    return (text or "").encode("utf-8", errors="ignore").decode("utf-8")


def embed_query(query: str) -> list[float]:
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
