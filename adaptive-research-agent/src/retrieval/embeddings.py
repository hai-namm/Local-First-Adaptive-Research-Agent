from langchain_ollama import OllamaEmbeddings

EMBEDDING_MODEL_NAME = "nomic-embed-text"


def get_embedding_model() -> OllamaEmbeddings:
    """Khởi tạo mô hình embedding local nomic-embed-text (dim=768)."""
    return OllamaEmbeddings(model=EMBEDDING_MODEL_NAME)


def embed_query(query: str) -> list[float]:
    """Tạo vector cho 1 câu truy vấn."""
    model = get_embedding_model()
    return model.embed_query(query)


def embed_documents(texts: list[str]) -> list[list[float]]:
    """Tạo vector cho danh sách nhiều văn bản/chunks."""
    model = get_embedding_model()
    return model.embed_documents(texts)


if __name__ == "__main__":
    vec = embed_query("What is LoRA?")
    print(f"[Embeddings] Model '{EMBEDDING_MODEL_NAME}' sinh vector độ dài: {len(vec)}")
