from src.models.local import get_local_model


def extract_text_content(content) -> str:
    """Chuẩn hoá phản hồi từ LLM (chuỗi text hoặc list part dict) thành 1 string thuần."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        texts = []
        for part in content:
            if isinstance(part, dict) and "text" in part:
                texts.append(part["text"])
            elif isinstance(part, str):
                texts.append(part)
        return "\n".join(texts).strip()
    return str(content).strip()


def get_chat_model(tier: str = "LOCAL", temperature: float = 0.2):
    """
    Factory function trả về mô hình tương ứng theo tier:
    - LOCAL: qwen2.5:3b (Ollama trên GPU)
    - CLOUD: Gemini 3.5 Flash Lite
    Tự động fallback về LOCAL nếu CLOUD gặp sự cố.
    """
    tier_upper = (tier or "LOCAL").upper()

    if tier_upper == "CLOUD":
        try:
            from src.models.cloud import get_cloud_model
            return get_cloud_model(temperature=temperature)
        except Exception as e:
            print(f"[Model Registry] Cảnh báo lỗi Cloud ({e}). Tự động fallback về LOCAL (Qwen 3B)...")
            return get_local_model(temperature=temperature)

    return get_local_model(temperature=temperature)


if __name__ == "__main__":
    m_local = get_chat_model("LOCAL")
    print("[Registry Test] Local model initialized:", type(m_local).__name__)
    m_cloud = get_chat_model("CLOUD")
    print("[Registry Test] Cloud model initialized:", type(m_cloud).__name__)
