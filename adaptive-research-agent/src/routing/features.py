import re

from src.research.entity_extractor import extract_key_phrases

REASONING_KEYWORDS = [
    "compare", "contrast", "trade-off", "tradeoff", "versus", "vs",
    "difference", "benchmark", "efficiency", "mechanism", "quantization",
    "scalability", "limitation", "privacy", "architectural", "mathematical",
    "so sánh", "đánh giá", "tối ưu", "cơ chế", "hiệu năng", "khác biệt"
]


def extract_question_features(question: str, evidence: list[dict] = None) -> dict:
    """
    Trích xuất các đặc trưng định lượng của câu hỏi và dữ liệu truy xuất
    để phục vụ cho bộ tính điểm độ phức tạp (Complexity Scorer).
    """
    clean_q = question.lower()
    words = re.findall(r"\w+", clean_q)
    word_count = len(words)

    # 1. Đo mức độ suy luận (Reasoning Intensity)
    matched_reasoning = [kw for kw in REASONING_KEYWORDS if kw in clean_q]
    reasoning_score = min(len(matched_reasoning) / 3.0, 1.0)

    # 2. Đo số lượng thực thể/thuật ngữ cần so sánh (Multi-entity count).
    #    Dùng extractor tất định, domain-agnostic thay vì danh sách ML hardcode.
    #    Hoạt động với Switch Transformer/Mixtral, CCT, CRISPR, vật lý, toán...
    matched_entities = extract_key_phrases(question)
    entity_score = min(len(matched_entities) / 3.0, 1.0)

    # 3. Đo khối lượng ngữ cảnh cần đọc (Context Volume)
    evidence_count = len(evidence) if evidence else 0
    total_evidence_chars = sum(len(e.get("text", "")) for e in evidence) if evidence else 0

    return {
        "word_count": word_count,
        "reasoning_matches": matched_reasoning,
        "reasoning_score": round(reasoning_score, 3),
        "matched_entities": matched_entities,
        "entity_score": round(entity_score, 3),
        "evidence_count": evidence_count,
        "total_evidence_chars": total_evidence_chars,
    }


if __name__ == "__main__":
    q = "Compare LoRA, QLoRA and full fine-tuning memory trade-offs and efficiency"
    feats = extract_question_features(q)
    print("Features extracted:", feats)
