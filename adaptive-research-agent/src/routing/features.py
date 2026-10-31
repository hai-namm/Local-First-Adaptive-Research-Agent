import re

REASONING_KEYWORDS = [
    "compare", "contrast", "trade-off", "tradeoff", "versus", "vs",
    "difference", "benchmark", "efficiency", "mechanism", "quantization",
    "scalability", "limitation", "privacy", "architectural", "mathematical",
    "so sánh", "đánh giá", "tối ưu", "cơ chế", "hiệu năng", "khác biệt"
]

TECHNICAL_ENTITIES = [
    "lora", "qlora", "dora", "fine-tuning", "finetuning", "peft",
    "transformer", "attention", "quantized", "int4", "int8", "fp16", "bf16",
    "gpu", "memory", "vram", "throughput", "latency", "loss"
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

    # 2. Đo số lượng thực thể công nghệ cần so sánh (Multi-entity count)
    matched_entities = [ent for ent in TECHNICAL_ENTITIES if ent in clean_q]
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
