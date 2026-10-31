from src.routing.features import extract_question_features

ROUTING_THRESHOLD = 0.55


def compute_complexity_score(features: dict) -> float:
    """
    Tính điểm độ phức tạp tổng hợp từ 0.0 đến 1.0 dựa trên các đặc trưng.
    """
    # 1. Điểm suy luận đa tầng (Trọng số 40%)
    reasoning_part = features.get("reasoning_score", 0.0) * 0.40

    # 2. Điểm số lượng thực thể công nghệ (Trọng số 35%)
    entity_part = features.get("entity_score", 0.0) * 0.35

    # 3. Điểm độ dài câu hỏi (Trọng số 15%)
    word_count = features.get("word_count", 0)
    length_score = min(word_count / 20.0, 1.0)
    length_part = length_score * 0.15

    # 4. Điểm khối lượng Evidence nếu có (Trọng số 10%)
    ev_count = features.get("evidence_count", 0)
    ev_score = min(ev_count / 6.0, 1.0)
    ev_part = ev_score * 0.10

    total_score = reasoning_part + entity_part + length_part + ev_part
    return round(min(max(total_score, 0.0), 1.0), 3)


def evaluate_routing_policy(question: str, evidence: list[dict] = None) -> dict:
    """
    Áp dụng chính sách định tuyến: So sánh điểm độ phức tạp với ngưỡng ROUTING_THRESHOLD.
    """
    features = extract_question_features(question, evidence)
    score = compute_complexity_score(features)

    if score >= ROUTING_THRESHOLD:
        tier = "CLOUD"
        reason = (
            f"Độ phức tạp cao ({score} >= {ROUTING_THRESHOLD}): "
            f"Đòi hỏi phân tích suy luận sâu ({features['reasoning_matches']}) "
            f"và so sánh đa thực thể ({features['matched_entities']})."
        )
    else:
        tier = "LOCAL"
        reason = (
            f"Độ phức tạp vừa phải ({score} < {ROUTING_THRESHOLD}): "
            f"Mô hình Local Qwen 3B (0đ) đủ khả năng xử lý chính xác và tiết kiệm chi phí."
        )

    return {
        "tier": tier,
        "complexity_score": score,
        "reason": reason,
        "features": features,
    }


if __name__ == "__main__":
    q_simple = "What is LoRA?"
    r_simple = evaluate_routing_policy(q_simple)
    print(f"Simple Q -> Tier: {r_simple['tier']} (Score: {r_simple['complexity_score']})")

    q_complex = "Compare LoRA, QLoRA and full fine-tuning trade-offs, memory efficiency and quantization mechanisms"
    r_complex = evaluate_routing_policy(q_complex)
    print(f"Complex Q -> Tier: {r_complex['tier']} (Score: {r_complex['complexity_score']})")
