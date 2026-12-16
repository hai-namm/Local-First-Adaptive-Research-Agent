from src.graph.state import ResearchState


def should_escalate(state: ResearchState) -> bool:
    """
    Kiểm tra xem task có cần leo thang (Reactive Escalation) từ LOCAL lên CLOUD không.
    Điều kiện:
    - Đang chạy ở tier LOCAL
    - Critic đánh giá FAIL (Local model phân tích chưa đạt hoặc thiếu bằng chứng quan trọng)
    - Chưa từng escalate trước đó
    """
    current_tier = state.get("model_tier", "LOCAL").upper()
    critic_status = state.get("critic_status", "PASS").upper()
    already_escalated = state.get("escalated", False)

    return (current_tier == "LOCAL") and (critic_status == "FAIL") and not already_escalated


def escalate_node(state: ResearchState) -> dict:
    """
    Escalation Node:
    Kích hoạt khi mô hình Local không vượt qua được bài kiểm tra của Critic.
    Tự động chuyển giao quyền xử lý lên CLOUD (Gemini API).
    """
    current_iter = state.get("iteration", 1)

    reason = (
        f"Local model failed validation at iteration #{current_iter}. "
        f"Escalating reasoning authority to Cloud tier (Gemini)."
    )

    print(f"[Escalation] Tier switched: LOCAL -> CLOUD (Reason: {reason})")

    return {
        "model_tier": "CLOUD",
        "escalated": True,
        "escalation_reason": reason,
        "iteration": current_iter + 1,
    }


if __name__ == "__main__":
    test_state: ResearchState = {
        "model_tier": "LOCAL",
        "critic_status": "FAIL",
        "escalated": False,
        "iteration": 1,
    }
    if should_escalate(test_state):
        res = escalate_node(test_state)
        print("Escalation result:", res)
