from src.graph.state import ResearchState


def should_escalate(state: ResearchState) -> bool:
    """
    Kiểm tra xem task có cần leo thang (Reactive Escalation) từ LOCAL lên CLOUD không.
    Điều kiện:
    - Đang chạy ở tier LOCAL
    - Critic đánh giá FAIL (Local model phân tích chưa đạt hoặc thiếu bằng chứng quan trọng)
    """
    current_tier = state.get("model_tier", "LOCAL").upper()
    critic_status = state.get("critic_status", "PASS").upper()
    already_escalated = state.get("escalated", False)

    return (current_tier == "LOCAL") and (critic_status == "FAIL") and not already_escalated


def escalate_node(state: ResearchState) -> dict:
    """
    Escalation Node (Phase 5):
    Kích hoạt khi mô hình Local không vượt qua được bài kiểm tra của Critic.
    Tự động nâng cấp quyền xử lý lên CLOUD (Gemini 3.5 Flash Lite) để giải quyết dứt điểm.
    """
    current_iter = state.get("iteration", 1)
    critique = state.get("critique", "")

    reason = (
        f"Mô hình Local Qwen 3B bị Critic đánh giá FAIL ở vòng lặp #{current_iter}. "
        f"Kích hoạt Reactive Escalation -> Nâng cấp quyền suy luận lên CLOUD (Gemini API)!"
    )

    print(f"\n⚡ =======================================================")
    print(f"⚡ [REACTIVE ESCALATION KÍCH HOẠT!]")
    print(f"⚡ Chuyển đổi Model Tier: [LOCAL] ---> [CLOUD]")
    print(f"⚡ Lý do: {reason}")
    print(f"⚡ =======================================================\n")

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
