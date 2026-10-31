from src.graph.state import ResearchState
from src.routing.policy import evaluate_routing_policy


def router_node(state: ResearchState) -> dict:
    """
    Router Node (Phase 4):
    Phân tích câu hỏi của người dùng và quyết định định tuyến thích ứng (Adaptive Routing)
    giữa LOCAL (Qwen 3B trên GPU local) và CLOUD (Gemini 3.5 Flash Lite).
    """
    question = state.get("question", "")
    evidence = state.get("evidence", [])

    decision = evaluate_routing_policy(question, evidence)
    tier = decision["tier"]
    score = decision["complexity_score"]
    reason = decision["reason"]

    model_name = "Gemini 3.5 Flash Lite (Cloud)" if tier == "CLOUD" else "Qwen 2.5 3B (Local GPU 0đ)"

    print(f"\n=======================================================")
    print(f"[Adaptive Router] Chấm điểm độ phức tạp: {score} / 1.0")
    print(f"[Adaptive Router] Quyết định: Phân luồng về [{tier}] -> {model_name}")
    print(f"[Adaptive Router] Lý do: {reason}")
    print(f"=======================================================\n")

    return {
        "model_tier": tier,
        "complexity_score": score,
        "routing_reason": reason,
    }


if __name__ == "__main__":
    test_state: ResearchState = {
        "question": "Compare LoRA, QLoRA and full fine-tuning trade-offs in large language models",
    }
    res = router_node(test_state)
    print("Router node output:", res)
