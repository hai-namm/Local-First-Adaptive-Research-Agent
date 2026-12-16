from src.graph.state import ResearchState
from src.routing.policy import evaluate_routing_policy


def router_node(state: ResearchState) -> dict:
    """
    Router Node:
    Phân tích câu hỏi của người dùng và quyết định định tuyến thích ứng (Adaptive Routing)
    giữa LOCAL (Qwen 3B trên GPU local) và CLOUD (Gemini API).
    Hỗ trợ routing_mode='force_local' hoặc 'force_cloud' cho 3-baseline benchmark.
    """
    question = state.get("question", "")
    evidence = state.get("evidence", [])
    routing_mode = str(state.get("routing_mode", "adaptive") or "adaptive").lower()

    decision = evaluate_routing_policy(question, evidence)
    score = decision["complexity_score"]

    if routing_mode == "force_local":
        tier = "LOCAL"
        reason = f"Baseline mode [force_local] (complexity={score:.3f})."
    elif routing_mode == "force_cloud":
        tier = "CLOUD"
        reason = f"Baseline mode [force_cloud] (complexity={score:.3f})."
    else:
        tier = decision["tier"]
        reason = decision["reason"]

    model_name = "Gemini Flash (Cloud)" if tier == "CLOUD" else "Qwen 2.5 3B (Local)"
    print(f"[Router] Mode: {routing_mode} | Complexity score: {score:.3f} | Selected tier: [{tier}] -> {model_name} | Reason: {reason}")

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
