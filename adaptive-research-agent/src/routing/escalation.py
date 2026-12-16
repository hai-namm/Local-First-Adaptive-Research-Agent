from src.graph.state import ResearchState


def should_escalate(state: ResearchState) -> bool:
    """Return True when a LOCAL run failed Critic validation and has not escalated yet."""
    current_tier = state.get("model_tier", "LOCAL").upper()
    critic_status = state.get("critic_status", "PASS").upper()
    already_escalated = state.get("escalated", False)
    return (current_tier == "LOCAL") and (critic_status == "FAIL") and not already_escalated


def escalate_node(state: ResearchState) -> dict:
    """Switch execution tier from LOCAL to CLOUD after Critic validation failure."""
    current_iter = state.get("iteration", 1)
    reason = f"Local validation failed at iteration #{current_iter}; escalating to Cloud tier."
    print(f"[Escalation] Tier switched: LOCAL -> CLOUD ({reason})")

    return {
        "model_tier": "CLOUD",
        "escalated": True,
        "escalation_reason": reason,
        "iteration": current_iter + 1,
    }
