from src.routing.features import extract_question_features

ROUTING_THRESHOLD = 0.55


def compute_complexity_score(features: dict) -> float:
    """Compute bounded [0, 1] query complexity score from extracted linguistic features."""
    reasoning_part = features.get("reasoning_score", 0.0) * 0.40
    entity_part = features.get("entity_score", 0.0) * 0.35
    length_part = min(features.get("word_count", 0) / 20.0, 1.0) * 0.15
    ev_part = min(features.get("evidence_count", 0) / 6.0, 1.0) * 0.10

    total = reasoning_part + entity_part + length_part + ev_part
    return round(min(max(total, 0.0), 1.0), 3)


def evaluate_routing_policy(question: str, evidence: list[dict] = None) -> dict:
    """Evaluate complexity against ROUTING_THRESHOLD to choose LOCAL or CLOUD."""
    features = extract_question_features(question, evidence)
    score = compute_complexity_score(features)

    if score >= ROUTING_THRESHOLD:
        tier = "CLOUD"
        reason = (
            f"High complexity ({score:.3f} >= {ROUTING_THRESHOLD}): "
            f"reasoning={features['reasoning_matches']}, entities={features['matched_entities']}."
        )
    else:
        tier = "LOCAL"
        reason = f"Moderate complexity ({score:.3f} < {ROUTING_THRESHOLD}): routing locally to Qwen 2.5 3B."

    return {
        "tier": tier,
        "complexity_score": score,
        "reason": reason,
        "features": features,
    }
