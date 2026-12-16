from src.cache.semantic_cache import lookup_semantic_cache, save_semantic_cache
from src.graph.state import ResearchState


def cache_lookup_node(state: ResearchState) -> dict:
    """Check Semantic Cache before running the research pipeline unless bypass_cache is True."""
    if state.get("bypass_cache"):
        print("[SemanticCache] Bypass requested -> Skipping cache lookup.")
        return {"cache_hit": False}

    question = state.get("question", "").strip()
    cached = lookup_semantic_cache(question, threshold=0.88)

    if cached:
        similarity = cached.get("similarity", 1.0)
        original_q = cached.get("question", "")
        tier = cached.get("model_tier", "LOCAL")
        hit_count = cached.get("hit_count", 1)

        print(f"[SemanticCache] HIT (similarity={similarity:.4f}) | Tier: {tier} | Hits: #{hit_count}")
        return {
            "cache_hit": True,
            "cached_similarity": similarity,
            "cached_question": original_q,
            "report": cached.get("report", ""),
            "claims": cached.get("claims", []),
            "papers": cached.get("sources", []),
            "model_tier": f"CACHE ({tier})",
        }

    print(f"[SemanticCache] MISS | Query: '{question}'")
    return {"cache_hit": False}


def cache_save_node(state: ResearchState) -> dict:
    """Persist verified PASS reports in Semantic Cache; skip FAIL/PARTIAL_PASS/ABSTAIN."""
    if state.get("cache_hit"):
        return {"cache_saved": False}

    critic_status = str(state.get("critic_status", "PASS")).upper()
    if critic_status != "PASS":
        print(f"[SemanticCache] Skip save: critic_status={critic_status} is not cacheable.")
        return {"cache_saved": False}

    question = state.get("question", "").strip()
    report = state.get("report", "").strip()
    claims = state.get("claims", [])
    papers = state.get("papers", [])
    tier = state.get("model_tier", "LOCAL")

    saved = False
    if question and report:
        try:
            save_semantic_cache(
                question=question,
                report=report,
                claims=claims,
                sources=papers,
                model_tier=tier,
            )
            saved = True
        except Exception as e:
            print(f"[SemanticCache] Save error: {e}")

    return {"cache_saved": saved}
