from src.cache.semantic_cache import lookup_semantic_cache, save_semantic_cache
from src.graph.state import ResearchState


def cache_lookup_node(state: ResearchState) -> dict:
    """
    Node tra cứu Semantic Cache trước khi khởi động bất kỳ tác tử hay LLM nào:
    - Nếu bypass_cache == True -> Bỏ qua cache để ép chạy mới.
    - Nếu câu hỏi tương tự đã có kết quả -> Cache HIT -> Trả về kết quả ngay lập tức.
    - Nếu chưa có -> Cache MISS -> Tiếp tục chuyển sang Router.
    """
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

        print(f"[SemanticCache] HIT (similarity: {similarity:.4f} >= 0.88) | Matching query: '{original_q}' | Tier: {tier} | Hit count: #{hit_count}")

        return {
            "cache_hit": True,
            "cached_similarity": similarity,
            "cached_question": original_q,
            "report": cached.get("report", ""),
            "claims": cached.get("claims", []),
            "papers": cached.get("sources", []),
            "model_tier": f"CACHE ({tier})",
        }

    print(f"[SemanticCache] MISS | No matching query found for: '{question}'")
    return {"cache_hit": False}


def cache_save_node(state: ResearchState) -> dict:
    """
    Node lưu báo cáo vừa tạo vào Semantic Cache sau khi Writer hoàn thành.
    Không lưu nếu phiên này là Cache HIT.
    """
    if state.get("cache_hit"):
        return {"cache_saved": False}

    # Chỉ PASS đầy đủ mới được tái sử dụng như một câu trả lời hoàn chỉnh.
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
            print(f"[SemanticCache] Error saving cache: {e}")

    return {"cache_saved": saved}
