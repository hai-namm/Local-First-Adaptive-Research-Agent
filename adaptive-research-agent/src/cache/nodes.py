from src.cache.semantic_cache import lookup_semantic_cache, save_semantic_cache
from src.graph.state import ResearchState


def cache_lookup_node(state: ResearchState) -> dict:
    """
    Node tra cứu Semantic Cache trước khi khởi động bất kỳ tác tử hay LLM nào:
    - Nếu câu hỏi tương tự đã có kết quả -> Cache HIT -> Trả về kết quả ngay lập tức.
    - Nếu chưa có -> Cache MISS -> Tiếp tục chuyển sang Router.
    """
    question = state.get("question", "").strip()
    print(f"\n=======================================================")
    print(f"[Semantic Cache] Đang kiểm tra Cache cho câu hỏi: '{question}'...")

    cached = lookup_semantic_cache(question, threshold=0.88)

    if cached:
        similarity = cached.get("similarity", 1.0)
        original_q = cached.get("question", "")
        tier = cached.get("model_tier", "LOCAL")
        hit_count = cached.get("hit_count", 1)

        print(f"[Semantic Cache] 🔥 CACHE HIT! (Độ tương đồng: {similarity:.4f} >= 0.88)")
        print(f" -> Khớp với câu hỏi đã lưu: '{original_q}'")
        print(f" -> Nguồn sinh ban đầu: [{tier}] | Lượt tái sử dụng: #{hit_count}")
        print(f" -> Bỏ qua toàn bộ Router, Searcher, PDF Parsing, LLM để trả về báo cáo ngay!")
        print(f"=======================================================\n")

        return {
            "cache_hit": True,
            "cached_similarity": similarity,
            "cached_question": original_q,
            "report": cached.get("report", ""),
            "claims": cached.get("claims", []),
            "papers": cached.get("sources", []),
            "model_tier": f"CACHE ({tier})",
        }

    print(f"[Semantic Cache] ❄️ CACHE MISS (Chưa có câu hỏi tương tự trong Cache).")
    print(f" -> Chuyển luồng sang Adaptive Router để bắt đầu nghiên cứu mới.")
    print(f"=======================================================\n")
    return {"cache_hit": False}


def cache_save_node(state: ResearchState) -> dict:
    """
    Node lưu báo cáo vừa tạo vào Semantic Cache sau khi Writer hoàn thành.
    Không lưu nếu phiên này là Cache HIT.
    """
    if state.get("cache_hit"):
        return {}

    question = state.get("question", "").strip()
    report = state.get("report", "").strip()
    claims = state.get("claims", [])
    papers = state.get("papers", [])
    tier = state.get("model_tier", "LOCAL")

    if question and report:
        try:
            save_semantic_cache(
                question=question,
                report=report,
                claims=claims,
                sources=papers,
                model_tier=tier,
            )
        except Exception as e:
            print(f"[Semantic Cache] Lỗi lưu cache: {e}")

    return {}

