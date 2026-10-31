from langgraph.graph import END, START, StateGraph

from src.agents.analyzer import analyzer_node
from src.agents.critic import critic_node
from src.agents.planner import planner_node
from src.agents.searcher import searcher_node
from src.agents.writer import writer_node
from src.cache.nodes import cache_lookup_node, cache_save_node
from src.graph.state import ResearchState
from src.routing.escalation import escalate_node
from src.routing.router import router_node

MAX_RESEARCH_ITERATIONS = 2  # Giới hạn tối đa 2 vòng lặp để tối ưu thời gian và VRAM


def cache_router(state: ResearchState) -> str:
    """
    Quyết định điều hướng sau khi kiểm tra Semantic Cache (Phase 6):
    - Nếu cache_hit == True -> Nhảy thẳng ra END (bỏ qua toàn bộ LLM/Search).
    - Nếu cache_hit == False -> Đi tiếp vào router.
    """
    if state.get("cache_hit"):
        return "hit"
    return "miss"


def re_search_prep_node(state: ResearchState) -> dict:
    """Tăng biến đếm iteration khi kích hoạt re-search."""
    current_iter = state.get("iteration", 1)
    new_iter = current_iter + 1
    print(f"\n[Workflow] Chuẩn bị Re-search vòng #{new_iter}...")
    return {"iteration": new_iter}


def critic_router(state: ResearchState) -> str:
    """
    Quyết định điều kiện sau khi Critic đánh giá (Phase 5: Reactive Escalation):
    1. Nếu Critic PASS -> Chuyển sang Writer.
    2. Nếu Critic FAIL và đang chạy ở LOCAL -> Kích hoạt leo thang lên CLOUD (escalate).
    3. Nếu Critic FAIL nhưng đã ở CLOUD hoặc đã từng escalate -> Re-search nếu còn lượt.
    4. Hết số vòng lặp tối đa -> Buộc chuyển sang Writer.
    """
    status = state.get("critic_status", "PASS")
    current_tier = state.get("model_tier", "LOCAL").upper()
    iteration = state.get("iteration", 1)
    max_iter = state.get("max_iterations", MAX_RESEARCH_ITERATIONS)
    already_escalated = state.get("escalated", False)

    # 1. Thẩm định PASS
    if status == "PASS":
        print(f"\n[Router Decision] Critic đánh giá PASS! Chuyển sang Writer viết báo cáo hoàn chỉnh.")
        return "writer"

    # 2. Thẩm định FAIL ở LOCAL -> Reactive Escalation lên CLOUD!
    if current_tier == "LOCAL" and not already_escalated and iteration < max_iter:
        print(f"\n[Router Decision] Local Model bị Critic đánh giá FAIL! Kích hoạt REACTIVE ESCALATION lên CLOUD...")
        return "escalate"

    # 3. Thẩm định FAIL ở CLOUD hoặc đã escalate -> Re-search thêm tài liệu
    if iteration < max_iter:
        print(f"\n[Router Decision] Critic đánh giá FAIL. Kích hoạt Re-search vòng #{iteration + 1}...")
        return "re_search_prep"

    # 4. Hết lượt lặp
    print(f"\n[Router Decision] Đã đạt ngưỡng tối đa ({max_iter} vòng). Chuyển sang Writer kèm cảnh báo hạn chế.")
    return "writer"


def build_graph():
    """
    Xây dựng Multi-Agent Graph (Phase 6: Semantic Cache + Adaptive Routing + Reactive Escalation):
    START -> cache_lookup
                 ├── HIT  -> END (Tức thời, 0 chi phí LLM)
                 └── MISS -> router -> planner -> searcher -> analyzer -> critic
                                                                             ├── PASS -> writer -> cache_save -> END
                                                                             ├── FAIL (Local) -> escalate -> searcher ...
                                                                             └── FAIL (Cloud) -> re_search_prep -> searcher ...
    """
    graph = StateGraph(ResearchState)

    # 1. Thêm các Node
    graph.add_node("cache_lookup", cache_lookup_node)
    graph.add_node("router", router_node)
    graph.add_node("planner", planner_node)
    graph.add_node("searcher", searcher_node)
    graph.add_node("analyzer", analyzer_node)
    graph.add_node("critic", critic_node)
    graph.add_node("escalate", escalate_node)
    graph.add_node("re_search_prep", re_search_prep_node)
    graph.add_node("writer", writer_node)
    graph.add_node("cache_save", cache_save_node)

    # 2. Bắt đầu bằng việc tra cứu Semantic Cache
    graph.add_edge(START, "cache_lookup")
    graph.add_conditional_edges(
        "cache_lookup",
        cache_router,
        {
            "hit": END,
            "miss": "router",
        },
    )

    # 3. Luồng nghiên cứu thích ứng (nếu Cache Miss)
    graph.add_edge("router", "planner")
    graph.add_edge("planner", "searcher")
    graph.add_edge("searcher", "analyzer")
    graph.add_edge("analyzer", "critic")

    # 4. Nhánh rẽ điều kiện (Conditional Edge) từ Critic
    graph.add_conditional_edges(
        "critic",
        critic_router,
        {
            "writer": "writer",
            "escalate": "escalate",
            "re_search_prep": "re_search_prep",
        },
    )

    # 5. Khi leo thang lên Cloud: quay lại searcher để lấy thêm tài liệu theo gợi ý của Critic
    graph.add_edge("escalate", "searcher")

    # 6. Khi re-search thông thường: quay lại searcher
    graph.add_edge("re_search_prep", "searcher")

    # 7. Writer hoàn tất báo cáo -> Lưu vào Semantic Cache -> Kết thúc
    graph.add_edge("writer", "cache_save")
    graph.add_edge("cache_save", END)

    return graph.compile()


if __name__ == "__main__":
    app = build_graph()
    print("[Workflow] Compiled LangGraph Phase 6 with Semantic Cache successfully!")
