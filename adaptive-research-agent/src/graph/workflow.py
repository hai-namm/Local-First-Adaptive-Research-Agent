from langgraph.graph import END, START, StateGraph

from src.agents.analyzer import analyzer_node
from src.agents.critic import critic_node
from src.agents.planner import planner_node
from src.agents.searcher import searcher_node
from src.agents.writer import GROUNDED_RATIO_THRESHOLD, writer_node
from src.cache.nodes import cache_lookup_node, cache_save_node
from src.graph.state import ResearchState
from src.routing.escalation import escalate_node
from src.routing.router import router_node

MAX_RESEARCH_ITERATIONS = 2


def cache_router(state: ResearchState) -> str:
    return "hit" if state.get("cache_hit") else "miss"


def search_router(state: ResearchState) -> str:
    """Bypass Analyzer/Critic when Searcher triggers an early abstention."""
    if str(state.get("critic_status", "")).upper() == "ABSTAIN":
        print("[Workflow] Early abstention triggered -> Routing directly to Writer.")
        return "writer"
    return "analyzer"


def re_search_prep_node(state: ResearchState) -> dict:
    new_iter = state.get("iteration", 1) + 1
    print(f"[Workflow] Preparing re-search iteration #{new_iter}...")
    return {"iteration": new_iter}


def critic_router(state: ResearchState) -> str:
    """
    Route after Critic evaluation:
    - PASS / PARTIAL_PASS / INFRA_ERROR -> writer
    - FAIL on LOCAL (adaptive, not yet escalated, iteration < max) -> escalate
    - FAIL otherwise (iteration < max) -> re_search_prep
    - Exhausted iterations -> writer
    """
    status = str(state.get("critic_status", "PASS")).upper()
    current_tier = state.get("model_tier", "LOCAL").upper()
    routing_mode = str(state.get("routing_mode", "adaptive") or "adaptive").lower()
    iteration = state.get("iteration", 1)
    max_iter = state.get("max_iterations", MAX_RESEARCH_ITERATIONS)
    already_escalated = state.get("escalated", False)

    if status == "PASS":
        print("[Workflow] Critic audit passed -> Routing to Writer.")
        return "writer"
    if status == "PARTIAL_PASS":
        print("[Workflow] Critic PARTIAL_PASS -> Routing to Writer with evidence gaps.")
        return "writer"
    if status == "INFRA_ERROR":
        print("[Workflow] Critic INFRA_ERROR -> Routing to safe error report.")
        return "writer"

    if (
        routing_mode != "force_local"
        and current_tier == "LOCAL"
        and not already_escalated
        and iteration < max_iter
    ):
        print("[Workflow] Local model failed audit -> Triggering reactive escalation to Cloud.")
        return "escalate"

    if iteration < max_iter:
        print(f"[Workflow] Critic audit failed ({current_tier}, mode={routing_mode}) -> Triggering re-search loop #{iteration + 1}...")
        return "re_search_prep"

    print(f"[Workflow] Maximum iterations reached ({max_iter}) -> Routing to Writer.")
    return "writer"


def writer_escalate_node(state: ResearchState) -> dict:
    """Escalate synthesis from LOCAL to CLOUD when sentence grounding falls below threshold."""
    ratio = float(state.get("grounded_sentence_ratio", 0.0) or 0.0)
    reason = f"Post-Writer grounding ratio {ratio:.2f} < {GROUNDED_RATIO_THRESHOLD:.2f} on LOCAL -> escalating Writer to CLOUD."
    print(f"[Workflow] {reason}")
    return {
        "model_tier": "CLOUD",
        "escalated": True,
        "writer_escalated": True,
        "escalation_reason": reason,
    }


def writer_router(state: ResearchState) -> str:
    """Gate synthesis output and escalate LOCAL writer failures to CLOUD when allowed."""
    routing_mode = str(state.get("routing_mode", "adaptive") or "adaptive").lower()
    current_tier = str(state.get("model_tier", "LOCAL") or "LOCAL").upper()
    status = str(state.get("critic_status", "PASS") or "PASS").upper()
    already_writer_escalated = bool(state.get("writer_escalated", False))
    claims = state.get("claims", [])
    ratio = float(state.get("grounded_sentence_ratio", 1.0) if state.get("grounded_sentence_ratio") is not None else 1.0)

    if (
        routing_mode != "force_local"
        and current_tier == "LOCAL"
        and not already_writer_escalated
        and status not in ("INFRA_ERROR", "ABSTAIN")
        and len(claims) > 0
        and ratio < GROUNDED_RATIO_THRESHOLD
    ):
        return "writer_escalate"
    return "cache_save"


def build_graph():
    """Compile the multi-agent research StateGraph."""
    graph = StateGraph(ResearchState)

    graph.add_node("cache_lookup", cache_lookup_node)
    graph.add_node("router", router_node)
    graph.add_node("planner", planner_node)
    graph.add_node("searcher", searcher_node)
    graph.add_node("analyzer", analyzer_node)
    graph.add_node("critic", critic_node)
    graph.add_node("escalate", escalate_node)
    graph.add_node("re_search_prep", re_search_prep_node)
    graph.add_node("writer", writer_node)
    graph.add_node("writer_escalate", writer_escalate_node)
    graph.add_node("cache_save", cache_save_node)

    graph.add_edge(START, "cache_lookup")
    graph.add_conditional_edges(
        "cache_lookup",
        cache_router,
        {"hit": END, "miss": "router"},
    )

    graph.add_edge("router", "planner")
    graph.add_edge("planner", "searcher")
    graph.add_conditional_edges(
        "searcher",
        search_router,
        {
            "analyzer": "analyzer",
            "writer": "writer",
        },
    )
    graph.add_edge("analyzer", "critic")

    graph.add_conditional_edges(
        "critic",
        critic_router,
        {
            "writer": "writer",
            "escalate": "escalate",
            "re_search_prep": "re_search_prep",
        },
    )

    graph.add_edge("escalate", "searcher")
    graph.add_edge("re_search_prep", "searcher")

    graph.add_conditional_edges(
        "writer",
        writer_router,
        {
            "writer_escalate": "writer_escalate",
            "cache_save": "cache_save",
        },
    )
    graph.add_edge("writer_escalate", "writer")
    graph.add_edge("cache_save", END)

    return graph.compile()
