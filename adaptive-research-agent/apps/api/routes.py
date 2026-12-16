import asyncio
import json
import os
import time
from typing import AsyncGenerator

from dotenv import load_dotenv
from fastapi import APIRouter, HTTPException, Query
import requests
from sse_starlette.sse import EventSourceResponse

# Load biến môi trường từ .env
load_dotenv()

from apps.api.schemas import (
    CacheItem,
    CacheStatsResponse,
    HealthResponse,
    ResearchRequest,
    ResearchResponse,
)
from src.cache.semantic_cache import clear_semantic_cache, list_cached_queries
from src.graph.workflow import build_graph
from src.retrieval.qdrant import get_qdrant_client

router = APIRouter()

# Khởi tạo sẵn graph singleton để tối ưu tốc độ gọi API
_GRAPH_INSTANCE = None


def get_compiled_graph():
    global _GRAPH_INSTANCE
    if _GRAPH_INSTANCE is None:
        _GRAPH_INSTANCE = build_graph()
    return _GRAPH_INSTANCE


@router.get("/health", response_model=HealthResponse)
def check_health():
    """Kiểm tra tình trạng sẵn sàng của toàn bộ hạ tầng (Ollama, Qdrant, Gemini API)."""
    # 1. Kiểm tra Ollama
    ollama_ready = False
    try:
        res = requests.get("http://localhost:11434/api/tags", timeout=2)
        ollama_ready = res.status_code == 200
    except Exception:
        ollama_ready = False

    # 2. Kiểm tra Qdrant
    qdrant_ready = False
    try:
        client = get_qdrant_client(persistent=True)
        client.get_collections()
        qdrant_ready = True
    except Exception:
        qdrant_ready = False

    # 3. Kiểm tra Gemini API Key
    gemini_configured = bool(os.getenv("GOOGLE_API_KEY"))

    status = "healthy" if (ollama_ready and qdrant_ready) else "degraded"
    return HealthResponse(
        status=status,
        ollama_ready=ollama_ready,
        qdrant_ready=qdrant_ready,
        gemini_configured=gemini_configured,
    )


@router.post("/api/research", response_model=ResearchResponse)
def research_endpoint(request: ResearchRequest):
    """
    Endpoint nghiên cứu khoa học đồng bộ:
    Nhận câu hỏi và trả về báo cáo hoàn chỉnh kèm siêu dữ liệu.
    """
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Câu hỏi không được để trống")

    app = get_compiled_graph()
    start_time = time.time()

    initial_state = {
        "question": question,
        "iteration": 1,
        "max_iterations": request.max_iterations,
        "escalated": False,
        "bypass_cache": request.bypass_cache,
    }

    try:
        final_state = app.invoke(initial_state)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi thực thi nghiên cứu: {str(e)}")

    latency = round(time.time() - start_time, 2)

    return ResearchResponse(
        question=question,
        report=final_state.get("report", ""),
        claims=final_state.get("claims", []),
        model_tier=final_state.get("model_tier", "LOCAL"),
        cache_hit=final_state.get("cache_hit", False),
        cached_similarity=final_state.get("cached_similarity"),
        cached_question=final_state.get("cached_question"),
        complexity_score=round(final_state.get("complexity_score", 0.0), 3),
        critic_status=final_state.get("critic_status", "N/A"),
        escalated=final_state.get("escalated", False),
        latency_seconds=latency,
    )


@router.get("/api/research/stream")
async def research_stream_endpoint(
    question: str = Query(..., description="Câu hỏi nghiên cứu"),
    max_iterations: int = Query(2, ge=1, le=5),
    bypass_cache: bool = Query(False, description="Bỏ qua Semantic Cache để ép chạy lại từ đầu"),
):
    """
    Endpoint Server-Sent Events (SSE) phát trực tiếp tiến trình chạy của từng tác tử:
    Client nhận cập nhật theo thời gian thực (Router, Searcher, Analyzer, Critic, Writer).
    """
    clean_q = question.strip()
    if not clean_q:
        raise HTTPException(status_code=400, detail="Câu hỏi không được để trống")

    async def event_generator() -> AsyncGenerator[dict, None]:
        app = get_compiled_graph()
        start_time = time.time()

        yield {
            "event": "start",
            "data": json.dumps({"message": f"Bắt đầu nghiên cứu: '{clean_q}'", "timestamp": time.time()}),
        }
        await asyncio.sleep(0.01)

        initial_state = {
            "question": clean_q,
            "iteration": 1,
            "max_iterations": max_iterations,
            "escalated": False,
            "bypass_cache": bypass_cache,
        }

        # Chạy stream qua Langgraph
        # Langgraph app.stream chạy đồng bộ, nên bọc generator
        final_state_accum = dict(initial_state)

        try:
            for step in app.stream(initial_state):
                for node_name, node_output in step.items():
                    if not isinstance(node_output, dict):
                        node_output = {}
                    final_state_accum.update(node_output)

                    # Format thông điệp thân thiện theo từng node
                    event_data = {"node": node_name}

                    if node_name == "cache_lookup":
                        hit = node_output.get("cache_hit", False)
                        event_data["cache_hit"] = hit
                        if hit:
                            event_data["message"] = f"Cache HIT (similarity: {node_output.get('cached_similarity', 1.0):.4f})"
                        else:
                            event_data["message"] = "Cache MISS. Initiating research pipeline."
                    elif node_name == "router":
                        tier = node_output.get("model_tier", "LOCAL")
                        score = node_output.get("complexity_score", 0.0)
                        event_data["tier"] = tier
                        event_data["score"] = score
                        event_data["message"] = f"Router: [{tier}] (Complexity score: {score:.3f})"

                    elif node_name == "planner":
                        queries = node_output.get("sub_questions", [])
                        event_data["queries"] = queries
                        event_data["message"] = f"Planner generated {len(queries)} search queries."

                    elif node_name == "searcher":
                        papers = node_output.get("papers", [])
                        evidence = node_output.get("evidence", [])
                        event_data["papers_count"] = len(papers)
                        event_data["evidence_count"] = len(evidence)
                        event_data["message"] = f"Searcher retrieved {len(papers)} papers and {len(evidence)} evidence chunks."

                    elif node_name == "analyzer":
                        claims = node_output.get("claims", [])
                        event_data["claims_count"] = len(claims)
                        event_data["message"] = f"Analyzer extracted {len(claims)} verified claims."

                    elif node_name == "critic":
                        status = node_output.get("critic_status", "PASS")
                        event_data["status"] = status
                        event_data["message"] = f"Critic audit completed: [{status}]"

                    elif node_name == "escalate":
                        event_data["message"] = "Reactive Escalation: Local tier escalated to Cloud (Gemini)."

                    elif node_name == "writer":
                        event_data["message"] = "Writer đã soạn thảo xong báo cáo nghiên cứu hoàn chỉnh."

                    elif node_name == "cache_save":
                        event_data["message"] = "Đã lưu trữ báo cáo vào Semantic Cache cho các lần sau."

                    yield {
                        "event": "node_update",
                        "data": json.dumps(event_data, ensure_ascii=False),
                    }
                    await asyncio.sleep(0.01)

            total_latency = round(time.time() - start_time, 2)
            yield {
                "event": "complete",
                "data": json.dumps(
                    {
                        "message": "Nghiên cứu hoàn tất!",
                        "report": final_state_accum.get("report") or "",
                        "claims": final_state_accum.get("claims") or [],
                        "model_tier": final_state_accum.get("model_tier") or "LOCAL",
                        "cache_hit": final_state_accum.get("cache_hit", False),
                        "complexity_score": round(final_state_accum.get("complexity_score", 0.0) or 0.0, 3),
                        "critic_status": final_state_accum.get("critic_status") or "N/A",
                        "latency_seconds": total_latency,
                    },
                    ensure_ascii=False,
                ),
            }
        except Exception as exc:
            yield {
                "event": "pipeline_error",
                "data": json.dumps({"message": f"Execution error: {str(exc)}"}, ensure_ascii=False),
            }

    return EventSourceResponse(event_generator())


@router.get("/api/cache", response_model=CacheStatsResponse)
def get_cache_stats():
    """Xem danh sách các câu hỏi và tần suất sử dụng trong Semantic Cache."""
    queries = list_cached_queries()
    items = [
        CacheItem(
            id=q["id"],
            question=q["question"] or "",
            model_tier=q["model_tier"] or "LOCAL",
            hit_count=q["hit_count"],
            created_at=q["created_at"] or "",
        )
        for q in queries
    ]
    return CacheStatsResponse(total_cached=len(items), items=items)


@router.delete("/api/cache")
def clear_cache_endpoint():
    """Xóa sạch toàn bộ Semantic Cache trong Qdrant."""
    try:
        clear_semantic_cache()
        return {"status": "success", "message": "Đã xóa toàn bộ Semantic Cache thành công."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi xóa cache: {str(e)}")

