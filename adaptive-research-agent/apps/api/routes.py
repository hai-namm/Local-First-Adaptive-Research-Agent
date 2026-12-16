import asyncio
import json
import os
import time
from typing import AsyncGenerator

from dotenv import load_dotenv
from fastapi import APIRouter, HTTPException, Query
import requests
from sse_starlette.sse import EventSourceResponse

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
_GRAPH_INSTANCE = None


def get_compiled_graph():
    global _GRAPH_INSTANCE
    if _GRAPH_INSTANCE is None:
        _GRAPH_INSTANCE = build_graph()
    return _GRAPH_INSTANCE


@router.get("/health", response_model=HealthResponse)
def check_health():
    """Check readiness of local Ollama, Qdrant, and Cloud Gemini configuration."""
    ollama_ready = False
    try:
        res = requests.get("http://localhost:11434/api/tags", timeout=2)
        ollama_ready = res.status_code == 200
    except Exception:
        ollama_ready = False

    qdrant_ready = False
    try:
        get_qdrant_client(persistent=True).get_collections()
        qdrant_ready = True
    except Exception:
        qdrant_ready = False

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
    """Execute the full research graph synchronously and return the verified report."""
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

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
        raise HTTPException(status_code=500, detail=f"Research pipeline error: {e}")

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
        latency_seconds=round(time.time() - start_time, 2),
    )


@router.get("/api/research/stream")
async def research_stream_endpoint(
    question: str = Query(..., description="Research question to investigate"),
    max_iterations: int = Query(2, ge=1, le=5),
    bypass_cache: bool = Query(False, description="Bypass semantic cache lookup"),
):
    """Stream node-level LangGraph progress events over Server-Sent Events (SSE)."""
    clean_q = question.strip()
    if not clean_q:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    async def event_generator() -> AsyncGenerator[dict, None]:
        app = get_compiled_graph()
        start_time = time.time()

        yield {
            "event": "start",
            "data": json.dumps({"message": f"Starting research: '{clean_q}'", "timestamp": time.time()}),
        }
        await asyncio.sleep(0.01)

        initial_state = {
            "question": clean_q,
            "iteration": 1,
            "max_iterations": max_iterations,
            "escalated": False,
            "bypass_cache": bypass_cache,
        }
        final_state_accum = dict(initial_state)

        try:
            for step in app.stream(initial_state):
                for node_name, node_output in step.items():
                    if not isinstance(node_output, dict):
                        node_output = {}
                    final_state_accum.update(node_output)

                    event_data = {"node": node_name}
                    if node_name == "cache_lookup":
                        hit = node_output.get("cache_hit", False)
                        event_data["cache_hit"] = hit
                        event_data["message"] = (
                            f"Cache HIT (similarity: {node_output.get('cached_similarity', 1.0):.4f})"
                            if hit
                            else "Cache MISS. Running research pipeline."
                        )
                    elif node_name == "router":
                        tier = node_output.get("model_tier", "LOCAL")
                        score = node_output.get("complexity_score", 0.0)
                        event_data["tier"] = tier
                        event_data["score"] = score
                        event_data["message"] = f"Router: [{tier}] (complexity={score:.3f})"
                    elif node_name == "planner":
                        queries = node_output.get("sub_questions", [])
                        event_data["queries"] = queries
                        event_data["message"] = f"Planner generated {len(queries)} search queries."
                    elif node_name == "searcher":
                        papers = node_output.get("papers", [])
                        evidence = node_output.get("evidence", [])
                        event_data["papers_count"] = len(papers)
                        event_data["evidence_count"] = len(evidence)
                        event_data["message"] = f"Searcher retrieved {len(papers)} papers and {len(evidence)} chunks."
                    elif node_name == "analyzer":
                        claims = node_output.get("claims", [])
                        event_data["claims_count"] = len(claims)
                        event_data["message"] = f"Analyzer extracted {len(claims)} verified claims."
                    elif node_name == "critic":
                        status = node_output.get("critic_status", "PASS")
                        event_data["status"] = status
                        event_data["message"] = f"Critic audit: [{status}]"
                    elif node_name == "escalate":
                        event_data["message"] = "Reactive escalation: LOCAL -> CLOUD (Gemini)."
                    elif node_name == "writer":
                        event_data["message"] = "Writer generated grounded research report."
                    elif node_name == "writer_escalate":
                        event_data["message"] = "Post-Writer escalation: LOCAL -> CLOUD (Gemini)."
                    elif node_name == "cache_save":
                        event_data["message"] = "Cache save step completed."

                    yield {
                        "event": "node_update",
                        "data": json.dumps(event_data, ensure_ascii=False),
                    }
                    await asyncio.sleep(0.01)

            yield {
                "event": "complete",
                "data": json.dumps(
                    {
                        "message": "Research completed.",
                        "report": final_state_accum.get("report") or "",
                        "claims": final_state_accum.get("claims") or [],
                        "model_tier": final_state_accum.get("model_tier") or "LOCAL",
                        "cache_hit": final_state_accum.get("cache_hit", False),
                        "complexity_score": round(final_state_accum.get("complexity_score", 0.0) or 0.0, 3),
                        "critic_status": final_state_accum.get("critic_status") or "N/A",
                        "latency_seconds": round(time.time() - start_time, 2),
                    },
                    ensure_ascii=False,
                ),
            }
        except Exception as exc:
            yield {
                "event": "pipeline_error",
                "data": json.dumps({"message": f"Execution error: {exc}"}, ensure_ascii=False),
            }

    return EventSourceResponse(event_generator())


@router.get("/api/cache", response_model=CacheStatsResponse)
def get_cache_stats():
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
    try:
        clear_semantic_cache()
        return {"status": "success", "message": "Semantic cache cleared."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed clearing cache: {e}")
