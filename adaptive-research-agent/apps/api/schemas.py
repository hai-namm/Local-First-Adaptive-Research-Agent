from typing import Any
from pydantic import BaseModel, Field


class ResearchRequest(BaseModel):
    question: str = Field(..., description="Câu hỏi nghiên cứu khoa học cần trả lời")
    max_iterations: int = Field(2, ge=1, le=5, description="Số vòng lặp nghiên cứu tối đa")
    bypass_cache: bool = Field(False, description="Bỏ qua cache để chạy mới toàn bộ")


class ClaimItem(BaseModel):
    claim: str
    evidence: str
    source: str
    confidence: float


class ResearchResponse(BaseModel):
    question: str
    report: str
    claims: list[dict[str, Any]]
    model_tier: str
    cache_hit: bool
    cached_similarity: float | None = None
    cached_question: str | None = None
    complexity_score: float
    critic_status: str
    escalated: bool
    latency_seconds: float


class CacheItem(BaseModel):
    id: str
    question: str
    model_tier: str
    hit_count: int
    created_at: str


class CacheStatsResponse(BaseModel):
    total_cached: int
    items: list[CacheItem]


class HealthResponse(BaseModel):
    status: str
    ollama_ready: bool
    qdrant_ready: bool
    gemini_configured: bool

