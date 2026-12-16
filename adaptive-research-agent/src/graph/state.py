from typing import TypedDict


class ResearchState(TypedDict, total=False):
    run_id: str
    question: str
    key_terms: list[str]
    sub_questions: list[str]
    retrieval_diag: dict
    papers: list[dict]
    evidence: list[dict]
    claims: list[dict]
    analysis: str
    critique: str
    critic_status: str                 # "PASS" | "PARTIAL_PASS" | "FAIL" | "INFRA_ERROR"
    critic_hard_failures: list[str]
    uncovered_sub_questions: list[str]
    grounding_coverage: float
    iteration: int
    max_iterations: int
    model_tier: str                    # "LOCAL" | "CLOUD"
    routing_mode: str                  # "adaptive" | "force_local" | "force_cloud"
    complexity_score: float
    routing_reason: str
    escalated: bool
    escalation_reason: str
    bypass_cache: bool
    cache_hit: bool
    cached_similarity: float
    cached_question: str
    input_tokens: int
    output_tokens: int
    search_latency_s: float
    grounded_sentence_ratio: float
    dropped_sentences_count: int
    writer_escalated: bool
    report: str
