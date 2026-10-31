from typing import TypedDict


class ResearchState(TypedDict, total=False):
    run_id: str              # Định danh phiên chạy duy nhất để cô lập retrieval
    question: str
    sub_questions: list[str]
    papers: list[dict]
    evidence: list[dict]
    claims: list[dict]
    analysis: str
    critique: str
    critic_status: str       # "PASS" hoặc "FAIL"
    iteration: int           # Vòng lặp nghiên cứu hiện tại (1, 2, ...)
    max_iterations: int      # Giới hạn tối đa (tránh loop vô hạn)
    model_tier: str          # "LOCAL" hoặc "CLOUD" (Phase 4 Adaptive Routing)
    complexity_score: float  # Điểm độ phức tạp 0.0 - 1.0
    routing_reason: str      # Lý do giải thích vì sao chọn tier đó
    escalated: bool          # Đã leo thang từ LOCAL lên CLOUD chưa (Phase 5)
    escalation_reason: str   # Lý do kích hoạt Reactive Escalation
    cache_hit: bool          # True nếu tìm thấy câu trả lời tương tự trong Semantic Cache (Phase 6)
    cached_similarity: float # Cosine similarity score với câu hỏi gốc trong cache
    cached_question: str     # Câu hỏi gốc đã được lưu trước đó
    report: str