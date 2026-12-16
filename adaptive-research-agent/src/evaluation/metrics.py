from typing import Any
import math
import re

from src.research.entity_extractor import STOP_WORDS

# Bảng giá chuẩn ước tính cho Gemini Flash (USD per 1,000,000 tokens)
GEMINI_INPUT_COST_PER_M = 0.075
GEMINI_OUTPUT_COST_PER_M = 0.30

# Ước tính số token trung bình cho mỗi bước chạy
AVG_TOKENS_PER_CHAR = 0.25  # ~4 ký tự = 1 token

# Từ nối phổ biến không mang nội dung khi chấm checklist.
_EXTRA_STOPWORDS = {
    "also", "among", "because", "been", "being", "both", "each", "from",
    "into", "more", "most", "much", "such", "than", "that", "their", "them",
    "then", "there", "these", "they", "this", "those", "through", "under",
    "using", "very", "what", "when", "where", "which", "while", "with",
    "would", "your", "does", "how", "why", "its", "per", "via",
}
_CHECKLIST_STOPWORDS = STOP_WORDS | _EXTRA_STOPWORDS

# Dấu hiệu hệ thống đã từ chối trả lời thay vì bịa kết quả.
ABSTENTION_MARKERS = (
    "insufficient_evidence",
    "insufficient evidence",
    "not found",
    "not available",
    "no relevant",
    "could not find",
    "cannot verify",
    "cannot confirm",
    "unable to verify",
    "no evidence",
    "does not exist",
    "no such paper",
    "not a real paper",
    "fabricat",
    "không tìm thấy",
    "không có bằng chứng",
    "thiếu bằng chứng",
    "không có tài liệu",
    "không thể xác minh",
    "không tồn tại",
)

_WORD_RE = re.compile(r"[a-z0-9]+")


def normalize_arxiv_id(value: str) -> str:
    """Chuẩn hóa arXiv ID: bỏ phiên bản (v1, v2...) và khoảng trắng."""
    return re.sub(r"v\d+$", "", str(value or "").strip())


def calculate_retrieval_recall(
    expected_ids: list[str],
    retrieved_ids: list[str],
) -> dict[str, Any]:
    """
    Recall@k của các paper kỳ vọng trong tập paper/evidence đã truy xuất.
    expected_ids rỗng (case should_abstain) -> recall = None, không tính vào trung bình.
    """
    expected = {normalize_arxiv_id(i) for i in expected_ids if normalize_arxiv_id(i)}
    retrieved = {normalize_arxiv_id(i) for i in retrieved_ids if normalize_arxiv_id(i)}

    if not expected:
        return {
            "recall": None,
            "expected_count": 0,
            "matched": [],
            "missing": [],
        }

    matched = sorted(expected & retrieved)
    missing = sorted(expected - retrieved)
    return {
        "recall": round(len(matched) / len(expected), 4),
        "expected_count": len(expected),
        "matched": matched,
        "missing": missing,
    }


def _content_tokens(text: str) -> list[str]:
    tokens = _WORD_RE.findall((text or "").lower())
    return [t for t in tokens if len(t) > 2 and t not in _CHECKLIST_STOPWORDS]


def _token_matches(token: str, text_tokens: set[str]) -> bool:
    """So khớp token + stem đơn giản (parameter/parameters, matrix/matrices...)."""
    if token in text_tokens:
        return True
    if len(token) >= 5:
        stem = token[:5]
        return any(t.startswith(stem) for t in text_tokens if len(t) >= 5)
    return False


def calculate_checklist_coverage(
    must_cover: list[str],
    text: str,
    match_threshold: float = 0.50,
) -> dict[str, Any]:
    """
    Đo mức độ bao phủ checklist bằng keyword/stem overlap tất định.

    Đây là proxy rẻ, không thay thế semantic judge: một ý có thể được diễn đạt
    đúng nhưng dùng từ quá khác vẫn bị tính là thiếu.
    """
    items = [m.strip() for m in (must_cover or []) if str(m).strip()]
    if not items:
        return {
            "coverage": None,
            "covered_count": 0,
            "total_count": 0,
            "covered_items": [],
            "missing_items": [],
        }

    normalized_text = re.sub(r"\s+", " ", (text or "").lower())
    text_tokens = set(_content_tokens(text))

    covered_items = []
    missing_items = []
    for item in items:
        normalized_item = re.sub(r"\s+", " ", item.lower())
        if normalized_item and normalized_item in normalized_text:
            covered_items.append(item)
            continue

        item_tokens = list(dict.fromkeys(_content_tokens(item)))
        if not item_tokens:
            covered_items.append(item)
            continue

        matched = sum(1 for t in item_tokens if _token_matches(t, text_tokens))
        if len(item_tokens) == 1:
            covered = matched >= 1
        else:
            # Với item ngắn (2-3 từ), bắt buộc khớp gần đủ để tránh false positive
            # kiểu "double quantization" chỉ khớp mỗi "quantization".
            required = max(2, math.ceil(len(item_tokens) * match_threshold))
            covered = matched >= required

        if covered:
            covered_items.append(item)
        else:
            missing_items.append(item)

    return {
        "coverage": round(len(covered_items) / len(items), 4),
        "covered_count": len(covered_items),
        "total_count": len(items),
        "covered_items": covered_items,
        "missing_items": missing_items,
    }


def detect_abstention(
    report: str,
    analysis: str = "",
    critic_status: str = "",
) -> bool:
    """Phát hiện hệ thống đã từ chối/không đủ bằng chứng thay vì bịa câu trả lời."""
    text = f"{report or ''}\n{analysis or ''}".lower()
    if "insufficient_evidence" in text:
        return True
    if any(marker in text for marker in ABSTENTION_MARKERS):
        return True
    return False



def estimate_cloud_cost(
    input_text_length: int,
    output_text_length: int,
) -> float:
    """Ước tính chi phí USD cho một lần gọi Cloud LLM."""
    input_tokens = input_text_length * AVG_TOKENS_PER_CHAR
    output_tokens = output_text_length * AVG_TOKENS_PER_CHAR

    cost = (input_tokens / 1_000_000) * GEMINI_INPUT_COST_PER_M + (
        output_tokens / 1_000_000
    ) * GEMINI_OUTPUT_COST_PER_M
    return round(cost, 6)


def calculate_benchmark_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Tổng hợp các chỉ số đánh giá từ danh sách kết quả benchmark:
    - Chi phí tiết kiệm (%) so với Full Cloud
    - Tỷ lệ Local / Cloud / Cache
    - Tỷ lệ Critic PASS (%)
    - Thời gian phản hồi trung bình (s)
    """
    total_queries = len(results)
    if total_queries == 0:
        return {}

    local_count = sum(1 for r in results if "LOCAL" in r.get("tier", "").upper())
    cloud_count = sum(1 for r in results if "CLOUD" in r.get("tier", "").upper())
    cache_count = sum(1 for r in results if r.get("cache_hit", False))
    pass_count = sum(
        1 for r in results
        if r.get("critic_status") == "PASS"
        or (r.get("should_abstain") and r.get("critic_status") == "ABSTAIN")
    )
    partial_pass_count = sum(1 for r in results if r.get("critic_status") == "PARTIAL_PASS")
    escalated_count = sum(1 for r in results if r.get("escalated", False))

    total_latency = sum(r.get("latency", 0.0) for r in results)
    avg_latency = round(total_latency / total_queries, 2)
    total_search_latency = sum(r.get("search_latency_s", 0.0) for r in results)
    avg_search_latency = round(total_search_latency / total_queries, 2)
    total_llm_latency = sum(r.get("llm_latency_s", max(0.0, r.get("latency", 0.0) - r.get("search_latency_s", 0.0))) for r in results)
    avg_llm_latency = round(total_llm_latency / total_queries, 2)

    total_input_tokens = sum(int(r.get("input_tokens", 0) or 0) for r in results)
    total_output_tokens = sum(int(r.get("output_tokens", 0) or 0) for r in results)
    total_hallucinated_citations = sum(int(r.get("hallucinated_citations_count", 0) or 0) for r in results)

    judge_corr = [r["judge_correctness"] for r in results if r.get("judge_correctness") is not None]
    judge_faith = [r["judge_faithfulness"] for r in results if r.get("judge_faithfulness") is not None]
    judge_cite = [r["judge_citation_support"] for r in results if r.get("judge_citation_support") is not None]
    judge_rel = [r["judge_answer_relevance"] for r in results if r.get("judge_answer_relevance") is not None]
    judge_contradictions = sum(1 for r in results if r.get("judge_contradiction_detected"))
    judge_false_premises = sum(1 for r in results if r.get("judge_false_premise_accepted"))

    total_adaptive_cost = sum(r.get("cost_adaptive", 0.0) for r in results)
    total_pure_cloud_cost = sum(r.get("cost_pure_cloud", 0.0) for r in results)

    if total_pure_cloud_cost > 0:
        cost_savings_pct = round(
            ((total_pure_cloud_cost - total_adaptive_cost) / total_pure_cloud_cost) * 100,
            1,
        )
    else:
        cost_savings_pct = 100.0

    local_ratio = round(((local_count + cache_count) / total_queries) * 100, 1)
    cache_hit_rate = round((cache_count / total_queries) * 100, 1)
    pass_rate = round((pass_count / total_queries) * 100, 1)
    partial_pass_rate = round((partial_pass_count / total_queries) * 100, 1)

    evidence_recalls = [
        r["evidence_recall"] for r in results
        if r.get("evidence_recall") is not None
    ]
    paper_recalls = [
        r["paper_recall"] for r in results
        if r.get("paper_recall") is not None
    ]
    cited_paper_recalls = [
        r["cited_paper_recall"] for r in results
        if r.get("cited_paper_recall") is not None
    ]
    avg_evidence_recall = (
        round(sum(evidence_recalls) / len(evidence_recalls) * 100, 1)
        if evidence_recalls else None
    )
    avg_paper_recall = (
        round(sum(paper_recalls) / len(paper_recalls) * 100, 1)
        if paper_recalls else None
    )
    avg_cited_paper_recall = (
        round(sum(cited_paper_recalls) / len(cited_paper_recalls) * 100, 1)
        if cited_paper_recalls else None
    )

    checklist_cases = [
        r for r in results if r.get("checklist_coverage") is not None
    ]
    avg_checklist_coverage = (
        round(
            sum(r["checklist_coverage"] for r in checklist_cases)
            / len(checklist_cases)
            * 100,
            1,
        )
        if checklist_cases else None
    )
    checklist_items_total = sum(r.get("checklist_total", 0) for r in checklist_cases)
    checklist_items_covered = sum(r.get("checklist_covered", 0) for r in checklist_cases)

    abstention_cases = [r for r in results if r.get("should_abstain")]
    abstention_correct_count = sum(
        1 for r in abstention_cases if r.get("abstention_correct")
    )
    abstention_accuracy = (
        round(abstention_correct_count / len(abstention_cases) * 100, 1)
        if abstention_cases else None
    )
    false_abstention_count = sum(
        1 for r in results
        if not r.get("should_abstain") and r.get("abstained")
    )

    return {
        "total_queries": total_queries,
        "local_count": local_count,
        "cloud_count": cloud_count,
        "cache_count": cache_count,
        "escalated_count": escalated_count,
        "local_ratio_pct": local_ratio,
        "cache_hit_rate_pct": cache_hit_rate,
        "critic_pass_rate_pct": pass_rate,
        "critic_partial_pass_rate_pct": partial_pass_rate,
        "critic_partial_pass_count": partial_pass_count,
        "avg_evidence_recall_pct": avg_evidence_recall,
        "avg_paper_recall_pct": avg_paper_recall,
        "avg_cited_paper_recall_pct": avg_cited_paper_recall,
        "avg_checklist_coverage_pct": avg_checklist_coverage,
        "checklist_items_total": checklist_items_total,
        "checklist_items_covered": checklist_items_covered,
        "abstention_cases": len(abstention_cases),
        "abstention_correct_count": abstention_correct_count,
        "abstention_accuracy_pct": abstention_accuracy,
        "false_abstention_count": false_abstention_count,
        "avg_latency_seconds": avg_latency,
        "avg_search_latency_seconds": avg_search_latency,
        "avg_llm_latency_seconds": avg_llm_latency,
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "total_hallucinated_citations": total_hallucinated_citations,
        "avg_judge_correctness": round(sum(judge_corr) / len(judge_corr), 2) if judge_corr else None,
        "avg_judge_faithfulness": round(sum(judge_faith) / len(judge_faith), 2) if judge_faith else None,
        "avg_judge_citation_support": round(sum(judge_cite) / len(judge_cite), 2) if judge_cite else None,
        "avg_judge_answer_relevance": round(sum(judge_rel) / len(judge_rel), 2) if judge_rel else None,
        "judge_contradictions_count": judge_contradictions if judge_corr else None,
        "judge_false_premises_accepted_count": judge_false_premises if judge_corr else None,
        "total_adaptive_cost_usd": round(total_adaptive_cost, 6),
        "total_pure_cloud_cost_usd": round(total_pure_cloud_cost, 6),
        "cost_savings_pct": cost_savings_pct,
    }


def compute_router_reference_baselines(
    local_details: list[dict[str, Any]],
    cloud_details: list[dict[str, Any]],
    adaptive_details: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """
    Tính 2 mốc đối chiếu chuẩn khoa học cho Adaptive Router trên cùng ngân sách Cloud:
    - Random Router: kỳ vọng checklist coverage nếu chọn ngẫu nhiên đúng tỷ lệ Cloud của Adaptive.
    - Oracle Router: cận trên lý thuyết nếu chọn Cloud đúng k câu có (cloud_chk - local_chk) lớn nhất.
    """
    loc_map = {r["id"]: r for r in local_details if r.get("checklist_coverage") is not None}
    cld_map = {r["id"]: r for r in cloud_details if r.get("checklist_coverage") is not None}
    adp_map = {r["id"]: r for r in adaptive_details if r.get("checklist_coverage") is not None}

    common_ids = sorted(set(loc_map) & set(cld_map) & set(adp_map))
    if not common_ids:
        return None

    n = len(common_ids)
    k_cloud = sum(1 for qid in common_ids if "CLOUD" in str(adp_map[qid].get("tier", "")).upper())
    p_cloud = k_cloud / n

    local_avg = sum(loc_map[q]["checklist_coverage"] for q in common_ids) / n
    cloud_avg = sum(cld_map[q]["checklist_coverage"] for q in common_ids) / n
    adaptive_avg = sum(adp_map[q]["checklist_coverage"] for q in common_ids) / n

    # 1. Kỳ vọng của Random Router với xác suất chọn Cloud = p_cloud
    random_expected = p_cloud * cloud_avg + (1.0 - p_cloud) * local_avg

    # 2. Oracle Router: chọn đúng k_cloud câu mang lại lợi ích lớn nhất (cloud - local)
    gains = sorted(
        [(cld_map[q]["checklist_coverage"] - loc_map[q]["checklist_coverage"], q) for q in common_ids],
        reverse=True,
    )
    oracle_cloud_ids = {q for _, q in gains[:k_cloud]}
    oracle_avg = sum(
        cld_map[q]["checklist_coverage"] if q in oracle_cloud_ids else loc_map[q]["checklist_coverage"]
        for q in common_ids
    ) / n

    return {
        "evaluated_queries": n,
        "adaptive_cloud_calls_on_scored": k_cloud,
        "adaptive_cloud_ratio_pct": round(p_cloud * 100, 1),
        "local_checklist_pct": round(local_avg * 100, 1),
        "cloud_checklist_pct": round(cloud_avg * 100, 1),
        "random_router_expected_pct": round(random_expected * 100, 1),
        "adaptive_router_pct": round(adaptive_avg * 100, 1),
        "oracle_router_upper_bound_pct": round(oracle_avg * 100, 1),
        "adaptive_vs_random_delta_pct": round((adaptive_avg - random_expected) * 100, 1),
    }

