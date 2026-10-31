from typing import Any

# Bảng giá chuẩn ước tính cho Gemini Flash (USD per 1,000,000 tokens)
GEMINI_INPUT_COST_PER_M = 0.075
GEMINI_OUTPUT_COST_PER_M = 0.30

# Ước tính số token trung bình cho mỗi bước chạy
AVG_TOKENS_PER_CHAR = 0.25  # ~4 ký tự = 1 token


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
    pass_count = sum(1 for r in results if r.get("critic_status") == "PASS")
    escalated_count = sum(1 for r in results if r.get("escalated", False))

    total_latency = sum(r.get("latency", 0.0) for r in results)
    avg_latency = round(total_latency / total_queries, 2)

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

    return {
        "total_queries": total_queries,
        "local_count": local_count,
        "cloud_count": cloud_count,
        "cache_count": cache_count,
        "escalated_count": escalated_count,
        "local_ratio_pct": local_ratio,
        "cache_hit_rate_pct": cache_hit_rate,
        "critic_pass_rate_pct": pass_rate,
        "avg_latency_seconds": avg_latency,
        "total_adaptive_cost_usd": round(total_adaptive_cost, 6),
        "total_pure_cloud_cost_usd": round(total_pure_cloud_cost, 6),
        "cost_savings_pct": cost_savings_pct,
    }

