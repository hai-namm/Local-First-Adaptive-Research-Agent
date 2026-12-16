import argparse
import json
from pathlib import Path
import re
import sys
import time
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

from src.evaluation.judges import evaluate_report_with_judge
from src.evaluation.metrics import (
    GEMINI_INPUT_COST_PER_M,
    GEMINI_OUTPUT_COST_PER_M,
    calculate_benchmark_summary,
    calculate_checklist_coverage,
    calculate_retrieval_recall,
    compute_router_reference_baselines,
    detect_abstention,
    estimate_cloud_cost,
)
from src.graph.workflow import build_graph

DATASET_PATH = PROJECT_ROOT / "evaluation" / "datasets" / "benchmark_questions.json"
RESULTS_JSON_PATH = PROJECT_ROOT / "evaluation" / "benchmark_results.json"
REPORT_MD_PATH = PROJECT_ROOT / "evaluation" / "benchmark_report.md"
REPORTS_OUTPUT_DIR = PROJECT_ROOT / "evaluation" / "reports"

MODE_TO_ROUTING = {
    "local": "force_local",
    "cloud": "force_cloud",
    "adaptive": "adaptive",
}

MODE_LABELS = {
    "local": "Full Local (Qwen 3B)",
    "cloud": "Full Cloud (Gemini Flash)",
    "adaptive": "Adaptive (Local + Cloud Escalation)",
}


def run_single_baseline(
    app,
    questions: list[dict],
    mode: str,
    max_iterations: int = 2,
    use_judge: bool = False,
    judge_tier: str = "CLOUD",
) -> tuple[dict, list[dict]]:
    """Chạy toàn bộ tập benchmark cho một baseline duy nhất ('local' | 'cloud' | 'adaptive')."""
    routing_mode = MODE_TO_ROUTING[mode]
    detailed_results: list[dict] = []

    print("\n" + "=" * 70)
    print(f"[Benchmark] Running Baseline: {MODE_LABELS[mode]} (routing_mode={routing_mode})")
    print("=" * 70)

    for idx, item in enumerate(questions, 1):
        q_id = item.get("id", f"q{idx}")
        question = item["question"]
        category = item.get("category", "General")
        expected_ids = item.get("expected_arxiv_ids", []) or []
        must_cover = item.get("must_cover", []) or []
        should_abstain = bool(item.get("should_abstain", False))

        print(f"[{mode.upper()} {idx}/{len(questions)}] [{q_id}] ({category}): {question}")

        start_time = time.time()
        try:
            state = app.invoke(
                {
                    "question": question,
                    "iteration": 1,
                    "max_iterations": max_iterations,
                    "escalated": False,
                    "routing_mode": routing_mode,
                    # Benchmark chạy retrieval thật, không đọc báo cáo cũ trong cache
                    "bypass_cache": True,
                }
            )
        except Exception as exc:
            print(f" -> [ERROR] {q_id} ({mode}) gặp lỗi runtime: {exc}")
            state = {
                "cache_hit": False,
                "model_tier": "CLOUD" if routing_mode == "force_cloud" else "LOCAL",
                "complexity_score": 0.0,
                "critic_status": "INFRA_ERROR",
                "escalated": False,
                "claims": [],
                "report": f"Runtime error: {exc}",
                "papers": [],
                "analysis": "",
                "evidence": [],
            }
        latency = round(time.time() - start_time, 2)

        cache_hit = state.get("cache_hit", False)
        tier = state.get("model_tier", "LOCAL")
        score = state.get("complexity_score", 0.0)
        status = state.get("critic_status", "PASS")
        escalated = state.get("escalated", False)
        claims = state.get("claims", [])
        report = state.get("report", "")
        papers = state.get("papers", [])
        analysis = state.get("analysis", "")
        evidence = state.get("evidence", [])

        # Lưu toàn bộ nội dung báo cáo từng câu ra file markdown để dễ kiểm tra thủ công
        mode_dir = REPORTS_OUTPUT_DIR / mode
        mode_dir.mkdir(parents=True, exist_ok=True)
        (mode_dir / f"{q_id}.md").write_text(report or "", encoding="utf-8")

        if cache_hit:
            paper_retrieval = {
                "recall": None, "matched": [], "missing": list(expected_ids),
                "expected_count": len(expected_ids),
            }
            evidence_retrieval = {
                "recall": None, "matched": [], "missing": list(expected_ids),
                "expected_count": len(expected_ids),
            }
        else:
            paper_retrieval = calculate_retrieval_recall(
                expected_ids, [p.get("arxiv_id", "") for p in papers]
            )
            evidence_retrieval = calculate_retrieval_recall(
                expected_ids, [e.get("arxiv_id", "") for e in evidence]
            )

        checklist_text = "\n".join(
            [report, analysis] + [c.get("claim", "") for c in claims]
        )
        checklist = calculate_checklist_coverage(must_cover, checklist_text)
        abstained = detect_abstention(report, analysis, status)
        abstention_correct = (
            bool(abstained and str(status).upper() != "INFRA_ERROR")
            if should_abstain else None
        )

        judge_scores = (
            evaluate_report_with_judge(
                question=question,
                report=report,
                evidence=evidence,
                must_cover=must_cover,
                should_abstain=should_abstain,
                judge_tier=judge_tier,
            )
            if use_judge else None
        )

        valid_arxiv_ids = {p.get("arxiv_id") for p in papers if p.get("arxiv_id")}
        cited_in_text = set(re.findall(r"(\d{4}\.\d{4,5})", report))
        cited_paper_retrieval = calculate_retrieval_recall(expected_ids, list(cited_in_text))
        hallucinated_ids = cited_in_text - valid_arxiv_ids if not cache_hit else set()

        evidence_text = " ".join([c.get("text", "") for c in evidence])
        input_tokens = int(state.get("input_tokens", 0) or 0)
        output_tokens = int(state.get("output_tokens", 0) or 0)
        search_latency_s = round(float(state.get("search_latency_s", 0.0) or 0.0), 2)
        llm_latency_s = round(max(0.0, latency - search_latency_s), 2)

        if input_tokens > 0 or output_tokens > 0:
            cost_pure_cloud = round(
                (input_tokens / 1_000_000) * GEMINI_INPUT_COST_PER_M
                + (output_tokens / 1_000_000) * GEMINI_OUTPUT_COST_PER_M,
                6,
            )
        else:
            input_len = len(question) + len(evidence_text) + 2000
            output_len = len(report) + len(analysis)
            cost_pure_cloud = estimate_cloud_cost(input_len, output_len)

        if cache_hit:
            cost_adaptive = 0.0
            actual_tier = "CACHE"
        elif "CLOUD" in tier.upper() or escalated:
            cost_adaptive = cost_pure_cloud
            actual_tier = "CLOUD"
        else:
            cost_adaptive = 0.0
            actual_tier = "LOCAL"

        record = {
            "id": q_id,
            "mode": mode,
            "question": question,
            "category": category,
            "cache_hit": cache_hit,
            "tier": actual_tier,
            "complexity_score": round(score, 3),
            "critic_status": status,
            "escalated": escalated,
            "claims_count": len(claims),
            "papers_count": len(papers),
            "expected_arxiv_ids": expected_ids,
            "paper_recall": paper_retrieval["recall"],
            "evidence_recall": evidence_retrieval["recall"],
            "cited_paper_recall": cited_paper_retrieval["recall"],
            "cited_arxiv_ids": sorted(cited_in_text),
            "recall_missing": sorted(
                set(paper_retrieval["missing"]) | set(evidence_retrieval["missing"])
            ),
            "checklist_coverage": checklist["coverage"],
            "checklist_covered": checklist["covered_count"],
            "checklist_total": checklist["total_count"],
            "checklist_missing": checklist["missing_items"],
            "should_abstain": should_abstain,
            "abstained": abstained,
            "abstention_correct": abstention_correct,
            "hallucinated_citations_count": len(hallucinated_ids),
            "judge_correctness": judge_scores["correctness"] if judge_scores else None,
            "judge_faithfulness": judge_scores["faithfulness"] if judge_scores else None,
            "judge_citation_support": judge_scores["citation_support"] if judge_scores else None,
            "judge_answer_relevance": judge_scores.get("answer_relevance") if judge_scores else None,
            "judge_contradiction_detected": judge_scores["contradiction_detected"] if judge_scores else None,
            "judge_false_premise_accepted": judge_scores["false_premise_accepted"] if judge_scores else None,
            "judge_unsupported_count": len(judge_scores.get("unsupported_statements", [])) if judge_scores else None,
            "judge_reasoning": judge_scores["reasoning"] if judge_scores else None,
            "grounded_sentence_ratio": state.get("grounded_sentence_ratio"),
            "dropped_sentences_count": state.get("dropped_sentences_count"),
            "writer_escalated": bool(state.get("writer_escalated", False)),
            "report_length": len(report),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency": latency,
            "search_latency_s": search_latency_s,
            "llm_latency_s": llm_latency_s,
            "cost_adaptive": cost_adaptive,
            "cost_pure_cloud": cost_pure_cloud,
        }
        detailed_results.append(record)

        paper_r_txt = f"{paper_retrieval['recall']:.2f}" if paper_retrieval["recall"] is not None else "n/a"
        ev_r_txt = f"{evidence_retrieval['recall']:.2f}" if evidence_retrieval["recall"] is not None else "n/a"
        chk_txt = f"{checklist['coverage']:.0%}" if checklist["coverage"] is not None else "n/a"
        gsr = state.get("grounded_sentence_ratio")
        gsr_txt = f"{gsr:.0%}" if isinstance(gsr, (int, float)) else "n/a"
        j_txt = (
            f" | Judge: C={judge_scores['correctness']}/F={judge_scores['faithfulness']}/S={judge_scores['citation_support']}/R={judge_scores.get('answer_relevance')}"
            if judge_scores else ""
        )
        cited_r_txt = f"{cited_paper_retrieval['recall']:.2f}" if cited_paper_retrieval["recall"] is not None else "n/a"
        print(
            f" -> {latency}s | Tier: [{actual_tier}] | Cost: ${cost_adaptive:.6f} "
            f"| Critic: [{status}] | PaperR: {paper_r_txt} | CitedR: {cited_r_txt} "
            f"| Checklist: {chk_txt} | Grounded: {gsr_txt} | Halluc: {len(hallucinated_ids)}{j_txt}"
        )

    summary = calculate_benchmark_summary(detailed_results)
    summary["mode"] = mode
    summary["label"] = MODE_LABELS[mode]
    return summary, detailed_results


def _fmt_pct(val) -> str:
    return f"{val}%" if val is not None else "n/a"


def generate_markdown_report(baselines: dict[str, dict], primary_mode: str) -> str:
    """Sinh báo cáo Markdown với bảng so sánh 3 Baseline hoàn toàn từ số liệu đo thật."""
    primary = baselines[primary_mode]
    primary_summary = primary["summary"]
    primary_details = primary["details"]

    ordered_modes = [m for m in ("local", "cloud", "adaptive") if m in baselines]

    lines = [
        "# Local-First Adaptive Multi-Agent Research System — 3-Baseline Benchmark Report",
        "",
        "## 1. Bảng So Sánh 3 Baseline (Số Liệu Đo Thực Tế)",
        "",
    ]

    header_cols = ["Chỉ số đánh giá"] + [MODE_LABELS[m] for m in ordered_modes]
    lines.append("| " + " | ".join(header_cols) + " |")
    lines.append("| " + " | ".join([":---"] + [":---:"] * len(ordered_modes)) + " |")

    def add_row(label: str, getter):
        vals = [getter(baselines[m]["summary"]) for m in ordered_modes]
        lines.append(f"| **{label}** | " + " | ".join(vals) + " |")

    add_row("Số câu kiểm thử", lambda s: str(s["total_queries"]))
    add_row("Paper Recall@k (Pool)", lambda s: _fmt_pct(s.get("avg_paper_recall_pct")))
    add_row("Cited-Paper Recall (References)", lambda s: _fmt_pct(s.get("avg_cited_paper_recall_pct")))
    add_row("Evidence Recall@k", lambda s: _fmt_pct(s.get("avg_evidence_recall_pct")))
    add_row("Checklist Coverage", lambda s: _fmt_pct(s.get("avg_checklist_coverage_pct")))
    add_row("Critic PASS (Strict)", lambda s: _fmt_pct(s.get("critic_pass_rate_pct")))
    add_row("Critic PARTIAL_PASS", lambda s: _fmt_pct(s.get("critic_partial_pass_rate_pct")))
    if any(baselines[m]["summary"].get("avg_judge_correctness") is not None for m in ordered_modes):
        add_row(
            "Judge Correctness (/5)",
            lambda s: f"{s['avg_judge_correctness']}/5" if s.get("avg_judge_correctness") is not None else "n/a",
        )
        add_row(
            "Judge Faithfulness (/5)",
            lambda s: f"{s['avg_judge_faithfulness']}/5" if s.get("avg_judge_faithfulness") is not None else "n/a",
        )
        add_row(
            "Judge Citation Support (/5)",
            lambda s: f"{s['avg_judge_citation_support']}/5" if s.get("avg_judge_citation_support") is not None else "n/a",
        )
        add_row(
            "Judge Answer Relevance (/5)",
            lambda s: f"{s['avg_judge_answer_relevance']}/5" if s.get("avg_judge_answer_relevance") is not None else "n/a",
        )
        add_row(
            "Judge Contradictions / False Premise",
            lambda s: (
                f"{s.get('judge_contradictions_count', 0)} / {s.get('judge_false_premises_accepted_count', 0)}"
                if s.get("avg_judge_correctness") is not None else "n/a"
            ),
        )
    add_row(
        "Abstention Accuracy (Trap cases)",
        lambda s: (
            f"{s['abstention_accuracy_pct']}% ({s['abstention_correct_count']}/{s['abstention_cases']})"
            if s.get("abstention_accuracy_pct") is not None else "n/a"
        ),
    )
    add_row("Hallucinated Citations", lambda s: str(s.get("total_hallucinated_citations", 0)))
    add_row("Cloud Calls", lambda s: f"{s['cloud_count']}/{s['total_queries']} (Escalated: {s['escalated_count']})")
    add_row("Tỷ lệ xử lý Local (0đ)", lambda s: _fmt_pct(s.get("local_ratio_pct")))
    add_row(
        "Total LLM Tokens (In / Out)",
        lambda s: f"{s.get('total_input_tokens', 0):,} / {s.get('total_output_tokens', 0):,}",
    )
    add_row("Avg Total Latency", lambda s: f"{s['avg_latency_seconds']}s")
    add_row("Avg LLM Latency (không tính tải PDF)", lambda s: f"{s.get('avg_llm_latency_seconds', 0.0)}s")
    add_row("Chi phí ước tính (USD)", lambda s: f"${s['total_adaptive_cost_usd']:.6f}")
    add_row("Tiết kiệm so với Full Cloud", lambda s: _fmt_pct(s.get("cost_savings_pct")))

    # Nếu có đủ 3 baseline -> thêm bảng so sánh Adaptive vs Random Router vs Oracle Router
    if all(m in baselines for m in ("local", "cloud", "adaptive")):
        ref = compute_router_reference_baselines(
            baselines["local"]["details"],
            baselines["cloud"]["details"],
            baselines["adaptive"]["details"],
        )
        if ref:
            lines.extend([
                "",
                "## 1b. Kiểm Định Giá Trị Adaptive Router (So Với Random & Oracle Router)",
                "",
                f"Đo trên **{ref['evaluated_queries']}** câu có checklist (cùng ngân sách **{ref['adaptive_cloud_calls_on_scored']}/{ref['evaluated_queries']}** Cloud calls = **{ref['adaptive_cloud_ratio_pct']}%**):",
                "",
                "| Chiến lược Router | Checklist Coverage | Ghi chú |",
                "| :--- | :---: | :--- |",
                f"| Full Local (0% Cloud) | {ref['local_checklist_pct']}% | Cận dưới |",
                f"| **Random Router ({ref['adaptive_cloud_ratio_pct']}% Cloud)** | **{ref['random_router_expected_pct']}%** | Kỳ vọng chọn ngẫu nhiên cùng chi phí |",
                f"| **Adaptive Router (Ours, {ref['adaptive_cloud_ratio_pct']}% Cloud)** | **{ref['adaptive_router_pct']}%** | Delta vs Random: **{ref['adaptive_vs_random_delta_pct']:+.1f}%** |",
                f"| Oracle Router ({ref['adaptive_cloud_ratio_pct']}% Cloud) | {ref['oracle_router_upper_bound_pct']}% | Cận trên lý thuyết |",
                f"| Full Cloud (100% Cloud) | {ref['cloud_checklist_pct']}% | Chi phí tối đa |",
            ])

    lines.extend([
        "",
        f"## 2. Chi Tiết Từng Câu Hỏi — `{MODE_LABELS[primary_mode]}`",
        "",
        "| ID | Danh mục | Tier | Paper Recall | Evidence Recall | Checklist | Abstain | Critic | Độ trễ | Chi phí | Trích dẫn ảo |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    for d in primary_details:
        p_rec = f"{d['paper_recall']:.2f}" if d.get("paper_recall") is not None else "n/a"
        e_rec = f"{d['evidence_recall']:.2f}" if d.get("evidence_recall") is not None else "n/a"
        chk = f"{d['checklist_coverage']:.0%}" if d.get("checklist_coverage") is not None else "n/a"
        if d.get("should_abstain"):
            abstain = "PASS" if d.get("abstention_correct") else "FAIL"
        elif d.get("abstained"):
            abstain = "false_abstain"
        else:
            abstain = "—"

        lines.append(
            f"| `{d['id']}` | {d['category']} | **{d['tier']}** | {p_rec} | {e_rec} "
            f"| {chk} | {abstain} | {d['critic_status']} | {d['latency']}s "
            f"| ${d['cost_adaptive']:.6f} | {d.get('hallucinated_citations_count', 0)} |"
        )

    lines.extend([
        "",
        "## 3. Ghi Chú Phương Pháp Đo",
        "- Toàn bộ câu chạy với `bypass_cache=True` để đo retrieval và generation thực tế, không lấy kết quả cũ trong cache.",
        "- **Full Local (`force_local`)**: ép toàn bộ pipeline chạy trên model cục bộ (`qwen2.5:3b`), tắt Reactive Escalation lên Cloud.",
        "- **Full Cloud (`force_cloud`)**: ép toàn bộ phân tích & viết báo cáo chạy trên Cloud (Gemini Flash).",
        "- **Adaptive (`adaptive`)**: Router dự đoán độ phức tạp $\\rightarrow$ chạy Local cho câu đơn giản và chỉ escalate lên Cloud khi câu phức tạp hoặc Critic đánh `FAIL`.",
    ])

    return "\n".join(lines)


def run_benchmark(
    modes: list[str] | None = None,
    limit: int | None = None,
    max_iterations: int = 2,
    use_judge: bool = False,
    judge_tier: str = "CLOUD",
) -> dict:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if not DATASET_PATH.exists():
        print(f"Error: Dataset file not found at {DATASET_PATH}")
        return {}

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        questions = json.load(f)

    if limit is not None and limit > 0:
        questions = questions[:limit]

    selected_modes = modes or ["local", "cloud", "adaptive"]
    print(
        f"[Benchmark] Loaded {len(questions)} queries | Modes: {selected_modes} "
        f"| Max iterations: {max_iterations} | LLM Judge: {use_judge} ({judge_tier})"
    )

    app = build_graph()
    baselines: dict[str, dict] = {}

    for mode in selected_modes:
        if mode not in MODE_TO_ROUTING:
            raise ValueError(f"Unsupported benchmark mode: {mode}")
        summary, details = run_single_baseline(
            app,
            questions,
            mode=mode,
            max_iterations=max_iterations,
            use_judge=use_judge,
            judge_tier=judge_tier,
        )
        baselines[mode] = {"summary": summary, "details": details}

    # Nếu có chạy cả 'cloud' thật, cập nhật lại tỷ lệ tiết kiệm chi phí thật của 'adaptive' so với 'cloud'
    if "cloud" in baselines and "adaptive" in baselines:
        real_cloud_cost = baselines["cloud"]["summary"]["total_adaptive_cost_usd"]
        real_adaptive_cost = baselines["adaptive"]["summary"]["total_adaptive_cost_usd"]
        if real_cloud_cost > 0:
            real_savings = round((real_cloud_cost - real_adaptive_cost) / real_cloud_cost * 100, 1)
            baselines["adaptive"]["summary"]["cost_savings_vs_measured_cloud_pct"] = real_savings

    primary_mode = "adaptive" if "adaptive" in baselines else selected_modes[-1]

    output_data = {
        "modes_run": selected_modes,
        "summary": baselines[primary_mode]["summary"],
        "details": baselines[primary_mode]["details"],
        "baselines": baselines,
    }
    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    markdown_report = generate_markdown_report(baselines, primary_mode=primary_mode)
    with open(REPORT_MD_PATH, "w", encoding="utf-8") as f:
        f.write(markdown_report)

    print("\n" + "=" * 70)
    print("[Benchmark] 3-Baseline Evaluation Completed!")
    for m in selected_modes:
        s = baselines[m]["summary"]
        print(
            f"  - {MODE_LABELS[m]:<36} | PaperR: {_fmt_pct(s.get('avg_paper_recall_pct')):>6} "
            f"| EvR: {_fmt_pct(s.get('avg_evidence_recall_pct')):>6} "
            f"| Chk: {_fmt_pct(s.get('avg_checklist_coverage_pct')):>6} "
            f"| Pass: {_fmt_pct(s.get('critic_pass_rate_pct')):>6} "
            f"| Cost: ${s['total_adaptive_cost_usd']:.5f} | AvgLat: {s['avg_latency_seconds']}s"
        )
    print(f"-> JSON results   : {RESULTS_JSON_PATH}")
    print(f"-> Markdown report: {REPORT_MD_PATH}")
    print("=" * 70 + "\n")
    return output_data


def main():
    parser = argparse.ArgumentParser(description="Run 3-baseline benchmark (local / cloud / adaptive).")
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["local", "cloud", "adaptive"],
        default=["local", "cloud", "adaptive"],
        help="Danh sách các baseline cần chạy (mặc định: local cloud adaptive).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Giới hạn số câu hỏi đầu tiên (dùng để chạy thử nhanh).",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=2,
        help="Số vòng lặp nghiên cứu tối đa cho mỗi câu (mặc định: 2).",
    )
    parser.add_argument(
        "--judge",
        action="store_true",
        help="Bật LLM-as-a-Judge (chấm Correctness, Faithfulness, Citation Support, Contradiction, False Premise).",
    )
    parser.add_argument(
        "--judge-tier",
        choices=["CLOUD", "LOCAL"],
        default="CLOUD",
        help="Tier model dùng cho LLM-as-a-Judge (mặc định: CLOUD).",
    )
    args = parser.parse_args()
    run_benchmark(
        modes=args.modes,
        limit=args.limit,
        max_iterations=args.max_iterations,
        use_judge=args.judge,
        judge_tier=args.judge_tier,
    )


if __name__ == "__main__":
    main()
