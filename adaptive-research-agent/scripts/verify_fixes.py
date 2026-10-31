import json
from pathlib import Path
import re
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.graph.workflow import build_graph

TEST_QUESTIONS = [
    {
        "id": "test_q1",
        "question": "Compare LoRA, QLoRA and full fine-tuning for large language models",
        "desc": "Kiểm tra Fix 2 & 4: References khớp 100% với citation trong bài, không bị lệch số index.",
    },
    {
        "id": "test_q2",
        "question": "Analyze the trade-offs between Mixture of Experts (MoE) architectures, speculative decoding, and model quantization in resource-constrained edge devices",
        "desc": "Kiểm tra Fix 4 & 5: Lọc bài lạc đề, Deterministic Validator phát hiện lỗi mismatch và kích hoạt Escalate nếu cần.",
    },
]

OUTPUT_DIR = PROJECT_ROOT / "evaluation" / "verification_reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def verify_pipeline():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print("=================================================================")
    print("🛠️ BẮT ĐẦU CHẠY KIỂM ĐỊNH REPORT 1 VÀ REPORT 2 (FRESH RUN)")
    print("=================================================================")

    app = build_graph()

    for idx, item in enumerate(TEST_QUESTIONS, 2):
        q = item["question"]
        qid = item["id"]
        print(f"\n[{idx}/3] Đang chạy kiểm thử: {q}")
        print(f" -> Mục tiêu: {item['desc']}")

        t_start = time.time()
        state = app.invoke(
            {
                "question": q,
                "iteration": 1,
                "max_iterations": 2,
                "escalated": False,
            }
        )
        elapsed = round(time.time() - t_start, 2)

        report = state.get("report", "")
        papers = state.get("papers", [])
        claims = state.get("claims", [])
        status = state.get("critic_status", "PASS")
        tier = state.get("model_tier", "LOCAL")
        escalated = state.get("escalated", False)

        safe_name = f"{idx:02d}_{qid}.md"
        (OUTPUT_DIR / safe_name).write_text(report, encoding="utf-8")

        valid_arxiv_ids = {p.get("arxiv_id") for p in papers if p.get("arxiv_id")}
        cited_in_text = set(re.findall(r"(\d{4}\.\d{4,5})", report))
        hallucinated = cited_in_text - valid_arxiv_ids

        print(f"\n--- KẾT QUẢ CHO [{qid}] ---")
        print(f" -> Thời gian: {elapsed}s | Model Tier: [{tier}] | Escalated: {escalated}")
        print(f" -> Phán quyết Critic: [{status}]")
        print(f" -> Số papers thật thu thập: {len(papers)}")
        print(f" -> Số claims đã kiểm chứng: {len(claims)}")
        print(f" -> Các mã arXiv ID thu thập: {valid_arxiv_ids}")
        print(f" -> Các mã arXiv ID được trích dẫn: {cited_in_text}")

        if hallucinated:
            print(f" ❌ CẢNH BÁO: Phát hiện {len(hallucinated)} mã ID bịa: {hallucinated}")
        else:
            print(f" ✅ THÀNH CÔNG: 100% mã trích dẫn khớp chính xác với tài liệu thật!")

        print(f" -> Báo cáo đã lưu: {OUTPUT_DIR / safe_name}")
        print("-----------------------------------------------------------------")


if __name__ == "__main__":
    verify_pipeline()
