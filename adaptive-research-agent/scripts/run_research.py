import sys
import time
from pathlib import Path

# Thêm thư mục gốc vào sys.path để import src mượt mà
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.graph.workflow import build_graph

OUTPUT_PATH = PROJECT_ROOT / "research_report.md"


def main() -> None:
    # Trên Windows console mặc định là cp1252, không in được ký tự Unicode
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    question = "Compare LoRA, QLoRA and full fine-tuning for large language models"
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])

    print(f"\n=======================================================")
    print(f"[Run Phase 6 - Semantic Cache + Adaptive Routing + Escalation]")
    print(f"Question: {question}")
    print(f"=======================================================\n")

    start_time = time.time()

    app = build_graph()
    initial_state = {
        "question": question,
        "iteration": 1,
        "max_iterations": 2,
        "escalated": False,
    }

    final_state = app.invoke(initial_state)
    elapsed = time.time() - start_time

    report = final_state.get("report", "")
    OUTPUT_PATH.write_text(report, encoding="utf-8")

    cache_hit = final_state.get("cache_hit", False)
    final_tier = final_state.get("model_tier", "LOCAL")
    score = final_state.get("complexity_score", 0.0)
    status = final_state.get("critic_status", "N/A")
    total_iters = final_state.get("iteration", 1)
    escalated = final_state.get("escalated", False)

    print(f"\n=======================================================")
    print(f"[Done] Nghiên cứu hoàn tất trong {elapsed:.2f} giây!")
    if cache_hit:
        sim = final_state.get("cached_similarity", 1.0)
        orig_q = final_state.get("cached_question", "")
        print(f"-> Kết Quả: [🔥 SEMANTIC CACHE HIT]")
        print(f"-> Độ tương đồng Cosine: {sim:.4f}")
        print(f"-> Câu hỏi gốc được lưu: '{orig_q}'")
        print(f"-> Tiết kiệm: 100% Token LLM & ArXiv/PDF Fetching!")
    else:
        init_tier = "LOCAL" if score < 0.55 else "CLOUD"
        print(f"-> Kết Quả: [❄️ SEMANTIC CACHE MISS - Nghiên cứu mới hoàn tất]")
        print(f"-> Predictive Routing: [{init_tier}] (Score: {score:.3f})")
        print(f"-> Reactive Escalation: [{'CÓ - Leo thang lên CLOUD' if escalated else 'KHÔNG'}]")
        print(f"-> Model Tier Cuối Cùng: [{final_tier}]")
        print(f"-> Phán Quyết Critic: [{status}] (vòng #{total_iters})")
        print(f"-> Đã lưu kết quả vào Semantic Cache cho các lần tra cứu sau.")
    print(f"-> Báo Cáo Nghiên Cứu: {OUTPUT_PATH}")
    print(f"=======================================================\n")


if __name__ == "__main__":
    main()
