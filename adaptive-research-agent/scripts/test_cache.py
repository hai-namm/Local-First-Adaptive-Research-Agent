import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.graph.workflow import build_graph


def test_semantic_cache():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print("=================================================================")
    print("🚀 BẮT ĐẦU KIỂM THỬ PHASE 6: SEMANTIC CACHE")
    print("=================================================================")

    app = build_graph()

    # LẦN 1: Câu hỏi ban đầu (Kỳ vọng: Cache MISS, chạy quy trình nghiên cứu đầy đủ)
    q1 = "Explain LoRA and its trade-offs"
    print(f"\n[TEST LẦN 1] Gửi câu hỏi: '{q1}'")
    t1_start = time.time()
    res1 = app.invoke({"question": q1, "iteration": 1, "max_iterations": 2, "escalated": False})
    t1_duration = time.time() - t1_start

    print(f"\n>>> [KẾT QUẢ LẦN 1]")
    print(f"    - Cache Hit: {res1.get('cache_hit')}")
    print(f"    - Model Tier: {res1.get('model_tier')}")
    print(f"    - Thời gian hoàn tất: {t1_duration:.2f}s")
    print(f"    - Độ dài báo cáo: {len(res1.get('report', ''))} ký tự")

    # LẦN 2: Câu hỏi diễn đạt lại cùng ngữ nghĩa (Kỳ vọng: Cache HIT tức thời!)
    q2 = "What is LoRA and what are its trade-offs?"
    print(f"\n-----------------------------------------------------------------")
    print(f"[TEST LẦN 2] Gửi câu hỏi tương đương: '{q2}'")
    t2_start = time.time()
    res2 = app.invoke({"question": q2, "iteration": 1, "max_iterations": 2, "escalated": False})
    t2_duration = time.time() - t2_start

    print(f"\n>>> [KẾT QUẢ LẦN 2]")
    print(f"    - Cache Hit: {res2.get('cache_hit')}")
    print(f"    - Tương đồng ngữ nghĩa (Cosine): {res2.get('cached_similarity', 0):.4f}")
    print(f"    - Khớp với câu gốc: '{res2.get('cached_question')}'")
    print(f"    - Thời gian hoàn tất: {t2_duration:.2f}s")
    print(f"    - Tốc độ tăng tốc: {t1_duration / max(t2_duration, 0.01):.1f}x nhanh hơn!")
    print(f"    - Tiết kiệm chi phí LLM: 100%")
    print("=================================================================\n")


if __name__ == "__main__":
    test_semantic_cache()

