import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.graph.workflow import build_graph

OUTPUT_PATH = PROJECT_ROOT / "research_report.md"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    bypass_cache = "--no-cache" in sys.argv or "--bypass-cache" in sys.argv
    clean_args = [a for a in sys.argv[1:] if a not in ("--no-cache", "--bypass-cache")]

    question = "Compare LoRA, QLoRA and full fine-tuning for large language models"
    if clean_args:
        question = " ".join(clean_args)

    print(f"[Research Engine] Starting research for query: '{question}' (bypass_cache={bypass_cache})")

    start_time = time.time()
    app = build_graph()
    initial_state = {
        "question": question,
        "iteration": 1,
        "max_iterations": 2,
        "escalated": False,
        "bypass_cache": bypass_cache,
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

    print(f"\n[Summary] Research completed in {elapsed:.2f}s")
    if cache_hit:
        sim = final_state.get("cached_similarity", 1.0)
        orig_q = final_state.get("cached_question", "")
        print(f"Status: Cache HIT (Cosine similarity: {sim:.4f})")
        print(f"Original query: '{orig_q}'")
    else:
        init_tier = "LOCAL" if score < 0.55 else "CLOUD"
        print(f"Status: Cache MISS (New research completed)")
        print(f"Initial routing: [{init_tier}] (Complexity score: {score:.3f})")
        print(f"Reactive escalation: {'Yes (escalated to Cloud)' if escalated else 'No'}")
        print(f"Final tier: [{final_tier}]")
        print(f"Critic audit verdict: [{status}] (total iterations: {total_iters})")
    print(f"Report saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
