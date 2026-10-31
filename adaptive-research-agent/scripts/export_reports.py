import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cache.semantic_cache import CACHE_COLLECTION_NAME
from src.retrieval.qdrant import get_qdrant_client

REPORTS_DIR = PROJECT_ROOT / "evaluation" / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def export_all_cached_reports():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    client = get_qdrant_client(persistent=True)

    points, _ = client.scroll(
        collection_name=CACHE_COLLECTION_NAME,
        limit=100,
        with_payload=True,
        with_vectors=False,
    )

    print(f"Tìm thấy {len(points)} báo cáo đã lưu trong Semantic Cache:")

    for idx, point in enumerate(points, 1):
        payload = point.payload or {}
        question = payload.get("question", f"report_{idx}")
        report = payload.get("report", "")
        model_tier = payload.get("model_tier", "LOCAL")
        created_at = payload.get("created_at", "")
        claims = payload.get("claims", [])
        sources = payload.get("sources", [])

        # Tạo tên file an toàn
        safe_name = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in question[:50]).strip("_")
        file_path = REPORTS_DIR / f"{idx:02d}_{safe_name}.md"

        content = [
            f"# 📄 Báo Cáo Nghiên Cứu: {question}",
            f"- **Model Tier**: `{model_tier}`",
            f"- **Thời Gian Tạo**: `{created_at}`",
            f"- **Số Lượng Luận Điểm Đã Kiểm Chứng (Claims)**: `{len(claims)}`",
            f"- **Số Tài Liệu Nguồn arXiv**: `{len(sources)}`",
            "",
            "---",
            "",
            report,
        ]

        file_path.write_text("\n".join(content), encoding="utf-8")
        print(f"  [{idx}] Đã xuất: {file_path.name} ({len(report)} ký tự)")

    print(f"\n-> Toàn bộ {len(points)} báo cáo đã được lưu tại: {REPORTS_DIR}")


if __name__ == "__main__":
    export_all_cached_reports()

