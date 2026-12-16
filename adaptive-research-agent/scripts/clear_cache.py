"""
Script tiện ích xóa toàn bộ Semantic Cache trong hệ thống:
1. Nếu Web Server (Uvicorn) đang chạy: Gọi API DELETE http://localhost:8000/api/cache để xóa an toàn (tránh xung đột file lock).
2. Nếu Web Server đang tắt: Mở trực tiếp Qdrant Local storage và xóa sạch collection.
"""

import sys
from pathlib import Path
import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main():
    print("=" * 60)
    print("  Đang tiến hành dọn sạch Semantic Research Cache...")
    print("=" * 60)

    # Cách 1: Thử gọi API nếu server đang chạy
    try:
        res = httpx.delete("http://127.0.0.1:8000/api/cache", timeout=5.0)
        if res.status_code == 200:
            print("[SUCCESS] Đã xóa toàn bộ Semantic Cache thông qua Web Server (Port 8000)!")
            print(f"Chi tiết: {res.json().get('message', 'OK')}")
            return
    except Exception:
        # Server không bật hoặc không phản hồi -> Chuyển sang Cách 2
        pass

    # Cách 2: Mở trực tiếp Qdrant client nếu server tắt
    try:
        from src.cache.semantic_cache import clear_semantic_cache
        clear_semantic_cache()
        print("[SUCCESS] Đã xóa toàn bộ Semantic Cache trực tiếp trong Qdrant Local Storage!")
    except Exception as e:
        print(f"[ERROR] Không thể xóa cache trực tiếp: {e}")
        print("Mẹo: Nếu Web server đang chạy, hãy bấm nút 'Clear All Cache' trên giao diện Web hoặc bấm 'Bypass Cache'.")


if __name__ == "__main__":
    main()
