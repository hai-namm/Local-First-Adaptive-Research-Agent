import json
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient
from apps.api.main import app


def test_api_endpoints():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    client = TestClient(app)

    print("=================================================================")
    print("🚀 BẮT ĐẦU KIỂM THỬ PHASE 8: FASTAPI & OBSERVABILITY")
    print("=================================================================")

    # 1. Test /health
    print("\n[1/4] Test Endpoint: GET /health")
    res = client.get("/health")
    print(f" -> Status Code: {res.status_code}")
    print(f" -> Response: {json.dumps(res.json(), indent=2, ensure_ascii=False)}")
    assert res.status_code == 200

    # 2. Test /api/cache
    print("\n[2/4] Test Endpoint: GET /api/cache")
    res = client.get("/api/cache")
    print(f" -> Status Code: {res.status_code}")
    data = res.json()
    print(f" -> Tổng số bài trong cache: {data.get('total_cached')}")
    assert res.status_code == 200

    # 3. Test POST /api/research (Với câu hỏi Cache Hit để kiểm tra tốc độ tức thì qua API)
    print("\n[3/4] Test Endpoint: POST /api/research (Test Cache Hit qua REST)")
    q = "What is LoRA and what are its trade-offs?"
    t_start = time.time()
    res = client.post("/api/research", json={"question": q, "max_iterations": 2})
    elapsed = time.time() - t_start
    print(f" -> Status Code: {res.status_code}")
    research_data = res.json()
    print(f" -> Cache Hit: {research_data.get('cache_hit')}")
    print(f" -> Model Tier: {research_data.get('model_tier')}")
    print(f" -> Thời gian phản hồi API: {elapsed:.2f}s")
    print(f" -> Độ dài báo cáo trả về: {len(research_data.get('report', ''))} ký tự")
    assert res.status_code == 200
    assert research_data.get("cache_hit") is True

    # 4. Test GET /api/research/stream (Server-Sent Events)
    print("\n[4/4] Test Endpoint: GET /api/research/stream (Server-Sent Events - SSE)")
    with client.stream("GET", f"/api/research/stream?question={q}") as stream_res:
        print(f" -> Status Code: {stream_res.status_code}")
        assert stream_res.status_code == 200
        event_count = 0
        for line in stream_res.iter_lines():
            if line:
                decoded = line.strip()
                if decoded.startswith("event:") or decoded.startswith("data:"):
                    print(f"    {decoded[:100]}...")
                    event_count += 1
                if event_count >= 6:
                    break

    print("\n=================================================================")
    print("🎯 TOÀN BỘ ENDPOINT CỦA PHASE 8 HOẠT ĐỘNG HOÀN HẢO 100%!")
    print("=================================================================\n")


if __name__ == "__main__":
    test_api_endpoints()

