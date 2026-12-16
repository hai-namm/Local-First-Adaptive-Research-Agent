    13222=import json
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

    print("=== Testing FastAPI Endpoints ===")

    # 1. Test /health
    print("\n[1/3] Test Endpoint: GET /health")
    res = client.get("/health")
    print(f" -> Status Code: {res.status_code}")
    print(f" -> Response: {json.dumps(res.json(), indent=2, ensure_ascii=False)}")
    assert res.status_code == 200
    assert res.json().get("status") == "healthy"

    # 2. Test /api/cache
    print("\n[2/3] Test Endpoint: GET /api/cache")
    res = client.get("/api/cache")
    print(f" -> Status Code: {res.status_code}")
    data = res.json()
    print(f" -> Cached items count: {data.get('total_cached')}")
    assert res.status_code == 200
    assert "items" in data

    # 3. Test GET / (Web Dashboard)
    print("\n[3/3] Test Endpoint: GET / (Dashboard UI)")
    res = client.get("/")
    print(f" -> Status Code: {res.status_code}")
    print(f" -> HTML Length: {len(res.text)} bytes")
    assert res.status_code == 200
    assert "<title>Local-First Adaptive Multi-Agent Research Engine</title>" in res.text

    print("\n[Test API] All endpoints tested successfully.\n")


if __name__ == "__main__":
    test_api_endpoints()
