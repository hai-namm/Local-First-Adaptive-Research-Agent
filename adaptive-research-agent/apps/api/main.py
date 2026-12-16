import sys
from pathlib import Path

# Đảm bảo PROJECT_ROOT luôn có trong sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from apps.api.routes import router

WEB_DIR = PROJECT_ROOT / "apps" / "web"


@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"[Server] Adaptive Research Agent server starting...")
    print(f"[Server] Web Dashboard: http://127.0.0.1:8000")
    print(f"[Server] API Docs:      http://127.0.0.1:8000/docs")
    yield
    print(f"[Server] Adaptive Research Agent server stopped.")


app = FastAPI(
    title="Local-First Adaptive Multi-Agent Research System",
    version="1.0.0",
    description="Production-ready FastAPI service powering an autonomous, local-first research assistant with adaptive routing, reactive escalation, and semantic caching.",
    lifespan=lifespan,
)

# Cấu hình CORS để phục vụ Web UI / Dashboard
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Gắn static files nếu cần
if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/", response_class=FileResponse)
def serve_dashboard():
    """Phục vụ trực tiếp giao diện Web Dashboard tại trang chủ http://127.0.0.1:8000/"""
    index_path = WEB_DIR / "index.html"
    return FileResponse(index_path)


# Gắn router API
app.include_router(router)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("apps.api.main:app", host="127.0.0.1", port=8000, reload=False)
