import sys
from pathlib import Path

# Đảm bảo PROJECT_ROOT luôn có trong sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from apps.api.routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("\n=======================================================")
    print("🚀 Local-First Adaptive Research Agent API Server Starting")
    print(f"📁 Workspace Root: {PROJECT_ROOT}")
    print("🌐 Endpoints: /health | /api/research | /api/research/stream | /api/cache")
    print("=======================================================\n")
    yield
    print("\n🛑 Local-First Adaptive Research Agent API Server Stopped.")


app = FastAPI(
    title="Local-First Adaptive Multi-Agent Research System API",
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

# Gắn router
app.include_router(router)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("apps.api.main:app", host="127.0.0.1", port=8000, reload=False)

