from contextlib import asynccontextmanager
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from apps.api.routes import router

WEB_DIR = PROJECT_ROOT / "apps" / "web"


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[Server] Adaptive Research Agent starting on http://127.0.0.1:8000")
    yield
    print("[Server] Adaptive Research Agent stopped.")


app = FastAPI(
    title="Local-First Adaptive Multi-Agent Research System",
    version="1.0.0",
    description="FastAPI service for local-first multi-agent arXiv research with adaptive routing, sentence-level verification, and semantic caching.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/", response_class=FileResponse)
def serve_dashboard():
    return FileResponse(WEB_DIR / "index.html")


app.include_router(router)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("apps.api.main:app", host="127.0.0.1", port=8000, reload=False)
