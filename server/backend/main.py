from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pathlib import Path

from api.upload import router as upload_router

app = FastAPI(
    title="ML Processing API",
    description="Multi-file upload and ML inference pipeline",
    version="1.0.0"
)

app.include_router(
    upload_router,
    prefix="/api",
    tags=["Processing"]
)

@app.get("/api/health")
async def health():
    return {"status": "healthy"}


frontend_dir = Path(__file__).resolve().parents[1] / "frontend"
static_dir = frontend_dir / "dist"

app.mount(
    "/",
    StaticFiles(
        directory=static_dir if static_dir.is_dir() else frontend_dir,
        html=True,
    ),
    name="frontend",
)
