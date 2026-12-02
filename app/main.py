"""FastAPI application entry point: initialises the backend and registers API routes."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1 import document_routes
from app.modules.document_processing import main as pipeline
from app.modules.document_processing.models.processing_models import settings
from app.modules.document_processing.services.file_service import root_dir
from app.modules.document_processing.services.ollama_service import OllamaService, OllamaUnavailableError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("workmind")


@asynccontextmanager
async def lifespan(_: FastAPI):
    root_dir().mkdir(parents=True, exist_ok=True)
    recovered = pipeline.recover_interrupted_jobs()
    if recovered:
        log.warning("Marked %d interrupted job(s) as failed", recovered)
    yield


app = FastAPI(title="WorkMind API", version="1.0.0", description="Step 1: document processing", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(document_routes.router, prefix="/api/v1")


@app.get("/api/health", tags=["health"])
def health():
    """Reports whether Ollama is reachable and whether the configured models are pulled."""
    wanted = {
        "qwen_1_content_audit": settings.qwen1_model,
        "qwen_2_structure_audit": settings.qwen2_model,
        "qwen_3_reconciliation": settings.qwen3_model,
    }
    client = OllamaService()
    try:
        installed = set(client.list_models())
        models = {
            role: {"model": m, "installed": m in installed or f"{m}:latest" in installed}
            for role, m in wanted.items()
        }
        return {"api": "ok", "ollama": {"available": True, "url": settings.ollama_base_url, "models": models}}
    except OllamaUnavailableError:
        return {
            "api": "ok",
            "ollama": {
                "available": False,
                "url": settings.ollama_base_url,
                "models": {role: {"model": m, "installed": False} for role, m in wanted.items()},
            },
        }
    finally:
        client.close()
