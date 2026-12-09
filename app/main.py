"""FastAPI application entry point: initialises the backend and registers API routes."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1 import chat_routes, document_routes
from app.modules.chatbot import main as chatbot
from app.modules.chatbot.models.chat_models import chat_settings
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
    chatbot.set_runtime(None)  # release the embedded Qdrant lock on shutdown


app = FastAPI(
    title="WorkMind API",
    version="2.0.0",
    description="Step 1: document processing. Step 2: employee chatbot (BGE-M3 + Qdrant + Qwen3)",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(document_routes.router, prefix="/api/v1")
app.include_router(chat_routes.router, prefix="/api/v1")


def _is_installed(name: str, installed: set[str]) -> bool:
    return name in installed or f"{name}:latest" in installed


def _chat_health(installed: set[str], ollama_up: bool) -> dict[str, Any]:
    """Phase 2 readiness: are BGE-M3 and Qwen3 pulled, and is Qdrant reachable?"""
    info: dict[str, Any] = {
        "embedding_model": {"model": chat_settings.embedding_model, "installed": _is_installed(chat_settings.embedding_model, installed)},
        "chat_model": {"model": chat_settings.chat_model, "installed": _is_installed(chat_settings.chat_model, installed)},
        "qdrant": {
            "mode": "server" if chat_settings.qdrant_url else "embedded",
            "location": chat_settings.qdrant_url or chat_settings.qdrant_path,
            "available": False,
            "chunks": 0,
        },
        "published_documents": 0,
        "in_sync": True,
    }
    published = chatbot.published_documents()
    info["published_documents"] = len(published)
    try:
        store = chatbot.get_runtime().store
        if store.ping():
            info["qdrant"]["available"] = True
            info["qdrant"]["chunks"] = store.count()
            # documents marked "published" must have all their chunks in Qdrant
            info["in_sync"] = info["qdrant"]["chunks"] == sum(d.chat.chunks for d in published)
    except Exception as exc:  # noqa: BLE001 - health must never raise
        info["qdrant"]["error"] = str(exc)[:200]
    if published and not info["qdrant"]["available"]:
        info["in_sync"] = False
    if not ollama_up:
        info["embedding_model"]["installed"] = info["chat_model"]["installed"] = False
    return info


@app.get("/api/health", tags=["health"])
def health():
    """Reports whether Ollama is reachable, whether the configured models are pulled, and Phase 2 readiness."""
    wanted = {
        "qwen_1_content_audit": settings.qwen1_model,
        "qwen_2_structure_audit": settings.qwen2_model,
        "qwen_3_reconciliation": settings.qwen3_model,
    }
    client = OllamaService()
    try:
        installed = set(client.list_models())
        up = True
    except OllamaUnavailableError:
        installed, up = set(), False
    finally:
        client.close()
    models = {role: {"model": m, "installed": up and _is_installed(m, installed)} for role, m in wanted.items()}
    return {
        "api": "ok",
        "ollama": {"available": up, "url": settings.ollama_base_url, "models": models},
        "chat": _chat_health(installed, up),
    }
