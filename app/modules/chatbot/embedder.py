"""BGE-M3 embeddings through Ollama (`ollama pull bge-m3`)."""
from __future__ import annotations

from typing import Protocol

from app.modules.document_processing.services.ollama_service import OllamaService

from .models.chat_models import chat_settings


class Embedder(Protocol):
    model: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class BgeM3Embedder:
    """Dense multilingual embeddings (1024 dimensions). BGE-M3 needs no query prefix."""

    def __init__(self, ollama: OllamaService, model: str | None = None, batch_size: int | None = None) -> None:
        self.ollama = ollama
        self.model = model or chat_settings.embedding_model
        self.batch_size = max(1, batch_size or chat_settings.embed_batch_size)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            vectors.extend(self.ollama.embed(self.model, texts[start : start + self.batch_size]))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.ollama.embed(self.model, [text])[0]
