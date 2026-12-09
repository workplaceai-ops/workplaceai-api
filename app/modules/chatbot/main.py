"""Entry point for the chatbot (Phase 2): publish documents to the knowledge base and answer questions.

    final_structured.json --chunk--> chunks.json --embed (BGE-M3)--> Qdrant --retrieve--> Qwen3 answer
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Optional

from app.modules.document_processing.models.processing_models import JobStatus, utc_now
from app.modules.document_processing.services import file_service
from app.modules.document_processing.services.ollama_service import OllamaError, OllamaService

from .chat_service import ChatService
from .chunker import DocumentChunker
from .embedder import BgeM3Embedder, Embedder
from .models.chat_models import ChatError, IndexingError, IndexResult, chat_settings
from .retriever import Retriever
from .vector_store import QdrantStore

log = logging.getLogger(__name__)


@dataclass
class ChatRuntime:
    """Everything the chatbot needs, built once and shared. Tests replace it with fakes."""

    embedder: Embedder
    store: QdrantStore
    chunker: DocumentChunker
    service: ChatService
    ollama: Optional[OllamaService] = None


_runtime: Optional[ChatRuntime] = None
_lock = threading.Lock()


def get_runtime() -> ChatRuntime:
    global _runtime
    with _lock:
        if _runtime is None:
            ollama = OllamaService()
            embedder = BgeM3Embedder(ollama)
            store = QdrantStore()
            _runtime = ChatRuntime(
                embedder=embedder,
                store=store,
                chunker=DocumentChunker(),
                service=ChatService(Retriever(embedder, store), ollama),
                ollama=ollama,
            )
        return _runtime


def set_runtime(runtime: Optional[ChatRuntime]) -> None:
    global _runtime
    with _lock:
        _runtime = runtime


# ---------------------------------------------------------------- publish / unpublish
def _set_chat(doc_id: str, **fields) -> None:
    def mutate(status: JobStatus) -> None:
        for name, value in fields.items():
            setattr(status.chat, name, value)

    file_service.update_status(doc_id, mutate)


def begin_indexing(doc_id: str) -> None:
    """Validate and mark the document as indexing. Raises IndexingError (safe to show) if it cannot be published."""
    status = file_service.read_status(doc_id)
    if status.status in ("pending", "running"):
        raise IndexingError("The document is still being processed.")
    if status.chat.state == "indexing":
        raise IndexingError("The document is already being published.")
    if not file_service.artifact_exists(doc_id, "final"):
        raise IndexingError("There is no final structured JSON for this document yet.")
    _set_chat(doc_id, state="indexing", error=None)


def index_document(doc_id: str, runtime: Optional[ChatRuntime] = None) -> IndexResult:
    """Chunk the final JSON, embed the chunks and store them in Qdrant (replacing any earlier version)."""
    rt = runtime or get_runtime()
    try:
        final = file_service.read_artifact(doc_id, "final")
        chunks = rt.chunker.chunk(doc_id, final)
        if not chunks:
            raise IndexingError("The final JSON has no text to publish.")
        vectors = rt.embedder.embed_documents([c.embed_text for c in chunks])
        rt.store.replace_document(doc_id, chunks, vectors)
        file_service.write_artifact(
            doc_id,
            "chunks",
            {
                "doc_id": doc_id,
                "embedding_model": rt.embedder.model,
                "chunk_count": len(chunks),
                "created_at": utc_now(),
                "chunks": [c.payload() for c in chunks],
            },
        )
        _set_chat(
            doc_id,
            state="indexed",
            chunks=len(chunks),
            indexed_at=utc_now(),
            embedding_model=rt.embedder.model,
            error=None,
        )
        return IndexResult(doc_id=doc_id, chunks=len(chunks), embedding_model=rt.embedder.model)
    except (ChatError, OllamaError) as exc:
        message = str(exc)
    except Exception as exc:  # noqa: BLE001
        log.exception("indexing %s failed", doc_id)
        message = f"Unexpected error: {type(exc).__name__}: {exc}"
    try:  # do not leave half a document searchable
        rt.store.delete_document(doc_id)
    except ChatError:
        pass
    _set_chat(doc_id, state="failed", chunks=0, error=message[:500])
    return IndexResult(doc_id=doc_id, chunks=0, embedding_model=rt.embedder.model, warnings=[message])


def unindex_document(doc_id: str, runtime: Optional[ChatRuntime] = None) -> None:
    """Remove a document from the chatbot. Raises ChatError if Qdrant cannot be reached."""
    rt = runtime or get_runtime()
    rt.store.delete_document(doc_id)
    _set_chat(doc_id, state="none", chunks=0, indexed_at=None, embedding_model=None, error=None)


def published_documents() -> list[JobStatus]:
    return [s for s in file_service.list_documents() if s.chat.state == "indexed"]
