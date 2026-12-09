"""Chatbot endpoints: publish documents to the knowledge base and ask questions."""
from __future__ import annotations

import json
from typing import Iterator

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from fastapi.responses import StreamingResponse

from app.modules.chatbot import main as chatbot
from app.modules.chatbot.main import ChatRuntime
from app.modules.chatbot.models.chat_models import ChatError, ChatRequest, IndexingError
from app.modules.document_processing.services import file_service
from app.modules.document_processing.services.file_service import DocumentNotFound, InvalidDocumentId

router = APIRouter(tags=["chatbot"])


def get_runtime() -> ChatRuntime:
    """Dependency (the tests replace it with fakes)."""
    return chatbot.get_runtime()


def _status_or_404(doc_id: str):
    try:
        return file_service.read_status(doc_id)
    except (DocumentNotFound, InvalidDocumentId):
        raise HTTPException(404, "Document not found")


# ------------------------------------------------------------ publish / unpublish
@router.post("/documents/{doc_id}/index", status_code=202)
def publish_document(doc_id: str, background_tasks: BackgroundTasks, rt: ChatRuntime = Depends(get_runtime)):
    """Publish a document's final JSON to the chatbot (chunk, embed with BGE-M3, store in Qdrant)."""
    _status_or_404(doc_id)
    try:
        chatbot.begin_indexing(doc_id)
    except IndexingError as exc:
        raise HTTPException(409, str(exc))
    background_tasks.add_task(chatbot.index_document, doc_id, rt)
    return file_service.read_status(doc_id).model_dump(mode="json")


@router.delete("/documents/{doc_id}/index", status_code=204)
def unpublish_document(doc_id: str, rt: ChatRuntime = Depends(get_runtime)):
    status = _status_or_404(doc_id)
    if status.chat.state == "indexing":
        raise HTTPException(409, "The document is being published; wait for it to finish.")
    try:
        chatbot.unindex_document(doc_id, rt)
    except ChatError as exc:
        raise HTTPException(503, str(exc))


# ----------------------------------------------------------------------------- chat
@router.get("/chat/documents")
def chat_documents():
    """The documents the chatbot can currently answer from."""
    return [
        {
            "doc_id": s.doc_id,
            "title": s.title or s.original_filename,
            "document_type": s.document_type,
            "chunks": s.chat.chunks,
            "indexed_at": s.chat.indexed_at,
        }
        for s in chatbot.published_documents()
    ]


@router.post("/chat")
def chat(request: ChatRequest, rt: ChatRuntime = Depends(get_runtime)):
    """Answer a question. Streams newline-delimited JSON events: sources, token..., done (or error)."""

    def events() -> Iterator[str]:
        for event in rt.service.stream_answer(request):
            yield json.dumps(event, ensure_ascii=False) + "\n"

    return StreamingResponse(
        events(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},  # no proxy buffering: tokens arrive live
    )
