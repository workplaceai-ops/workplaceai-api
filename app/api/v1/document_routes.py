"""API endpoints for uploading, processing and managing documents."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import ValidationError

from app.modules.chatbot import main as chatbot
from app.modules.chatbot.models.chat_models import ChatError
from app.modules.document_processing import main as pipeline
from app.modules.document_processing.input_manager import InputError
from app.modules.document_processing.models.processing_models import UserInfo, settings
from app.modules.document_processing.services import file_service
from app.modules.document_processing.services.file_service import (
    ARTIFACT_PATHS,
    DocumentNotFound,
    InvalidDocumentId,
)

router = APIRouter(prefix="/documents", tags=["documents"])

MEDIA_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain",
    ".md": "text/markdown",
}


def _remove_from_chatbot(doc_id: str, status) -> None:
    """Reprocessing or deleting changes/removes the verified content, so it must leave the chatbot first.
    If Qdrant cannot be reached we stop, rather than leave stale answers behind."""
    if status.chat.state == "indexing":
        raise HTTPException(409, "This document is being published to the chatbot; wait for it to finish.")
    if status.chat.state != "none":
        try:
            chatbot.unindex_document(doc_id)
        except ChatError as exc:
            raise HTTPException(503, f"Could not remove the document from the chatbot first: {exc}")


def _status_or_404(doc_id: str):
    try:
        return file_service.read_status(doc_id)
    except (DocumentNotFound, InvalidDocumentId):
        raise HTTPException(404, "Document not found")


@router.post("", status_code=202)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    document_type: str = Form(...),
    title: Optional[str] = Form(None),
    description: Optional[str] = Form(None),
    notes: Optional[str] = Form(None),
):
    """Upload a document with its type and basic info, and start processing it."""
    try:
        info = UserInfo(
            document_type=document_type.strip(),
            title=(title or "").strip() or None,
            description=(description or "").strip() or None,
            notes=(notes or "").strip() or None,
        )
    except ValidationError as exc:
        raise HTTPException(422, "; ".join(f"{e['loc'][-1]}: {e['msg']}" for e in exc.errors()))

    # Read at most limit+1 bytes so an oversized upload cannot exhaust memory.
    limit = settings.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    try:
        doc_id = pipeline.submit_document(file.filename or "document", data, info)
    except InputError as exc:
        raise HTTPException(400, str(exc))

    background_tasks.add_task(pipeline.run_pipeline, doc_id)
    return file_service.read_status(doc_id).model_dump(mode="json")


@router.get("")
def list_documents():
    return [s.model_dump(mode="json") for s in file_service.list_documents()]


@router.get("/{doc_id}")
def get_document(doc_id: str):
    status = _status_or_404(doc_id)
    return {**status.model_dump(mode="json"), "artifacts": file_service.list_artifacts(doc_id)}


@router.get("/{doc_id}/artifacts/{artifact}")
def get_artifact(doc_id: str, artifact: str):
    _status_or_404(doc_id)
    if artifact not in ARTIFACT_PATHS:
        raise HTTPException(404, f"Unknown artifact '{artifact}'")
    try:
        return JSONResponse(file_service.read_artifact(doc_id, artifact))
    except FileNotFoundError:
        raise HTTPException(404, "This artifact has not been generated (yet)")


@router.get("/{doc_id}/original")
def download_original(doc_id: str):
    _status_or_404(doc_id)
    path = file_service.find_original(doc_id)
    if path is None:
        raise HTTPException(404, "Original file not found")
    return FileResponse(path, media_type=MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream"), filename=path.name)


@router.post("/{doc_id}/reprocess", status_code=202)
def reprocess_document(doc_id: str, background_tasks: BackgroundTasks):
    status = _status_or_404(doc_id)
    if status.status in ("pending", "running"):
        raise HTTPException(409, "This document is already being processed")
    _remove_from_chatbot(doc_id, status)
    pipeline.mark_for_rerun(doc_id)
    background_tasks.add_task(pipeline.run_pipeline, doc_id)
    return file_service.read_status(doc_id).model_dump(mode="json")


@router.delete("/{doc_id}", status_code=204)
def delete_document(doc_id: str):
    status = _status_or_404(doc_id)
    if status.status in ("pending", "running"):
        raise HTTPException(409, "Cannot delete a document while it is being processed")
    _remove_from_chatbot(doc_id, status)
    file_service.delete_document(doc_id)
