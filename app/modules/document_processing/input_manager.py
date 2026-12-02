"""Receives the original document, document type and user-provided basic information."""
from __future__ import annotations

import shutil
from pathlib import Path

from .models.processing_models import CombinedInput, UserInfo, settings
from .parsers.original_content_parser import extract_document
from .services import file_service


class InputError(ValueError):
    """The upload is not acceptable (bad type, empty, too large...)."""


def save_upload(filename: str, data: bytes, user_info: UserInfo) -> str:
    """Store an uploaded document and its user info; return the new document id.

    This is quick and synchronous so the API can answer immediately. Text extraction
    happens later, inside the pipeline's ``input_preparation`` step.
    """
    ext = Path(filename or "").suffix.lower()
    if ext not in settings.allowed_extensions:
        allowed = ", ".join(sorted(settings.allowed_extensions))
        raise InputError(f"Unsupported file type '{ext or 'none'}'. Allowed: {allowed}.")
    if not data:
        raise InputError("The uploaded file is empty.")
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise InputError(f"The file is larger than {settings.max_upload_mb} MB.")

    doc_id = file_service.create_document(Path(filename).stem)
    try:
        file_service.save_original(doc_id, ext, data)
        file_service.write_artifact(doc_id, "user_info", user_info.model_dump(mode="json"))
        file_service.init_status(doc_id, user_info, Path(filename).name)
    except Exception:
        shutil.rmtree(file_service.doc_dir(doc_id, must_exist=False), ignore_errors=True)
        raise
    return doc_id


def load_combined_input(doc_id: str) -> CombinedInput:
    """Original document + user info -> combined input (pipeline step 1)."""
    path = file_service.find_original(doc_id)
    if path is None:
        raise InputError("The original document file is missing from storage.")
    user_info = file_service.read_user_info(doc_id)
    extraction = extract_document(path)
    return CombinedInput(
        doc_id=doc_id,
        document_name=doc_id,
        file_path=path,
        file_type=path.suffix.lower().lstrip("."),
        user_info=user_info,
        extraction=extraction,
    )
