"""Creates, saves, reads, updates and retrieves document-processing files.

Layout (matches the agreed storage structure):

    storage/document_processing/<doc_id>/
        input/            <doc_id>_original.<ext>, <doc_id>_user_info.json
        parser_outputs/   <doc_id>_parser_{1,2,3}.json
        original_content/ <doc_id>_original_content.json
        audits/           <doc_id>_structure_audit.json, <doc_id>_content_audit.json
        comparison/       <doc_id>_discrepancy_report.json
        final/            <doc_id>_final_structured.json
        chunks/           <doc_id>_chunks.json        (Phase 2, created when published to the chatbot)
        status.json       (job/step tracking used by the API and the UI)
"""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

from ..models.processing_models import JobStatus, UserInfo, new_steps, settings, utc_now

ARTIFACT_PATHS: dict[str, tuple[str, str]] = {
    "user_info": ("input", "user_info.json"),
    "parser_1": ("parser_outputs", "parser_1.json"),
    "parser_2": ("parser_outputs", "parser_2.json"),
    "parser_3": ("parser_outputs", "parser_3.json"),
    "original_content": ("original_content", "original_content.json"),
    "structure_audit": ("audits", "structure_audit.json"),
    "content_audit": ("audits", "content_audit.json"),
    "discrepancy_report": ("comparison", "discrepancy_report.json"),
    "final": ("final", "final_structured.json"),
    "chunks": ("chunks", "chunks.json"),  # Phase 2: chatbot chunks built from the final JSON
}
SUBDIRS = ("input", "parser_outputs", "original_content", "audits", "comparison", "final", "chunks")
# Artifacts that are re-created on every run (everything except the user's inputs).
OUTPUT_ARTIFACTS = [k for k in ARTIFACT_PATHS if k != "user_info"]

_DOC_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,99}$")
_status_lock = threading.RLock()


class DocumentNotFound(LookupError):
    pass


class InvalidDocumentId(ValueError):
    pass


def root_dir() -> Path:
    return settings.storage_dir / "document_processing"


# ----------------------------------------------------------------------- ids/paths
def valid_doc_id(doc_id: str) -> bool:
    return bool(_DOC_ID_RE.match(doc_id or ""))


def doc_dir(doc_id: str, must_exist: bool = True) -> Path:
    if not valid_doc_id(doc_id):
        raise InvalidDocumentId(f"Invalid document id: {doc_id!r}")
    path = root_dir() / doc_id
    if must_exist and not path.is_dir():
        raise DocumentNotFound(doc_id)
    return path


def sanitize_name(name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_\-]+", "_", name).strip("_-")
    return clean[:80] or "document"


def create_document(preferred_name: str) -> str:
    """Create the folder tree for a new document and return its unique id."""
    base = sanitize_name(preferred_name)
    root_dir().mkdir(parents=True, exist_ok=True)
    candidate, n = base, 1
    while True:
        try:
            (root_dir() / candidate).mkdir()  # atomic: fails if it already exists
            break
        except FileExistsError:
            n += 1
            candidate = f"{base}_{n}"
    for sub in SUBDIRS:
        (root_dir() / candidate / sub).mkdir()
    return candidate


def artifact_path(doc_id: str, key: str) -> Path:
    if key not in ARTIFACT_PATHS:
        raise KeyError(key)
    sub, suffix = ARTIFACT_PATHS[key]
    return doc_dir(doc_id) / sub / f"{doc_id}_{suffix}"


# --------------------------------------------------------------------------- json
def write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def read_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def write_artifact(doc_id: str, key: str, data: Any) -> Path:
    path = artifact_path(doc_id, key)
    write_json_atomic(path, data)
    return path


def read_artifact(doc_id: str, key: str) -> Any:
    path = artifact_path(doc_id, key)
    if not path.is_file():
        raise FileNotFoundError(key)
    return read_json(path)


def artifact_exists(doc_id: str, key: str) -> bool:
    return artifact_path(doc_id, key).is_file()


def list_artifacts(doc_id: str) -> dict[str, bool]:
    return {key: artifact_exists(doc_id, key) for key in ARTIFACT_PATHS}


# ------------------------------------------------------------------ original file
def save_original(doc_id: str, extension: str, data: bytes) -> Path:
    path = doc_dir(doc_id) / "input" / f"{doc_id}_original{extension.lower()}"
    path.write_bytes(data)
    return path


def find_original(doc_id: str) -> Optional[Path]:
    matches = sorted((doc_dir(doc_id) / "input").glob(f"{doc_id}_original.*"))
    return matches[0] if matches else None


def read_user_info(doc_id: str) -> UserInfo:
    return UserInfo.model_validate(read_artifact(doc_id, "user_info"))


def clear_outputs(doc_id: str) -> None:
    """Remove every generated artifact, keeping the original and user info."""
    for key in OUTPUT_ARTIFACTS:
        path = artifact_path(doc_id, key)
        if path.is_file():
            path.unlink()


def delete_document(doc_id: str) -> None:
    shutil.rmtree(doc_dir(doc_id))


# ----------------------------------------------------------------------- status
def _status_path(doc_id: str) -> Path:
    return doc_dir(doc_id) / "status.json"


def read_status(doc_id: str) -> JobStatus:
    with _status_lock:
        path = _status_path(doc_id)
        if not path.is_file():
            raise DocumentNotFound(doc_id)
        return JobStatus.model_validate(read_json(path))


def write_status(status: JobStatus) -> None:
    with _status_lock:
        status.updated_at = utc_now()
        write_json_atomic(_status_path(status.doc_id), status.model_dump(mode="json"))


def init_status(doc_id: str, user_info: UserInfo, original_filename: str) -> JobStatus:
    status = JobStatus(
        doc_id=doc_id,
        document_type=user_info.document_type,
        title=user_info.title,
        original_filename=original_filename,
        steps=new_steps(),
    )
    write_status(status)
    return status


def update_status(doc_id: str, mutator: Callable[[JobStatus], None]) -> JobStatus:
    """Read-modify-write the status file under a lock (safe across pipeline threads)."""
    with _status_lock:
        status = read_status(doc_id)
        mutator(status)
        write_status(status)
        return status


def reset_status(doc_id: str) -> JobStatus:
    def _reset(s: JobStatus) -> None:
        s.status = "pending"
        s.steps = new_steps()
        s.warnings = []
        s.error = None

    return update_status(doc_id, _reset)


def list_documents() -> list[JobStatus]:
    root = root_dir()
    if not root.is_dir():
        return []
    out: list[JobStatus] = []
    for child in root.iterdir():
        if child.is_dir() and valid_doc_id(child.name):
            try:
                out.append(read_status(child.name))
            except Exception:  # unreadable/partial folder: skip it
                continue
    return sorted(out, key=lambda s: s.created_at, reverse=True)
