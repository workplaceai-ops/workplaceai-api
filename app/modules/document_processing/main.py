"""Entry point for the document-processing pipeline.

Used by the API (``start`` / ``run_pipeline``) and runnable from the command line:

    python -m app.modules.document_processing.main path/to/file.pdf --type "Employee Handbook"
"""
from __future__ import annotations

import argparse
import logging
import threading
from pathlib import Path
from typing import Optional

from .input_manager import save_upload
from .models.processing_models import JobStatus, UserInfo, settings
from .pipeline_controller import PipelineController
from .services import file_service
from .services.ollama_service import OllamaService

log = logging.getLogger(__name__)

# Local models are heavy: by default only one document is processed at a time.
_slots = threading.BoundedSemaphore(max(1, settings.max_concurrent_jobs))


def submit_document(filename: str, data: bytes, user_info: UserInfo) -> str:
    """Store the upload and return its document id (the pipeline is started separately)."""
    return save_upload(filename, data, user_info)


def run_pipeline(doc_id: str, ollama: Optional[OllamaService] = None) -> JobStatus:
    """Run the whole pipeline for one stored document (blocking)."""
    with _slots:
        return PipelineController(doc_id, ollama).run()


def mark_for_rerun(doc_id: str) -> None:
    """Reset a document so the UI shows it as queued before the pipeline picks it up."""
    file_service.clear_outputs(doc_id)
    file_service.reset_status(doc_id)


def recover_interrupted_jobs() -> int:
    """After a server restart, jobs left pending/running can never finish: mark them failed."""
    count = 0
    for status in file_service.list_documents():
        if status.chat.state == "indexing":

            def stop_indexing(s: JobStatus) -> None:
                s.chat.state = "failed"
                s.chat.error = "Interrupted by a server restart. Publish it again."

            file_service.update_status(status.doc_id, stop_indexing)
            count += 1
        if status.status in ("pending", "running"):

            def mutate(s: JobStatus) -> None:
                s.status = "failed"
                s.error = "Interrupted by a server restart. Use Reprocess to run it again."
                for step in s.steps:
                    if step.status in ("pending", "running"):
                        step.status = "skipped" if step.status == "pending" else "failed"

            file_service.update_status(status.doc_id, mutate)
            count += 1
    return count


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Run the WorkMind document-processing pipeline.")
    parser.add_argument("file", type=Path)
    parser.add_argument("--type", required=True, dest="document_type", help="e.g. 'Employee Handbook'")
    parser.add_argument("--title")
    parser.add_argument("--description")
    parser.add_argument("--notes")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    info = UserInfo(
        document_type=args.document_type, title=args.title, description=args.description, notes=args.notes
    )
    doc_id = submit_document(args.file.name, args.file.read_bytes(), info)
    status = run_pipeline(doc_id)
    print(f"{doc_id}: {status.status}")
    for step in status.steps:
        print(f"  {step.label:<26} {step.status}{' (fallback)' if step.fallback_used else ''}")
    if status.error:
        print("Error:", status.error)
    if file_service.artifact_exists(doc_id, "final"):
        print("Final:", file_service.artifact_path(doc_id, "final"))


if __name__ == "__main__":
    _cli()
