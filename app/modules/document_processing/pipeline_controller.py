"""Controls processing order, dependencies, fail-safe handling, retries and step execution.

    input -> [Docling | Marker | PyMuPDF | original_content]       (parallel)
          -> [structure_audit | content_audit]                      (parallel)
          -> discrepancy_comparison -> final_reconciliation

Fail-safe rules
  * input_preparation, original_content, or ALL parsers failing aborts the run.
  * A parser that does not support the file type (e.g. PyMuPDF on a DOCX) is skipped without retries.
  * One or two parsers failing only produces a warning; the rest carry on.
  * A failed audit is replaced by an empty audit (with the error) so later steps still run.
  * The reconciler falls back to the best parser if the model cannot produce a valid result.
"""
from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Optional

from .auditing import content_auditor, structure_auditor
from .comparison.discrepancy_comparator import compare
from .input_manager import load_combined_input
from .models.processing_models import (
    CombinedInput,
    JobStatus,
    ParserUnsupportedError,
    StepStatus,
    settings,
    utc_now,
)
from .parsers import BaseParser
from .parsers.original_content_parser import OriginalContentParser
from .parsers.parser_1 import DoclingParser
from .parsers.parser_2 import MarkerParser
from .parsers.parser_3 import PyMuPDFParser
from .reconciliation import final_reconciler
from .services import file_service
from .services.json_validator import validate_artifact
from .services.ollama_service import OllamaService, OllamaUnavailableError

log = logging.getLogger(__name__)

# Docling and Marker load large ML models: run heavy parsers one at a time to keep memory in check.
_HEAVY_PARSER_LOCK = threading.Lock()

PARSERS: dict[str, BaseParser] = {p.key: p for p in (DoclingParser(), MarkerParser(), PyMuPDFParser())}
AUDITORS = {"structure_audit": structure_auditor, "content_audit": content_auditor}
STEP_KEYS = [
    "input_preparation",
    "parser_1",
    "parser_2",
    "parser_3",
    "original_content",
    "structure_audit",
    "content_audit",
    "discrepancy_comparison",
    "final_reconciliation",
]


class PipelineController:
    def __init__(self, doc_id: str, ollama: Optional[OllamaService] = None) -> None:
        self.doc_id = doc_id
        self._owns_ollama = ollama is None
        self.ollama = ollama or OllamaService()
        self.parsed: dict[str, dict] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ public
    def run(self) -> JobStatus:
        try:
            return self._run()
        except Exception as exc:  # noqa: BLE001 - last line of defence: never leave a job "running"
            log.exception("Pipeline crashed for %s", self.doc_id)
            return self._finish("failed", error=f"Unexpected error: {type(exc).__name__}: {exc}")
        finally:
            if self._owns_ollama:
                self.ollama.close()

    # ---------------------------------------------------------------- pipeline
    def _run(self) -> JobStatus:
        fs = file_service
        fs.clear_outputs(self.doc_id)
        fs.reset_status(self.doc_id)
        fs.update_status(self.doc_id, lambda s: setattr(s, "status", "running"))

        if not self.ollama.is_available():
            self._warn(
                f"Ollama is not reachable at {settings.ollama_base_url}. The parsers still run, but the "
                "audits will be unavailable and the final file will be a fallback (best parser, unchanged)."
            )

        # 1. Input preparation
        ok, combined = self._step("input_preparation", lambda: load_combined_input(self.doc_id), retries=0)
        if not ok:
            return self._abort("Input preparation failed.")
        for note in combined.extraction.warnings:
            self._warn(note)

        # 2-5. Parsers and original content extraction, in parallel
        with ThreadPoolExecutor(max_workers=4, thread_name_prefix="extract") as pool:
            parser_futures = [pool.submit(self._parser_step, parser, combined) for parser in PARSERS.values()]
            original_future = pool.submit(self._original_step, combined)
            for f in parser_futures:
                f.result()
            original = original_future.result()

        if original is None:
            return self._abort("Original content extraction failed.")
        if not self.parsed:
            return self._abort("All three parsers failed.")
        failed_parsers = [k for k in PARSERS if k not in self.parsed]
        if failed_parsers:
            self._warn(f"Continuing without: {', '.join(failed_parsers)}.")

        # 6-7. Audits, in parallel
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="audit") as pool:
            audit_futures = {
                key: pool.submit(self._audit_step, key, mod, original) for key, mod in AUDITORS.items()
            }
            audits = {key: f.result() for key, f in audit_futures.items()}

        # 8. Python comparison
        ok, discrepancy = self._step(
            "discrepancy_comparison",
            lambda: self._write("discrepancy_report", compare(audits["structure_audit"], audits["content_audit"])),
            retries=0,
        )
        if not ok:
            discrepancy = {}

        # 9. Final reconciliation
        def reconcile() -> dict:
            result = final_reconciler.run(
                self.parsed,
                original,
                audits["structure_audit"],
                audits["content_audit"],
                discrepancy,
                self.ollama,
            )
            result = self._write("final", result)
            if result.get("reconciliation_method") == "fallback":
                self._set_step(
                    "final_reconciliation",
                    fallback_used=True,
                    message=f"Used {result.get('base_parser')} unchanged ({result.get('fallback_reason', '')[:200]})",
                )
            return result

        ok, _ = self._step("final_reconciliation", reconcile, retries=0)
        if not ok:
            return self._abort("Final reconciliation failed.")
        return self._finish()

    # -------------------------------------------------------------- step bodies
    def _parser_step(self, parser: BaseParser, combined: CombinedInput) -> None:
        def work() -> dict:
            if parser.heavy:
                with _HEAVY_PARSER_LOCK:
                    data = parser.parse(combined)
            else:
                data = parser.parse(combined)
            data = self._write(parser.key, data)
            with self._lock:
                self.parsed[parser.key] = data
            return data

        self._step(parser.key, work)

    def _original_step(self, combined: CombinedInput) -> Optional[dict]:
        ok, data = self._step(
            "original_content",
            lambda: OriginalContentParser().parse(self.doc_id, Path(combined.file_path), combined.extraction),
            retries=0,
        )
        return data if ok else None

    def _audit_step(self, key: str, module: Any, original: dict) -> dict:
        audit_type = key.replace("_audit", "")
        with self._lock:
            parsed = dict(self.parsed)

        def work() -> dict:
            return self._write(key, module.run(parsed, original, self.ollama))

        ok, data = self._step(key, work)
        if ok:
            return data
        error = self._get_step(key).error or "Audit failed"
        empty = {"audit_type": audit_type, "parsers": {}, "recommended_parser": None, "summary": "", "error": error}
        self._write(key, empty)
        self._set_step(key, fallback_used=True, message="Audit unavailable; an empty audit was recorded.")
        return empty

    # ----------------------------------------------------------------- helpers
    def _write(self, key: str, data: Any) -> dict:
        data = validate_artifact(key, data)
        file_service.write_artifact(self.doc_id, key, data)
        return data

    def _step(self, key: str, fn: Callable[[], Any], retries: Optional[int] = None) -> tuple[bool, Any]:
        retries = settings.step_retries if retries is None else retries
        self._set_step(key, status="running", started_at=utc_now(), finished_at=None, error=None, attempts=0)
        last: Optional[Exception] = None
        for attempt in range(1, retries + 2):
            self._set_step(key, attempts=attempt)
            try:
                result = fn()
                self._set_step(key, status="completed", finished_at=utc_now())
                return True, result
            except (OllamaUnavailableError, ParserUnsupportedError) as exc:  # retrying cannot help
                last = exc
                break
            except Exception as exc:  # noqa: BLE001
                last = exc
                log.warning("Step %s failed (attempt %d/%d): %s", key, attempt, retries + 1, exc)
                if attempt <= retries:
                    time.sleep(min(settings.retry_backoff_seconds * attempt, 10))
        self._set_step(
            key,
            status="failed",
            finished_at=utc_now(),
            error=f"{type(last).__name__}: {last}"[:500],
        )
        return False, None

    def _get_step(self, key: str) -> StepStatus:
        return next(s for s in file_service.read_status(self.doc_id).steps if s.key == key)

    def _set_step(self, key: str, **fields: Any) -> None:
        def mutate(status: JobStatus) -> None:
            for step in status.steps:
                if step.key == key:
                    for name, value in fields.items():
                        setattr(step, name, value)

        file_service.update_status(self.doc_id, mutate)

    def _warn(self, message: str) -> None:
        file_service.update_status(self.doc_id, lambda s: s.warnings.append(message))

    def _abort(self, reason: str) -> JobStatus:
        def mutate(status: JobStatus) -> None:
            for step in status.steps:
                if step.status in ("pending", "running"):
                    step.status = "skipped"

        file_service.update_status(self.doc_id, mutate)
        return self._finish("failed", error=reason)

    def _finish(self, forced: Optional[str] = None, error: Optional[str] = None) -> JobStatus:
        def mutate(status: JobStatus) -> None:
            if forced:
                status.status = forced  # type: ignore[assignment]
                status.error = error
                if forced == "failed":
                    for step in status.steps:
                        if step.status == "running":
                            step.status = "failed"
                    return
            degraded = any(s.status == "failed" or s.fallback_used for s in status.steps) or bool(status.warnings)
            status.status = "completed_with_warnings" if degraded else "completed"

        return file_service.update_status(self.doc_id, mutate)
