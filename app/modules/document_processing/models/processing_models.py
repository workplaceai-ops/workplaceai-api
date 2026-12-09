"""Data models, schemas and runtime settings for the document-processing pipeline.

Everything that crosses a module boundary (parser output, audit reports, the
final document, job status) is defined here. The LLM-facing models are
deliberately tolerant (``extra="ignore"`` plus coercing validators) because
local models often return numbers as strings, ``null`` instead of ``[]`` etc.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

# api/app/modules/document_processing/models/processing_models.py -> api/
API_ROOT = Path(__file__).resolve().parents[4]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- #
# Settings (all overridable through environment variables, see api/.env.example)
# --------------------------------------------------------------------------- #
class Settings:
    def __init__(self) -> None:
        env = os.environ.get
        self.storage_dir = Path(env("STORAGE_DIR") or (API_ROOT / "storage")).resolve()

        self.ollama_base_url = env("OLLAMA_BASE_URL", "http://localhost:11434")
        self.ollama_timeout = float(env("OLLAMA_TIMEOUT_SECONDS", "900"))
        self.ollama_num_ctx = int(env("OLLAMA_NUM_CTX", "16384"))

        # Parsers 1-3 (Docling, Marker, PyMuPDF) do not use Ollama. Only the Qwen roles do.
        default_model = env("DEFAULT_MODEL", "qwen2.5:7b")
        self.qwen1_model = env("QWEN1_MODEL", default_model)  # content auditor
        self.qwen2_model = env("QWEN2_MODEL", default_model)  # structure auditor
        self.qwen3_model = env("QWEN3_MODEL", default_model)  # final reconciler

        # Character budget for prompts (rough: 1 token ~ 3-4 chars).
        self.max_context_chars = int(env("MAX_CONTEXT_CHARS", "40000"))

        self.step_retries = int(env("STEP_RETRIES", "1"))
        self.retry_backoff_seconds = float(env("RETRY_BACKOFF_SECONDS", "2"))
        self.llm_max_attempts = int(env("LLM_MAX_ATTEMPTS", "2"))
        self.max_concurrent_jobs = int(env("MAX_CONCURRENT_JOBS", "1"))

        self.max_upload_mb = int(env("MAX_UPLOAD_MB", "50"))
        self.allowed_extensions = {".pdf", ".docx", ".txt", ".md"}
        self.cors_origins = [
            o.strip()
            for o in env("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
            if o.strip()
        ]


settings = Settings()

PARSER_KEYS = ("parser_1", "parser_2", "parser_3")

# key, label, kind, engine
STEP_DEFS: list[tuple[str, str, str, str]] = [
    ("input_preparation", "Input preparation", "python", "Python"),
    ("parser_1", "Parser 1", "python", "Docling"),
    ("parser_2", "Parser 2", "python", "Marker"),
    ("parser_3", "Parser 3", "python", "PyMuPDF"),
    ("original_content", "Original content", "python", "Python"),
    ("structure_audit", "Structure audit", "llm", "Qwen 2"),
    ("content_audit", "Content audit", "llm", "Qwen 1"),
    ("discrepancy_comparison", "Discrepancy comparison", "python", "Python"),
    ("final_reconciliation", "Final reconciliation", "llm", "Qwen 3"),
]


# --------------------------------------------------------------------------- #
# Coercion helpers
# --------------------------------------------------------------------------- #
def _to_int(value: Any, default: Optional[int] = None) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _to_str(value: Any) -> str:
    return "" if value is None else str(value)


class _Tolerant(BaseModel):
    model_config = ConfigDict(extra="ignore")


# --------------------------------------------------------------------------- #
# Input
# --------------------------------------------------------------------------- #
class UserInfo(BaseModel):
    document_type: str = Field(min_length=1, max_length=100)
    title: Optional[str] = Field(default=None, max_length=300)
    description: Optional[str] = Field(default=None, max_length=2000)
    notes: Optional[str] = Field(default=None, max_length=4000)


@dataclass
class ExtractionResult:
    pages: list[str]
    page_basis: str = "native"  # "native" (real pages) or "pseudo" (chunked text)
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class CombinedInput:
    """Original document + user supplied information (pipeline step 1)."""

    doc_id: str
    document_name: str
    file_path: Path
    file_type: str
    user_info: UserInfo
    extraction: ExtractionResult

    @property
    def pages(self) -> list[str]:
        return self.extraction.pages


# --------------------------------------------------------------------------- #
# Parser output
# --------------------------------------------------------------------------- #
class Section(_Tolerant):
    id: str = ""
    title: str = ""
    level: int = 1
    content: str = ""
    page_start: Optional[int] = None
    page_end: Optional[int] = None

    @field_validator("id", "title", "content", mode="before")
    @classmethod
    def _str(cls, v: Any) -> str:
        return _to_str(v)

    @field_validator("level", mode="before")
    @classmethod
    def _level(cls, v: Any) -> int:
        return max(1, min(6, _to_int(v, 1) or 1))

    @field_validator("page_start", "page_end", mode="before")
    @classmethod
    def _page(cls, v: Any) -> Optional[int]:
        return _to_int(v, None)


class ParserUnsupportedError(RuntimeError):
    """A parser cannot handle this file type (not retryable)."""


def renumber_sections(sections: list[Section]) -> list[Section]:
    for i, s in enumerate(sections, 1):
        s.id = f"s{i}"
    return sections


class ParsedDocument(_Tolerant):
    parser: str = ""
    document_title: str = ""
    document_type: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
    sections: list[Section] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @field_validator("document_title", "document_type", "parser", mode="before")
    @classmethod
    def _str(cls, v: Any) -> str:
        return _to_str(v)

    @field_validator("metadata", mode="before")
    @classmethod
    def _meta(cls, v: Any) -> dict:
        return v if isinstance(v, dict) else {}

    @field_validator("sections", mode="before")
    @classmethod
    def _sections(cls, v: Any) -> list:
        return v if isinstance(v, list) else []

    @field_validator("warnings", mode="before")
    @classmethod
    def _warnings(cls, v: Any) -> list[str]:
        if isinstance(v, str):
            return [v]
        return [str(x) for x in v] if isinstance(v, list) else []


# --------------------------------------------------------------------------- #
# Audits
# --------------------------------------------------------------------------- #
class AuditIssue(_Tolerant):
    id: str = ""
    section_ref: str = ""
    severity: Literal["low", "medium", "high"] = "medium"
    description: str = ""
    suggested_fix: str = ""

    @field_validator("id", "section_ref", "description", "suggested_fix", mode="before")
    @classmethod
    def _str(cls, v: Any) -> str:
        return _to_str(v)

    @field_validator("severity", mode="before")
    @classmethod
    def _sev(cls, v: Any) -> str:
        s = _to_str(v).strip().lower()
        if s in ("critical", "major", "severe"):
            return "high"
        if s in ("minor", "info", "cosmetic"):
            return "low"
        return s if s in ("low", "medium", "high") else "medium"


class ParserAudit(_Tolerant):
    score: Optional[float] = None
    issues: list[AuditIssue] = Field(default_factory=list)

    @field_validator("score", mode="before")
    @classmethod
    def _score(cls, v: Any) -> Optional[float]:
        if v is None or isinstance(v, bool):
            return None
        try:
            f = float(v)
        except (TypeError, ValueError):
            return None
        if 0 < f <= 1:  # model answered on a 0-1 scale
            f *= 100
        return max(0.0, min(100.0, f))

    @field_validator("issues", mode="before")
    @classmethod
    def _issues(cls, v: Any) -> list:
        if not isinstance(v, list):
            return []
        return [{"description": x} if isinstance(x, str) else x for x in v]


class AuditReport(_Tolerant):
    audit_type: str = ""
    parsers: dict[str, ParserAudit] = Field(default_factory=dict)
    recommended_parser: Optional[str] = None
    summary: str = ""
    error: Optional[str] = None

    @field_validator("parsers", mode="before")
    @classmethod
    def _parsers(cls, v: Any) -> Any:
        if isinstance(v, list):  # [{"parser": "parser_1", ...}]
            out = {}
            for item in v:
                if isinstance(item, dict) and item.get("parser"):
                    out[str(item["parser"])] = item
            return out
        return v if isinstance(v, dict) else {}

    @field_validator("summary", mode="before")
    @classmethod
    def _summary(cls, v: Any) -> str:
        return _to_str(v)

    @field_validator("recommended_parser", mode="before")
    @classmethod
    def _rec(cls, v: Any) -> Optional[str]:
        return str(v) if v else None


# --------------------------------------------------------------------------- #
# Final reconciliation
# --------------------------------------------------------------------------- #
class FinalSectionDraft(Section):
    """What the reconciler LLM returns. ``content_from`` lets it point at a
    parser section ("parser_2:s4") instead of copying a long body."""

    content_from: Optional[str] = None

    @field_validator("content_from", mode="before")
    @classmethod
    def _cf(cls, v: Any) -> Optional[str]:
        return str(v) if v else None


class FinalDraft(_Tolerant):
    document_title: str = ""
    document_type: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
    sections: list[FinalSectionDraft] = Field(default_factory=list)
    reconciliation_notes: list[str] = Field(default_factory=list)
    confidence: Optional[float] = None

    @field_validator("document_title", "document_type", mode="before")
    @classmethod
    def _str(cls, v: Any) -> str:
        return _to_str(v)

    @field_validator("metadata", mode="before")
    @classmethod
    def _meta(cls, v: Any) -> dict:
        return v if isinstance(v, dict) else {}

    @field_validator("sections", mode="before")
    @classmethod
    def _sections(cls, v: Any) -> list:
        return v if isinstance(v, list) else []

    @field_validator("reconciliation_notes", mode="before")
    @classmethod
    def _notes(cls, v: Any) -> list[str]:
        if v is None:
            return []
        if isinstance(v, str):
            return [v]
        return [str(x) for x in v] if isinstance(v, list) else []

    @field_validator("confidence", mode="before")
    @classmethod
    def _conf(cls, v: Any) -> Optional[float]:
        try:
            f = float(v)
        except (TypeError, ValueError):
            return None
        if f > 1:
            f /= 100
        return max(0.0, min(1.0, f))


class FinalDocument(_Tolerant):
    document_title: str = ""
    document_type: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
    sections: list[Section] = Field(default_factory=list)
    reconciliation_notes: list[str] = Field(default_factory=list)
    confidence: Optional[float] = None
    reconciliation_method: Literal["llm", "fallback"] = "llm"
    base_parser: Optional[str] = None
    fallback_reason: Optional[str] = None
    stats: dict[str, Any] = Field(default_factory=dict)
    generated_at: str = Field(default_factory=utc_now)


# --------------------------------------------------------------------------- #
# Job status
# --------------------------------------------------------------------------- #
StepState = Literal["pending", "running", "completed", "failed", "skipped"]
JobState = Literal["pending", "running", "completed", "completed_with_warnings", "failed"]


class StepStatus(BaseModel):
    key: str
    label: str
    kind: Literal["llm", "python"]
    engine: str = ""
    status: StepState = "pending"
    attempts: int = 0
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    error: Optional[str] = None
    fallback_used: bool = False
    message: Optional[str] = None


class ChatIndexStatus(BaseModel):
    """Whether the document's final JSON is published to the employee chatbot (Phase 2)."""

    state: Literal["none", "indexing", "indexed", "failed"] = "none"
    chunks: int = 0
    indexed_at: Optional[str] = None
    embedding_model: Optional[str] = None
    error: Optional[str] = None


class JobStatus(BaseModel):
    doc_id: str
    status: JobState = "pending"
    document_type: str = ""
    title: Optional[str] = None
    original_filename: str = ""
    created_at: str = Field(default_factory=utc_now)
    updated_at: str = Field(default_factory=utc_now)
    steps: list[StepStatus] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error: Optional[str] = None
    chat: ChatIndexStatus = Field(default_factory=ChatIndexStatus)


def new_steps() -> list[StepStatus]:
    return [StepStatus(key=k, label=label, kind=kind, engine=engine) for k, label, kind, engine in STEP_DEFS]  # type: ignore[arg-type]
