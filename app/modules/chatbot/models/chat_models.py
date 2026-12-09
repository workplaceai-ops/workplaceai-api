"""Settings, request/response models and errors for the Phase 2 chatbot."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator

from app.modules.document_processing.models.processing_models import settings as pipeline_settings


class ChatSettings:
    """All values can be overridden with environment variables (see api/.env.example)."""

    def __init__(self) -> None:
        env = os.environ.get
        # Models (served by Ollama)
        self.embedding_model = env("EMBEDDING_MODEL", "bge-m3")
        self.chat_model = env("CHAT_MODEL", "qwen3:4b-instruct-2507-q4_K_M")
        self.chat_temperature = float(env("CHAT_TEMPERATURE", "0.2"))
        self.chat_num_ctx = int(env("CHAT_NUM_CTX", "8192"))
        self.embed_batch_size = int(env("EMBED_BATCH_SIZE", "16"))

        # Qdrant: a server when QDRANT_URL is set, otherwise embedded storage in QDRANT_PATH
        self.qdrant_url = env("QDRANT_URL", "").strip()
        self.qdrant_api_key = env("QDRANT_API_KEY") or None
        self.qdrant_path = env("QDRANT_PATH") or str(pipeline_settings.storage_dir / "qdrant")
        self.qdrant_collection = env("QDRANT_COLLECTION", "workmind_chunks")

        # Chunking
        self.chunk_max_chars = int(env("CHUNK_MAX_CHARS", "1200"))
        self.chunk_overlap_chars = int(env("CHUNK_OVERLAP_CHARS", "150"))

        # Retrieval
        self.retrieval_top_k = int(env("RETRIEVAL_TOP_K", "6"))
        self.retrieval_min_score = float(env("RETRIEVAL_MIN_SCORE", "0.30"))
        self.context_max_chars = int(env("CONTEXT_MAX_CHARS", "6000"))

        # Conversation limits
        self.max_history_turns = int(env("CHAT_MAX_HISTORY_TURNS", "6"))
        self.max_question_chars = int(env("CHAT_MAX_QUESTION_CHARS", "2000"))


chat_settings = ChatSettings()

NO_ANSWER_TEXT = (
    "I couldn't find anything about that in the company documents. "
    "Try rephrasing your question, or ask the owner of the relevant document or your HR/team lead."
)


# ------------------------------------------------------------------------ errors
class ChatError(RuntimeError):
    """An error whose message is safe to show to the user."""


class VectorStoreError(ChatError):
    pass


class IndexingError(ChatError):
    pass


# ------------------------------------------------------------------------ chunks
@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    document_type: str
    section_id: str
    section_title: str
    heading_path: list[str]
    page_start: Optional[int]
    page_end: Optional[int]
    chunk_index: int
    text: str
    embed_text: str  # what is embedded: document title + heading path + text

    def payload(self) -> dict[str, Any]:
        """What is stored next to the vector in Qdrant (and in the chunks JSON artifact)."""
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "doc_title": self.doc_title,
            "document_type": self.document_type,
            "section_id": self.section_id,
            "section_title": self.section_title,
            "heading_path": self.heading_path,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "chunk_index": self.chunk_index,
            "text": self.text,
        }


@dataclass
class RetrievedChunk:
    payload: dict[str, Any]
    score: float


# ---------------------------------------------------------------------- requests
class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class ChatRequest(BaseModel):
    question: str = Field(max_length=chat_settings.max_question_chars)
    history: list[ChatTurn] = Field(default_factory=list, max_length=60)
    doc_ids: Optional[list[str]] = Field(default=None, max_length=50)

    @field_validator("question")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("The question is empty.")
        return v


class Source(BaseModel):
    n: int
    chunk_id: str
    doc_id: str
    doc_title: str
    section_title: str
    heading_path: list[str]
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    score: float
    snippet: str


@dataclass
class IndexResult:
    doc_id: str
    chunks: int
    embedding_model: str
    warnings: list[str] = field(default_factory=list)
