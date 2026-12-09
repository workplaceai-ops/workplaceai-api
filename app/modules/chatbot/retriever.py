"""Finds the chunks that are relevant to an employee's question."""
from __future__ import annotations

from typing import Optional

from .embedder import Embedder
from .models.chat_models import ChatSettings, ChatTurn, RetrievedChunk, chat_settings
from .vector_store import QdrantStore

SHORT_FOLLOW_UP_WORDS = 6


class Retriever:
    def __init__(self, embedder: Embedder, store: QdrantStore, settings: Optional[ChatSettings] = None) -> None:
        self.embedder = embedder
        self.store = store
        self.settings = settings or chat_settings

    @staticmethod
    def build_query(question: str, history: list[ChatTurn]) -> str:
        """A short follow-up ("and for contractors?") has no topic of its own: borrow the
        previous question so the search still lands in the right place."""
        if history and len(question.split()) <= SHORT_FOLLOW_UP_WORDS:
            previous = next((t.content for t in reversed(history) if t.role == "user"), "")
            if previous:
                return f"{previous[:300]}\n{question}"
        return question

    def retrieve(
        self, question: str, history: Optional[list[ChatTurn]] = None, doc_ids: Optional[list[str]] = None
    ) -> list[RetrievedChunk]:
        vector = self.embedder.embed_query(self.build_query(question, history or []))
        return self.store.search(vector, self.settings.retrieval_top_k, self.settings.retrieval_min_score, doc_ids)
