"""Answers an employee's question: retrieve chunks, build the prompt, stream Qwen3's reply.

``ChatService.stream_answer`` yields small event dicts that the API sends as NDJSON:

    {"type": "sources", "sources": [...]}        the passages the answer is based on (sent first)
    {"type": "token", "text": "..."}             pieces of the answer
    {"type": "done", "model": ..., "retrieved": n, "elapsed_ms": ...}
    {"type": "error", "message": "..."}          instead of "done" when something failed

When nothing relevant is found the model is NOT called: the fixed "not found" reply is sent
instead, which is both faster and the only reliable way to stop made-up answers.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Iterator, Optional, Protocol

from app.modules.document_processing.services.ollama_service import OllamaError, OllamaUnavailableError

from .models.chat_models import (
    NO_ANSWER_TEXT,
    ChatError,
    ChatRequest,
    ChatSettings,
    ChatTurn,
    RetrievedChunk,
    Source,
    chat_settings,
)
from .retriever import Retriever

log = logging.getLogger(__name__)
SYSTEM_PROMPT = (Path(__file__).resolve().parent / "prompts" / "chat_system.txt").read_text(encoding="utf-8")
SNIPPET_CHARS = 320


class ChatLLM(Protocol):
    def chat_stream(
        self, model: str, messages: list[dict[str, str]], *, temperature: float = ..., num_ctx: Optional[int] = ..., think: bool = ...
    ) -> Iterator[str]: ...


class ThinkFilter:
    """Removes ``<think>...</think>`` blocks from a streamed reply, even when a tag is split
    across two pieces. Qwen3 can emit its reasoning this way on Ollama versions without the
    ``think`` switch."""

    OPEN = "<think>"
    CLOSE = "</think>"

    def __init__(self) -> None:
        self._buf = ""
        self._inside = False
        self._strip_leading = False

    @staticmethod
    def _partial_suffix(text: str, tag: str) -> int:
        """Length of the longest proper prefix of ``tag`` that ``text`` ends with."""
        for k in range(min(len(tag) - 1, len(text)), 0, -1):
            if text.endswith(tag[:k]):
                return k
        return 0

    def _emit(self, text: str, out: list[str]) -> None:
        if self._strip_leading:
            text = text.lstrip("\n")
            if text:
                self._strip_leading = False
        if text:
            out.append(text)

    def feed(self, piece: str) -> str:
        self._buf += piece
        out: list[str] = []
        while True:
            if self._inside:
                i = self._buf.find(self.CLOSE)
                if i == -1:
                    keep = self._partial_suffix(self._buf, self.CLOSE)
                    self._buf = self._buf[len(self._buf) - keep :] if keep else ""
                    break
                self._buf = self._buf[i + len(self.CLOSE) :]
                self._inside = False
                self._strip_leading = True
            else:
                i = self._buf.find(self.OPEN)
                if i == -1:
                    keep = self._partial_suffix(self._buf, self.OPEN)
                    cut = len(self._buf) - keep
                    self._emit(self._buf[:cut], out)
                    self._buf = self._buf[cut:]
                    break
                self._emit(self._buf[:i], out)
                self._buf = self._buf[i + len(self.OPEN) :]
                self._inside = True
        return "".join(out)

    def flush(self) -> str:
        out: list[str] = []
        if not self._inside:
            self._emit(self._buf, out)
        self._buf = ""
        return "".join(out)


class ChatService:
    def __init__(self, retriever: Retriever, llm: ChatLLM, settings: Optional[ChatSettings] = None) -> None:
        self.retriever = retriever
        self.llm = llm
        self.settings = settings or chat_settings

    # ------------------------------------------------------------------ prompt
    def _fit_context(self, hits: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Keep the best passages that fit the context budget (always at least one)."""
        kept: list[RetrievedChunk] = []
        used = 0
        for hit in hits:  # already sorted best first
            size = len(hit.payload.get("text", ""))
            if kept and used + size > self.settings.context_max_chars:
                continue
            kept.append(hit)
            used += size
        return kept

    @staticmethod
    def _location(p: dict[str, Any]) -> str:
        path = " > ".join(p.get("heading_path") or []) or p.get("section_title") or ""
        start, end = p.get("page_start"), p.get("page_end")
        pages = ""
        if start is not None:
            pages = f" (pp. {start}-{end})" if end not in (None, start) else f" (p. {start})"
        return f"{p.get('doc_title', '')}" + (f" > {path}" if path else "") + pages

    def build_messages(self, question: str, history: list[ChatTurn], hits: list[RetrievedChunk]) -> list[dict[str, str]]:
        context = "\n\n".join(
            f"[{i}] {self._location(h.payload)}\n{h.payload.get('text', '')}" for i, h in enumerate(hits, 1)
        )
        user = f"Context from company documents:\n\n{context}\n\nEmployee's question: {question}"
        if "qwen3" in self.settings.chat_model.lower():
            user += "\n\n/no_think"  # Qwen3's soft switch; the API flag below does the same on newer Ollama
        recent = history[-(self.settings.max_history_turns * 2) :]
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages += [{"role": t.role, "content": t.content[:2000]} for t in recent]
        messages.append({"role": "user", "content": user})
        return messages

    @staticmethod
    def to_sources(hits: list[RetrievedChunk]) -> list[Source]:
        sources = []
        for i, h in enumerate(hits, 1):
            p = h.payload
            text = " ".join((p.get("text") or "").split())
            sources.append(
                Source(
                    n=i,
                    chunk_id=p.get("chunk_id", ""),
                    doc_id=p.get("doc_id", ""),
                    doc_title=p.get("doc_title", ""),
                    section_title=p.get("section_title", ""),
                    heading_path=p.get("heading_path") or [],
                    page_start=p.get("page_start"),
                    page_end=p.get("page_end"),
                    score=round(h.score, 3),
                    snippet=text[:SNIPPET_CHARS] + ("…" if len(text) > SNIPPET_CHARS else ""),
                )
            )
        return sources

    # ------------------------------------------------------------------ answering
    def stream_answer(self, request: ChatRequest) -> Iterator[dict[str, Any]]:
        started = time.monotonic()
        try:
            hits = self._fit_context(self.retriever.retrieve(request.question, request.history, request.doc_ids))
            yield {"type": "sources", "sources": [s.model_dump() for s in self.to_sources(hits)]}

            if not hits:
                yield {"type": "token", "text": NO_ANSWER_TEXT}
            else:
                think_filter = ThinkFilter()
                messages = self.build_messages(request.question, request.history, hits)
                for piece in self.llm.chat_stream(
                    self.settings.chat_model,
                    messages,
                    temperature=self.settings.chat_temperature,
                    num_ctx=self.settings.chat_num_ctx,
                    think=False,
                ):
                    text = think_filter.feed(piece)
                    if text:
                        yield {"type": "token", "text": text}
                tail = think_filter.flush()
                if tail:
                    yield {"type": "token", "text": tail}

            yield {
                "type": "done",
                "model": self.settings.chat_model,
                "retrieved": len(hits),
                "elapsed_ms": int((time.monotonic() - started) * 1000),
            }
        except OllamaUnavailableError:
            yield {"type": "error", "message": "The AI service (Ollama) is not reachable right now. Please try again shortly."}
        except OllamaError as exc:
            log.warning("chat failed: %s", exc)
            yield {"type": "error", "message": str(exc)}
        except ChatError as exc:
            log.warning("chat failed: %s", exc)
            yield {"type": "error", "message": str(exc)}
        except Exception:  # noqa: BLE001 - never leave the stream hanging without a final event
            log.exception("unexpected chat failure")
            yield {"type": "error", "message": "Something went wrong while answering. Please try again."}
