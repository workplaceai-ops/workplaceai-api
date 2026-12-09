"""Divides the final resolved JSON into searchable chunks (pure Python, no models).

Each section's text is split at paragraph boundaries into chunks of at most
``max_chars`` characters (long paragraphs are split at sentences, then at spaces), with a
small overlap between neighbouring chunks of the same section. Every chunk remembers its
heading path ("Runbook > 3. Taking a Build > 3.1 Pull the latest code") and page range, and
the text that gets embedded is prefixed with that context so a short chunk such as a bullet
list still knows what it is about.
"""
from __future__ import annotations

import re
import uuid
from typing import Any

from .models.chat_models import Chunk, chat_settings

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_PARAGRAPH = re.compile(r"\n\s*\n")
_NAMESPACE = uuid.UUID("6f1c2f0e-7c53-4a4e-9a4b-3d2f2c6f9b11")
_GENERIC_TITLES = {"preamble", "document"}


def chunk_uuid(doc_id: str, index: int) -> str:
    """Stable id, so indexing the same document twice produces the same points."""
    return str(uuid.uuid5(_NAMESPACE, f"{doc_id}:{index}"))


def _hard_split(text: str, limit: int) -> list[str]:
    parts: list[str] = []
    while len(text) > limit:
        cut = text.rfind(" ", 0, limit)
        if cut < limit * 0.5:
            cut = limit
        parts.append(text[:cut].strip())
        text = text[cut:].strip()
    if text:
        parts.append(text)
    return parts


def split_text(text: str, max_chars: int, overlap: int) -> list[str]:
    """Split ``text`` into pieces of at most ~``max_chars`` characters."""
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []

    budget = max(200, max_chars - overlap)
    # (text, separator that joins it to the previous unit)
    units: list[tuple[str, str]] = []
    for para in _PARAGRAPH.split(text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= budget:
            units.append((para, "\n\n"))
            continue
        first = True
        for sentence in _SENTENCE_END.split(para):
            sentence = sentence.strip()
            if not sentence:
                continue
            for piece in [sentence] if len(sentence) <= budget else _hard_split(sentence, budget):
                units.append((piece, "\n\n" if first else " "))
                first = False

    pieces: list[str] = []
    current = ""
    for unit, sep in units:
        if current and len(current) + len(sep) + len(unit) > budget:
            pieces.append(current)
            current = unit
        else:
            current = f"{current}{sep}{unit}" if current else unit
    if current:
        pieces.append(current)

    out = [pieces[0]]
    for prev, piece in zip(pieces, pieces[1:]):
        tail = prev[-overlap:] if overlap else ""
        if tail:
            space = tail.find(" ")  # begin the overlap at a word boundary
            if 0 <= space < len(tail) - 1:
                tail = tail[space + 1 :]
            out.append(f"… {tail}\n{piece}")
        else:
            out.append(piece)
    return out


class DocumentChunker:
    def __init__(self, max_chars: int | None = None, overlap_chars: int | None = None) -> None:
        self.max_chars = max_chars or chat_settings.chunk_max_chars
        self.overlap_chars = chat_settings.chunk_overlap_chars if overlap_chars is None else overlap_chars

    def chunk(self, doc_id: str, final: dict[str, Any]) -> list[Chunk]:
        """Build chunks from a ``final_structured.json`` payload."""
        doc_title = (final.get("document_title") or doc_id).strip()
        doc_type = final.get("document_type") or ""
        chunks: list[Chunk] = []
        stack: list[tuple[int, str]] = []  # (level, title) of the headings above the current section

        for section in final.get("sections", []):
            title = (section.get("title") or "").strip()
            level = int(section.get("level") or 1)
            while stack and stack[-1][0] >= level:
                stack.pop()
            if title and title.lower() not in _GENERIC_TITLES:
                stack.append((level, title))
            path = [t for _, t in stack]

            body = (section.get("content") or "").strip()
            if not body:
                continue  # a heading with no text of its own: only contributes to the path
            header = " > ".join([doc_title, *path]) if path else doc_title
            for piece in split_text(body, self.max_chars, self.overlap_chars):
                index = len(chunks)
                chunks.append(
                    Chunk(
                        chunk_id=chunk_uuid(doc_id, index),
                        doc_id=doc_id,
                        doc_title=doc_title,
                        document_type=doc_type,
                        section_id=str(section.get("id") or ""),
                        section_title=title,
                        heading_path=path,
                        page_start=section.get("page_start"),
                        page_end=section.get("page_end"),
                        chunk_index=index,
                        text=piece,
                        embed_text=f"{header}\n\n{piece}",
                    )
                )
        return chunks
