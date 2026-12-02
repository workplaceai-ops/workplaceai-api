"""Extracts the original document content (page by page) and saves it as JSON.

This is the ground truth the auditors compare the three parsers against, so it
does no interpretation: just text out of the file.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Optional

from ..models.processing_models import ExtractionResult, utc_now
from ..services import file_service

PSEUDO_PAGE_CHARS = 3500


class ExtractionError(RuntimeError):
    pass


def _paginate(blocks: list[str], target: int = PSEUDO_PAGE_CHARS) -> list[str]:
    """Group paragraphs into pseudo-pages for formats that have no fixed pages."""
    pages: list[str] = []
    current: list[str] = []
    size = 0
    for block in blocks:
        if current and size + len(block) > target:
            pages.append("\n".join(current))
            current, size = [], 0
        current.append(block)
        size += len(block) + 1
    if current:
        pages.append("\n".join(current))
    return pages or [""]


def _extract_pdf(path: Path) -> ExtractionResult:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as exc:  # noqa: BLE001
                raise ExtractionError("The PDF is password protected.") from exc
        pages: list[str] = []
        warnings: list[str] = []
        for i, page in enumerate(reader.pages, 1):
            try:
                pages.append(page.extract_text() or "")
            except Exception as exc:  # noqa: BLE001 - one bad page must not sink the document
                pages.append("")
                warnings.append(f"Page {i}: text extraction failed ({type(exc).__name__}).")
    except PdfReadError as exc:
        raise ExtractionError(f"The PDF could not be read: {exc}") from exc
    return ExtractionResult(pages=pages, page_basis="native", warnings=warnings)


def _extract_docx(path: Path) -> ExtractionResult:
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    try:
        doc = Document(str(path))
    except Exception as exc:  # noqa: BLE001
        raise ExtractionError(f"The Word document could not be read: {exc}") from exc

    blocks: list[str] = []
    for child in doc.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            para = Paragraph(child, doc)
            text = para.text.strip()
            if not text:
                continue
            style = (para.style.name if para.style is not None else "") or ""
            m = re.match(r"Heading (\d)", style)
            if m:
                text = f"{'#' * int(m.group(1))} {text}"
            elif style == "Title":
                text = f"# {text}"
            blocks.append(text)
        elif tag == "tbl":
            table = Table(child, doc)
            for row in table.rows:
                cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                if any(cells):
                    blocks.append(" | ".join(cells))
    return ExtractionResult(
        pages=_paginate(blocks),
        page_basis="pseudo",
        notes=[
            "DOCX has no fixed pages: text is grouped into pseudo-pages.",
            "Word heading styles are written as markdown '#' prefixes.",
        ],
    )


def _extract_text(path: Path) -> ExtractionResult:
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    if "\f" in text:
        return ExtractionResult(pages=text.split("\f"), page_basis="native")
    return ExtractionResult(
        pages=_paginate(text.splitlines()),
        page_basis="pseudo",
        notes=["Plain text has no fixed pages: text is grouped into pseudo-pages."],
    )


def extract_document(path: Path) -> ExtractionResult:
    ext = path.suffix.lower()
    if ext == ".pdf":
        result = _extract_pdf(path)
    elif ext == ".docx":
        result = _extract_docx(path)
    elif ext in (".txt", ".md"):
        result = _extract_text(path)
    else:
        raise ExtractionError(f"Unsupported file type: {ext or 'unknown'}")
    if not any(p.strip() for p in result.pages):
        result.warnings.append(
            "No extractable text was found. The file may be a scan or image-only PDF; OCR is not configured."
        )
    return result


class OriginalContentParser:
    """Extracts the ground-truth text of the source file and saves it as original_content.json."""

    def parse(self, doc_id: str, path: Path, extraction: Optional[ExtractionResult] = None) -> dict:
        extraction = extraction or extract_document(path)
        pages = [
            {"page": i, "text": text, "char_count": len(text)} for i, text in enumerate(extraction.pages, 1)
        ]
        joined = "\n".join(extraction.pages)
        data = {
            "doc_id": doc_id,
            "file_name": path.name,
            "file_type": path.suffix.lower().lstrip("."),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "page_count": len(pages),
            "page_basis": extraction.page_basis,
            "char_count": len(joined),
            "word_count": len(joined.split()),
            "pages": pages,
            "notes": extraction.notes,
            "warnings": extraction.warnings,
            "extracted_at": utc_now(),
        }
        file_service.write_artifact(doc_id, "original_content", data)
        return data
