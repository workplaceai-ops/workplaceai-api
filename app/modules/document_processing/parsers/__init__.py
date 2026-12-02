"""Parser base class and shared helpers.

Each parser lives in its own module as its own class and only implements ``_extract``:

    parser_1.py  DoclingParser   (Docling)
    parser_2.py  MarkerParser    (Marker)
    parser_3.py  PyMuPDFParser   (PyMuPDF)

``BaseParser.parse`` handles the work they all share: file-type check, building the
metadata and returning a validated ``ParsedDocument`` as a plain dict.
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

from ..models.processing_models import (
    CombinedInput,
    ParsedDocument,
    ParserUnsupportedError,
    Section,
    renumber_sections,
)


@dataclass
class ExtractedContent:
    """What a parser's ``_extract`` returns."""

    sections: list[Section]
    title: str = ""
    warnings: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


class SectionBuilder:
    """Collects heading + body lines into sections. Text before the first heading is
    kept as a "Preamble" section (or "Document" when there are no headings at all)."""

    def __init__(self, joiner: str = "\n") -> None:
        self.joiner = joiner
        self.sections: list[Section] = []
        self._current: Optional[dict] = None
        self._pre: list[str] = []
        self._pre_pages: list[int] = []
        self.has_headings = False

    @staticmethod
    def _tidy(text: str) -> str:
        return re.sub(r"\n{3,}", "\n\n", text).strip()

    def start(self, title: str, level: int, page: Optional[int]) -> None:
        self.finish_current()
        self.has_headings = True
        self._current = {"title": title, "level": max(1, level), "parts": [], "start": page, "end": page}

    def add(self, text: str, page: Optional[int] = None) -> None:
        if self._current is not None:
            self._current["parts"].append(text)
            if text.strip() and page is not None:
                self._current["end"] = page
        else:
            self._pre.append(text)
            if text.strip() and page is not None:
                self._pre_pages.append(page)

    def finish_current(self) -> None:
        c = self._current
        if c is not None:
            self.sections.append(
                Section(
                    title=c["title"],
                    level=c["level"],
                    content=self._tidy(self.joiner.join(c["parts"])),
                    page_start=c["start"],
                    page_end=c["end"],
                )
            )
            self._current = None

    def build(self) -> list[Section]:
        self.finish_current()
        pre = self._tidy(self.joiner.join(self._pre))
        if pre:
            self.sections.insert(
                0,
                Section(
                    title="Preamble" if self.sections else "Document",
                    level=1,
                    content=pre,
                    page_start=min(self._pre_pages) if self._pre_pages else None,
                    page_end=max(self._pre_pages) if self._pre_pages else None,
                ),
            )
        return self.sections


class BaseParser(ABC):
    key: str  # "parser_1" ... used for file names and in audit reports
    label: str  # human readable tool name
    method: str  # written to metadata.parse_method
    supported_extensions: frozenset[str]
    heavy: bool = False  # loads large ML models: the controller runs heavy parsers one at a time

    def parse(self, combined: CombinedInput) -> dict:
        ext = combined.file_path.suffix.lower()
        if ext not in self.supported_extensions:
            supported = ", ".join(sorted(self.supported_extensions))
            raise ParserUnsupportedError(
                f"{self.label} supports {supported} only (got '{ext}'). The other parsers will handle this file."
            )
        extracted = self._extract(combined)
        ui = combined.user_info
        sections = renumber_sections(extracted.sections)
        title = ui.title or extracted.title or (sections[0].title if sections else "") or combined.document_name
        return ParsedDocument(
            parser=self.key,
            document_title=title[:300],
            document_type=ui.document_type,
            metadata={
                "parse_method": self.method,
                "page_count": len(combined.pages),
                "source_file": combined.file_path.name,
                "description": ui.description,
                "user_notes": ui.notes,
                **extracted.metadata,
            },
            sections=sections,
            warnings=extracted.warnings,
        ).model_dump(mode="json")

    @abstractmethod
    def _extract(self, combined: CombinedInput) -> ExtractedContent:
        """Read ``combined.file_path`` and return its sections."""
