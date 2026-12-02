"""Parser 1: Docling.

Docling (IBM) converts PDF, DOCX and Markdown into a structured document tree with
layout-aware reading order, section headers, lists and tables. We walk that tree and
group the items under their section headers. Docling runs locally; the first run
downloads its layout/table models.
"""
from __future__ import annotations

import tempfile
import threading
from pathlib import Path
from typing import Any, Optional

from ..models.processing_models import CombinedInput
from . import BaseParser, ExtractedContent, SectionBuilder

SKIP_LABELS = {"page_header", "page_footer", "picture", "chart", "key_value_region", "form"}


class DoclingParser(BaseParser):
    key = "parser_1"
    label = "Docling"
    method = "docling"
    supported_extensions = frozenset({".pdf", ".docx", ".md", ".txt"})  # .txt is converted as markdown
    heavy = True

    _converter: Any = None
    _lock = threading.Lock()

    @classmethod
    def _get_converter(cls):
        """Docling loads heavy models: create the converter once per process."""
        with cls._lock:
            if cls._converter is None:
                from docling.document_converter import DocumentConverter

                cls._converter = DocumentConverter()
            return cls._converter

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _label(item: Any) -> str:
        label = getattr(item, "label", None)
        return str(getattr(label, "value", label) or "").lower()

    @staticmethod
    def _page(item: Any) -> Optional[int]:
        prov = getattr(item, "prov", None)
        return prov[0].page_no if prov else None

    @staticmethod
    def _item_text(item: Any, doc: Any, label: str) -> str:
        if label == "table":
            try:
                return item.export_to_markdown(doc=doc).strip()
            except TypeError:  # signature differs between Docling versions
                return item.export_to_markdown().strip()
        text = (getattr(item, "text", "") or "").strip()
        if label == "list_item" and text:
            return f"{getattr(item, 'marker', None) or '-'} {text}"
        return text

    # ------------------------------------------------------------------ parsing
    def _convert(self, path: Path) -> Any:
        with tempfile.TemporaryDirectory(prefix="docling-") as tmp:
            source = path
            if path.suffix.lower() == ".txt":  # Docling has no plain-text backend; markdown is a superset
                source = Path(tmp) / f"{path.stem}.md"
                source.write_bytes(path.read_bytes())
            return self._get_converter().convert(str(source)).document

    def _extract(self, combined: CombinedInput) -> ExtractedContent:
        doc = self._convert(combined.file_path)
        builder = SectionBuilder(joiner="\n\n")
        doc_title = ""

        for item, _depth in doc.iterate_items():
            label = self._label(item)
            if label in SKIP_LABELS:
                continue
            page = self._page(item)
            if label == "title":
                doc_title = doc_title or (getattr(item, "text", "") or "").strip()
            elif label == "section_header":
                builder.start((getattr(item, "text", "") or "").strip(), getattr(item, "level", 1) or 1, page)
            else:
                text = self._item_text(item, doc, label)
                if text:
                    builder.add(text, page)

        sections = builder.build()
        warnings: list[str] = []
        if not sections:
            warnings.append("Docling returned no text.")
        elif not builder.has_headings:
            warnings.append("No section headers were detected; the whole text is one section.")
        return ExtractedContent(sections=sections, title=doc_title, warnings=warnings)
