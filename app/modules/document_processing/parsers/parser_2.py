"""Parser 2: Marker.

Marker (datalab) converts PDF/DOCX to clean Markdown using layout and OCR models
(it can read scanned PDFs, unlike the other two). We ask it for paginated Markdown,
then split that Markdown into sections at its ``#`` headings. Marker runs locally; the
first run downloads its models.
"""
from __future__ import annotations

import re
import threading
from typing import Any

from ..models.processing_models import CombinedInput
from . import BaseParser, ExtractedContent, SectionBuilder

PAGE_SEPARATOR = re.compile(r"^\{(\d+)\}-{20,}\s*$")  # "{3}------------------------------------------------"
HEADING = re.compile(r"^(?P<hashes>#{1,6})\s+(?P<title>.+?)\s*#*\s*$")
FENCE = re.compile(r"^\s*(```|~~~)")


class MarkerParser(BaseParser):
    key = "parser_2"
    label = "Marker"
    method = "marker"
    supported_extensions = frozenset({".pdf", ".docx"})
    heavy = True

    _converter: Any = None
    _lock = threading.Lock()

    @classmethod
    def _get_converter(cls):
        """Marker loads several large models: create the converter once per process."""
        with cls._lock:
            if cls._converter is None:
                from marker.config.parser import ConfigParser
                from marker.converters.pdf import PdfConverter
                from marker.models import create_model_dict

                config = ConfigParser({"output_format": "markdown", "paginate_output": True})
                cls._converter = PdfConverter(
                    config=config.generate_config_dict(),
                    artifact_dict=create_model_dict(),
                    processor_list=config.get_processors(),
                    renderer=config.get_renderer(),
                    llm_service=config.get_llm_service(),
                )
            return cls._converter

    @staticmethod
    def _clean_title(text: str) -> str:
        text = re.sub(r"</?[a-zA-Z][^>]*>", "", text)  # stray html such as <span id="page-1-0"></span>
        text = re.sub(r"\[(.*?)\]\(.*?\)", r"\1", text)  # markdown links
        text = re.sub(r"[*_`]+", "", text)
        return re.sub(r"\s+", " ", text).strip()

    def markdown_to_builder(self, markdown: str) -> SectionBuilder:
        """Split paginated Markdown into sections at its headings."""
        builder = SectionBuilder()
        page = None
        in_fence = False
        for raw in markdown.splitlines():
            sep = PAGE_SEPARATOR.match(raw)
            if sep and not in_fence:
                page = int(sep.group(1)) + 1  # Marker page ids are zero-based
                continue
            if FENCE.match(raw):
                in_fence = not in_fence
            m = None if in_fence else HEADING.match(raw)
            title = self._clean_title(m.group("title")) if m else ""
            if m and title:
                builder.start(title, len(m.group("hashes")), page)
            else:
                builder.add(raw, page)
        return builder

    def _extract(self, combined: CombinedInput) -> ExtractedContent:
        from marker.output import text_from_rendered

        rendered = self._get_converter()(str(combined.file_path))
        markdown, _, _images = text_from_rendered(rendered)
        builder = self.markdown_to_builder(markdown)
        sections = builder.build()

        warnings: list[str] = []
        if not sections:
            warnings.append("Marker returned no text.")
        elif not builder.has_headings:
            warnings.append("No headings were detected; the whole text is one section.")
        first_h1 = next((s.title for s in sections if s.level == 1 and s.title not in ("Preamble", "Document")), "")
        return ExtractedContent(sections=sections, title=first_h1, warnings=warnings)
