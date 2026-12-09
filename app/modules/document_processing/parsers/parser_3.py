"""Parser 3: PyMuPDF.

Reads text with font information (size, bold) straight from the PDF, so headings are
detected by typography, plus the PDF's own bookmarks/outline when it has one. Strips
running headers/footers and page numbers. No ML models and no LLM: it is the fastest
of the three parsers. PDF only.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Optional

from ..models.processing_models import CombinedInput, ParserUnsupportedError
from . import BaseParser, ExtractedContent, SectionBuilder

BULLETS = {"•", "◦", "▪", "▫", "●", "○", "■", "□", "–", "—", "-", "·", "‣", "⁃"}
PAGE_NUMBER = re.compile(r"^(?:page\s+)?\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?$", re.I)
EXPLICIT_PAGE = re.compile(r"^page\s+\d", re.I)
_PAGE_TOKEN = re.compile(r"\bpage\s+\d+(?:\s*(?:of|/)\s*\d+)?", re.I)


@dataclass
class Line:
    page: int
    text: str
    size: float
    bold: bool
    y0: float
    y1: float
    block: int
    level: Optional[int] = None  # set when classified as a heading
    blank_before: bool = False


class PyMuPDFParser(BaseParser):
    key = "parser_3"
    label = "PyMuPDF"
    method = "pymupdf"
    supported_extensions = frozenset({".pdf"})
    heavy = False

    HEADING_SIZE_RATIO = 1.12  # a line this much bigger than body text is a heading
    EDGE_FRACTION = 0.07  # top/bottom 7% of a page is header/footer territory
    MAX_SIZE_LEVELS = 4

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _norm(text: str) -> str:
        return _PAGE_TOKEN.sub("page #", re.sub(r"\s+", " ", text.strip().lower()))

    @staticmethod
    def _norm_title(text: str) -> str:
        return re.sub(r"[\W_]+", " ", text.lower()).strip()

    def _collect_lines(self, doc) -> list[Line]:
        lines: list[Line] = []
        block_id = 0
        for page_no, page in enumerate(doc, 1):
            for block in page.get_text("dict").get("blocks", []):
                if block.get("type") != 0:
                    continue
                block_id += 1
                first = True
                for ln in block.get("lines", []):
                    spans = [s for s in ln.get("spans", []) if s.get("text", "").strip()]
                    if not spans:
                        continue
                    sizes: Counter[float] = Counter()
                    bold_chars = total = 0
                    for s in spans:
                        n = len(s["text"].strip())
                        sizes[round(s["size"] * 2) / 2] += n
                        total += n
                        if (s.get("flags", 0) & 16) or "bold" in s.get("font", "").lower():
                            bold_chars += n
                    lines.append(
                        Line(
                            page=page_no,
                            text="".join(s["text"] for s in ln["spans"]).strip(),
                            size=sizes.most_common(1)[0][0],
                            bold=total > 0 and bold_chars / total > 0.9,
                            y0=ln["bbox"][1],
                            y1=ln["bbox"][3],
                            block=block_id,
                            blank_before=first,
                        )
                    )
                    first = False
        return self._join_bullets(lines)

    @staticmethod
    def _join_bullets(lines: list[Line]) -> list[Line]:
        """PDFs often draw the bullet glyph as its own text run. Glue it to the text on the same row."""
        out: list[Line] = []
        for i, ln in enumerate(lines):
            nxt = lines[i + 1] if i + 1 < len(lines) else None
            if (
                ln.text in BULLETS
                and nxt is not None
                and nxt.page == ln.page
                and abs(nxt.y0 - ln.y0) <= max(3.0, ln.size * 0.6)
            ):
                nxt.text = f"{ln.text} {nxt.text}"
                nxt.blank_before = nxt.blank_before or ln.blank_before
                continue
            out.append(ln)
        return out

    def _drop_noise(self, doc, lines: list[Line]) -> tuple[list[Line], int]:
        """Remove running headers/footers (repeated in the page margins) and page numbers."""
        n_pages = len(doc)
        heights = {i: p.rect.height for i, p in enumerate(doc, 1)}

        def in_margin(ln: Line) -> bool:
            h = heights[ln.page]
            return ln.y1 <= h * self.EDGE_FRACTION or ln.y0 >= h * (1 - self.EDGE_FRACTION)

        repeated: set[str] = set()
        if n_pages >= 3:
            per_page: dict[int, set[str]] = {}
            for ln in lines:
                if in_margin(ln) and len(ln.text) <= 90:
                    per_page.setdefault(ln.page, set()).add(self._norm(ln.text))
            seen: Counter[str] = Counter()
            for keys in per_page.values():
                seen.update(keys)
            repeated = {k for k, v in seen.items() if v >= max(3, math.ceil(n_pages * 0.6))}

        kept: list[Line] = []
        removed = 0
        for ln in lines:
            if in_margin(ln) and (self._norm(ln.text) in repeated or PAGE_NUMBER.match(ln.text)):
                removed += 1
            elif EXPLICIT_PAGE.match(ln.text) and PAGE_NUMBER.match(ln.text):
                removed += 1
            else:
                kept.append(ln)
        return kept, removed

    @staticmethod
    def _body_size(lines: list[Line]) -> float:
        counts: Counter[float] = Counter()
        for ln in lines:
            counts[ln.size] += len(ln.text)
        return counts.most_common(1)[0][0] if counts else 0.0

    def _classify(self, lines: list[Line], toc: dict[str, int]) -> None:
        """Mark heading lines and give them a level (bookmarks first, then font size, then bold)."""
        body = self._body_size(lines)
        sizes = sorted({ln.size for ln in lines if body and ln.size >= body * self.HEADING_SIZE_RATIO}, reverse=True)
        size_level = {s: i + 1 for i, s in enumerate(sizes[: self.MAX_SIZE_LEVELS])}
        bold_level = min(6, len(size_level) + 1)

        for ln in lines:
            text = ln.text
            if not text or len(text) > 160 or sum(c.isalnum() for c in text) < 2:
                continue  # empty, too long, or just symbols/bullets
            if text[0] in BULLETS and text[1:2] == " ":
                continue  # a bullet list item is body text, never a heading
            key = self._norm_title(text)
            if key in toc:
                ln.level = toc[key]
            elif ln.size in size_level and not text.endswith((".", ",", ";")) and not PAGE_NUMBER.match(text):
                ln.level = size_level[ln.size]
            elif (
                ln.bold
                and len(text) <= 80
                and len(text.split()) <= 12
                and not text.endswith((".", ",", ";", ":"))
                and not PAGE_NUMBER.match(text)
                and (text[0].isupper() or text[0].isdigit())
            ):
                ln.level = bold_level

    @staticmethod
    def _merge_heading_lines(lines: list[Line]) -> list[Line]:
        """A heading wrapped over several lines of one block becomes a single heading line."""
        out: list[Line] = []
        for ln in lines:
            prev = out[-1] if out else None
            if (
                prev
                and ln.level is not None
                and prev.level == ln.level
                and prev.block == ln.block
                and prev.page == ln.page
                and prev.size == ln.size
            ):
                prev.text = f"{prev.text} {ln.text}"
                prev.y1 = ln.y1
            else:
                out.append(ln)
        return out

    # ------------------------------------------------------------------ parsing
    def _extract(self, combined: CombinedInput) -> ExtractedContent:
        import pymupdf

        with pymupdf.open(str(combined.file_path)) as doc:
            if doc.needs_pass:
                raise ParserUnsupportedError("The PDF is password protected.")
            lines = self._collect_lines(doc)
            try:
                toc = {self._norm_title(t): max(1, min(6, lvl)) for lvl, t, _ in doc.get_toc() if t.strip()}
            except Exception:  # noqa: BLE001 - a broken outline must not break parsing
                toc = {}
            lines, removed = self._drop_noise(doc, lines)

        warnings: list[str] = []
        if not lines:
            warnings.append("No text layer was found (scanned PDF?). OCR is not configured for this parser.")

        self._classify(lines, toc)
        lines = self._merge_heading_lines(lines)

        builder = SectionBuilder()
        for ln in lines:
            if ln.level is not None:
                builder.start(ln.text, ln.level, ln.page)
            else:
                if ln.blank_before:
                    builder.add("", ln.page)
                builder.add(ln.text, ln.page)
        sections = builder.build()

        if lines and not builder.has_headings:
            warnings.append("No headings were detected; the whole text is one section.")
        if removed:
            warnings.append(f"Removed {removed} running header/footer/page-number line(s).")
        first = next((h.text for h in lines if h.level is not None), "") or (lines[0].text if lines else "")
        return ExtractedContent(
            sections=sections,
            title=first[:150],
            warnings=warnings,
            metadata={"heading_source": "pdf-bookmarks+font-size" if toc else "font-size"},
        )
