"""Qwen 2: audits the structure of the three parser JSON files against the original content."""
from __future__ import annotations

import json
from pathlib import Path

from ..models.processing_models import AuditReport, ParserAudit, settings
from ..services.ollama_service import OllamaService, shrink_to_budget

PROMPT = (Path(__file__).resolve().parents[1] / "prompts" / "structure_audit.txt").read_text(encoding="utf-8")


def _outline(doc: dict) -> dict:
    return {
        "document_title": doc.get("document_title", ""),
        "section_count": len(doc.get("sections", [])),
        "sections": [
            {
                "id": s.get("id"),
                "title": s.get("title"),
                "level": s.get("level"),
                "page_start": s.get("page_start"),
                "page_end": s.get("page_end"),
                "content_chars": len(s.get("content", "")),
                "preview": (s.get("content", "") or "")[:80],
            }
            for s in doc.get("sections", [])
        ],
    }


def normalize(report: AuditReport, parser_names: list[str], audit_type: str) -> dict:
    """Force the audit into a consistent shape: right type, every parser present, no strays."""
    report.audit_type = audit_type
    report.parsers = {name: report.parsers.get(name, ParserAudit()) for name in parser_names}
    if report.recommended_parser not in parser_names:
        report.recommended_parser = None
    return report.model_dump(mode="json")


def run(parsed: dict[str, dict], original: dict, ollama: OllamaService) -> dict:
    payload = {
        "original_content": [{"page": p["page"], "text": p["text"]} for p in original.get("pages", [])],
        "parser_outputs": {name: _outline(doc) for name, doc in parsed.items()},
    }
    # Leave headroom for the prompt itself.
    payload, truncated = shrink_to_budget(payload, settings.max_context_chars - len(PROMPT))
    payload["original_content_truncated"] = truncated
    report = ollama.chat_validated(
        settings.qwen2_model, PROMPT, json.dumps(payload, ensure_ascii=False), AuditReport
    )
    return normalize(report, list(parsed), "structure")
