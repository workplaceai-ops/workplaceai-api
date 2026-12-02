"""Qwen 1: audits the content of the three parser JSON files against the original content."""
from __future__ import annotations

import json
from pathlib import Path

from ..models.processing_models import AuditReport, settings
from ..services.ollama_service import OllamaService, shrink_to_budget
from .structure_auditor import normalize

PROMPT = (Path(__file__).resolve().parents[1] / "prompts" / "content_audit.txt").read_text(encoding="utf-8")


def _compact(doc: dict) -> dict:
    return {
        "document_title": doc.get("document_title", ""),
        "sections": [
            {"id": s.get("id"), "title": s.get("title"), "content": s.get("content", "")}
            for s in doc.get("sections", [])
        ],
    }


def run(parsed: dict[str, dict], original: dict, ollama: OllamaService) -> dict:
    payload = {
        "original_content": [{"page": p["page"], "text": p["text"]} for p in original.get("pages", [])],
        "parser_outputs": {name: _compact(doc) for name, doc in parsed.items()},
    }
    payload, truncated = shrink_to_budget(payload, settings.max_context_chars - len(PROMPT))
    payload["content_truncated"] = truncated
    report = ollama.chat_validated(
        settings.qwen1_model, PROMPT, json.dumps(payload, ensure_ascii=False), AuditReport
    )
    return normalize(report, list(parsed), "content")
