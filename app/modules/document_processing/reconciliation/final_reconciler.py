"""Qwen 3: reconciles the three parser JSONs, original content, both audits and the
discrepancy report into the final structured JSON.

If the model is unavailable or keeps returning unusable output, a deterministic fallback
picks the best parser (by audit score, else by coverage of the original text) so the
pipeline always ends with a final file. The result says which method produced it.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Optional

from ..models.processing_models import (
    FinalDocument,
    FinalDraft,
    Section,
    renumber_sections,
    settings,
    utc_now,
)
from ..services.json_validator import JSONValidationError
from ..services.ollama_service import TRUNC_MARK, OllamaError, OllamaService, shrink_to_budget

log = logging.getLogger(__name__)
PROMPT = (Path(__file__).resolve().parents[1] / "prompts" / "final_reconciliation.txt").read_text(encoding="utf-8")
_REF = re.compile(r"(parser_\d+)\W+(\S+)", re.I)


def _norm(s: str) -> str:
    return re.sub(r"\W+", " ", (s or "").lower()).strip()


def _find_section(parsed: dict[str, dict], ref: Optional[str]) -> Optional[dict]:
    m = _REF.search(ref or "")
    if not m:
        return None
    doc = parsed.get(m.group(1).lower())
    if not doc:
        return None
    wanted = m.group(2).strip().lower()
    return next((s for s in doc.get("sections", []) if str(s.get("id", "")).lower() == wanted), None)


def _best_title_match(parsed: dict[str, dict], title: str, ranking: list[str]) -> Optional[dict]:
    """Section with the same title in the best-ranked parser that has one."""
    key = _norm(title)
    if not key:
        return None
    for name in ranking:
        for s in parsed[name].get("sections", []):
            if _norm(s.get("title", "")) == key and s.get("content"):
                return s
    return None


def _content_chars(doc: dict) -> int:
    return sum(len(s.get("content", "")) for s in doc.get("sections", []))


def _ranking(parsed: dict[str, dict], discrepancy: dict) -> list[str]:
    """Parser names, best first. Audit ranking when scores exist, else text coverage."""
    comparison = discrepancy.get("parser_comparison", {})
    scored = [
        n
        for n in discrepancy.get("ranking", [])
        if n in parsed and comparison.get(n, {}).get("average_score") is not None
    ]
    rest = sorted((n for n in parsed if n not in scored), key=lambda n: -_content_chars(parsed[n]))
    return scored + rest


def _stats(sections: list[Section], original: dict) -> dict:
    chars = sum(len(s.content) for s in sections)
    orig = original.get("char_count") or 0
    return {
        "section_count": len(sections),
        "content_chars": chars,
        "original_chars": orig,
        "coverage": round(chars / orig, 3) if orig else None,
    }


# --------------------------------------------------------------------------- fallback
def fallback(
    parsed: dict[str, dict], original: dict, discrepancy: dict, reason: str
) -> dict:
    ranking = _ranking(parsed, discrepancy)
    base = ranking[0]
    doc = parsed[base]
    sections = renumber_sections([Section.model_validate(s) for s in doc.get("sections", [])])
    basis = "its audit score" if base in discrepancy.get("ranking", []) and discrepancy.get(
        "parser_comparison", {}
    ).get(base, {}).get("average_score") is not None else "text coverage (no usable audit scores)"
    return FinalDocument(
        document_title=doc.get("document_title", ""),
        document_type=doc.get("document_type", ""),
        metadata=doc.get("metadata", {}),
        sections=sections,
        reconciliation_notes=[
            f"Automatic fallback: used {base} unchanged, chosen by {basis}.",
            "No LLM reconciliation was applied; known audit issues were not corrected.",
        ],
        confidence=None,
        reconciliation_method="fallback",
        base_parser=base,
        fallback_reason=reason[:500],
        stats=_stats(sections, original),
    ).model_dump(mode="json")


# ------------------------------------------------------------------------------- LLM
def _build_payload(parsed, original, structure_audit, content_audit, discrepancy) -> dict:
    return {
        "parser_outputs": {
            name: {
                "document_title": doc.get("document_title", ""),
                "sections": [
                    {k: s.get(k) for k in ("id", "title", "level", "page_start", "page_end", "content")}
                    for s in doc.get("sections", [])
                ],
            }
            for name, doc in parsed.items()
        },
        "original_content": [{"page": p["page"], "text": p["text"]} for p in original.get("pages", [])],
        "structure_audit": structure_audit,
        "content_audit": content_audit,
        "discrepancy_report": discrepancy,
    }


def _resolve(draft: FinalDraft, parsed: dict[str, dict], ranking: list[str]) -> tuple[list[Section], list[str]]:
    """Turn the model's draft into real sections: fill ``content_from`` references and
    repair any text the model copied from a truncated prompt."""
    notes: list[str] = []
    sections: list[Section] = []
    for d in draft.sections:
        content = d.content
        source = _find_section(parsed, d.content_from)
        if source is None and d.content_from:
            notes.append(f"Section '{d.title}': unresolved content_from '{d.content_from}'.")

        if TRUNC_MARK in content:
            repl = source or _best_title_match(parsed, d.title, ranking)
            if repl is not None:
                content = repl.get("content", "")
                notes.append(f"Section '{d.title}': replaced truncated text with the parser's full text.")
            else:
                content = content.replace(TRUNC_MARK, "")
                notes.append(f"Section '{d.title}': text may be incomplete (prompt was truncated).")
        elif not content.strip():
            repl = source or _best_title_match(parsed, d.title, ranking)
            if repl is not None:
                content = repl.get("content", "")
                if source is None:
                    notes.append(f"Section '{d.title}': body filled from best-ranked parser by title match.")

        sections.append(
            Section(
                title=d.title,
                level=d.level,
                content=content,
                page_start=d.page_start,
                page_end=d.page_end,
            )
        )
    return renumber_sections(sections), notes


def run(
    parsed: dict[str, dict],
    original: dict,
    structure_audit: dict,
    content_audit: dict,
    discrepancy: dict,
    ollama: OllamaService,
) -> dict:
    ranking = _ranking(parsed, discrepancy)
    payload = _build_payload(parsed, original, structure_audit, content_audit, discrepancy)
    payload, truncated = shrink_to_budget(payload, settings.max_context_chars - len(PROMPT))
    payload["content_truncated"] = truncated

    try:
        draft = ollama.chat_validated(
            settings.qwen3_model, PROMPT, json.dumps(payload, ensure_ascii=False), FinalDraft
        )
        if not draft.sections:
            raise JSONValidationError("The reconciler returned no sections.")
        sections, repair_notes = _resolve(draft, parsed, ranking)
        if not any(s.content.strip() for s in sections):
            raise JSONValidationError("The reconciled document has no body text.")
    except (OllamaError, JSONValidationError) as exc:
        log.warning("Reconciliation fell back to a parser: %s", exc)
        return fallback(parsed, original, discrepancy, f"{type(exc).__name__}: {exc}")

    first = parsed[ranking[0]]
    return FinalDocument(
        document_title=draft.document_title or first.get("document_title", ""),
        document_type=draft.document_type or first.get("document_type", ""),
        metadata={**first.get("metadata", {}), **draft.metadata},
        sections=sections,
        reconciliation_notes=[*draft.reconciliation_notes, *repair_notes],
        confidence=draft.confidence,
        reconciliation_method="llm",
        base_parser=None,
        stats={**_stats(sections, original), "prompt_truncated": truncated},
        generated_at=utc_now(),
    ).model_dump(mode="json")
