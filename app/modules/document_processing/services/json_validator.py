"""Extracts JSON from LLM replies and validates it against the pipeline schemas."""
from __future__ import annotations

import json
import re
from typing import Any, Type, TypeVar

from pydantic import BaseModel, ValidationError

from ..models.processing_models import AuditReport, FinalDocument, ParsedDocument, UserInfo

T = TypeVar("T", bound=BaseModel)


class JSONValidationError(ValueError):
    """Raised when a payload is not valid JSON or does not match its schema."""


_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.S | re.I)


def extract_json(text: str) -> Any:
    """Parse JSON from a model reply, tolerating code fences and surrounding prose."""
    s = (text or "").strip()
    m = _FENCE.match(s)
    if m:
        s = m.group(1).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    start, end = s.find("{"), s.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(s[start : end + 1])
        except json.JSONDecodeError:
            pass
    raise JSONValidationError("The reply is not valid JSON (it may have been cut off).")


def validate_model(data: Any, model_cls: Type[T]) -> T:
    if not isinstance(data, dict):
        raise JSONValidationError("Expected a JSON object at the top level.")
    try:
        return model_cls.model_validate(data)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or '<root>'}: {e['msg']}" for e in exc.errors()[:5]
        )
        raise JSONValidationError(f"Schema validation failed: {problems}") from exc


ARTIFACT_SCHEMAS: dict[str, Type[BaseModel]] = {
    "user_info": UserInfo,
    "parser_1": ParsedDocument,
    "parser_2": ParsedDocument,
    "parser_3": ParsedDocument,
    "structure_audit": AuditReport,
    "content_audit": AuditReport,
    "final": FinalDocument,
}


def validate_artifact(key: str, data: Any) -> dict:
    """Validate an artifact before it is written to disk and return it normalised.

    Artifacts without a schema (original content, discrepancy report) only have
    to be JSON objects.
    """
    schema = ARTIFACT_SCHEMAS.get(key)
    if schema is None:
        if not isinstance(data, dict):
            raise JSONValidationError(f"Artifact '{key}' must be a JSON object.")
        return data
    return validate_model(data, schema).model_dump(mode="json")
