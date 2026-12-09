"""Communication with Ollama and helpers for fitting data into model context."""
from __future__ import annotations

import json
import logging
from typing import Any, Iterator, Optional, Type, TypeVar

import httpx
from pydantic import BaseModel

from ..models.processing_models import settings
from . import json_validator
from .json_validator import JSONValidationError

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

TRUNC_MARK = " …[truncated]"


class OllamaError(RuntimeError):
    """Any failure talking to Ollama (retryable)."""


class OllamaUnavailableError(OllamaError):
    """Ollama cannot be reached at all (not worth retrying)."""


class OllamaService:
    def __init__(self, base_url: Optional[str] = None, timeout: Optional[float] = None) -> None:
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.timeout = timeout or settings.ollama_timeout
        self._client = httpx.Client(
            base_url=self.base_url, timeout=httpx.Timeout(self.timeout, connect=5.0)
        )

    def close(self) -> None:
        self._client.close()

    # ------------------------------------------------------------------ status
    def is_available(self) -> bool:
        try:
            return self._client.get("/api/tags", timeout=3.0).status_code == 200
        except httpx.HTTPError:
            return False

    def list_models(self) -> list[str]:
        try:
            resp = self._client.get("/api/tags", timeout=5.0)
            resp.raise_for_status()
            return [m.get("name", "") for m in resp.json().get("models", [])]
        except (httpx.HTTPError, ValueError) as exc:
            raise OllamaUnavailableError(f"Cannot reach Ollama at {self.base_url}") from exc

    # -------------------------------------------------------------------- chat
    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        json_mode: bool = True,
    ) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "num_ctx": settings.ollama_num_ctx},
        }
        if json_mode:
            payload["format"] = "json"
        try:
            resp = self._client.post("/api/chat", json=payload)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise OllamaUnavailableError(f"Cannot reach Ollama at {self.base_url}") from exc
        except httpx.TimeoutException as exc:
            raise OllamaError(f"Ollama timed out after {self.timeout:.0f}s (model '{model}')") from exc
        except httpx.HTTPError as exc:
            raise OllamaError(f"Ollama request failed: {exc}") from exc

        if resp.status_code == 404:
            raise OllamaError(f"Model '{model}' was not found in Ollama. Run: ollama pull {model}")
        if resp.status_code >= 400:
            raise OllamaError(f"Ollama returned HTTP {resp.status_code}: {resp.text[:300]}")
        try:
            content = (resp.json().get("message") or {}).get("content", "")
        except ValueError as exc:
            raise OllamaError("Ollama returned a non-JSON HTTP body") from exc
        if not content.strip():
            raise OllamaError(f"Model '{model}' returned an empty reply")
        return content

    # --------------------------------------------------------------- embeddings
    def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        """Embed ``texts`` with an Ollama embedding model (e.g. bge-m3). One vector per text."""
        if not texts:
            return []
        try:
            resp = self._client.post("/api/embed", json={"model": model, "input": texts})
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise OllamaUnavailableError(f"Cannot reach Ollama at {self.base_url}") from exc
        except httpx.TimeoutException as exc:
            raise OllamaError(f"Ollama timed out while embedding (model '{model}')") from exc
        except httpx.HTTPError as exc:
            raise OllamaError(f"Ollama request failed: {exc}") from exc
        if resp.status_code == 404:
            raise OllamaError(f"Embedding model '{model}' was not found in Ollama. Run: ollama pull {model}")
        if resp.status_code >= 400:
            raise OllamaError(f"Ollama returned HTTP {resp.status_code}: {resp.text[:300]}")
        try:
            vectors = resp.json().get("embeddings") or []
        except ValueError as exc:
            raise OllamaError("Ollama returned a non-JSON HTTP body") from exc
        if len(vectors) != len(texts) or not all(vectors):
            raise OllamaError(f"Model '{model}' returned {len(vectors)} embeddings for {len(texts)} texts")
        return vectors

    # ------------------------------------------------------------ streaming chat
    def chat_stream(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        num_ctx: Optional[int] = None,
        think: bool = False,
    ) -> Iterator[str]:
        """Yield the model's reply piece by piece. ``think=False`` turns off Qwen3's reasoning mode."""
        options: dict[str, Any] = {"temperature": temperature}
        if num_ctx:
            options["num_ctx"] = num_ctx
        payload: dict[str, Any] = {"model": model, "messages": messages, "stream": True, "options": options}
        send_think = True
        for _attempt in range(2):
            if send_think:
                payload["think"] = think
            else:
                payload.pop("think", None)
            try:
                with self._client.stream("POST", "/api/chat", json=payload) as resp:
                    if resp.status_code >= 400:
                        body = resp.read().decode("utf-8", "replace")[:300]
                        if resp.status_code == 404:
                            raise OllamaError(f"Model '{model}' was not found in Ollama. Run: ollama pull {model}")
                        if resp.status_code == 400 and send_think and "think" in body.lower():
                            send_think = False  # an older Ollama that rejects the field: retry without it
                            continue
                        raise OllamaError(f"Ollama returned HTTP {resp.status_code}: {body}")
                    for line in resp.iter_lines():
                        if not line.strip():
                            continue
                        try:
                            data = json.loads(line)
                        except ValueError:
                            continue
                        if data.get("error"):
                            raise OllamaError(str(data["error"])[:300])
                        piece = (data.get("message") or {}).get("content", "")
                        if piece:
                            yield piece
                        if data.get("done"):
                            return
                    return
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                raise OllamaUnavailableError(f"Cannot reach Ollama at {self.base_url}") from exc
            except httpx.TimeoutException as exc:
                raise OllamaError(f"Ollama timed out (model '{model}')") from exc
            except httpx.HTTPError as exc:
                raise OllamaError(f"Ollama request failed: {exc}") from exc

    def chat_validated(
        self,
        model: str,
        system: str,
        user: str,
        schema: Type[T],
        *,
        max_attempts: Optional[int] = None,
        temperature: float = 0.0,
    ) -> T:
        """Chat, parse the reply as JSON and validate it; re-ask with the error on failure."""
        attempts = max_attempts or settings.llm_max_attempts
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        last: Exception = JSONValidationError("no attempt made")
        for attempt in range(1, attempts + 1):
            raw = self.chat(model, messages, temperature=temperature)
            try:
                return json_validator.validate_model(json_validator.extract_json(raw), schema)
            except JSONValidationError as exc:
                last = exc
                log.warning("Model %s gave invalid JSON (attempt %d/%d): %s", model, attempt, attempts, exc)
                messages += [
                    {"role": "assistant", "content": raw[:4000]},
                    {
                        "role": "user",
                        "content": f"Your previous reply was invalid: {exc} "
                        "Reply again with ONLY one valid JSON object that matches the required schema.",
                    },
                ]
        raise last


# ----------------------------------------------------------------------- helpers
def json_size(obj: Any) -> int:
    return len(json.dumps(obj, ensure_ascii=False))


def _truncate_strings(obj: Any, cap: int) -> Any:
    if isinstance(obj, str):
        return obj if len(obj) <= cap else obj[:cap] + TRUNC_MARK
    if isinstance(obj, list):
        return [_truncate_strings(x, cap) for x in obj]
    if isinstance(obj, dict):
        return {k: _truncate_strings(v, cap) for k, v in obj.items()}
    return obj


def shrink_to_budget(payload: Any, budget: int) -> tuple[Any, bool]:
    """Shorten the longest strings until the JSON fits ``budget`` characters.

    Returns ``(payload, was_truncated)``. Long strings are cut uniformly so every
    section keeps a representative head rather than dropping whole sections.
    """
    if json_size(payload) <= budget:
        return payload, False
    candidate = payload
    for cap in (8000, 4000, 2000, 1000, 600, 300, 150, 80):
        candidate = _truncate_strings(payload, cap)
        if json_size(candidate) <= budget:
            break
    return candidate, True
