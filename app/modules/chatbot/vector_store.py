"""Qdrant: stores and retrieves document chunks.

Uses a Qdrant server when ``QDRANT_URL`` is set, otherwise embedded storage in
``QDRANT_PATH`` (no extra service to install; one API process only). ``QDRANT_PATH=:memory:``
keeps everything in RAM (used by the tests).
"""
from __future__ import annotations

import logging
import threading
from typing import Any, Callable, Optional, TypeVar

from qdrant_client import QdrantClient
from qdrant_client import models as qm

from .models.chat_models import Chunk, ChatSettings, RetrievedChunk, VectorStoreError, chat_settings

log = logging.getLogger(__name__)
T = TypeVar("T")
UPSERT_BATCH = 64


class QdrantStore:
    def __init__(self, settings: Optional[ChatSettings] = None, client: Optional[QdrantClient] = None) -> None:
        self.settings = settings or chat_settings
        self._client = client
        self._lock = threading.RLock()  # embedded mode is not safe for concurrent use

    # ------------------------------------------------------------------ plumbing
    @property
    def collection(self) -> str:
        return self.settings.qdrant_collection

    def _get_client(self) -> QdrantClient:
        if self._client is None:
            s = self.settings
            if s.qdrant_url:
                self._client = QdrantClient(url=s.qdrant_url, api_key=s.qdrant_api_key, timeout=30)
            elif s.qdrant_path == ":memory:":
                self._client = QdrantClient(":memory:")
            else:
                self._client = QdrantClient(path=s.qdrant_path)
        return self._client

    def _call(self, what: str, fn: Callable[[QdrantClient], T]) -> T:
        with self._lock:
            try:
                return fn(self._get_client())
            except VectorStoreError:
                raise
            except Exception as exc:  # noqa: BLE001 - qdrant raises many different types
                where = self.settings.qdrant_url or self.settings.qdrant_path
                raise VectorStoreError(f"Qdrant error while {what} ({where}): {str(exc)[:300]}") from exc

    def close(self) -> None:
        with self._lock:
            if self._client is not None:
                self._client.close()
                self._client = None

    # ------------------------------------------------------------------ operations
    def ping(self) -> bool:
        try:
            self._call("checking the connection", lambda c: c.get_collections())
            return True
        except VectorStoreError:
            return False

    def ensure_collection(self, dim: int) -> None:
        def run(c: QdrantClient) -> None:
            if c.collection_exists(self.collection):
                size = c.get_collection(self.collection).config.params.vectors.size  # type: ignore[union-attr]
                if size != dim:
                    raise VectorStoreError(
                        f"Collection '{self.collection}' stores {size}-dimension vectors but the embedding model "
                        f"produces {dim}. Set a different QDRANT_COLLECTION, or delete the old collection."
                    )
                return
            c.create_collection(
                self.collection, vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE)
            )
            if self.settings.qdrant_url:  # speeds up filtering by document; embedded mode ignores indexes
                try:
                    c.create_payload_index(self.collection, "doc_id", qm.PayloadSchemaType.KEYWORD)
                except Exception:  # noqa: BLE001
                    log.debug("payload index not created", exc_info=True)

        self._call("preparing the collection", run)

    @staticmethod
    def _doc_filter(doc_ids: list[str]) -> qm.Filter:
        return qm.Filter(must=[qm.FieldCondition(key="doc_id", match=qm.MatchAny(any=doc_ids))])

    def delete_document(self, doc_id: str) -> None:
        def run(c: QdrantClient) -> None:
            if c.collection_exists(self.collection):
                c.delete(self.collection, points_selector=qm.FilterSelector(filter=self._doc_filter([doc_id])))

        self._call("removing a document", run)

    def replace_document(self, doc_id: str, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        """Remove the document's old points and store the new ones."""
        if len(chunks) != len(vectors):
            raise VectorStoreError("chunk and vector counts differ")
        if not chunks:
            self.delete_document(doc_id)
            return
        self.ensure_collection(len(vectors[0]))

        def run(c: QdrantClient) -> None:
            c.delete(self.collection, points_selector=qm.FilterSelector(filter=self._doc_filter([doc_id])))
            for start in range(0, len(chunks), UPSERT_BATCH):
                batch = [
                    qm.PointStruct(id=ch.chunk_id, vector=vec, payload=ch.payload())
                    for ch, vec in zip(chunks[start : start + UPSERT_BATCH], vectors[start : start + UPSERT_BATCH])
                ]
                c.upsert(self.collection, points=batch, wait=True)

        self._call("storing chunks", run)

    def search(
        self, vector: list[float], top_k: int, min_score: float, doc_ids: Optional[list[str]] = None
    ) -> list[RetrievedChunk]:
        def run(c: QdrantClient) -> list[RetrievedChunk]:
            if not c.collection_exists(self.collection):
                return []
            result = c.query_points(
                self.collection,
                query=vector,
                limit=top_k,
                score_threshold=min_score,
                query_filter=self._doc_filter(doc_ids) if doc_ids else None,
                with_payload=True,
            )
            return [RetrievedChunk(payload=dict(p.payload or {}), score=float(p.score)) for p in result.points]

        return self._call("searching", run)

    def count(self, doc_id: Optional[str] = None) -> int:
        def run(c: QdrantClient) -> int:
            if not c.collection_exists(self.collection):
                return 0
            flt = self._doc_filter([doc_id]) if doc_id else None
            return c.count(self.collection, count_filter=flt, exact=True).count

        return self._call("counting", run)
