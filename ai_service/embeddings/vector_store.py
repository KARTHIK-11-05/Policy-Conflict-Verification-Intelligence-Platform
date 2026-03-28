"""
Vector store abstraction — Qdrant (primary) with FAISS in-memory fallback.

Strategy pattern:
  VectorStore (abstract)
    ├── QdrantStore   — uses local/remote Qdrant instance
    └── FAISSStore    — in-process FAISS flat-L2 index (no external deps)

The active store is selected by `USE_QDRANT` env flag via `get_vector_store()`.
"""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from app.core.config import get_settings
from app.core.logging import get_logger

settings = get_settings()
logger = get_logger(__name__)


@dataclass
class SearchResult:
    clause_id: str
    score: float          # cosine similarity (higher = more similar)
    payload: dict | None = None


# ── Abstract Interface ────────────────────────────────────────────────────────

class VectorStore(ABC):
    @abstractmethod
    def upsert(self, clause_id: str, vector: np.ndarray) -> None: ...

    @abstractmethod
    def search(self, query_vector: np.ndarray, top_k: int = 10) -> list[SearchResult]: ...

    @abstractmethod
    def delete(self, clause_id: str) -> None: ...

    @abstractmethod
    def count(self) -> int: ...


# ── Qdrant Implementation ─────────────────────────────────────────────────────

class QdrantStore(VectorStore):
    """
    Stores and searches embeddings using Qdrant.
    Collection is created automatically if it doesn't exist.
    """

    def __init__(self):
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, VectorParams

        self._client = QdrantClient(host=settings.QDRANT_HOST, port=settings.QDRANT_PORT)
        self._collection = settings.QDRANT_COLLECTION
        self._dim = settings.EMBEDDING_DIMENSION

        # Ensure collection exists
        existing = [c.name for c in self._client.get_collections().collections]
        if self._collection not in existing:
            self._client.create_collection(
                collection_name=self._collection,
                vectors_config=VectorParams(size=self._dim, distance=Distance.COSINE),
            )
            logger.info("qdrant_collection_created", name=self._collection, dim=self._dim)

    def upsert(self, clause_id: str, vector: np.ndarray) -> None:
        from qdrant_client.models import PointStruct

        self._client.upsert(
            collection_name=self._collection,
            points=[
                PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_DNS, clause_id)),
                    vector=vector.tolist(),
                    payload={"clause_id": clause_id},
                )
            ],
        )

    def search(self, query_vector: np.ndarray, top_k: int = 10) -> list[SearchResult]:
        hits = self._client.search(
            collection_name=self._collection,
            query_vector=query_vector.tolist(),
            limit=top_k,
            with_payload=True,
        )
        return [
            SearchResult(
                clause_id=h.payload["clause_id"],
                score=h.score,
                payload=h.payload,
            )
            for h in hits
        ]

    def delete(self, clause_id: str) -> None:
        from qdrant_client.models import Filter, FieldCondition, MatchValue
        self._client.delete(
            collection_name=self._collection,
            points_selector=Filter(
                must=[FieldCondition(key="clause_id", match=MatchValue(value=clause_id))]
            ),
        )

    def count(self) -> int:
        return self._client.count(self._collection).count


# ── FAISS Fallback Implementation ─────────────────────────────────────────────

class FAISSStore(VectorStore):
    """
    In-memory FAISS flat L2 index as a zero-dependency fallback.
    Data is NOT persisted across restarts (acceptable for dev/testing).
    """

    def __init__(self):
        import faiss

        self._dim = settings.EMBEDDING_DIMENSION
        self._index = faiss.IndexFlatIP(self._dim)   # inner product = cosine for unit vecs
        self._id_map: list[str] = []                 # positional mapping: faiss_idx → clause_id
        logger.info("faiss_store_initialised", dim=self._dim)

    def upsert(self, clause_id: str, vector: np.ndarray) -> None:
        import faiss

        v = vector.reshape(1, -1).astype(np.float32)
        faiss.normalize_L2(v)

        if clause_id in self._id_map:
            # FAISS flat index doesn't support in-place update — skip duplicates
            return

        self._index.add(v)
        self._id_map.append(clause_id)

    def search(self, query_vector: np.ndarray, top_k: int = 10) -> list[SearchResult]:
        import faiss

        if self._index.ntotal == 0:
            return []

        q = query_vector.reshape(1, -1).astype(np.float32)
        faiss.normalize_L2(q)
        k = min(top_k, self._index.ntotal)
        scores, indices = self._index.search(q, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append(SearchResult(clause_id=self._id_map[idx], score=float(score)))
        return results

    def delete(self, clause_id: str) -> None:
        # FAISSFlatIndex doesn't support deletion; rebuild is needed in production.
        logger.warning("faiss_delete_not_supported", clause_id=clause_id)

    def count(self) -> int:
        return self._index.ntotal


# ── Factory ───────────────────────────────────────────────────────────────────

_store: VectorStore | None = None


def get_vector_store() -> VectorStore:
    """Return the active vector store singleton (Qdrant or FAISS)."""
    global _store
    if _store is None:
        if settings.USE_QDRANT:
            try:
                _store = QdrantStore()
                logger.info("vector_store_active", backend="qdrant")
            except Exception as exc:
                logger.warning("qdrant_unavailable_using_faiss", error=str(exc))
                _store = FAISSStore()
        else:
            _store = FAISSStore()
            logger.info("vector_store_active", backend="faiss")
    return _store
