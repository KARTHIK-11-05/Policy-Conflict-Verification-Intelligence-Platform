"""
Embedding service — orchestrates DB ↔ vector store for clause embeddings.

Responsibilities:
  - Embed a batch of clauses (from DB) and persist to ClauseEmbedding table + vector store
  - compute_similarity(clause_id) → top-K similar clauses with latency logging
  - Cache embeddings in DB (ClauseEmbedding) to avoid re-computation
"""

from __future__ import annotations

import time

import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_service.embeddings.pipeline import embed_texts, cosine_similarity
from ai_service.embeddings.vector_store import get_vector_store, SearchResult
from app.core.config import get_settings
from app.core.logging import get_logger
from app.db.models import Clause, ClauseEmbedding

settings = get_settings()
logger = get_logger(__name__)


# ── Embed & store a version's clauses ─────────────────────────────────────────

async def embed_version_clauses(
    db: AsyncSession,
    version_id: str,
    force: bool = False,
) -> dict:
    """
    Compute and persist embeddings for all clauses in a PolicyVersion.
    Skips clauses that already have a cached embedding (unless force=True).

    Returns summary dict with counts and total latency.
    """
    # Fetch clauses
    result = await db.execute(select(Clause).where(Clause.version_id == version_id))
    clauses: list[Clause] = list(result.scalars().all())

    if not clauses:
        return {"version_id": version_id, "embedded": 0, "skipped": 0, "latency_ms": 0}

    # Identify which need embedding
    if not force:
        embedded_ids_q = await db.execute(
            select(ClauseEmbedding.clause_id).where(
                ClauseEmbedding.clause_id.in_([c.id for c in clauses])
            )
        )
        already_embedded = set(embedded_ids_q.scalars().all())
        to_embed = [c for c in clauses if c.id not in already_embedded]
    else:
        to_embed = clauses

    if not to_embed:
        logger.info("all_clauses_already_embedded", version_id=version_id, count=len(clauses))
        return {"version_id": version_id, "embedded": 0, "skipped": len(clauses), "latency_ms": 0}

    # Batch embed
    t0 = time.perf_counter()
    texts = [c.text for c in to_embed]
    vectors: np.ndarray = embed_texts(texts)
    embed_ms = (time.perf_counter() - t0) * 1000

    # Persist to DB and vector store
    store = get_vector_store()
    for clause, vector in zip(to_embed, vectors):
        vec_list = vector.tolist()

        # DB record
        db_emb = ClauseEmbedding(
            clause_id=clause.id,
            model_name=settings.EMBEDDING_MODEL,
            dimension=len(vec_list),
            vector=vec_list,
        )
        db.add(db_emb)

        # Vector store
        store.upsert(clause.id, vector)

    await db.flush()

    total_ms = (time.perf_counter() - t0) * 1000
    logger.info(
        "version_embedded",
        version_id=version_id,
        count=len(to_embed),
        embed_ms=round(embed_ms, 1),
        total_ms=round(total_ms, 1),
    )
    return {
        "version_id": version_id,
        "embedded": len(to_embed),
        "skipped": len(clauses) - len(to_embed),
        "latency_ms": round(total_ms, 2),
    }


# ── Similarity search ─────────────────────────────────────────────────────────

async def compute_similarity(
    db: AsyncSession,
    clause_id: str,
    top_k: int = 10,
) -> dict:
    """
    Return the top-K most similar clauses to a given clause_id.
    Uses the cached DB embedding (falls back to re-computing if missing).
    """
    t0 = time.perf_counter()

    # Load query embedding from DB cache
    result = await db.execute(
        select(ClauseEmbedding).where(ClauseEmbedding.clause_id == clause_id)
    )
    db_emb: ClauseEmbedding | None = result.scalar_one_or_none()

    if db_emb is None:
        # Fallback: re-embed on-the-fly
        clause_q = await db.execute(select(Clause).where(Clause.id == clause_id))
        clause = clause_q.scalar_one_or_none()
        if not clause:
            raise ValueError(f"Clause {clause_id!r} not found")
        from ai_service.embeddings.pipeline import embed_single
        query_vector = embed_single(clause.text)
        logger.info("embedding_computed_on_the_fly", clause_id=clause_id)
    else:
        query_vector = np.array(db_emb.vector, dtype=np.float32)

    # Vector store search
    store = get_vector_store()
    raw_results: list[SearchResult] = store.search(query_vector, top_k=top_k + 1)  # +1 to exclude self

    # Filter out the query clause itself
    filtered = [r for r in raw_results if r.clause_id != clause_id][:top_k]

    latency_ms = (time.perf_counter() - t0) * 1000
    logger.info(
        "similarity_search_complete",
        clause_id=clause_id,
        top_k=top_k,
        results=len(filtered),
        latency_ms=round(latency_ms, 2),
    )

    return {
        "clause_id": clause_id,
        "top_k": top_k,
        "results": [{"clause_id": r.clause_id, "score": round(r.score, 6)} for r in filtered],
        "latency_ms": round(latency_ms, 2),
    }
