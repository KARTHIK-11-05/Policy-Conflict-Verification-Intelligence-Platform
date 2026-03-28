"""
Cross-org policy benchmarking service.

Algorithm:
  1. Compute a single representative embedding per PolicyVersion
     (mean-pool all clause embeddings = "document centroid")
  2. Rank all other versions by cosine similarity to the query version
  3. Return top-K ranked versions with similarity scores
  4. Persist rankings to PolicyRanking table
  5. Cache results in Redis (TTL configurable)

Comparison methods:
  - mean_pooling  : cosine(mean(A), mean(B))  — fast, smooth
  - max_sim       : max over all clause pairs  — catches any single overlap
  - centroid      : alias for mean_pooling (keeps API surface consistent)
"""

from __future__ import annotations

import json
import time
from typing import Literal

import numpy as np
from sqlalchemy import select, delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.logging import get_logger
from app.db.models import Clause, ClauseEmbedding, PolicyVersion
from app.db.models.ranking import PolicyRanking

settings = get_settings()
logger = get_logger(__name__)

ComparisonMethod = Literal["mean_pooling", "max_sim", "centroid"]

# ── Redis cache helpers ───────────────────────────────────────────────────────

def _cache_key(version_id: str, method: str, top_k: int) -> str:
    return f"benchmark:{version_id}:{method}:{top_k}"


def _get_redis():
    try:
        import redis as redis_lib
        return redis_lib.Redis.from_url(settings.REDIS_URL, decode_responses=True)
    except Exception:
        return None


def _cache_get(key: str) -> list | None:
    r = _get_redis()
    if r is None:
        return None
    try:
        val = r.get(key)
        return json.loads(val) if val else None
    except Exception:
        return None


def _cache_set(key: str, value: list, ttl: int = 300) -> None:
    r = _get_redis()
    if r is None:
        return
    try:
        r.setex(key, ttl, json.dumps(value))
    except Exception as exc:
        logger.warning("redis_cache_set_failed", key=key, error=str(exc))


# ── Version centroid computation ──────────────────────────────────────────────

async def _load_version_centroid(
    db: AsyncSession,
    version_id: str,
) -> np.ndarray | None:
    """
    Load mean-pooled clause embedding (centroid) for a PolicyVersion.
    Returns None if the version has no embeddings.
    """
    emb_q = await db.execute(
        select(ClauseEmbedding)
        .join(Clause, ClauseEmbedding.clause_id == Clause.id)
        .where(Clause.version_id == version_id)
    )
    embeddings = emb_q.scalars().all()
    if not embeddings:
        return None

    matrix = np.array([e.vector for e in embeddings], dtype=np.float32)
    centroid = matrix.mean(axis=0)
    norm = np.linalg.norm(centroid)
    if norm > 0:
        centroid /= norm
    return centroid


async def _load_all_version_embeddings(
    db: AsyncSession,
    version_id: str,
) -> np.ndarray | None:
    """Return all clause embeddings for a version as a matrix (N×D)."""
    emb_q = await db.execute(
        select(ClauseEmbedding)
        .join(Clause, ClauseEmbedding.clause_id == Clause.id)
        .where(Clause.version_id == version_id)
    )
    embeddings = emb_q.scalars().all()
    if not embeddings:
        return None
    return np.array([e.vector for e in embeddings], dtype=np.float32)


def _max_sim_score(mat_a: np.ndarray, mat_b: np.ndarray) -> float:
    """
    Max-similarity: for each clause in A, find max cosine sim to any clause in B,
    then average across A clauses. Captures any single strong overlap.
    """
    sim_matrix = mat_a @ mat_b.T   # (|A| × |B|)
    max_per_clause_a = sim_matrix.max(axis=1)
    return float(max_per_clause_a.mean())


# ── Main benchmark function ───────────────────────────────────────────────────

async def benchmark_version(
    db: AsyncSession,
    source_version_id: str,
    top_k: int = 10,
    comparison_method: ComparisonMethod = "mean_pooling",
    overwrite: bool = False,
    cache_ttl: int = 300,
) -> dict:
    """
    Rank all PolicyVersions (with embeddings) by similarity to source_version_id.

    Returns:
        {
          "source_version_id": ...,
          "method": ...,
          "top_k": ...,
          "rankings": [{target_version_id, rank, similarity_score, policy_title, organisation}, ...],
          "latency_ms": ...,
          "from_cache": bool,
        }
    """
    cache_key = _cache_key(source_version_id, comparison_method, top_k)

    # Cache hit
    cached = _cache_get(cache_key)
    if cached and not overwrite:
        logger.info("benchmark_cache_hit", version_id=source_version_id)
        return {
            "source_version_id": source_version_id,
            "method": comparison_method,
            "top_k": top_k,
            "rankings": cached,
            "from_cache": True,
            "latency_ms": 0,
        }

    t_start = time.perf_counter()

    # Validate source version
    vq = await db.execute(select(PolicyVersion).where(PolicyVersion.id == source_version_id))
    source_version = vq.scalar_one_or_none()
    if not source_version:
        raise ValueError(f"PolicyVersion {source_version_id!r} not found")

    # Load source embeddings
    if comparison_method == "max_sim":
        source_mat = await _load_all_version_embeddings(db, source_version_id)
        if source_mat is None:
            raise ValueError("Source version has no embeddings. Run /embed first.")
    else:
        source_centroid = await _load_version_centroid(db, source_version_id)
        if source_centroid is None:
            raise ValueError("Source version has no embeddings. Run /embed first.")

    # Get all other versions that have at least one embedding
    subq = (
        select(Clause.version_id.distinct())
        .join(ClauseEmbedding, ClauseEmbedding.clause_id == Clause.id)
        .where(Clause.version_id != source_version_id)
    )
    target_ids_q = await db.execute(subq)
    target_version_ids = target_ids_q.scalars().all()

    if not target_version_ids:
        return {
            "source_version_id": source_version_id,
            "method": comparison_method,
            "top_k": top_k,
            "rankings": [],
            "from_cache": False,
            "latency_ms": 0,
        }

    # Score each candidate
    scores: list[tuple[str, float]] = []
    for tvid in target_version_ids:
        if comparison_method == "max_sim":
            target_mat = await _load_all_version_embeddings(db, tvid)
            if target_mat is None:
                continue
            score = _max_sim_score(source_mat, target_mat)
        else:
            # mean_pooling / centroid
            target_centroid = await _load_version_centroid(db, tvid)
            if target_centroid is None:
                continue
            score = float(np.dot(source_centroid, target_centroid))

        scores.append((tvid, score))

    # Sort and take top-K
    scores.sort(key=lambda x: x[1], reverse=True)
    top_scores = scores[:top_k]

    # Load policy metadata for each target version
    rankings = []
    for rank, (tvid, score) in enumerate(top_scores, start=1):
        tv_q = await db.execute(select(PolicyVersion).where(PolicyVersion.id == tvid))
        tv = tv_q.scalar_one_or_none()
        title = org = None
        if tv and tv.policy:
            title = tv.policy.title
            org = tv.policy.organisation
        rankings.append({
            "rank": rank,
            "target_version_id": tvid,
            "similarity_score": round(score, 6),
            "policy_title": title,
            "organisation": org,
        })

    # Persist to DB
    if overwrite:
        await db.execute(
            delete(PolicyRanking).where(
                PolicyRanking.source_version_id == source_version_id,
                PolicyRanking.comparison_method == comparison_method,
            )
        )
        await db.flush()

    for entry in rankings:
        rec = PolicyRanking(
            source_version_id=source_version_id,
            target_version_id=entry["target_version_id"],
            rank=entry["rank"],
            similarity_score=entry["similarity_score"],
            embedding_method=settings.EMBEDDING_MODEL,
            comparison_method=comparison_method,
        )
        db.add(rec)
    await db.flush()

    latency_ms = round((time.perf_counter() - t_start) * 1000, 2)

    result = {
        "source_version_id": source_version_id,
        "method": comparison_method,
        "top_k": top_k,
        "total_candidates": len(scores),
        "rankings": rankings,
        "from_cache": False,
        "latency_ms": latency_ms,
    }

    # Cache the rankings list
    _cache_set(cache_key, rankings, ttl=cache_ttl)

    logger.info(
        "benchmark_complete",
        version_id=source_version_id,
        candidates=len(scores),
        top_k=len(rankings),
        method=comparison_method,
        latency_ms=latency_ms,
    )
    return result
