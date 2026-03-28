"""
Benchmark API endpoints.

POST /benchmark/{version_id}/run      → Run cross-org similarity benchmark (Admin)
GET  /benchmark/{version_id}/rankings → Get stored top-K rankings
GET  /benchmark/{version_id}/compare  → Side-by-side comparison of two versions
DELETE /benchmark/{version_id}/cache  → Invalidate Redis cache for a version
"""

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dependencies import get_current_user, require_admin
from app.core.logging import get_logger
from app.db.models import User
from app.db.models.ranking import PolicyRanking
from app.db.session import get_db
from app.services.benchmark_service import benchmark_version, _cache_key

router = APIRouter()
logger = get_logger(__name__)


class BenchmarkRequest(BaseModel):
    top_k: int = 10
    comparison_method: str = "mean_pooling"   # "mean_pooling" | "max_sim" | "centroid"
    overwrite: bool = False
    cache_ttl: int = 300     # seconds


@router.post(
    "/{version_id}/run",
    summary="Run cross-org policy similarity benchmark (Admin only)",
    status_code=status.HTTP_200_OK,
)
async def run_benchmark(
    version_id: str,
    payload: BenchmarkRequest,
    db: AsyncSession = Depends(get_db),
    _: User = Depends(require_admin),
):
    """
    Computes the top-K most similar PolicyVersions to the given version
    across all organisations using embedding comparison.

    Methods:
      - mean_pooling: cosine similarity of mean clause embeddings (fast)
      - max_sim:      max similarity over all clause pairs (finds any overlap)
      - centroid:     alias for mean_pooling
    """
    if payload.comparison_method not in ("mean_pooling", "max_sim", "centroid"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="comparison_method must be one of: mean_pooling, max_sim, centroid",
        )

    try:
        result = await benchmark_version(
            db,
            source_version_id=version_id,
            top_k=payload.top_k,
            comparison_method=payload.comparison_method,
            overwrite=payload.overwrite,
            cache_ttl=payload.cache_ttl,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    return result


@router.get(
    "/{version_id}/rankings",
    summary="Get stored top-K similarity rankings for a version",
)
async def get_rankings(
    version_id: str,
    comparison_method: str = Query("mean_pooling"),
    limit: int = Query(10, ge=1, le=50),
    db: AsyncSession = Depends(get_db),
    _: User = Depends(get_current_user),
):
    """Returns stored rankings from the DB without re-running the benchmark."""
    result = await db.execute(
        select(PolicyRanking)
        .where(
            PolicyRanking.source_version_id == version_id,
            PolicyRanking.comparison_method == comparison_method,
        )
        .order_by(PolicyRanking.rank)
        .limit(limit)
    )
    rankings = result.scalars().all()

    if not rankings:
        raise HTTPException(
            status_code=404,
            detail="No rankings found. Run POST /benchmark/{version_id}/run first.",
        )

    return {
        "source_version_id": version_id,
        "comparison_method": comparison_method,
        "count": len(rankings),
        "rankings": [
            {
                "rank": r.rank,
                "target_version_id": r.target_version_id,
                "similarity_score": r.similarity_score,
                "embedding_method": r.embedding_method,
                "comparison_method": r.comparison_method,
            }
            for r in rankings
        ],
    }


@router.get(
    "/compare",
    summary="Side-by-side structural comparison of two policy versions",
)
async def compare_versions(
    version_a: str = Query(..., description="First version ID"),
    version_b: str = Query(..., description="Second version ID"),
    db: AsyncSession = Depends(get_db),
    _: User = Depends(get_current_user),
):
    """
    Returns stored mean_pooling similarity between two specific versions.
    If no stored ranking exists, returns None (run /run first).
    """
    result_ab = await db.execute(
        select(PolicyRanking).where(
            PolicyRanking.source_version_id == version_a,
            PolicyRanking.target_version_id == version_b,
        )
    )
    result_ba = await db.execute(
        select(PolicyRanking).where(
            PolicyRanking.source_version_id == version_b,
            PolicyRanking.target_version_id == version_a,
        )
    )
    rec_ab = result_ab.scalar_one_or_none()
    rec_ba = result_ba.scalar_one_or_none()

    return {
        "version_a": version_a,
        "version_b": version_b,
        "a_to_b": {
            "rank": rec_ab.rank,
            "similarity_score": rec_ab.similarity_score,
            "method": rec_ab.comparison_method,
        } if rec_ab else None,
        "b_to_a": {
            "rank": rec_ba.rank,
            "similarity_score": rec_ba.similarity_score,
            "method": rec_ba.comparison_method,
        } if rec_ba else None,
    }


@router.delete(
    "/{version_id}/cache",
    summary="Invalidate the Redis benchmark cache for a version (Admin only)",
)
async def invalidate_cache(
    version_id: str,
    _: User = Depends(require_admin),
):
    """Clears cached rankings so the next /run call re-computes fresh results."""
    from app.services.benchmark_service import _get_redis
    r = _get_redis()
    cleared = 0
    if r:
        for method in ("mean_pooling", "max_sim", "centroid"):
            for k in range(1, 51):
                key = _cache_key(version_id, method, k)
                cleared += r.delete(key)

    return {
        "version_id": version_id,
        "cache_cleared": cleared > 0,
        "keys_deleted": cleared,
    }
