"""
Embedding API endpoints.

POST /embeddings/{version_id}/embed   → Trigger embedding for a version (Admin)
GET  /embeddings/{version_id}/status  → Check embedding status
POST /embeddings/similarity           → Compute top-K similar clauses
GET  /embeddings/{version_id}/matrix  → Return pairwise similarity matrix
"""

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, status
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dependencies import get_current_user, require_admin
from app.core.logging import get_logger
from app.db.models import Clause, ClauseEmbedding, PolicyVersion, User
from app.db.session import get_db
from app.services.embedding_service import compute_similarity, embed_version_clauses

router = APIRouter()
logger = get_logger(__name__)


class SimilarityRequest(BaseModel):
    clause_id: str
    top_k: int = 10


@router.post(
    "/{version_id}/embed",
    summary="Trigger clause embedding for a policy version (Admin only)",
    status_code=status.HTTP_202_ACCEPTED,
)
async def trigger_embedding(
    version_id: str,
    force: bool = Query(False, description="Re-embed even if already cached"),
    background_tasks: BackgroundTasks = BackgroundTasks(),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_admin),
):
    """
    Enqueues embedding of all clauses in a version.
    Uses FastAPI BackgroundTasks for lightweight async; for large policies
    this delegates to Celery (embedding_tasks.embed_version).
    """
    result = await db.execute(select(PolicyVersion).where(PolicyVersion.id == version_id))
    version = result.scalar_one_or_none()
    if not version:
        raise HTTPException(status_code=404, detail="PolicyVersion not found")

    # For smaller payloads, run directly; dispatch to Celery for large batches
    async def _run_embedding():
        async with db.get_bind().connect() as conn:
            pass  # connection validation

    # Count clauses first to decide sync vs async dispatch
    count_q = await db.execute(
        select(Clause).where(Clause.version_id == version_id)
    )
    clause_count = len(count_q.scalars().all())

    if clause_count <= 100:
        # Run synchronously in background (FastAPI BackgroundTasks)
        background_tasks.add_task(
            _embed_in_background, version_id=version_id, force=force
        )
        return {
            "status": "accepted",
            "version_id": version_id,
            "clause_count": clause_count,
            "mode": "background",
            "message": "Embedding started in background. Check /status for progress.",
        }
    else:
        # Dispatch to Celery worker
        from app.services.embedding_tasks import embed_version as celery_embed
        task = celery_embed.delay(version_id, force=force)
        return {
            "status": "queued",
            "version_id": version_id,
            "clause_count": clause_count,
            "task_id": task.id,
            "mode": "celery",
            "message": "Large policy dispatched to Celery worker.",
        }


async def _embed_in_background(version_id: str, force: bool) -> None:
    """Helper coroutine for FastAPI BackgroundTasks."""
    from app.db.session import AsyncSessionLocal
    async with AsyncSessionLocal() as db:
        try:
            await embed_version_clauses(db, version_id, force=force)
            await db.commit()
        except Exception as exc:
            logger.error("background_embedding_failed", version_id=version_id, error=str(exc))
            await db.rollback()


@router.get("/{version_id}/status", summary="Check embedding status for a version")
async def embedding_status(version_id: str, db: AsyncSession = Depends(get_db)):
    """Returns total clauses vs embedded clauses for a version."""
    clauses_q = await db.execute(select(Clause).where(Clause.version_id == version_id))
    clauses = clauses_q.scalars().all()

    if not clauses:
        raise HTTPException(status_code=404, detail="No clauses found for this version")

    clause_ids = [c.id for c in clauses]
    embedded_q = await db.execute(
        select(ClauseEmbedding.clause_id).where(ClauseEmbedding.clause_id.in_(clause_ids))
    )
    embedded_ids = set(embedded_q.scalars().all())

    total = len(clauses)
    embedded = len(embedded_ids)
    return {
        "version_id": version_id,
        "total_clauses": total,
        "embedded": embedded,
        "pending": total - embedded,
        "progress_pct": round(embedded / max(total, 1) * 100, 1),
        "complete": embedded == total,
    }


@router.post("/similarity", summary="Compute top-K similar clauses for a given clause")
async def similarity_search(
    payload: SimilarityRequest,
    db: AsyncSession = Depends(get_db),
    _: User = Depends(get_current_user),
):
    """
    Returns the top-K most semantically similar clauses.
    Requires the clause to have an embedding cached in DB or Qdrant.
    """
    try:
        result = await compute_similarity(db, payload.clause_id, top_k=payload.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return result


@router.get("/{version_id}/matrix", summary="Pairwise similarity matrix for a version's clauses")
async def similarity_matrix(
    version_id: str,
    limit: int = Query(50, ge=2, le=200, description="Max clauses to include"),
    db: AsyncSession = Depends(get_db),
    _: User = Depends(require_admin),
):
    """
    Returns an N×N cosine similarity matrix for the first `limit` embedded
    clauses in a version. Used for visualisation and research.
    """
    import time
    import numpy as np
    from ai_service.embeddings.pipeline import pairwise_cosine_matrix

    t0 = time.perf_counter()
    emb_q = await db.execute(
        select(ClauseEmbedding)
        .join(Clause, ClauseEmbedding.clause_id == Clause.id)
        .where(Clause.version_id == version_id)
        .limit(limit)
    )
    embeddings_rows = emb_q.scalars().all()

    if len(embeddings_rows) < 2:
        raise HTTPException(status_code=400, detail="Need at least 2 embedded clauses for a matrix")

    ids = [e.clause_id for e in embeddings_rows]
    matrix = pairwise_cosine_matrix(
        np.array([e.vector for e in embeddings_rows], dtype=np.float32)
    )

    latency_ms = (time.perf_counter() - t0) * 1000
    return {
        "version_id": version_id,
        "clause_count": len(ids),
        "clause_ids": ids,
        "matrix": matrix.tolist(),
        "latency_ms": round(latency_ms, 2),
    }
