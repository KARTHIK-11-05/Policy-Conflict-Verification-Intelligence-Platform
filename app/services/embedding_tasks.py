"""
Celery async tasks for embedding pipeline.
These run in background workers (queue: 'embeddings').
"""

from celery import shared_task

from app.core.logging import get_logger

logger = get_logger(__name__)


@shared_task(
    name="app.services.embedding_tasks.embed_version",
    queue="embeddings",
    bind=True,
    max_retries=3,
    default_retry_delay=30,
)
def embed_version(self, version_id: str, force: bool = False) -> dict:
    """
    Background task: embed all clauses in a PolicyVersion.
    Called after segmentation completes.
    """
    import asyncio
    from sqlalchemy.ext.asyncio import AsyncSession
    from app.db.session import AsyncSessionLocal
    from app.services.embedding_service import embed_version_clauses

    async def _run():
        async with AsyncSessionLocal() as db:
            try:
                result = await embed_version_clauses(db, version_id, force=force)
                await db.commit()
                return result
            except Exception as exc:
                await db.rollback()
                raise exc

    try:
        return asyncio.run(_run())
    except Exception as exc:
        logger.error("embed_version_task_failed", version_id=version_id, error=str(exc))
        raise self.retry(exc=exc)


@shared_task(
    name="app.services.embedding_tasks.embed_single_clause",
    queue="embeddings",
    bind=True,
    max_retries=2,
)
def embed_single_clause(self, clause_id: str) -> dict:
    """
    Background task: embed a single clause (e.g. after edit).
    """
    import asyncio
    from app.db.session import AsyncSessionLocal
    from sqlalchemy import select
    from app.db.models import Clause, ClauseEmbedding
    from ai_service.embeddings.pipeline import embed_single
    from ai_service.embeddings.vector_store import get_vector_store
    from app.core.config import get_settings
    settings = get_settings()

    async def _run():
        async with AsyncSessionLocal() as db:
            result = await db.execute(select(Clause).where(Clause.id == clause_id))
            clause = result.scalar_one_or_none()
            if not clause:
                return {"error": f"Clause {clause_id} not found"}

            vector = embed_single(clause.text)
            store = get_vector_store()
            store.upsert(clause_id, vector)

            db_emb = ClauseEmbedding(
                clause_id=clause_id,
                model_name=settings.EMBEDDING_MODEL,
                dimension=len(vector),
                vector=vector.tolist(),
            )
            db.add(db_emb)
            await db.commit()
            return {"clause_id": clause_id, "status": "embedded"}

    try:
        return asyncio.run(_run())
    except Exception as exc:
        raise self.retry(exc=exc)
