"""
Conflict analysis API endpoints.

POST /conflicts/{version_id}/analyse  → Run conflict analysis (Admin)
GET  /conflicts/{version_id}          → List conflict records for a version
GET  /conflicts/{version_id}/summary  → Aggregated stats
"""

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dependencies import get_current_user, require_admin
from app.core.logging import get_logger
from app.db.models import ConflictRecord, User
from app.db.models.analysis import ClassifierMode
from app.db.session import get_db
from app.services.conflict_service import run_conflict_analysis
from pydantic import BaseModel

router = APIRouter()
logger = get_logger(__name__)


class AnalyseRequest(BaseModel):
    t_duplicate: float | None = None
    t_modified: float | None = None
    overwrite: bool = False


@router.post(
    "/{version_id}/analyse",
    summary="Run conflict analysis on a policy version (Admin only)",
    status_code=status.HTTP_200_OK,
)
async def analyse_conflicts(
    version_id: str,
    payload: AnalyseRequest,
    db: AsyncSession = Depends(get_db),
    _: User = Depends(require_admin),
):
    """
    Builds the pairwise clause similarity matrix and classifies
    all clause pairs using the baseline fixed-threshold classifier.
    Stores results in ConflictRecord table.
    """
    try:
        result = await run_conflict_analysis(
            db,
            version_id=version_id,
            classifier_mode=ClassifierMode.BASELINE,
            t_duplicate=payload.t_duplicate,
            t_modified=payload.t_modified,
            overwrite=payload.overwrite,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    return result


@router.get(
    "/{version_id}",
    summary="List conflict records for a policy version",
)
async def list_conflicts(
    version_id: str,
    conflict_type: str | None = Query(None, description="Filter: duplicate|modified|new"),
    classifier_mode: str = Query("baseline"),
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=200),
    db: AsyncSession = Depends(get_db),
    _: User = Depends(get_current_user),
):
    query = (
        select(ConflictRecord)
        .where(
            ConflictRecord.policy_version_id == version_id,
            ConflictRecord.classifier_mode == classifier_mode,
        )
        .order_by(ConflictRecord.similarity_score.desc())
        .offset(skip)
        .limit(limit)
    )
    if conflict_type:
        query = query.where(ConflictRecord.conflict_type == conflict_type)

    result = await db.execute(query)
    records = result.scalars().all()

    return [
        {
            "id": r.id,
            "source_clause_id": r.source_clause_id,
            "target_clause_id": r.target_clause_id,
            "similarity_score": r.similarity_score,
            "conflict_type": r.conflict_type,
            "classifier_mode": r.classifier_mode,
            "t_duplicate": r.t_duplicate,
            "t_modified": r.t_modified,
            "execution_time_ms": r.execution_time_ms,
        }
        for r in records
    ]


@router.get(
    "/{version_id}/summary",
    summary="Aggregated conflict statistics for a version",
)
async def conflict_summary(
    version_id: str,
    classifier_mode: str = Query("baseline"),
    db: AsyncSession = Depends(get_db),
    _: User = Depends(get_current_user),
):
    result = await db.execute(
        select(
            ConflictRecord.conflict_type,
            func.count(ConflictRecord.id).label("count"),
            func.avg(ConflictRecord.similarity_score).label("avg_score"),
            func.min(ConflictRecord.similarity_score).label("min_score"),
            func.max(ConflictRecord.similarity_score).label("max_score"),
        )
        .where(
            ConflictRecord.policy_version_id == version_id,
            ConflictRecord.classifier_mode == classifier_mode,
        )
        .group_by(ConflictRecord.conflict_type)
    )
    rows = result.all()
    return {
        "version_id": version_id,
        "classifier_mode": classifier_mode,
        "by_type": [
            {
                "conflict_type": row.conflict_type,
                "count": row.count,
                "avg_similarity": round(float(row.avg_score), 4) if row.avg_score else None,
                "min_similarity": round(float(row.min_score), 4) if row.min_score else None,
                "max_similarity": round(float(row.max_score), 4) if row.max_score else None,
            }
            for row in rows
        ],
    }
