"""
Experiments API endpoints — adaptive analysis and side-by-side comparison.

POST /experiments/{version_id}/adaptive   → Run adaptive analysis
GET  /experiments/                        → List experiment runs
GET  /experiments/{run_id}                → Get a specific experiment run
"""

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dependencies import get_current_user, require_admin
from app.db.models import ExperimentRun, User
from app.db.session import get_db
from app.services.adaptive_service import run_adaptive_analysis

router = APIRouter()


class AdaptiveRequest(BaseModel):
    alpha: float | None = None
    percentile_modified: float | None = None
    run_name: str | None = None
    compare_baseline: bool = True
    overwrite: bool = False


@router.post(
    "/{version_id}/adaptive",
    summary="Run adaptive threshold analysis (Admin only)",
    status_code=status.HTTP_200_OK,
)
async def run_adaptive(
    version_id: str,
    payload: AdaptiveRequest,
    db: AsyncSession = Depends(get_db),
    _: User = Depends(require_admin),
):
    """
    Derives adaptive thresholds from the clause similarity distribution
    and classifies conflict pairs. Results stored alongside baseline for comparison.
    """
    try:
        result = await run_adaptive_analysis(
            db,
            version_id=version_id,
            alpha=payload.alpha,
            percentile_modified=payload.percentile_modified,
            run_name=payload.run_name,
            compare_baseline=payload.compare_baseline,
            overwrite=payload.overwrite,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    return result


@router.get("/", summary="List all experiment runs")
async def list_experiments(
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
    _: User = Depends(get_current_user),
):
    result = await db.execute(
        select(ExperimentRun)
        .order_by(ExperimentRun.created_at.desc())
        .offset(skip)
        .limit(limit)
    )
    runs = result.scalars().all()
    return [
        {
            "id": r.id,
            "policy_version_id": r.policy_version_id,
            "run_name": r.run_name,
            "classifier_mode": r.classifier_mode,
            "t_duplicate": r.t_duplicate,
            "t_modified": r.t_modified,
            "alpha": r.alpha,
            "accuracy": r.accuracy,
            "f1_score": r.f1_score,
            "total_clauses": r.total_clauses,
            "avg_latency_ms": r.avg_latency_ms,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in runs
    ]


@router.get("/{run_id}", summary="Get a specific experiment run")
async def get_experiment(
    run_id: str,
    db: AsyncSession = Depends(get_db),
    _: User = Depends(get_current_user),
):
    result = await db.execute(select(ExperimentRun).where(ExperimentRun.id == run_id))
    run = result.scalar_one_or_none()
    if not run:
        raise HTTPException(status_code=404, detail="ExperimentRun not found")

    return {
        "id": run.id,
        "policy_version_id": run.policy_version_id,
        "run_name": run.run_name,
        "classifier_mode": run.classifier_mode,
        "thresholds": {"t_duplicate": run.t_duplicate, "t_modified": run.t_modified, "alpha": run.alpha},
        "metrics": {
            "accuracy": run.accuracy,
            "precision": run.precision,
            "recall": run.recall,
            "f1_score": run.f1_score,
            "false_positive_rate": run.false_positive_rate,
            "avg_latency_ms": run.avg_latency_ms,
            "total_clauses": run.total_clauses,
        },
        "extra_metadata": run.extra_metadata,
        "created_at": run.created_at.isoformat() if run.created_at else None,
    }
