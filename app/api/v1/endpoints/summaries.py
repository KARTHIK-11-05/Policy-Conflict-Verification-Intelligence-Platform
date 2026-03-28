"""
Summary API endpoints.

POST /summaries/{version_id}/generate     → Generate summary (Admin/Reviewer)
GET  /summaries/{version_id}              → Get summary for a version
POST /summaries/{summary_id}/approve      → Approve summary (Reviewer)
GET  /summaries/{version_id}/json         → Raw structured JSON output
"""

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dependencies import get_current_user, require_admin, require_reviewer
from app.core.logging import get_logger
from app.db.models import User
from app.db.models.summary import PolicySummary
from app.db.session import get_db
from app.services.summary_service import approve_summary, generate_summary

router = APIRouter()
logger = get_logger(__name__)


class GenerateSummaryRequest(BaseModel):
    method: str = "auto"        # "auto" | "llm" | "extractive"
    model: str | None = None    # Override LLM model name
    overwrite: bool = False


@router.post(
    "/{version_id}/generate",
    summary="Generate a structured policy summary (Admin/Reviewer)",
    status_code=status.HTTP_201_CREATED,
)
async def generate(
    version_id: str,
    payload: GenerateSummaryRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Generates a structured summary with:
      - overview (plain-English paragraph)
      - pros (3-7 advantages)
      - cons (3-7 risks/disadvantages)
      - key_clauses (top 3-5 clauses with rationale)

    Uses LLM if available, falls back to extractive TF-IDF method.
    """
    try:
        summary = await generate_summary(
            db,
            version_id=version_id,
            method=payload.method,
            model=payload.model,
            overwrite=payload.overwrite,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    return _format_summary(summary)


@router.get(
    "/{version_id}",
    summary="Get the latest summary for a policy version",
)
async def get_summary(
    version_id: str,
    db: AsyncSession = Depends(get_db),
    _: User = Depends(get_current_user),
):
    result = await db.execute(
        select(PolicySummary)
        .where(PolicySummary.policy_version_id == version_id)
        .order_by(PolicySummary.created_at.desc())
    )
    summary = result.scalars().first()
    if not summary:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No summary found. Run POST /summaries/{version_id}/generate first.",
        )
    return _format_summary(summary)


@router.post(
    "/{summary_id}/approve",
    summary="Reviewer approves a summary",
)
async def approve(
    summary_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_reviewer),
):
    try:
        summary = await approve_summary(db, summary_id, reviewer_id=current_user.id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    return {
        "summary_id": summary.id,
        "is_approved": summary.is_approved,
        "approved_by": summary.approved_by,
        "message": "Summary approved successfully.",
    }


@router.get(
    "/{version_id}/json",
    summary="Get raw structured JSON output for a version's summary",
)
async def get_summary_json(
    version_id: str,
    db: AsyncSession = Depends(get_db),
    _: User = Depends(get_current_user),
):
    result = await db.execute(
        select(PolicySummary)
        .where(PolicySummary.policy_version_id == version_id)
        .order_by(PolicySummary.created_at.desc())
    )
    summary = result.scalars().first()
    if not summary:
        raise HTTPException(status_code=404, detail="No summary found")

    return summary.full_json or {
        "overview": summary.overview,
        "pros": summary.pros,
        "cons": summary.cons,
        "key_clauses": summary.key_clauses,
    }


def _format_summary(summary: PolicySummary) -> dict:
    return {
        "id": summary.id,
        "version_id": summary.policy_version_id,
        "method": summary.method,
        "model_name": summary.model_name,
        "status": summary.status,
        "is_approved": summary.is_approved,
        "overview": summary.overview,
        "pros": summary.pros or [],
        "cons": summary.cons or [],
        "key_clauses": summary.key_clauses or [],
        "created_at": summary.created_at.isoformat() if summary.created_at else None,
    }
