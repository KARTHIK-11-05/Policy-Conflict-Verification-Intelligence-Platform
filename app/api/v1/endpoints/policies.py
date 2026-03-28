"""
Policy upload and clause management API endpoints.

POST /policies/upload             → Admin: upload PDF/TXT, extract text
POST /policies/{id}/segment       → Admin: run clause segmentation
GET  /policies/                   → List all policies
GET  /policies/{id}               → Policy detail
GET  /policies/{id}/clauses       → List clauses for current version
"""

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.dependencies import get_current_user, require_admin
from app.core.logging import get_logger
from app.db.models import Clause, Policy, PolicyVersion, User
from app.db.session import get_db
from app.schemas.policy import (
    ClauseResponse,
    PolicyCreateResponse,
    PolicyDetailResponse,
    PolicyListItem,
    SegmentationRequest,
)
from app.services.policy_service import (
    create_policy_from_upload,
    get_current_version,
    get_policy_or_404,
    segment_policy_version,
)

router = APIRouter()
logger = get_logger(__name__)


@router.post(
    "/upload",
    response_model=PolicyCreateResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a policy document (Admin only)",
)
async def upload_policy(
    file: UploadFile = File(...),
    title: str = Form(..., min_length=3, max_length=512),
    description: str | None = Form(None),
    organisation: str | None = Form(None),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_admin),
):
    content = await file.read()
    try:
        policy, version = await create_policy_from_upload(
            db,
            file_content=content,
            original_filename=file.filename or "upload",
            title=title,
            description=description,
            organisation=organisation,
            uploaded_by=current_user.id,
            mime_type=file.content_type,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    return PolicyCreateResponse(
        id=policy.id,
        title=policy.title,
        original_filename=policy.original_filename,
        status=policy.status,
        version_id=version.id,
        message="Policy uploaded and text extracted. Run /segment to create clauses.",
    )


@router.post(
    "/{policy_id}/segment",
    summary="Run clause segmentation on the current policy version (Admin only)",
)
async def run_segmentation(
    policy_id: str,
    payload: SegmentationRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_admin),
):
    await get_policy_or_404(db, policy_id)
    version = await get_current_version(db, policy_id)
    if not version:
        raise HTTPException(status_code=404, detail="No active version found for this policy")

    try:
        clauses = await segment_policy_version(
            db, version.id, method=payload.method, re_segment=payload.re_segment
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    return {
        "policy_id": policy_id,
        "version_id": version.id,
        "method": payload.method,
        "clauses_created": len(clauses),
        "clause_count": len(clauses),
        "message": f"Segmented {len(clauses)} clauses using '{payload.method}' strategy.",
    }


@router.post(
    "/versions/{version_id}/segment",
    summary="Run clause segmentation using a version ID directly (Admin only)",
)
async def run_segmentation_by_version(
    version_id: str,
    payload: SegmentationRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_admin),
):
    result = await db.execute(select(PolicyVersion).where(PolicyVersion.id == version_id))
    version = result.scalar_one_or_none()
    if not version:
        raise HTTPException(status_code=404, detail=f"PolicyVersion '{version_id}' not found")

    try:
        clauses = await segment_policy_version(
            db, version.id, method=payload.method, re_segment=payload.re_segment
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    return {
        "policy_id": str(version.policy_id),
        "version_id": version_id,
        "method": payload.method,
        "clauses_created": len(clauses),
        "clause_count": len(clauses),
        "message": f"Segmented {len(clauses)} clauses using '{payload.method}' strategy.",
    }


@router.get("/", response_model=list[PolicyListItem], summary="List all policies")
async def list_policies(
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Policy)
        .options(selectinload(Policy.versions))
        .order_by(Policy.created_at.desc())
        .offset(skip)
        .limit(limit)
    )
    policies = result.scalars().all()
    
    out = []
    for p in policies:
        current_version = next((v for v in p.versions if v.is_current), None)
        out.append(
            PolicyListItem(
                id=p.id,
                title=p.title,
                organisation=p.organisation,
                status=p.status,
                is_public=p.is_public,
                created_at=p.created_at.isoformat(),
                latest_version_id=current_version.id if current_version else None
            )
        )
    return out

@router.delete("/{policy_id}", summary="Delete a policy (Admin only)")
async def delete_policy(
    policy_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_admin)
):
    policy = await get_policy_or_404(db, policy_id)
    await db.delete(policy)
    await db.commit()
    return {"message": "Policy deleted successfully"}


@router.get("/{policy_id}", response_model=PolicyDetailResponse, summary="Get policy details")
async def get_policy(policy_id: str, db: AsyncSession = Depends(get_db)):
    policy = await get_policy_or_404(db, policy_id)
    versions = await db.execute(
        select(PolicyVersion).where(PolicyVersion.policy_id == policy_id)
    )
    version_count = len(versions.scalars().all())
    return PolicyDetailResponse(
        id=policy.id,
        title=policy.title,
        description=policy.description,
        organisation=policy.organisation,
        original_filename=policy.original_filename,
        status=policy.status,
        is_public=policy.is_public,
        version_count=version_count,
    )


@router.get(
    "/{policy_id}/clauses",
    response_model=list[ClauseResponse],
    summary="List clauses for the current policy version",
)
async def list_clauses(
    policy_id: str,
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=200),
    db: AsyncSession = Depends(get_db),
):
    version = await get_current_version(db, policy_id)
    if not version:
        raise HTTPException(status_code=404, detail="No active version found")

    result = await db.execute(
        select(Clause)
        .where(Clause.version_id == version.id)
        .order_by(Clause.order_index)
        .offset(skip)
        .limit(limit)
    )
    clauses = result.scalars().all()
    return [
        ClauseResponse(
            id=c.id,
            version_id=c.version_id,
            order_index=c.order_index,
            text=c.text,
            segmentation_method=c.segmentation_method,
            word_count=c.word_count,
            char_count=c.char_count,
        )
        for c in clauses
    ]
