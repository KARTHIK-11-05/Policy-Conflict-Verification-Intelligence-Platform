"""
Policy upload and clause management service.
Handles: file storage, text extraction, segmentation, clause persistence.
"""

import os
import shutil
import time
import uuid
from pathlib import Path

from sqlalchemy import select, delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.logging import get_logger
from app.db.models import (
    Policy,
    PolicyVersion,
    Clause,
    PolicyStatus,
)
from app.utils.text_extraction import extract_text_from_file
from ai_service.segmentation.engine import get_segmenter

settings = get_settings()
logger = get_logger(__name__)


# ── File storage ──────────────────────────────────────────────────────────────

def _ensure_upload_dir() -> Path:
    path = Path(settings.UPLOAD_DIR)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_upload(file_content: bytes, original_filename: str) -> str:
    """Persist an uploaded file and return its storage path."""
    upload_dir = _ensure_upload_dir()
    suffix = Path(original_filename).suffix.lower()
    stored_name = f"{uuid.uuid4().hex}{suffix}"
    dest = upload_dir / stored_name
    dest.write_bytes(file_content)
    logger.info("file_saved", path=str(dest), size_bytes=len(file_content))
    return str(dest)


def validate_upload(filename: str, size_bytes: int) -> None:
    """Raise ValueError for disallowed extensions or oversized files."""
    suffix = Path(filename).suffix.lstrip(".").lower()
    if suffix not in settings.ALLOWED_EXTENSIONS:
        raise ValueError(f"File type '{suffix}' not allowed. Accepted: {settings.ALLOWED_EXTENSIONS}")

    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    if size_bytes > max_bytes:
        raise ValueError(
            f"File size {size_bytes / 1_048_576:.1f} MB exceeds limit of {settings.MAX_UPLOAD_SIZE_MB} MB"
        )


# ── Policy creation ───────────────────────────────────────────────────────────

async def create_policy_from_upload(
    db: AsyncSession,
    *,
    file_content: bytes,
    original_filename: str,
    title: str,
    description: str | None,
    organisation: str | None,
    uploaded_by: str,
    mime_type: str | None,
) -> tuple[Policy, PolicyVersion]:
    """
    Persist file, create Policy and PolicyVersion (with extracted text).
    Does NOT run segmentation — caller can trigger that separately.
    """
    validate_upload(original_filename, len(file_content))
    file_path = save_upload(file_content, original_filename)

    # Extract text
    try:
        raw_text, method = extract_text_from_file(file_path, mime_type)
    except Exception as exc:
        logger.error("text_extraction_failed", error=str(exc))
        raw_text, method = "", "failed"

    policy = Policy(
        title=title,
        description=description,
        organisation=organisation,
        original_filename=original_filename,
        file_path=file_path,
        file_size_bytes=len(file_content),
        mime_type=mime_type,
        status=PolicyStatus.PROCESSING,
        uploaded_by=uploaded_by,
    )
    db.add(policy)
    await db.flush()

    version = PolicyVersion(
        policy_id=policy.id,
        version_number=1,
        raw_text=raw_text,
        extraction_method=method,
        is_current=True,
    )
    db.add(version)
    await db.flush()

    policy.status = PolicyStatus.ACTIVE
    logger.info("policy_created", policy_id=policy.id, version_id=version.id)
    return policy, version


# ── Clause segmentation ───────────────────────────────────────────────────────

async def segment_policy_version(
    db: AsyncSession,
    version_id: str,
    method: str = "rule_based",
    re_segment: bool = False,
) -> list[Clause]:
    """
    Run the requested segmentation strategy on a PolicyVersion,
    store results in the clauses table, and return the clause list.
    """
    result = await db.execute(select(PolicyVersion).where(PolicyVersion.id == version_id))
    version: PolicyVersion | None = result.scalar_one_or_none()
    if not version:
        raise ValueError(f"PolicyVersion {version_id!r} not found")

    if not version.raw_text:
        raise ValueError("PolicyVersion has no extracted text — run text extraction first")

    # Optionally wipe existing clauses
    if re_segment:
        await db.execute(delete(Clause).where(Clause.version_id == version_id))
        await db.flush()

    # Check if already segmented
    existing = await db.execute(select(Clause).where(Clause.version_id == version_id))
    if existing.scalars().first() and not re_segment:
        clauses = (await db.execute(select(Clause).where(Clause.version_id == version_id))).scalars().all()
        logger.info("clauses_already_exist", version_id=version_id, count=len(clauses))
        return list(clauses)

    start = time.perf_counter()
    segmenter = get_segmenter(method)
    raw_clauses = segmenter.segment(version.raw_text)
    elapsed_ms = (time.perf_counter() - start) * 1000

    clauses: list[Clause] = []
    for rc in raw_clauses:
        clause = Clause(
            version_id=version_id,
            text=rc.text,
            order_index=rc.order_index,
            segmentation_method=rc.segmentation_method,
            word_count=rc.word_count,
            char_count=rc.char_count,
        )
        db.add(clause)
        clauses.append(clause)

    await db.flush()

    logger.info(
        "segmentation_complete",
        version_id=version_id,
        method=method,
        clause_count=len(clauses),
        elapsed_ms=round(elapsed_ms, 2),
    )
    return clauses


# ── Queries ───────────────────────────────────────────────────────────────────

async def get_policy_or_404(db: AsyncSession, policy_id: str) -> Policy:
    result = await db.execute(select(Policy).where(Policy.id == policy_id))
    policy = result.scalar_one_or_none()
    if not policy:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="Policy not found")
    return policy


async def get_current_version(db: AsyncSession, policy_id: str) -> PolicyVersion | None:
    result = await db.execute(
        select(PolicyVersion)
        .where(PolicyVersion.policy_id == policy_id, PolicyVersion.is_current == True)
    )
    return result.scalar_one_or_none()
