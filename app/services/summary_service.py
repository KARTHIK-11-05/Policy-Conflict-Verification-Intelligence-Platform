"""
Summary service — orchestrates LLM → extractive fallback approach.
Persists to PolicySummary table and handles reviewer approval.
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_service.summariser.extractive import extractive_summarise
from ai_service.summariser.llm import llm_summarise
from app.core.config import get_settings
from app.core.logging import get_logger
from app.db.models import Clause, PolicyVersion
from app.db.models.summary import PolicySummary, SummaryMethod, SummaryStatus

settings = get_settings()
logger = get_logger(__name__)


async def generate_summary(
    db: AsyncSession,
    version_id: str,
    method: str = "auto",       # "auto" | "llm" | "extractive"
    model: str | None = None,
    overwrite: bool = False,
) -> PolicySummary:
    """
    Generate and persist a structured summary for a PolicyVersion.

    Method "auto":
      - Tries LLM first (OpenAI → Ollama)
      - Falls back to extractive if LLM unavailable/fails

    Returns the persisted PolicySummary row.
    """
    # Validate version
    vq = await db.execute(select(PolicyVersion).where(PolicyVersion.id == version_id))
    version = vq.scalar_one_or_none()
    if not version:
        raise ValueError(f"PolicyVersion {version_id!r} not found")

    # Check for existing summary
    if not overwrite:
        existing_q = await db.execute(
            select(PolicySummary).where(
                PolicySummary.policy_version_id == version_id,
                PolicySummary.status == SummaryStatus.COMPLETE.value,
            )
        )
        existing = existing_q.scalar_one_or_none()
        if existing:
            logger.info("summary_already_exists", version_id=version_id)
            return existing

    # Load clauses
    clauses_q = await db.execute(
        select(Clause)
        .where(Clause.version_id == version_id)
        .order_by(Clause.order_index)
    )
    clauses = list(clauses_q.scalars().all())

    clause_dicts = [{"order_index": c.order_index, "text": c.text} for c in clauses]

    # Create a placeholder summary row
    summary = PolicySummary(
        policy_version_id=version_id,
        status=SummaryStatus.PENDING.value,
        method=SummaryMethod.EXTRACTIVE.value,
        model_name="extractive",
    )
    db.add(summary)
    await db.flush()

    # ── Attempt LLM summarisation ─────────────────────────
    llm_result: dict | None = None
    if method in ("auto", "llm") and clause_dicts:
        llm_result = llm_summarise(clause_dicts, model=model)

    if llm_result:
        used_method = SummaryMethod.LLM.value
        used_model = model or settings.SUMMARY_MODEL
        result = llm_result
        logger.info("llm_summary_used", version_id=version_id, model=used_model)
    else:
        # Extractive fallback
        if not version.raw_text:
            raise ValueError("No raw text available and LLM failed. Run text extraction first.")

        ext = extractive_summarise(version.raw_text, clauses=clauses)
        result = {
            "overview": ext.overview,
            "pros": ext.pros,
            "cons": ext.cons,
            "key_clauses": ext.key_clauses,
        }
        used_method = SummaryMethod.EXTRACTIVE.value
        used_model = "extractive"
        logger.info("extractive_summary_used", version_id=version_id)

    # Persist
    summary.overview = result.get("overview", "")
    summary.pros = result.get("pros", [])
    summary.cons = result.get("cons", [])
    summary.key_clauses = result.get("key_clauses", [])
    summary.full_json = result
    summary.method = used_method
    summary.model_name = used_model
    summary.status = SummaryStatus.COMPLETE.value

    await db.flush()
    logger.info("summary_persisted", version_id=version_id, method=used_method, id=summary.id)
    return summary


async def approve_summary(
    db: AsyncSession,
    summary_id: str,
    reviewer_id: str,
) -> PolicySummary:
    """Mark a summary as reviewer-approved."""
    result = await db.execute(select(PolicySummary).where(PolicySummary.id == summary_id))
    summary = result.scalar_one_or_none()
    if not summary:
        raise ValueError(f"Summary {summary_id!r} not found")

    summary.is_approved = True
    summary.approved_by = reviewer_id
    await db.flush()
    logger.info("summary_approved", summary_id=summary_id, reviewer=reviewer_id)
    return summary
