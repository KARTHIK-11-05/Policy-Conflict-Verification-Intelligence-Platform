"""
PolicySummary ORM model — stores structured LLM-generated and extractive summaries.
"""

from __future__ import annotations

import enum

from sqlalchemy import Boolean, Column, ForeignKey, String, Text
from sqlalchemy.dialects.postgresql import JSONB, UUID as PG_UUID
from sqlalchemy.orm import relationship

from app.db.models.base import Base, TimestampMixin, UUIDPrimaryKeyMixin


class SummaryMethod(str, enum.Enum):
    LLM = "llm"
    EXTRACTIVE = "extractive"
    HYBRID = "hybrid"


class SummaryStatus(str, enum.Enum):
    PENDING = "pending"
    COMPLETE = "complete"
    FAILED = "failed"


class PolicySummary(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """
    Stores a structured summary for a PolicyVersion.

    Fields:
      overview        — one-paragraph plain-English overview
      pros            — list of JSON strings (advantages)
      cons            — list of JSON strings (disadvantages / risks)
      key_clauses     — list of {order_index, text, reason} JSON dicts
      full_json       — raw LLM response for audit
      method          — 'llm' | 'extractive' | 'hybrid'
      model_name      — LLM model identifier (or 'extractive')
      is_approved     — Reviewer-approved flag
      approved_by     — User who approved
    """

    __tablename__ = "policy_summaries"

    policy_version_id = Column(
        PG_UUID(as_uuid=False),
        ForeignKey("policy_versions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    status = Column(String(32), default=SummaryStatus.PENDING.value, nullable=False)
    method = Column(String(32), nullable=False, default=SummaryMethod.EXTRACTIVE.value)
    model_name = Column(String(128), nullable=True)

    # Structured output fields
    overview = Column(Text, nullable=True)
    pros = Column(JSONB, nullable=True)          # list[str]
    cons = Column(JSONB, nullable=True)           # list[str]
    key_clauses = Column(JSONB, nullable=True)    # list[{order_index, text, reason}]
    full_json = Column(JSONB, nullable=True)      # raw LLM response

    # Review workflow
    is_approved = Column(Boolean, default=False, nullable=False)
    approved_by = Column(
        PG_UUID(as_uuid=False),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )

    # Relationships
    version = relationship("PolicyVersion", back_populates="summaries", lazy="selectin")
    approver = relationship("User", foreign_keys=[approved_by], lazy="selectin")
