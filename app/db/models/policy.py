"""
Policy, PolicyVersion, and Clause models.
"""

import enum

from sqlalchemy import (
    Boolean,
    Enum,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.models.base import Base, TimestampMixin, UUIDPrimaryKeyMixin


class PolicyStatus(str, enum.Enum):
    DRAFT = "draft"
    PROCESSING = "processing"
    ACTIVE = "active"
    ARCHIVED = "archived"


class Policy(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """Top-level policy document uploaded by an admin."""

    __tablename__ = "policies"
    __table_args__ = (
        Index("ix_policies_organisation", "organisation"),
        Index("ix_policies_status", "status"),
    )

    title: Mapped[str] = mapped_column(String(512), nullable=False)
    description: Mapped[str | None] = mapped_column(Text)
    organisation: Mapped[str | None] = mapped_column(String(255))
    original_filename: Mapped[str] = mapped_column(String(512), nullable=False)
    file_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    file_size_bytes: Mapped[int | None] = mapped_column(Integer)
    mime_type: Mapped[str | None] = mapped_column(String(128))
    status: Mapped[str] = mapped_column(
        Enum(PolicyStatus, name="policy_status_enum"),
        default=PolicyStatus.DRAFT,
        nullable=False,
    )
    is_public: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    # FK
    uploaded_by: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )

    # Relationships
    uploaded_by_user: Mapped["User"] = relationship("User", back_populates="policies")  # type: ignore[name-defined]
    versions: Mapped[list["PolicyVersion"]] = relationship(
        "PolicyVersion", back_populates="policy", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<Policy {self.title[:40]}>"


class PolicyVersion(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """Immutable snapshot of a policy at a point in time."""

    __tablename__ = "policy_versions"
    __table_args__ = (
        Index("ix_policy_versions_policy_id", "policy_id"),
        Index("ix_policy_versions_version_number", "version_number"),
    )

    policy_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("policies.id", ondelete="CASCADE"), nullable=False
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    raw_text: Mapped[str | None] = mapped_column(Text)
    extraction_method: Mapped[str | None] = mapped_column(String(64))  # "pypdf2"|"tesseract"
    is_current: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    change_summary: Mapped[str | None] = mapped_column(Text)

    # Relationships
    policy: Mapped[Policy] = relationship("Policy", back_populates="versions")
    clauses: Mapped[list["Clause"]] = relationship(
        "Clause", back_populates="version", cascade="all, delete-orphan"
    )
    conflict_records: Mapped[list["ConflictRecord"]] = relationship(  # type: ignore[name-defined]
        "ConflictRecord", back_populates="policy_version"
    )
    experiment_runs: Mapped[list["ExperimentRun"]] = relationship(  # type: ignore[name-defined]
        "ExperimentRun", back_populates="policy_version"
    )
    summaries: Mapped[list["PolicySummary"]] = relationship(  # type: ignore[name-defined]
        "PolicySummary", back_populates="version", cascade="all, delete-orphan"
    )


    def __repr__(self) -> str:
        return f"<PolicyVersion policy={self.policy_id} v{self.version_number}>"


class Clause(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """An atomic clause extracted and segmented from a policy version."""

    __tablename__ = "clauses"
    __table_args__ = (
        Index("ix_clauses_version_id", "version_id"),
        Index("ix_clauses_order_index", "order_index"),
    )

    version_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("policy_versions.id", ondelete="CASCADE"), nullable=False
    )
    text: Mapped[str] = mapped_column(Text, nullable=False)
    order_index: Mapped[int] = mapped_column(Integer, nullable=False)
    segmentation_method: Mapped[str | None] = mapped_column(String(64))  # "rule_based"|"semantic"
    word_count: Mapped[int | None] = mapped_column(Integer)
    char_count: Mapped[int | None] = mapped_column(Integer)

    # Relationships
    version: Mapped[PolicyVersion] = relationship("PolicyVersion", back_populates="clauses")
    embedding: Mapped["ClauseEmbedding | None"] = relationship(  # type: ignore[name-defined]
        "ClauseEmbedding", back_populates="clause", uselist=False, cascade="all, delete-orphan"
    )
    conflict_as_source: Mapped[list["ConflictRecord"]] = relationship(  # type: ignore[name-defined]
        "ConflictRecord", foreign_keys="ConflictRecord.source_clause_id", back_populates="source_clause"
    )
    conflict_as_target: Mapped[list["ConflictRecord"]] = relationship(  # type: ignore[name-defined]
        "ConflictRecord", foreign_keys="ConflictRecord.target_clause_id", back_populates="target_clause"
    )

    def __repr__(self) -> str:
        return f"<Clause version={self.version_id} idx={self.order_index}>"
