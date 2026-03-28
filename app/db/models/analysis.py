"""
AI-layer models: ClauseEmbedding, ConflictRecord, ExperimentRun.
"""

import enum

from sqlalchemy import (
    ARRAY,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.models.base import Base, TimestampMixin, UUIDPrimaryKeyMixin


class ConflictType(str, enum.Enum):
    DUPLICATE = "duplicate"
    MODIFIED = "modified"
    NEW = "new"


class ClassifierMode(str, enum.Enum):
    BASELINE = "baseline"
    ADAPTIVE = "adaptive"
    LOGISTIC = "logistic"


class ClauseEmbedding(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """Cached dense vector embedding for a clause."""

    __tablename__ = "clause_embeddings"
    __table_args__ = (Index("ix_clause_embeddings_clause_id", "clause_id"),)

    clause_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("clauses.id", ondelete="CASCADE"), nullable=False, unique=True
    )
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    dimension: Mapped[int] = mapped_column(Integer, nullable=False)
    vector: Mapped[list[float]] = mapped_column(ARRAY(Float), nullable=False)
    qdrant_point_id: Mapped[str | None] = mapped_column(String(64))

    # Relationship
    clause: Mapped["Clause"] = relationship("Clause", back_populates="embedding")  # type: ignore[name-defined]

    def __repr__(self) -> str:
        return f"<ClauseEmbedding clause={self.clause_id} dim={self.dimension}>"


class ConflictRecord(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """Result of comparing two clauses for conflicts."""

    __tablename__ = "conflict_records"
    __table_args__ = (
        Index("ix_conflict_records_policy_version", "policy_version_id"),
        Index("ix_conflict_records_conflict_type", "conflict_type"),
        Index("ix_conflict_records_classifier_mode", "classifier_mode"),
    )

    policy_version_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("policy_versions.id", ondelete="CASCADE"), nullable=False
    )
    source_clause_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("clauses.id", ondelete="CASCADE"), nullable=False
    )
    target_clause_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("clauses.id", ondelete="CASCADE"), nullable=False
    )
    similarity_score: Mapped[float] = mapped_column(Float, nullable=False)
    conflict_type: Mapped[str] = mapped_column(
        Enum(ConflictType, name="conflict_type_enum"), nullable=False
    )
    classifier_mode: Mapped[str] = mapped_column(
        Enum(ClassifierMode, name="classifier_mode_enum"),
        default=ClassifierMode.BASELINE,
        nullable=False,
    )
    t_duplicate: Mapped[float | None] = mapped_column(Float)
    t_modified: Mapped[float | None] = mapped_column(Float)
    execution_time_ms: Mapped[float | None] = mapped_column(Float)

    # Relationships
    policy_version: Mapped["PolicyVersion"] = relationship(  # type: ignore[name-defined]
        "PolicyVersion", back_populates="conflict_records"
    )
    source_clause: Mapped["Clause"] = relationship(  # type: ignore[name-defined]
        "Clause", foreign_keys=[source_clause_id], back_populates="conflict_as_source"
    )
    target_clause: Mapped["Clause"] = relationship(  # type: ignore[name-defined]
        "Clause", foreign_keys=[target_clause_id], back_populates="conflict_as_target"
    )

    def __repr__(self) -> str:
        return f"<ConflictRecord {self.conflict_type} score={self.similarity_score:.3f}>"


class ExperimentRun(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """Tracks a single evaluation experiment run with metrics."""

    __tablename__ = "experiment_runs"
    __table_args__ = (Index("ix_experiment_runs_policy_version", "policy_version_id"),)

    policy_version_id: Mapped[str | None] = mapped_column(
        UUID(as_uuid=False), ForeignKey("policy_versions.id", ondelete="SET NULL"), nullable=True
    )
    run_name: Mapped[str] = mapped_column(String(255), nullable=False)
    classifier_mode: Mapped[str] = mapped_column(
        Enum(ClassifierMode, name="classifier_mode_enum2"), nullable=False
    )
    t_duplicate: Mapped[float | None] = mapped_column(Float)
    t_modified: Mapped[float | None] = mapped_column(Float)
    alpha: Mapped[float | None] = mapped_column(Float)

    # Metrics
    accuracy: Mapped[float | None] = mapped_column(Float)
    precision: Mapped[float | None] = mapped_column(Float)
    recall: Mapped[float | None] = mapped_column(Float)
    f1_score: Mapped[float | None] = mapped_column(Float)
    false_positive_rate: Mapped[float | None] = mapped_column(Float)
    avg_latency_ms: Mapped[float | None] = mapped_column(Float)
    total_clauses: Mapped[int | None] = mapped_column(Integer)

    extra_metadata: Mapped[dict | None] = mapped_column(JSON)

    # Relationships
    policy_version: Mapped["PolicyVersion | None"] = relationship(  # type: ignore[name-defined]
        "PolicyVersion", back_populates="experiment_runs"
    )

    def __repr__(self) -> str:
        return f"<ExperimentRun {self.run_name} mode={self.classifier_mode}>"
