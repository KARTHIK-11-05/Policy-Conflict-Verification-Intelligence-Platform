"""
PolicyRanking ORM model — stores cross-org top-K similarity rankings.

Each record represents: "version A is ranked K-th most similar to version B"
Used for benchmarking across organisations and displaying a similarity leaderboard.
"""

from __future__ import annotations

from sqlalchemy import Column, Float, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import relationship

from app.db.models.base import Base, TimestampMixin, UUIDPrimaryKeyMixin


class PolicyRanking(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """
    Stores a top-K ranking entry produced by the benchmarking module.

    source_version_id    — the version being ranked against
    target_version_id    — the candidate version
    rank                 — position in the top-K list (1 = most similar)
    similarity_score     — cosine similarity of mean clause embeddings
    embedding_method     — model used (e.g. 'all-MiniLM-L6-v2')
    comparison_method    — 'mean_pooling' | 'max_sim' | 'centroid'
    """

    __tablename__ = "policy_rankings"
    __table_args__ = (
        UniqueConstraint(
            "source_version_id", "target_version_id", "comparison_method",
            name="uq_ranking_pair_method",
        ),
    )

    source_version_id = Column(
        PG_UUID(as_uuid=False),
        ForeignKey("policy_versions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    target_version_id = Column(
        PG_UUID(as_uuid=False),
        ForeignKey("policy_versions.id", ondelete="CASCADE"),
        nullable=False,
    )
    rank = Column(Integer, nullable=False)
    similarity_score = Column(Float, nullable=False)
    embedding_method = Column(String(128), nullable=True)
    comparison_method = Column(String(64), nullable=False, default="mean_pooling")

    # Relationships
    source_version = relationship(
        "PolicyVersion",
        foreign_keys=[source_version_id],
        lazy="selectin",
    )
    target_version = relationship(
        "PolicyVersion",
        foreign_keys=[target_version_id],
        lazy="selectin",
    )
