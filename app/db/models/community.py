"""
Community interaction models: Comment, Vote, AuditLog.
"""

import enum

from sqlalchemy import (
    Enum,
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


class VoteType(str, enum.Enum):
    UP = "up"
    DOWN = "down"


class AuditAction(str, enum.Enum):
    CREATE = "create"
    UPDATE = "update"
    DELETE = "delete"
    LOGIN = "login"
    LOGOUT = "logout"
    UPLOAD = "upload"
    ANALYSE = "analyse"
    APPROVE = "approve"


class Comment(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """Comment on a policy's summary by any authenticated user."""

    __tablename__ = "comments"
    __table_args__ = (Index("ix_comments_policy_id", "policy_id"),)

    policy_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("policies.id", ondelete="CASCADE"), nullable=False
    )
    user_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    parent_id: Mapped[str | None] = mapped_column(
        UUID(as_uuid=False), ForeignKey("comments.id", ondelete="CASCADE"), nullable=True
    )
    body: Mapped[str] = mapped_column(Text, nullable=False)
    is_deleted: Mapped[bool] = mapped_column(default=False, nullable=False)

    # Relationships
    user: Mapped["User"] = relationship("User", back_populates="comments")  # type: ignore[name-defined]
    replies: Mapped[list["Comment"]] = relationship("Comment")
    votes: Mapped[list["Vote"]] = relationship("Vote", back_populates="comment")


class Vote(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """Up/down vote on a comment — one vote per user per comment."""

    __tablename__ = "votes"
    __table_args__ = (
        Index("ix_votes_comment_id", "comment_id"),
        Index("ix_votes_user_comment", "user_id", "comment_id", unique=True),
    )

    comment_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("comments.id", ondelete="CASCADE"), nullable=False
    )
    user_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    vote_type: Mapped[str] = mapped_column(
        Enum(VoteType, name="vote_type_enum"), nullable=False
    )

    # Relationships
    comment: Mapped[Comment] = relationship("Comment", back_populates="votes")
    user: Mapped["User"] = relationship("User", back_populates="votes")  # type: ignore[name-defined]


class AuditLog(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """Immutable audit log of all significant platform actions."""

    __tablename__ = "audit_logs"
    __table_args__ = (
        Index("ix_audit_logs_user_id", "user_id"),
        Index("ix_audit_logs_resource_type", "resource_type"),
        Index("ix_audit_logs_action", "action"),
        Index("ix_audit_logs_created_at", "created_at"),
    )

    user_id: Mapped[str | None] = mapped_column(
        UUID(as_uuid=False), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    action: Mapped[str] = mapped_column(
        Enum(AuditAction, name="audit_action_enum"), nullable=False
    )
    resource_type: Mapped[str | None] = mapped_column(String(64))  # "policy"|"clause"|"user" …
    resource_id: Mapped[str | None] = mapped_column(String(64))
    ip_address: Mapped[str | None] = mapped_column(String(64))
    user_agent: Mapped[str | None] = mapped_column(String(512))
    extra: Mapped[dict | None] = mapped_column(JSON)

    # Relationships
    user: Mapped["User | None"] = relationship("User", back_populates="audit_logs")  # type: ignore[name-defined]
