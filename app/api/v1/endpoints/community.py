"""
Community API endpoints — comments and votes.

POST /community/comments     → Post a comment on a policy
GET  /community/comments     → List comments for a policy
POST /community/votes        → Cast a vote on a comment
"""

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import selectinload
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dependencies import get_current_user
from app.core.logging import get_logger
from app.db.models import Comment, Vote, AuditLog, User, Policy
from app.db.models.community import VoteType, AuditAction
from app.db.session import get_db

router = APIRouter()
logger = get_logger(__name__)


class CommentCreate(BaseModel):
    policy_id: str
    body: str
    parent_id: str | None = None


class VoteCreate(BaseModel):
    target: str           # "comment"
    target_id: str
    vote_type: str        # "upvote" | "downvote"


@router.post("/comments", status_code=status.HTTP_201_CREATED)
async def create_comment(
    payload: CommentCreate,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Post a comment on a policy."""
    # Verify policy exists
    pq = await db.execute(select(Policy).where(Policy.id == payload.policy_id))
    if not pq.scalar_one_or_none():
        raise HTTPException(status_code=404, detail="Policy not found")

    comment = Comment(
        policy_id=payload.policy_id,
        user_id=current_user.id,
        body=payload.body,
        parent_id=payload.parent_id,
    )
    db.add(comment)
    await db.flush()  # generate comment.id before referencing it

    log = AuditLog(
        user_id=current_user.id,
        action=AuditAction.CREATE.value,
        resource_type="comment",
        resource_id=str(comment.id),
    )
    db.add(log)
    await db.flush()

    logger.info("comment_created", comment_id=comment.id, user=current_user.id)
    return {
        "id": comment.id,
        "policy_id": comment.policy_id,
        "body": comment.body,
        "author_username": current_user.username,
        "upvotes": 0,
        "downvotes": 0,
        "created_at": comment.created_at.isoformat() if comment.created_at else None,
    }


@router.get("/comments")
async def list_comments(
    policy_id: str = Query(...),
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """List comments for a policy with vote counts."""
    result = await db.execute(
        select(Comment)
        .options(selectinload(Comment.user))
        .where(Comment.policy_id == policy_id)
        .order_by(Comment.created_at.desc())
        .offset(skip)
        .limit(limit)
    )
    comments = result.scalars().all()

    output = []
    for c in comments:
        # Count votes
        up_q = await db.execute(
            select(Vote).where(Vote.comment_id == c.id, Vote.vote_type == VoteType.UP.value)
        )
        dn_q = await db.execute(
            select(Vote).where(Vote.comment_id == c.id, Vote.vote_type == VoteType.DOWN.value)
        )
        upvotes   = len(up_q.scalars().all())
        downvotes = len(dn_q.scalars().all())

        output.append({
            "id": c.id,
            "body": c.body,
            "author_username": c.user.username if c.user else "unknown",
            "upvotes": upvotes,
            "downvotes": downvotes,
            "created_at": c.created_at.isoformat() if c.created_at else None,
        })
    return output


@router.post("/votes", status_code=status.HTTP_201_CREATED)
async def cast_vote(
    payload: VoteCreate,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Cast or toggle a vote on a comment."""
    if payload.vote_type not in ("up", "down", "upvote", "downvote"):
        raise HTTPException(status_code=400, detail="vote_type must be 'up'/'upvote' or 'down'/'downvote'")
    # Normalise to the enum value used in DB
    vote_type_normalised = "up" if payload.vote_type in ("up", "upvote") else "down"

    # Check for existing vote by this user on this comment
    existing_q = await db.execute(
        select(Vote).where(
            Vote.user_id == current_user.id,
            Vote.comment_id == payload.target_id,
        )
    )
    existing = existing_q.scalar_one_or_none()

    if existing:
        if existing.vote_type == vote_type_normalised:
            # Toggle off
            await db.delete(existing)
            await db.flush()
            return {"action": "removed", "vote_type": vote_type_normalised}
        else:
            existing.vote_type = vote_type_normalised
            await db.flush()
            return {"action": "changed", "vote_type": vote_type_normalised}

    vote = Vote(
        user_id=current_user.id,
        comment_id=payload.target_id,
        vote_type=vote_type_normalised,
    )
    db.add(vote)
    await db.flush()

    return {"action": "created", "vote_type": payload.vote_type}
