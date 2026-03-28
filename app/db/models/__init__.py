"""
DB models package — import everything so Alembic auto-detects all tables.
"""

from app.db.models.user import User, Role, RoleName, user_roles
from app.db.models.policy import Policy, PolicyVersion, Clause, PolicyStatus
from app.db.models.analysis import (
    ClauseEmbedding,
    ConflictRecord,
    ExperimentRun,
    ConflictType,
    ClassifierMode,
)
from app.db.models.community import Comment, Vote, AuditLog, VoteType, AuditAction
from app.db.models.summary import PolicySummary, SummaryMethod, SummaryStatus
from app.db.models.ranking import PolicyRanking

__all__ = [
    "User", "Role", "RoleName", "user_roles",
    "Policy", "PolicyVersion", "Clause", "PolicyStatus",
    "ClauseEmbedding", "ConflictRecord", "ExperimentRun",
    "ConflictType", "ClassifierMode",
    "Comment", "Vote", "AuditLog", "VoteType", "AuditAction",
    "PolicySummary", "SummaryMethod", "SummaryStatus",
    "PolicyRanking",
]
