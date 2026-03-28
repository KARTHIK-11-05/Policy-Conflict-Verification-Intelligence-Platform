"""
FastAPI dependencies for JWT authentication and RBAC.
Usage:
    current_user = Depends(get_current_user)
    admin_user   = Depends(require_role(RoleName.ADMIN))
"""

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import decode_token
from app.db.models import User, RoleName
from app.db.session import get_db

bearer_scheme = HTTPBearer(auto_error=False)

_401 = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="Not authenticated",
    headers={"WWW-Authenticate": "Bearer"},
)
_403 = HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Insufficient permissions")


async def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: AsyncSession = Depends(get_db),
) -> User:
    """Extract and validate JWT, return the authenticated User model."""
    if not credentials:
        raise _401

    try:
        payload = decode_token(credentials.credentials)
    except JWTError:
        raise _401

    if payload.get("type") != "access":
        raise _401

    user_id: str | None = payload.get("sub")
    if not user_id:
        raise _401

    result = await db.execute(select(User).where(User.id == user_id))
    user: User | None = result.scalar_one_or_none()

    if not user or not user.is_active:
        raise _401

    return user


def require_role(*roles: RoleName):
    """Dependency factory — returns a dependency that enforces one of the given roles."""

    async def _check(current_user: User = Depends(get_current_user)) -> User:
        for role in roles:
            if current_user.has_role(role):
                return current_user
        raise _403

    return _check


# Pre-built role guards
require_admin = require_role(RoleName.ADMIN, RoleName.SUPER_ADMIN)
require_reviewer = require_role(RoleName.REVIEWER, RoleName.ADMIN, RoleName.SUPER_ADMIN)
require_super_admin = require_role(RoleName.SUPER_ADMIN)
