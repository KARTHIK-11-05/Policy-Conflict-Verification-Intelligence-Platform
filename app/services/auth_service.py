"""
Authentication service — registration, login, token management.
"""

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.logging import get_logger
from app.core.security import (
    create_access_token,
    create_refresh_token,
    hash_password,
    verify_password,
    decode_token,
)
from app.db.models import User, Role, RoleName
from app.schemas.auth import UserRegisterRequest, UserLoginRequest, TokenResponse

settings = get_settings()
logger = get_logger(__name__)


class AuthError(Exception):
    """Raised for authentication / authorisation failures."""


async def _get_role(db: AsyncSession, name: RoleName) -> Role | None:
    result = await db.execute(select(Role).where(Role.name == name.value))
    return result.scalar_one_or_none()


async def register_user(db: AsyncSession, payload: UserRegisterRequest) -> User:
    """Create a new user with the community_user role."""
    # Check uniqueness
    existing = await db.execute(select(User).where(User.email == payload.email))
    if existing.scalar_one_or_none():
        raise AuthError("email_already_registered")

    existing_u = await db.execute(select(User).where(User.username == payload.username))
    if existing_u.scalar_one_or_none():
        raise AuthError("username_already_taken")

    community_role = await _get_role(db, RoleName.COMMUNITY_USER)
    if not community_role:
        raise AuthError("roles_not_seeded")

    user = User(
        email=payload.email,
        username=payload.username,
        hashed_password=hash_password(payload.password),
        full_name=payload.full_name,
        organisation=payload.organisation,
    )
    user.roles = [community_role]
    db.add(user)
    await db.flush()

    logger.info("user_registered", user_id=user.id, email=user.email)
    return user


async def login_user(db: AsyncSession, payload: UserLoginRequest) -> TokenResponse:
    """Authenticate user and return JWT token pair."""
    result = await db.execute(select(User).where(User.email == payload.email))
    user: User | None = result.scalar_one_or_none()

    if not user or not verify_password(payload.password, user.hashed_password):
        raise AuthError("invalid_credentials")

    if not user.is_active:
        raise AuthError("account_inactive")

    access = create_access_token(user.id, user.role_names)
    refresh = create_refresh_token(user.id)

    logger.info("user_login", user_id=user.id)
    return TokenResponse(
        access_token=access,
        refresh_token=refresh,
        expires_in=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
    )


async def refresh_tokens(db: AsyncSession, refresh_token: str) -> TokenResponse:
    """Validate refresh token and issue a new access token."""
    from jose import JWTError

    try:
        payload = decode_token(refresh_token)
    except JWTError:
        raise AuthError("invalid_refresh_token")

    if payload.get("type") != "refresh":
        raise AuthError("invalid_token_type")

    user_id: str = payload["sub"]
    result = await db.execute(select(User).where(User.id == user_id))
    user: User | None = result.scalar_one_or_none()

    if not user or not user.is_active:
        raise AuthError("user_not_found")

    access = create_access_token(user.id, user.role_names)
    new_refresh = create_refresh_token(user.id)

    return TokenResponse(
        access_token=access,
        refresh_token=new_refresh,
        expires_in=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
    )
