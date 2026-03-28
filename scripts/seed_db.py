"""
Seed script — creates all roles and a default super-admin user.
Run with: uv run python scripts/seed_db.py
"""

import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import AsyncSessionLocal, engine, Base
from app.db.models import Role, User, RoleName
from app.core.security import hash_password
from app.core.logging import setup_logging, get_logger

setup_logging()
logger = get_logger(__name__)

ROLES = [
    (RoleName.SUPER_ADMIN, "Full platform control"),
    (RoleName.ADMIN, "Upload policies and manage content"),
    (RoleName.REVIEWER, "Review and approve policy summaries"),
    (RoleName.COMMUNITY_USER, "View published summaries and comment"),
]

DEFAULT_ADMIN_EMAIL = os.getenv("SEED_ADMIN_EMAIL", "admin@policyiq.dev")
DEFAULT_ADMIN_PASSWORD = os.getenv("SEED_ADMIN_PASSWORD", "Admin@12345!")


async def seed_roles(db: AsyncSession) -> dict[str, Role]:
    """Upsert all roles, return name → Role mapping."""
    role_map: dict[str, Role] = {}
    for role_name, description in ROLES:
        result = await db.execute(select(Role).where(Role.name == role_name.value))
        role = result.scalar_one_or_none()
        if not role:
            role = Role(name=role_name.value, description=description)
            db.add(role)
            logger.info("role_created", name=role_name.value)
        else:
            logger.info("role_exists", name=role_name.value)
        role_map[role_name.value] = role
    await db.flush()
    return role_map


async def seed_admin(db: AsyncSession, role_map: dict[str, Role]) -> None:
    """Create a default super-admin user if one doesn't exist."""
    result = await db.execute(select(User).where(User.email == DEFAULT_ADMIN_EMAIL))
    existing = result.scalar_one_or_none()
    if existing:
        logger.info("admin_exists", email=DEFAULT_ADMIN_EMAIL)
        return

    admin = User(
        email=DEFAULT_ADMIN_EMAIL,
        username="superadmin",
        hashed_password=hash_password(DEFAULT_ADMIN_PASSWORD),
        full_name="Platform Super Admin",
        is_active=True,
        is_verified=True,
    )
    admin.roles = [
        role_map[RoleName.SUPER_ADMIN.value],
        role_map[RoleName.ADMIN.value],
    ]
    db.add(admin)
    await db.flush()
    logger.info("admin_created", email=DEFAULT_ADMIN_EMAIL)
    print(f"\n✅ Super-admin created: {DEFAULT_ADMIN_EMAIL} / {DEFAULT_ADMIN_PASSWORD}")
    print("   ⚠️  Change this password immediately in production!\n")


async def main() -> None:
    logger.info("seed_start")

    # Ensure tables exist (for dev only — production uses Alembic)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with AsyncSessionLocal() as db:
        role_map = await seed_roles(db)
        await seed_admin(db, role_map)
        await db.commit()

    logger.info("seed_complete")
    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
