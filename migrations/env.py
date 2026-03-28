"""
Alembic env.py — configured for async SQLAlchemy with psycopg.
Runs in online mode only (no offline mode needed for this project).
"""

import asyncio
from logging.config import fileConfig

from alembic import context
from sqlalchemy.ext.asyncio import async_engine_from_config
from sqlalchemy import pool

# Load all models so Alembic knows about every table
import app.db.models  # noqa: F401 — side-effect import
from app.db.session import Base
from app.core.config import get_settings

settings = get_settings()

# Alembic Config object
config = context.config

# Override sqlalchemy.url from our pydantic settings
# Use sync URL for Alembic (it wraps it in run_sync anyway)
config.set_main_option("sqlalchemy.url", settings.DATABASE_URL_SYNC)

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def run_migrations_online() -> None:
    """Run migrations in 'online' mode using async engine."""

    connectable = async_engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
        url=settings.DATABASE_URL,  # async URL
    )

    async def do_run():
        async with connectable.connect() as connection:
            await connection.run_sync(_run_sync_migrations)

    asyncio.run(do_run())


def _run_sync_migrations(connection):
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        compare_type=True,
        compare_server_default=True,
    )
    with context.begin_transaction():
        context.run_migrations()


run_migrations_online()
