"""
Health check endpoints — liveness and readiness probes.
"""

import time
from typing import Any

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.session import get_db

router = APIRouter()
_startup_time = time.time()
settings = get_settings()


@router.get("/", summary="Liveness probe")
async def liveness() -> dict[str, Any]:
    """Simple liveness check — returns 200 if the process is alive."""
    return {
        "status": "ok",
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "environment": settings.ENVIRONMENT,
        "uptime_seconds": round(time.time() - _startup_time, 2),
    }


@router.get("/ready", summary="Readiness probe")
async def readiness(db: AsyncSession = Depends(get_db)) -> dict[str, Any]:
    """
    Readiness check — verifies DB connectivity.
    Returns 200 when the service is ready to accept traffic.
    """
    from sqlalchemy import text

    try:
        await db.execute(text("SELECT 1"))
        db_ok = True
        db_message = "connected"
    except Exception as exc:
        db_ok = False
        db_message = str(exc)

    return {
        "status": "ready" if db_ok else "degraded",
        "checks": {
            "database": {"ok": db_ok, "message": db_message},
        },
    }
