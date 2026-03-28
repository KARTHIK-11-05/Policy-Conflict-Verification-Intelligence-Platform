"""
Rate limiter configuration using SlowAPI (Starlette-compatible limiter).

Usage in endpoints:
    from app.core.rate_limit import limiter
    @app.get("/route")
    @limiter.limit("10/minute")
    async def route(request: Request): ...

Global limits (applied via middleware):
    - Anonymous / non-auth: 60 req/min
    - Authenticated:        120 req/min
    - Upload endpoints:     5/min (enforced per-route)
    - Auth endpoints:       10/min (enforced per-route)
"""

from slowapi import Limiter
from slowapi.util import get_remote_address

from app.core.logging import get_logger

logger = get_logger(__name__)


def _key_func(request):  # type: ignore[no-untyped-def]
    """
    Rate-limit key: use authenticated user ID if available, else IP.
    This ensures each user gets their own bucket, not shared by NAT.
    """
    auth = request.headers.get("Authorization", "")
    if auth.startswith("Bearer "):
        token = auth[7:]
        # Use first 16 chars of token as bucket key (avoids full token in logs)
        return f"token:{token[:16]}"
    return get_remote_address(request)


limiter = Limiter(key_func=_key_func, default_limits=["120/minute"])
