"""
Async performance utilities:
  - timeout_guard: wraps an async coroutine with a configurable deadline
  - run_in_executor: offloads CPU-bound work to a thread pool
  - retry_async: simple exponential-backoff retry decorator
"""

from __future__ import annotations

import asyncio
import functools
import logging
import time
from typing import Any, Callable, Coroutine, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


async def timeout_guard(
    coro: Coroutine[Any, Any, T],
    seconds: float,
    label: str = "operation",
) -> T:
    """
    Run `coro` with a hard timeout.

    Args:
        coro:    Async coroutine to run.
        seconds: Deadline in seconds.
        label:   Human-readable name for logging.

    Raises:
        asyncio.TimeoutError if deadline is exceeded.
    """
    t0 = time.perf_counter()
    try:
        result = await asyncio.wait_for(coro, timeout=seconds)
        elapsed = (time.perf_counter() - t0) * 1000
        logger.info(f"[perf] {label} completed in {elapsed:.1f}ms")
        return result
    except asyncio.TimeoutError:
        elapsed = (time.perf_counter() - t0) * 1000
        logger.warning(f"[perf] {label} TIMED OUT after {elapsed:.1f}ms (limit={seconds}s)")
        raise asyncio.TimeoutError(f"{label} exceeded {seconds}s deadline")


async def run_in_executor(func: Callable[..., T], *args: Any) -> T:
    """
    Run a synchronous CPU-bound function in the default thread pool executor,
    keeping the event loop free.

    Usage:
        result = await run_in_executor(heavy_sync_function, arg1, arg2)
    """
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, functools.partial(func, *args))


def retry_async(
    max_attempts: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0,
    exceptions: tuple = (Exception,),
):
    """
    Decorator for async functions — retries with exponential backoff.

    Args:
        max_attempts: Maximum number of total attempts (including first).
        delay:        Initial wait in seconds before first retry.
        backoff:      Multiplier applied to delay after each failure.
        exceptions:   Exception types to catch and retry on.
    """
    def decorator(func: Callable[..., Coroutine[Any, Any, T]]) -> Callable[..., Coroutine[Any, Any, T]]:
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> T:
            current_delay = delay
            last_exc: Exception | None = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return await func(*args, **kwargs)
                except exceptions as exc:
                    last_exc = exc
                    if attempt < max_attempts:
                        logger.warning(
                            f"[retry] {func.__name__} attempt {attempt}/{max_attempts} failed: {exc}. "
                            f"Retrying in {current_delay:.1f}s…"
                        )
                        await asyncio.sleep(current_delay)
                        current_delay *= backoff
            raise last_exc  # type: ignore[misc]
        return wrapper
    return decorator
