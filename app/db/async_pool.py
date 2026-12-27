"""One event loop and async PostgreSQL pool for time-limited operations."""

from atexit import register
from contextlib import ExitStack
from threading import Lock

from anyio.from_thread import BlockingPortal, start_blocking_portal
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.config import settings
from app.db.database import engine

# A separate async pool is required so anyio.fail_after can bound checkout,
# SQL execution, and psycopg recovery independently of the sync QueuePool.
async_engine = create_async_engine(
    engine.url,
    pool_pre_ping=True,
    pool_size=settings.database_pool_size,
    max_overflow=settings.database_max_overflow,
)
_resources = ExitStack()
_portal_lock = Lock()
_portal: BlockingPortal | None = None


def database_portal() -> BlockingPortal:
    """Return the shared blocking portal owning the async PostgreSQL pool."""

    # A single loop owns the async pool across synchronous workflow workers.
    global _portal

    with _portal_lock:
        if _portal is None:
            _portal = _resources.enter_context(start_blocking_portal())

        return _portal


@register
def _close_pool() -> None:
    """Dispose the shared async engine and close the portal at process exit."""

    global _portal

    with _portal_lock:
        portal = _portal
        _portal = None

        if portal is not None:
            try:
                portal.call(async_engine.dispose)
            finally:
                _resources.close()
