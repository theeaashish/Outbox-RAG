"""One event loop and async PostgreSQL pool for time-limited operations."""

from atexit import register
from contextlib import ExitStack
from threading import Lock

from anyio.from_thread import BlockingPortal, start_blocking_portal
from sqlalchemy.ext.asyncio import create_async_engine

from app.db.database import engine

async_engine = create_async_engine(engine.url, pool_pre_ping=True)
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

    if _portal is not None:
        try:
            _portal.call(async_engine.dispose)
        finally:
            _resources.close()
