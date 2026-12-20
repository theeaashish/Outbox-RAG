from __future__ import annotations

from atexit import register
from collections.abc import Callable
from contextlib import ExitStack
from threading import Lock
from time import monotonic

from anyio import fail_after
from anyio.from_thread import BlockingPortal, start_blocking_portal
from sqlalchemy import text
from sqlalchemy.engine import Connection
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.orm import Session

from app.db.classification import classify_database_exception
from app.db.database import engine
from app.db.session import managed_session

_read_engine = create_async_engine(engine.url, pool_pre_ping=True)
_resources = ExitStack()
_portal_lock = Lock()
_portal: BlockingPortal | None = None


def _read_portal() -> BlockingPortal:
    # A single loop owns the async pool across synchronous workflow workers.
    global _portal
    with _portal_lock:
        if _portal is None:
            _portal = _resources.enter_context(start_blocking_portal())
        return _portal


@register
def _close_read_pool() -> None:
    if _portal is not None:
        try:
            _portal.call(_read_engine.dispose)
        finally:
            _resources.close()


def run_bounded_read[T](
    read: Callable[[Session], T],
    *,
    deadline: float,
    before_execute: Callable[[], object] | None = None,
) -> T:
    """Run one synchronous repository read with an absolute database I/O deadline."""

    def read_in_session(connection: Connection) -> T:
        """Check cancellation, set statement_timeout, and execute the read."""
        # Cancellation may have won while waiting for a pooled connection.
        if before_execute is not None:
            before_execute()
        with managed_session(bind=connection) as db:
            remaining_ms = int((deadline - monotonic()) * 1000)
            if remaining_ms < 1:
                raise TimeoutError
            db.execute(
                text("SELECT set_config('statement_timeout', :timeout, true)"),
                {"timeout": f"{remaining_ms}ms"},
            )
            if monotonic() >= deadline:
                raise TimeoutError
            return read(db)

    async def read_with_deadline() -> T:
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError
        # Level cancellation also bounds psycopg's recovery from a cancelled read.
        with fail_after(remaining):
            async with _read_engine.connect() as connection:
                return await connection.run_sync(read_in_session)

    try:
        if monotonic() >= deadline:
            raise TimeoutError
        result = _read_portal().call(read_with_deadline)
        if monotonic() >= deadline:
            raise TimeoutError
        return result
    except (TimeoutError, SQLAlchemyError) as exc:
        raise classify_database_exception(
            exc,
            transient_message="Retrieval database temporarily unavailable",
            permanent_message="Retrieval database read failed",
        ) from exc
