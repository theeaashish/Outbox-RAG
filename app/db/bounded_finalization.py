"""Bound database work for one completed Balanced answer."""

import logging
from asyncio import CancelledError
from collections.abc import Callable
from dataclasses import dataclass, field
from threading import Event
from time import monotonic

from anyio import current_time, fail_after
from sqlalchemy import event
from sqlalchemy.engine import Connection
from sqlalchemy.exc import DBAPIError
from sqlalchemy.exc import TimeoutError as PoolTimeout
from sqlalchemy.ext.asyncio import AsyncConnection
from sqlalchemy.orm import Session

from app.core.exceptions import FinalizationTimeout
from app.db import async_pool
from app.db.session import managed_session

logger = logging.getLogger(__name__)
CLEANUP_SECONDS = 1.0


@dataclass(frozen=True, slots=True)
class FinalizationBudget:
    """Validation, writes, reload and title work share this absolute deadline."""

    deadline: float
    committing: Event = field(default_factory=Event)

    @property
    def settlement_deadline(self) -> float:
        """Return the deadline including the bounded post-deadline commit allowance."""

        return self.deadline + CLEANUP_SECONDS

    def remaining(self) -> float:
        """Return remaining finalization seconds or raise FinalizationTimeout."""

        seconds = self.deadline - monotonic()

        if seconds <= 0:
            raise FinalizationTimeout

        return seconds


def _run_repository[T](
    connection: Connection,
    operation: Callable[[Session], T],
    budget: FinalizationBudget,
    write: bool,
) -> T:
    """Execute one repository operation with transaction-local SQL and lock limits."""

    def apply_limits(conn, cursor, statement, parameters, context, executemany):
        """Cap statement_timeout and lock_timeout to the remaining budget."""

        # This includes implicit ORM queries, such as loading the source collection.
        milliseconds = int(budget.remaining() * 1000)

        if milliseconds < 2:
            raise FinalizationTimeout

        cursor.execute(
            "SELECT set_config('statement_timeout', %s, true), "
            "set_config('lock_timeout', %s, true)",
            (f"{milliseconds}ms", f"{milliseconds // 2}ms"),
        )
        budget.remaining()

    event.listen(connection, "before_cursor_execute", apply_limits)

    try:
        # The outer connection owns the transaction. Flush all writes before
        # entering the commit window so no inserts can start during settlement.
        with managed_session(bind=connection) as db:
            result = operation(db)

            if write:
                db.flush()

            return result
    finally:
        event.remove(connection, "before_cursor_execute", apply_limits)


async def _commit(connection: AsyncConnection, budget: FinalizationBudget) -> None:
    """Only a commit already in flight can use the cleanup allowance."""

    budget.committing.set()

    try:
        budget.remaining()
        await connection.commit()
    except CancelledError:
        # SQLAlchemy releases or invalidates the connection on cancellation.
        logger.warning("Commit settlement timed out, outcome unknown")
        raise
    except (DBAPIError, OSError) as exc:
        if (
            isinstance(exc, DBAPIError)
            and not exc.connection_invalidated
            and getattr(exc.orig, "sqlstate", None)
        ):
            raise

        logger.warning("Connection lost during commit, outcome unknown")

        try:
            await connection.invalidate()
        except (DBAPIError, OSError):
            logger.warning("Failed to invalidate lost connection", exc_info=True)

        raise FinalizationTimeout from exc
    finally:
        budget.committing.clear()


def run_finalization[T](
    operation: Callable[[Session], T],
    budget: FinalizationBudget,
    *,
    write: bool,
) -> T:
    """Run one transaction. A post-commit reload gets a fresh transaction."""

    async def execute() -> T:
        """Execute checkout, transaction work, and optional bounded commit."""

        # Level cancellation bounds checkout, network reads and driver recovery.
        with fail_after(budget.remaining()) as scope:
            async with async_pool.async_engine.connect() as connection:
                budget.remaining()
                await connection.begin()

                result = await connection.run_sync(
                    _run_repository, operation, budget, write
                )

                if write:
                    # Convert the remaining monotonic interval to AnyIO's clock.
                    remaining = budget.settlement_deadline - monotonic()
                    scope.deadline = current_time() + remaining
                    await _commit(connection, budget)

                budget.remaining()

                return result

    budget.remaining()

    try:
        result = async_pool.database_portal().call(execute)
    except (TimeoutError, PoolTimeout) as exc:
        raise FinalizationTimeout from exc
    except DBAPIError as exc:
        if getattr(exc.orig, "sqlstate", None) in {"57014", "55P03"}:
            raise FinalizationTimeout from exc

        raise

    budget.remaining()

    return result
