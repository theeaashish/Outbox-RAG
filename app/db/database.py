import logging
from time import perf_counter

from sqlalchemy import create_engine, event

from app.core.config import settings

logger = logging.getLogger(__name__)

engine = create_engine(
    settings.database_url,
    echo=False,
    pool_pre_ping=True,
    pool_size=settings.database_pool_size,
    max_overflow=settings.database_max_overflow,
)


@event.listens_for(engine, "before_cursor_execute")
def _start_query(conn, cursor, statement, parameters, context, executemany):
    """Record the start timestamp before a SQLAlchemy cursor execution."""

    context.query_start = perf_counter()


@event.listens_for(engine, "after_cursor_execute")
def _finish_query(conn, cursor, statement, parameters, context, executemany):
    """Log query execution duration and warn when it exceeds the slow threshold."""

    duration = (perf_counter() - context.query_start) * 1000
    slow = duration >= settings.log_slow_query_ms

    logger.log(
        logging.WARNING if slow else logging.DEBUG,
        "Slow database query" if slow else "Database query completed",
        extra={"duration_ms": round(duration, 2)},
    )
