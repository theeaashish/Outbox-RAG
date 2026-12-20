"""Central logging configuration shared by the API, Celery workers, and Beat."""

import logging
import os
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

from app.core.config import settings
from app.core.logging.files import LogFile
from app.core.logging.formatting import EventFormatter


def _include_record(record: logging.LogRecord) -> bool:
    """Drop duplicate framework exception echoes already logged with trace IDs."""

    # The request middleware and Celery failure signal already report these
    # exceptions with their IDs. Framework echoes have no additional context.
    if record.name == "uvicorn.error" and str(record.msg).startswith(
        "Exception in ASGI application"
    ):
        return False

    return not (
        record.name == "celery.app.trace"
        and record.exc_info
        and record.levelno == logging.ERROR
    )


def configure_logging(*, worker: bool = False) -> None:
    """Install the same output policy for Uvicorn, Celery workers and Beat."""

    zone = ZoneInfo(settings.log_timezone)

    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(
        EventFormatter(
            zone,
            style_name=settings.log_format,
            color=settings.log_color_enabled
            and sys.stderr.isatty()
            and "NO_COLOR" not in os.environ,
        )
    )

    handlers: list[logging.Handler] = [console]

    if settings.log_file_enabled:
        for name, days in [
            ("worker" if worker else "app", settings.log_retention_days),
            ("error", settings.log_error_retention_days),
        ]:
            handler = LogFile(
                Path(settings.log_directory) / f"{name}.log",
                zone,
                settings.log_max_file_size_mb * 1024**2,
                days,
                settings.log_compression_enabled,
            )
            handler.setFormatter(EventFormatter(zone, file=True))

            if name == "error":
                handler.setLevel(logging.ERROR)

            handlers.append(handler)

    # Keep SDK wire traffic, SQL parameters and Celery task arguments out of logs.
    for sink in handlers:
        sink.addFilter(_include_record)

    logging.basicConfig(level=logging.WARNING, handlers=handlers, force=True)
    logging.getLogger("app").setLevel(settings.log_level.upper())

    for name in ("uvicorn", "uvicorn.error", "uvicorn.access", "celery"):
        logger = logging.getLogger(name)
        logger.handlers.clear()
        logger.propagate = True
        logger.setLevel(logging.WARNING)
