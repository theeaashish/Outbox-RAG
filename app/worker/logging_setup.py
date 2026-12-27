"""Register logging hooks before Celery builds its task tracers."""

import logging
from typing import Any

from celery import signals

from app.core.logging import configure_logging
from app.core.logging.context import current_trace, task_trace

logger = logging.getLogger(__name__)


@signals.setup_logging.connect
def setup_worker_logging(**kwargs: Any) -> None:
    """Configure shared logging handlers for Celery workers and Beat."""

    configure_logging(worker=True)


@signals.worker_ready.connect
def worker_ready(**kwargs: Any) -> None:
    """Log when a Celery worker finishes starting and is ready for tasks."""

    logger.info("Celery worker ready", extra={"phase": "success"})


@signals.beat_init.connect
def beat_ready(**kwargs: Any) -> None:
    """Log when the Celery Beat scheduler finishes initializing."""

    logger.info("Celery scheduler started", extra={"phase": "success"})


@signals.worker_shutdown.connect
def worker_stopped(**kwargs: Any) -> None:
    """Log when a Celery worker begins shutting down."""

    logger.info("Celery worker stopped")


@signals.task_prerun.connect
def enter_task(task: Any, task_id: str, **kwargs: Any) -> None:
    """Bind the incoming trace context before a Celery task executes."""

    request = task.request
    request.trace_token = current_trace.set(task_trace(request.headers, task_id))

    logger.debug("Task started", extra={"task_name": task.name, "phase": "start"})


@signals.task_retry.connect
def retry_task(sender: Any, **kwargs: Any) -> None:
    """Log when a Celery task is scheduled to retry."""

    logger.warning(
        "Task scheduled for retry",
        extra={
            "task_name": sender.name,
            "retry_count": sender.request.retries + 1,
        },
    )


@signals.task_failure.connect
def fail_task(sender: Any, exception: Exception, **kwargs: Any) -> None:
    """Log an unhandled Celery task failure with its exception traceback."""

    logger.error("Task failed", extra={"task_name": sender.name}, exc_info=exception)


@signals.task_postrun.connect
def exit_task(task: Any, state: str, **kwargs: Any) -> None:
    """Log task completion and always reset the task's trace context."""

    try:
        logger.debug("Task finished", extra={"task_name": task.name, "status": state})
    finally:
        request = getattr(task, "request", None)
        token = getattr(request, "trace_token", None)
        if request is not None and token is not None:
            request.trace_token = None
            current_trace.reset(token)
