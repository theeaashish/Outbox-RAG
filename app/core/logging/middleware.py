"""ASGI request tracing middleware and route-level request lifecycle logging."""

import asyncio
import logging
from http import HTTPStatus
from time import perf_counter
from uuid import UUID, uuid4

from fastapi import FastAPI, Request
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.config import settings
from app.core.logging.context import Trace, current_trace, upload_flow

logger = logging.getLogger(__name__)


def _route(scope: Scope) -> str:
    """Resolve the matched route template without exposing raw path parameters."""

    template = getattr(scope.get("route"), "path", "<unmatched>")

    for prefix in (settings.api_v1_prefix, settings.api_v2_prefix):
        if scope["path"].startswith(prefix + "/") and not template.startswith(
            prefix + "/"
        ):
            return prefix + template

    return template


async def log_request_start(request: Request) -> None:
    """Bind document upload flow IDs and emit a start log for matched routes."""

    # At dependency resolution the route template is known. Never log the raw URL.
    if document_id := request.path_params.get("document_id"):
        try:
            upload_flow(UUID(str(document_id)))
        except ValueError:
            pass  # FastAPI will return the usual validation error.

    if settings.log_requests_enabled:
        route = _route(request.scope)
        logger.log(
            logging.DEBUG if route == "/health" else logging.INFO,
            f"{request.method} {route}",
            extra={"phase": "start"},
        )


class RequestLogging:
    """ASGI middleware that attaches trace IDs and logs each HTTP request outcome."""

    def __init__(self, app: ASGIApp):
        """Store the wrapped ASGI application."""

        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Create a per-request Trace, inject response ID headers, and log completion."""

        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = str(uuid4())
        trace = Trace(flow_id=request_id, request_id=request_id)
        token = current_trace.set(trace)

        started = perf_counter()
        status = 500
        streaming = False
        finished = False

        async def send_with_ids(message: Message) -> None:
            """Attach trace headers on response start and track body completion."""

            nonlocal status, streaming, finished

            if message["type"] == "http.response.start":
                status = message["status"]
                headers = MutableHeaders(scope=message)
                headers["X-Request-ID"] = request_id
                headers["X-Flow-ID"] = trace.flow_id
                streaming = headers.get("content-type", "").startswith(
                    "text/event-stream"
                )

            await send(message)

            if message["type"] == "http.response.body" and not message.get("more_body"):
                finished = True

        try:
            await self.app(scope, receive, send_with_ids)

        except asyncio.CancelledError:
            trace.stream_error = "cancelled"
            raise

        except Exception as exc:
            trace.failure = exc
            raise

        finally:
            try:
                self._log_result(scope, trace, status, started, streaming, finished)
            finally:
                trace.failure = None
                current_trace.reset(token)

    @staticmethod
    def _log_result(
        scope: Scope,
        trace: Trace,
        status: int,
        started: float,
        streaming: bool,
        finished: bool,
    ) -> None:
        """Classify the request outcome, severity, and duration and emit its log."""

        duration = round((perf_counter() - started) * 1000, 2)
        route = _route(scope)
        level, outcome = logging.INFO, "completed"

        if status >= 500 or (trace.failure and status < 400):
            level, outcome = logging.ERROR, "failed"
        elif status >= 400:
            level, outcome = logging.WARNING, "rejected"
        elif trace.stream_error or not finished:
            level, outcome = logging.WARNING, "interrupted"
        elif not streaming and duration >= settings.log_slow_request_ms:
            level, outcome = logging.WARNING, "completed slowly"
        elif route == "/health":
            level = logging.DEBUG

        if settings.log_requests_enabled or level >= logging.WARNING:
            if status >= 400 and status in HTTPStatus:
                outcome += f" ({HTTPStatus(status).phrase})"

            logger.log(
                level,
                f"{scope['method']} {route} {outcome}",
                extra={
                    "phase": "success",
                    "status_code": status,
                    "duration_ms": duration,
                    "error_code": trace.stream_error,
                    "error_type": type(trace.failure).__name__
                    if trace.failure
                    else None,
                },
                exc_info=trace.failure if level == logging.ERROR else None,
            )


class LoggedAPI(FastAPI):
    """FastAPI subclass that wraps the full middleware stack in RequestLogging."""

    def build_middleware_stack(self) -> ASGIApp:
        """Wrap Starlette's outer middleware stack so debug 500s are also traced."""

        # Wrap Starlette's outer ServerErrorMiddleware too, including debug 500s.
        return RequestLogging(super().build_middleware_stack())
