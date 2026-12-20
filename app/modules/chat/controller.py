from __future__ import annotations

import asyncio
import logging
import sys
from collections.abc import AsyncIterator, Sequence
from typing import Any, Protocol, TypeVar, cast
from uuid import UUID, uuid4

from fastapi import Request
from sse_starlette.sse import EventSourceResponse
from starlette.concurrency import run_in_threadpool

from app.core.ai.llm.registry import LLMProviderRegistry
from app.core.config import settings
from app.core.exceptions import (
    AIServiceException,
    CitationValidationException,
    DatabaseException,
    ResourceNotFoundException,
)
from app.core.logging.context import current_trace
from app.modules.chat import mapper
from app.modules.chat.protocol.adapter import AGUIProtocolAdapter
from app.modules.chat.schemas import (
    ChatModelInfo,
    ChatModelsResponse,
    ChatResponse,
)
from app.modules.chat.service import (
    ChatEventStream,
    ChatService,
    ChatStreamEvent,
    ChatStreamEventType,
    ChatStreamToken,
)
from app.modules.chat.streaming import ChatStreamCancelReason

logger = logging.getLogger(__name__)

_STREAM_END = object()
_T_co = TypeVar("_T_co", covariant=True)


def _next_stream_event(stream: ChatEventStream) -> ChatStreamEvent | object:
    """Advance a synchronous stream without leaking StopIteration across await."""

    return next(stream, _STREAM_END)


class StreamSink(Protocol[_T_co]):
    """Protocol for adapting internal chat stream events to wire formats."""

    def on_start(self) -> Sequence[_T_co]: ...

    def on_event(self, event: ChatStreamEvent) -> Sequence[_T_co]: ...

    def on_error(self, *, code: str, message: str) -> Sequence[_T_co]: ...


class V1ProtocolSink:
    """Sink for v1 SSE events consumed by EventSourceResponse."""

    def on_start(self) -> Sequence[dict[str, Any]]:
        return []

    def on_event(self, event: ChatStreamEvent) -> Sequence[dict[str, Any]]:
        return [mapper.to_sse_event(event)]

    def on_error(self, *, code: str, message: str) -> Sequence[dict[str, Any]]:
        return [mapper.to_sse_error(code=code, message=message)]


async def _stream_loop[T](
    stream: ChatEventStream,
    request: Request,
    sink: StreamSink[T],
) -> AsyncIterator[T]:
    loop = asyncio.get_running_loop()
    generation_start = loop.time()
    total_deadline = generation_start + settings.chat_stream_total_timeout_seconds
    ttft_deadline = generation_start + settings.chat_stream_first_token_timeout_seconds

    first_token_received = False
    last_token_time: float | None = None
    terminal_emitted = False
    pending_task: asyncio.Task[Any] | None = None

    def _consume_task_exception(task: asyncio.Task[Any]) -> None:
        if not task.cancelled():
            task.exception()

    def report_error(*, code: str, message: str) -> Sequence[T]:
        """Record a stream error on the active trace, log it, and emit sink events."""

        trace = current_trace.get()

        if trace:
            trace.stream_error = code

        logger.error(
            "Chat stream failed", extra={"error_code": code}, exc_info=sys.exception()
        )

        return sink.on_error(code=code, message=message)

    try:
        for item in sink.on_start():
            yield item

        while True:
            if await request.is_disconnected():
                if trace := current_trace.get():
                    trace.stream_error = "disconnect"
                stream.request_cancel(ChatStreamCancelReason.CLIENT_DISCONNECT)
                return

            now = loop.time()

            if not first_token_received:
                token_deadline = ttft_deadline
            else:
                assert last_token_time is not None
                token_deadline = (
                    last_token_time + settings.chat_stream_idle_timeout_seconds
                )

            active_deadline = min(total_deadline, token_deadline)
            remaining_timeout = active_deadline - now

            if total_deadline <= token_deadline:
                timeout_reason = ChatStreamCancelReason.TOTAL_TIMEOUT
                timeout_code = "TOTAL_TIMEOUT"
                timeout_message = (
                    "Assistant response exceeded the generation time limit"
                )
            elif not first_token_received:
                timeout_reason = ChatStreamCancelReason.TTFT_TIMEOUT
                timeout_code = "TTFT_TIMEOUT"
                timeout_message = (
                    "Assistant response timed out waiting for the first token"
                )
            else:
                timeout_reason = ChatStreamCancelReason.IDLE_TIMEOUT
                timeout_code = "IDLE_TIMEOUT"
                timeout_message = "Assistant response stalled while generating"

            if remaining_timeout <= 0:
                cancelled = stream.request_cancel(timeout_reason)
                if cancelled and not terminal_emitted:
                    terminal_emitted = True
                    for item in report_error(
                        code=timeout_code,
                        message=timeout_message,
                    ):
                        yield item
                return

            pending_task = asyncio.create_task(
                run_in_threadpool(_next_stream_event, stream)
            )
            pending_task.add_done_callback(_consume_task_exception)
            try:
                event = await asyncio.wait_for(
                    asyncio.shield(pending_task),
                    timeout=remaining_timeout,
                )
            except TimeoutError:
                cancelled = stream.request_cancel(timeout_reason)
                if cancelled:
                    if not terminal_emitted:
                        terminal_emitted = True
                        for item in report_error(
                            code=timeout_code,
                            message=timeout_message,
                        ):
                            yield item
                    return
                event = await pending_task

            if event is _STREAM_END:
                if not terminal_emitted:
                    terminal_emitted = True
                    for item in report_error(
                        code="INTERNAL_ERROR",
                        message="Streaming ended before completion",
                    ):
                        yield item
                return

            domain_event = cast(ChatStreamEvent, event)
            if (
                domain_event.type == ChatStreamEventType.TOKEN
                and isinstance(domain_event.payload, ChatStreamToken)
                and domain_event.payload.delta
            ):
                first_token_received = True
                last_token_time = loop.time()

            for item in sink.on_event(domain_event):
                yield item

            if domain_event.type == ChatStreamEventType.COMPLETE:
                terminal_emitted = True
                return
    except asyncio.CancelledError:
        stream.request_cancel(ChatStreamCancelReason.CLIENT_DISCONNECT)
        raise
    except ResourceNotFoundException:
        if not terminal_emitted:
            terminal_emitted = True
            for item in report_error(
                code="conversation_not_found",
                message="Conversation not found",
            ):
                yield item
    except DatabaseException:
        if not terminal_emitted:
            terminal_emitted = True
            for item in report_error(
                code="PERSISTENCE_ERROR",
                message="Failed to save assistant response",
            ):
                yield item
    except AIServiceException as exc:
        if not terminal_emitted:
            terminal_emitted = True
            if (
                exc.code == "OUTPUT_LIMIT"
                or stream.snapshot.cancel_reason == ChatStreamCancelReason.OUTPUT_LIMIT
            ):
                for item in report_error(
                    code="OUTPUT_LIMIT",
                    message="Assistant response exceeded the output limit",
                ):
                    yield item
            elif isinstance(exc, CitationValidationException):
                for item in report_error(
                    code="VALIDATION_ERROR",
                    message="Assistant response failed citation validation",
                ):
                    yield item
            else:
                for item in report_error(
                    code="PROVIDER_ERROR",
                    message="Assistant generation failed",
                ):
                    yield item
    except Exception:  # noqa: BLE001
        if not terminal_emitted:
            terminal_emitted = True
            for item in report_error(
                code="INTERNAL_ERROR",
                message="Internal streaming error",
            ):
                yield item
    finally:
        await run_in_threadpool(stream.close)
        if pending_task is not None and not pending_task.done():
            try:
                await asyncio.wait_for(asyncio.shield(pending_task), timeout=1.0)
            except (TimeoutError, asyncio.CancelledError):
                pass
            except Exception:
                logger.debug(
                    "Unexpected error during stream task cleanup",
                    exc_info=True,
                )
        if (
            pending_task is not None
            and pending_task.done()
            and not pending_task.cancelled()
        ):
            pending_task.exception()


class ChatController:
    """Thin controller for synchronous and streaming chat requests."""

    def __init__(
        self,
        *,
        chat_service: ChatService,
        llm_registry: LLMProviderRegistry | None = None,
    ) -> None:
        self._chat_service = chat_service
        self._llm_registry = llm_registry

    def get_available_models(self) -> ChatModelsResponse:
        """Return the available chat models and default selection for clients."""
        if self._llm_registry is not None:
            models = [
                ChatModelInfo(
                    id=m.id,
                    name=m.name,
                    provider=m.provider,
                    is_default=m.is_default,
                )
                for m in self._llm_registry.get_available_models()
            ]
            default_model = self._llm_registry.default_model_id
        else:
            default_model = settings.groq_chat_model
            models = [
                ChatModelInfo(
                    id=settings.groq_chat_model,
                    name=f"Groq ({settings.groq_chat_model})",
                    provider="groq",
                    is_default=True,
                ),
                ChatModelInfo(
                    id=settings.gemini_chat_model,
                    name=f"Gemini ({settings.gemini_chat_model})",
                    provider="gemini",
                    is_default=False,
                ),
            ]

        return ChatModelsResponse(
            default_model=default_model,
            models=models,
        )

    async def send_message(
        self,
        *,
        user_id: UUID,
        conversation_id: UUID,
        content: str,
        model: str | None = None,
    ) -> ChatResponse:
        """Generate one assistant response and map it to the API contract."""

        result = await run_in_threadpool(
            self._chat_service.send_message,
            user_id=user_id,
            conversation_id=conversation_id,
            content=content,
            model=model,
        )

        return mapper.to_chat_response(
            assistant_message=result.assistant_message,
        )

    async def stream_message(
        self,
        *,
        user_id: UUID,
        conversation_id: UUID,
        content: str,
        request: Request,
        model: str | None = None,
    ) -> EventSourceResponse:
        """Prepare a turn, then expose its provider output as SSE events."""

        prepared = await run_in_threadpool(
            self._chat_service.prepare_turn,
            user_id=user_id,
            conversation_id=conversation_id,
            content=content,
            model=model,
        )
        stream = self._chat_service.stream_prepared_turn(prepared=prepared)
        sink = V1ProtocolSink()

        return EventSourceResponse(
            _stream_loop(stream, request, sink),
            ping=settings.chat_stream_ping_interval_seconds,
            headers={
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
            },
        )

    async def stream_ag_ui_message(
        self,
        *,
        user_id: UUID,
        conversation_id: UUID,
        content: str,
        request: Request,
        client_run_id: str | None = None,
        model: str | None = None,
    ) -> EventSourceResponse:
        """Prepare a turn, then expose its provider output as AG-UI SSE frames."""

        prepared = await run_in_threadpool(
            self._chat_service.prepare_turn,
            user_id=user_id,
            conversation_id=conversation_id,
            content=content,
            model=model,
        )
        stream = self._chat_service.stream_prepared_turn(prepared=prepared)
        run_id = client_run_id or str(uuid4())
        adapter = AGUIProtocolAdapter(
            run_id=run_id,
            thread_id=str(conversation_id),
            assistant_message_id=prepared.assistant_message_id,
        )

        return EventSourceResponse(
            _stream_loop(stream, request, adapter),
            ping=settings.chat_stream_ping_interval_seconds,
            headers={
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
            },
        )
