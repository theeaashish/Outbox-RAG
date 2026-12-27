from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Sequence
from time import monotonic
from typing import Any, Protocol, TypeVar
from uuid import UUID, uuid4

from fastapi import Request
from sse_starlette.sse import EventSourceResponse
from starlette.concurrency import run_in_threadpool

from app.core.ai.llm.registry import LLMProviderRegistry
from app.core.ai.workflow.models import ChatEffort
from app.core.config import settings
from app.core.exceptions import (
    AIServiceException,
    CitationValidationException,
    DatabaseException,
    FinalizationTimeout,
    ResourceNotFoundException,
)
from app.core.logging.context import current_trace
from app.db.bounded_finalization import CLEANUP_SECONDS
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
)
from app.modules.chat.streaming import (
    ChatStreamCancelReason,
    ChatStreamState,
    GenerationWatchdog,
)

logger = logging.getLogger(__name__)

_T_co = TypeVar("_T_co", covariant=True)


def _next_stream_event(stream: ChatEventStream) -> ChatStreamEvent | None:
    """Advance a synchronous stream without leaking StopIteration across await."""

    return next(stream, None)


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


class _StreamTimeout(Exception):
    """Internal timeout carrying the public error code and message."""

    def __init__(self, reason: ChatStreamCancelReason) -> None:
        """Build a timeout exception for the given cancellation reason."""

        self.code = reason.name
        self.message = {
            ChatStreamCancelReason.TOTAL_TIMEOUT: "Assistant response exceeded the generation time limit",
            ChatStreamCancelReason.TTFT_TIMEOUT: "Assistant response timed out waiting for the first token",
            ChatStreamCancelReason.IDLE_TIMEOUT: "Assistant response stalled while generating",
        }[reason]


class _UnexpectedStreamEnd(Exception):
    """Raised when the stream ends without a terminal completion or cancel."""


class _StreamReader:
    """Own the one pending synchronous read across generation and persistence."""

    def __init__(self, stream: ChatEventStream) -> None:
        """Initialize watchdog tracking and completion notification for one stream."""

        self.stream = stream
        self.pending: asyncio.Task[ChatStreamEvent | None] | None = None
        self.completion: asyncio.Future[None] | None = None

        if isinstance(stream, ChatEventStream) and stream.lifecycle.balanced:
            loop = asyncio.get_running_loop()
            completed: asyncio.Future[None] = loop.create_future()
            self.completion = completed

            def notify_completion() -> None:
                """Wake the event loop when Balanced provider completion wins."""

                loop.call_soon_threadsafe(completed.set_result, None)

            self.watchdog = stream.lifecycle.start_generation(notify_completion)
        else:
            self.watchdog = GenerationWatchdog.start()

    def _pending_read(self) -> asyncio.Task[ChatStreamEvent | None]:
        """Return the single in-flight read task, starting one if none exists."""

        if self.pending is None:
            self.pending = asyncio.create_task(
                run_in_threadpool(_next_stream_event, self.stream)
            )

        return self.pending

    async def _read_finalization(self, deadline: float) -> ChatStreamEvent | None:
        """Await the pending read under the shared absolute finalization deadline."""

        remaining = deadline - monotonic()

        if remaining <= 0:
            raise FinalizationTimeout

        try:
            return await asyncio.wait_for(
                asyncio.shield(self._pending_read()), remaining
            )
        except TimeoutError as exc:
            raise FinalizationTimeout from exc

    async def _read_generation(self) -> ChatStreamEvent | None:
        """Wait for the next generation event, completion signal, or deadline."""

        remaining = self.watchdog.deadline - monotonic()

        if remaining > 0:
            read = self._pending_read()

            # asyncio.wait leaves the read running when the deadline or completion wins.
            waiting: set[asyncio.Future[Any]] = {read}

            if self.completion is not None:
                waiting.add(self.completion)

            done, _ = await asyncio.wait(
                waiting, timeout=remaining, return_when=asyncio.FIRST_COMPLETED
            )

            if read in done:
                return read.result()

            if self.completion is not None and self.completion in done:
                deadline = self.stream.snapshot.finalization_deadline
                assert deadline is not None

                return await self._read_finalization(deadline)

        # Both a pre-expired deadline and a timed-out read race with completion.
        reason = self.watchdog.reason

        if self.stream.request_cancel(reason):
            raise _StreamTimeout(reason)

        snapshot = self.stream.snapshot

        if snapshot.state == ChatStreamState.FAILED:
            if self.pending is not None:
                if not self.pending.done():
                    await asyncio.wait({self.pending}, timeout=CLEANUP_SECONDS)

                if self.pending.done():
                    return self.pending.result()

            raise RuntimeError("Stream failed before completion")

        if snapshot.state == ChatStreamState.CANCELLED:
            return None

        if self.completion is not None:
            if snapshot.finalization_deadline is None:
                raise RuntimeError(
                    "Completed Balanced turn has no finalization deadline"
                )

            return await self._read_finalization(snapshot.finalization_deadline)

        # Fast has always allowed a completed provider to finish persisting.
        return await self._pending_read()

    async def next_event(self) -> ChatStreamEvent | None:
        """Return the next stream event using generation or finalization bounds."""

        snapshot = self.stream.snapshot

        if self.completion is not None and snapshot.finalization_deadline is not None:
            event = await self._read_finalization(snapshot.finalization_deadline)
        else:
            event = await self._read_generation()

        self.pending = None

        if self.completion is not None:
            snapshot = self.stream.snapshot

            if snapshot.state == ChatStreamState.CANCELLED:
                if snapshot.cancel_reason is not None and snapshot.cancel_reason in (
                    ChatStreamCancelReason.TOTAL_TIMEOUT,
                    ChatStreamCancelReason.TTFT_TIMEOUT,
                    ChatStreamCancelReason.IDLE_TIMEOUT,
                ):
                    raise _StreamTimeout(snapshot.cancel_reason)

                return None

            if snapshot.budget is not None and snapshot.state not in {
                ChatStreamState.ASSISTANT_DURABLE,
                ChatStreamState.DONE,
            }:
                snapshot.budget.remaining()

            if snapshot.watchdog is not None:
                self.watchdog = snapshot.watchdog

        elif event and event.type == ChatStreamEventType.TOKEN and event.is_progress:
            self.watchdog = self.watchdog.after_progress(monotonic())

        return event

    async def observe_commit(self) -> None:
        """Wait only for the original read if it is committing when time runs out."""

        budget = self.stream.snapshot.budget

        if budget and budget.committing.is_set() and self.pending:
            remaining = budget.settlement_deadline - monotonic()

            if remaining > 0:
                await asyncio.wait({self.pending}, timeout=remaining)

    async def close(self) -> None:
        """Cancel the stream and wait for cleanup within the shared allowance."""

        # close() can wait for the generator lock while the worker finishes I/O.
        self.stream.request_cancel(ChatStreamCancelReason.CLIENT_DISCONNECT)
        closing = asyncio.create_task(run_in_threadpool(self.stream.close))
        tasks: list[asyncio.Task[Any]] = [closing]

        if self.pending is not None:
            tasks.append(self.pending)

        for task in tasks:
            task.add_done_callback(_consume_task_exception)

        allowance = CLEANUP_SECONDS

        if self.completion is not None and (budget := self.stream.snapshot.budget):
            allowance = min(
                allowance, max(0.0, budget.settlement_deadline - monotonic())
            )

        await asyncio.wait(tasks, timeout=allowance)


def _consume_task_exception(task: asyncio.Task[Any]) -> None:
    """Retrieve exceptions from abandoned tasks to suppress event-loop warnings."""

    if not task.cancelled():
        task.exception()


def _stream_error(exc: Exception, stream: ChatEventStream) -> tuple[str, str]:
    """Map one terminal failure to a safe client-facing code and message."""

    if isinstance(exc, _UnexpectedStreamEnd):
        return "INTERNAL_ERROR", "Streaming ended before completion"

    if isinstance(exc, _StreamTimeout):
        return exc.code, exc.message

    if isinstance(exc, FinalizationTimeout):
        return exc.code, exc.message

    if isinstance(exc, ResourceNotFoundException):
        return "conversation_not_found", "Conversation not found"

    if isinstance(exc, DatabaseException):
        return "PERSISTENCE_ERROR", "Failed to save assistant response"

    if isinstance(exc, AIServiceException):
        if (
            exc.code == "OUTPUT_LIMIT"
            or stream.snapshot.cancel_reason == ChatStreamCancelReason.OUTPUT_LIMIT
        ):
            return "OUTPUT_LIMIT", "Assistant response exceeded the output limit"

        if isinstance(exc, CitationValidationException):
            return "VALIDATION_ERROR", "Assistant response failed citation validation"

        return "PROVIDER_ERROR", "Assistant generation failed"

    return "INTERNAL_ERROR", "Internal streaming error"


async def _stream_loop[T](
    stream: ChatEventStream,
    request: Request,
    sink: StreamSink[T],
) -> AsyncIterator[T]:
    """Drive a chat event stream with disconnect checks, watchdogs, and cleanup."""

    reader = _StreamReader(stream)

    try:
        for item in sink.on_start():
            yield item

        while not await request.is_disconnected():
            event = await reader.next_event()

            if event is None:
                if (
                    stream.snapshot.cancel_reason
                    == ChatStreamCancelReason.CLIENT_DISCONNECT
                ):
                    return

                raise _UnexpectedStreamEnd

            if reader.completion is not None and await request.is_disconnected():
                break

            for item in sink.on_event(event):
                yield item

            if event.type == ChatStreamEventType.COMPLETE:
                return

        if trace := current_trace.get():
            trace.stream_error = "disconnect"

    except Exception as exc:
        if isinstance(exc, FinalizationTimeout):
            await reader.observe_commit()

        if reader.completion is not None and await request.is_disconnected():
            return

        code, message = _stream_error(exc, stream)

        if trace := current_trace.get():
            trace.stream_error = code

        logger.exception("Chat stream failed", extra={"error_code": code})

        for item in sink.on_error(code=code, message=message):
            yield item

    finally:
        await reader.close()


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
        effort: ChatEffort = ChatEffort.FAST,
    ) -> EventSourceResponse:
        """Prepare a turn, then expose its provider output as AG-UI SSE frames."""

        prepared = await run_in_threadpool(
            self._chat_service.prepare_turn,
            user_id=user_id,
            conversation_id=conversation_id,
            content=content,
            model=model,
            effort=effort,
        )
        stream = self._chat_service.stream_prepared_turn(prepared=prepared)
        run_id = client_run_id or str(uuid4())
        adapter = AGUIProtocolAdapter(
            run_id=run_id,
            thread_id=str(conversation_id),
            assistant_message_id=prepared.assistant_message_id,
            balanced=prepared.uses_graph,
        )

        return EventSourceResponse(
            _stream_loop(stream, request, adapter),
            ping=settings.chat_stream_ping_interval_seconds,
            headers={
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
            },
        )
