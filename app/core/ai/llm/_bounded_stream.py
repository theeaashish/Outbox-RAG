from __future__ import annotations

import logging
from collections.abc import Callable, Generator, Iterator
from contextlib import ExitStack, closing, contextmanager, nullcontext
from contextvars import ContextVar
from itertools import chain
from threading import Lock

import httpx
from langchain_core.messages import AIMessageChunk, BaseMessageChunk

from app.core.ai._deadline_transport import (
    ProviderRequestCancelled,
    ProviderRequestDeadline,
)
from app.core.ai.classification import classify_ai_exception
from app.core.ai.llm._responses import extract_answer_text
from app.core.ai.llm.models import (
    LLMStreamCompletion,
    LLMStreamDelta,
    LLMStreamEvent,
    LLMUsage,
)
from app.core.exceptions import AIServiceException

type AnswerChunk = tuple[str, str | None, LLMUsage | None]

_stream_cleanup: ContextVar[ExitStack | None] = ContextVar(
    "llm_stream_cleanup", default=None
)
logger = logging.getLogger(__name__)


def register_stream_response(response: httpx.Response) -> None:
    """Give the stream ownership of the response as soon as HTTPX opens it."""

    cleanup = _stream_cleanup.get()

    if cleanup is not None:
        cleanup.callback(response.close)


@contextmanager
def capture_stream_response(cleanup: ExitStack) -> Generator[None]:
    # Scope registration to opening the stream, before control returns to callers.
    token = _stream_cleanup.set(cleanup)

    try:
        yield
    finally:
        _stream_cleanup.reset(token)


class ProviderLLMStream:
    """Allow cooperative close from the lifecycle while the worker owns a read."""

    def __init__(
        self,
        source: Generator[AnswerChunk, None, None],
        *,
        model: str,
        deadline: ProviderRequestDeadline | None = None,
    ) -> None:
        self._lock = Lock()
        self._closed = False
        self._reading = False
        self._deadline = deadline
        self._iterator = self._events(source, model)

    def __iter__(self) -> Iterator[LLMStreamEvent]:
        return self

    def __next__(self) -> LLMStreamEvent:
        with self._lock:
            if self._closed:
                raise StopIteration

            if self._reading:
                raise RuntimeError("Concurrent iteration of a provider stream")

            self._reading = True

        try:
            with (
                self._deadline.activate()
                if self._deadline is not None
                else nullcontext()
            ):
                event = next(self._iterator)

        except ProviderRequestCancelled:
            raise StopIteration from None
        except BaseException:
            self.close()
            raise

        finally:
            with self._lock:
                self._reading = False
                closed = self._closed

            if closed:
                self._iterator.close()

        if closed:
            raise StopIteration

        return event

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            reading = self._reading

        if self._deadline is not None:
            self._deadline.cancel()
        if not reading:
            self._iterator.close()

    def _events(
        self, source: Generator[AnswerChunk, None, None], model: str
    ) -> Generator[LLMStreamEvent, None, None]:
        finish_reason = "unknown"
        usage = None

        with closing(source):
            for answer, reported_finish, reported_usage in source:
                with self._lock:
                    if self._closed:
                        return

                if reported_finish is not None:
                    finish_reason = reported_finish

                if reported_usage is not None:
                    usage = reported_usage

                if answer:
                    yield LLMStreamDelta(content=answer)

        yield LLMStreamCompletion(model=model, finish_reason=finish_reason, usage=usage)


def stream_langchain_chunks(
    source: Iterator[BaseMessageChunk],
    *,
    model: str,
    message_count: int,
    normalize_finish_reason: Callable[[str], str],
) -> ProviderLLMStream:
    return ProviderLLMStream(
        _langchain_chunks(source, model, message_count, normalize_finish_reason),
        model=model,
    )


def _max_optional(previous: int | None, current: int | None) -> int | None:
    if previous is None:
        return current
    if current is None:
        return previous
    return max(previous, current)


def _langchain_chunks(
    source: Iterator[BaseMessageChunk],
    model: str,
    message_count: int,
    normalize_finish_reason: Callable[[str], str],
) -> Generator[AnswerChunk, None, None]:
    usage: LLMUsage | None = None
    try:
        with ExitStack() as cleanup:
            close = getattr(source, "close", None)
            if callable(close):
                cleanup.callback(close)

            # LangChain opens the SDK stream on the first read. Its iterator
            # can stop before the SDK has released the HTTP response.
            with capture_stream_response(cleanup):
                first = next(source, None)
            if first is None:
                return

            for chunk in chain((first,), source):
                raw_finish = chunk.response_metadata.get("finish_reason")
                finish = (
                    normalize_finish_reason(str(raw_finish))
                    if raw_finish is not None
                    else None
                )
                if (
                    isinstance(chunk, AIMessageChunk)
                    and chunk.usage_metadata is not None
                ):
                    current = chunk.usage_metadata
                    input_tokens = current.get("input_tokens")
                    output_tokens = current.get("output_tokens")
                    total_tokens = current.get("total_tokens")
                    if usage is None:
                        usage = LLMUsage(input_tokens, output_tokens, total_tokens)
                    else:
                        prompt = _max_optional(usage.prompt_tokens, input_tokens)
                        completion = _max_optional(
                            usage.completion_tokens, output_tokens
                        )
                        total = (
                            prompt + completion
                            if prompt is not None and completion is not None
                            else _max_optional(usage.total_tokens, total_tokens)
                        )
                        usage = LLMUsage(prompt, completion, total)

                yield extract_answer_text(chunk.content), finish, usage
    except AIServiceException:
        raise
    except Exception as exc:
        logger.exception(
            "LLM stream failed",
            extra={"model": model, "message_count": message_count},
        )
        raise classify_ai_exception(
            exc,
            transient_message="LLM stream temporarily unavailable",
            permanent_message="LLM stream failed",
        ) from exc
