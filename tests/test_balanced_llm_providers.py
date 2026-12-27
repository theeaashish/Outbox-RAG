from __future__ import annotations

import json
from asyncio import CancelledError
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier, Event
from types import SimpleNamespace
from typing import Literal, assert_type
from unittest.mock import MagicMock
from uuid import uuid4

import httpx
import pytest
from anyio import sleep, to_thread
from pydantic import BaseModel, ValidationError

from app.core.ai.embeddings.base import EmbeddingGenerator
from app.core.ai.llm.base import LLMProvider
from app.core.ai.llm.gemini import GeminiLLMProvider
from app.core.ai.llm.groq import GroqLLMProvider
from app.core.ai.llm.models import (
    ChatMessage,
    LLMStreamCompletion,
    LLMStreamDelta,
    LLMUsage,
)
from app.core.ai.workflow.balanced_graph import build_balanced_graph, run_balanced_graph
from app.core.ai.workflow.models import (
    BalancedWorkflowConfig,
    BalancedWorkflowDependencies,
    QueryPlanOutput,
    RefinementOutput,
    WorkflowDeadline,
)
from app.core.ai.workflow.state import BalancedRagInput
from app.core.config import settings
from app.core.exceptions import (
    AIProviderTimeoutException,
    AIRateLimitException,
    AIServiceException,
    StructuredOutputException,
    TransientAIServiceException,
)
from app.db.models.enums import MessageRole
from app.modules.chat.streaming import ChatStreamCancelReason, ChatStreamLifecycle
from app.modules.retrieval import detached

type Vendor = Literal["gemini", "groq"]
type Handler = Callable[[httpx.Request], httpx.Response]
type AsyncHandler = Callable[[httpx.Request], Awaitable[httpx.Response]]

MESSAGES = [
    ChatMessage(role=MessageRole.SYSTEM, content="Plan a search."),
    ChatMessage(role=MessageRole.USER, content="How do indexes work?"),
    ChatMessage(role=MessageRole.ASSISTANT, content="Prior answer."),
    ChatMessage(role=MessageRole.USER, content="How about PostgreSQL?"),
]


class ProviderTransport:
    def __init__(self, vendor: Vendor, monkeypatch: pytest.MonkeyPatch) -> None:
        self.vendor = vendor
        self.requests: list[httpx.Request] = []
        if vendor == "gemini":
            monkeypatch.setattr(settings, "google_api_key", "test-gemini-key")
            self.model = "gemini-3.5-flash-lite"
            self.provider = GeminiLLMProvider(
                self.model, max_output_tokens=411, timeout=9
            )
        else:
            monkeypatch.setattr(settings, "groq_api_key", "test-groq-key")
            self.model = "openai/gpt-oss-120b"
            self.provider = GroqLLMProvider(
                self.model, max_output_tokens=411, timeout=9
            )

        def handle_request(
            _transport: httpx.HTTPTransport, request: httpx.Request
        ) -> httpx.Response:
            self.requests.append(request)
            return self.handler(request)

        async def handle_async_request(
            _transport: httpx.AsyncHTTPTransport, request: httpx.Request
        ) -> httpx.Response:
            self.requests.append(request)
            if self.async_handler is not None:
                return await self.async_handler(request)
            response = self.handler(request)
            assert isinstance(response.stream, httpx.SyncByteStream)
            return httpx.Response(
                response.status_code,
                headers=response.headers,
                stream=AsyncTestBody(response.stream),
            )

        self.handler: Handler = lambda _: self.complete('{"queries":["test"]}')
        self.async_handler: AsyncHandler | None = None
        monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle_request)
        monkeypatch.setattr(
            httpx.AsyncHTTPTransport, "handle_async_request", handle_async_request
        )

    def complete(self, content: object, finish: str = "stop") -> httpx.Response:
        if self.vendor == "gemini":
            candidates = (
                []
                if content is None
                else [
                    {
                        "finishReason": {"length": "MAX_TOKENS"}.get(
                            finish, finish.upper()
                        ),
                        "content": {
                            "role": "model",
                            "parts": [
                                {
                                    "text": "PRIVATE",
                                    "thought": True,
                                    "thoughtSignature": "dGVzdA==",
                                },
                                {"text": content},
                            ],
                        },
                    }
                ]
            )
            return httpx.Response(
                200, json={"candidates": candidates, "modelVersion": self.model}
            )

        choices = (
            []
            if content is None
            else [
                {
                    "index": 0,
                    "finish_reason": finish,
                    "message": {
                        "role": "assistant",
                        "content": content,
                        "reasoning": "PRIVATE",
                    },
                }
            ]
        )
        return httpx.Response(
            200,
            json={
                "id": "completion",
                "object": "chat.completion",
                "created": 1,
                "model": self.model,
                "choices": choices,
            },
        )

    def sse(
        self,
        *,
        content: str | None = None,
        finish: str | None = None,
        usage: bool = False,
    ) -> bytes:
        if self.vendor == "gemini":
            usage_data = {
                "promptTokenCount": 8,
                "candidatesTokenCount": 4,
                "thoughtsTokenCount": 2,
                "totalTokenCount": 14,
            }
            payload: dict[str, object] = {"modelVersion": self.model}
            if usage:
                payload["usageMetadata"] = usage_data
            else:
                part = (
                    {"text": content}
                    if content is not None
                    else {"text": "PRIVATE", "thought": True}
                )
                candidate: dict[str, object] = {
                    "content": {"role": "model", "parts": [part]}
                }
                if finish is not None:
                    candidate["finishReason"] = {"length": "MAX_TOKENS"}.get(
                        finish, finish.upper()
                    )
                payload["candidates"] = [candidate]
        else:
            delta = (
                {"content": content}
                if content is not None
                else {"reasoning": "PRIVATE"}
            )
            choices = (
                [] if usage else [{"index": 0, "delta": delta, "finish_reason": finish}]
            )
            payload = {
                "id": "stream",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": self.model,
                "choices": choices,
            }
            if usage:
                payload["x_groq"] = {
                    "usage": {
                        "prompt_tokens": 8,
                        "completion_tokens": 6,
                        "total_tokens": 14,
                    }
                }
        return f"data: {json.dumps(payload)}\n\n".encode()


@pytest.fixture(params=["gemini", "groq"])
def transport(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> ProviderTransport:
    return ProviderTransport(request.param, monkeypatch)


@pytest.mark.parametrize(
    ("content", "queries"),
    [
        (
            '{"queries":[" index types ", "", " index types "]}',
            [" index types ", "", " index types "],
        ),
        ('{"queries":[]}', []),
    ],
)
def test_query_plan(
    transport: ProviderTransport, content: str, queries: list[str]
) -> None:
    transport.handler = lambda _: transport.complete(content)
    provider: LLMProvider = transport.provider
    result = provider.generate_structured(
        MESSAGES, QueryPlanOutput, timeout_seconds=6.125, max_output_tokens=256
    )
    assert_type(result, QueryPlanOutput)
    assert result.queries == queries
    (request,) = transport.requests
    assert request.extensions["timeout"] == dict.fromkeys(
        ("connect", "read", "write", "pool"), 6.125
    )
    data = json.loads(request.content)

    if transport.vendor == "gemini":
        assert request.url.path.endswith(f"/{transport.model}:generateContent")
        assert request.headers["x-server-timeout"] == "10"
        assert data["generationConfig"]["responseMimeType"] == "application/json"
        assert (
            data["generationConfig"]["responseJsonSchema"]
            == QueryPlanOutput.model_json_schema()
        )
        assert data["generationConfig"]["maxOutputTokens"] == 256
        assert data["generationConfig"]["thinkingConfig"] == {"include_thoughts": False}
        assert data["systemInstruction"]["parts"] == [{"text": MESSAGES[0].content}]
        assert [message["role"] for message in data["contents"]] == [
            "user",
            "model",
            "user",
        ]
    else:
        assert data["model"] == transport.model
        assert data["response_format"] == {"type": "json_object"}
        assert data["max_completion_tokens"] == 256
        assert data["include_reasoning"] is False
        assert "reasoning_format" not in data
        schema_instruction, *messages = data["messages"]
        assert schema_instruction["role"] == "system"
        assert (
            json.loads(schema_instruction["content"].split("\n", 1)[1])
            == QueryPlanOutput.model_json_schema()
        )
        assert messages == [
            {"role": msg.role, "content": msg.content} for msg in MESSAGES
        ]


@pytest.mark.parametrize(
    ("content", "query"),
    [
        ('{"query":"postgresql indexes"}', "postgresql indexes"),
        ('{"query":null}', None),
        ("{}", None),
    ],
)
def test_refinement(
    transport: ProviderTransport, content: str, query: str | None
) -> None:
    transport.handler = lambda _: transport.complete(content)
    result = transport.provider.generate_structured(
        MESSAGES, RefinementOutput, timeout_seconds=0.125, max_output_tokens=200
    )
    assert_type(result, RefinementOutput)
    assert result.query == query
    (request,) = transport.requests
    data = json.loads(request.content)
    tokens = (
        data["generationConfig"]["maxOutputTokens"]
        if transport.vendor == "gemini"
        else data["max_completion_tokens"]
    )
    assert tokens == 200
    assert request.extensions["timeout"]["read"] == 0.125


@pytest.mark.parametrize(
    "content", ['{"queries":', "{}", '{"queries":"index"}', '{"queries":[1]}', "", None]
)
def test_invalid_structured_output(
    transport: ProviderTransport, content: str | None
) -> None:
    transport.handler = lambda _: transport.complete(content)
    with pytest.raises(StructuredOutputException) as error:
        transport.provider.generate_structured(
            MESSAGES, QueryPlanOutput, timeout_seconds=6, max_output_tokens=256
        )
    if content:
        assert isinstance(error.value.__cause__, ValidationError)
        error_type = error.value.__cause__.errors()[0]["type"]
        if content == '{"queries":':
            assert error_type == "json_invalid"
        else:
            assert error_type in {"missing", "list_type", "string_type"}
    assert len(transport.requests) == 1


@pytest.mark.parametrize(
    ("finish", "expected"),
    [
        ("length", StructuredOutputException),
        ("safety", AIServiceException),
        ("other", AIServiceException),
    ],
)
def test_unsuccessful_structured_finish(
    transport: ProviderTransport, finish: str, expected: type[AIServiceException]
) -> None:
    transport.handler = lambda _: transport.complete('{"queries":[]}', finish)
    with pytest.raises(expected) as error:
        transport.provider.generate_structured(
            MESSAGES, QueryPlanOutput, timeout_seconds=6, max_output_tokens=256
        )
    assert type(error.value) is expected
    assert len(transport.requests) == 1


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (429, AIRateLimitException),
        (408, AIProviderTimeoutException),
        (503, TransientAIServiceException),
        (400, AIServiceException),
        (401, AIServiceException),
        (403, AIServiceException),
        (404, AIServiceException),
        (501, AIServiceException),
        (307, AIServiceException),
    ],
)
@pytest.mark.parametrize("streamed", [False, True])
def test_status_failure_has_one_attempt(
    transport: ProviderTransport,
    status: int,
    expected: type[AIServiceException],
    streamed: bool,
) -> None:
    transport.handler = lambda _: httpx.Response(
        status,
        headers={"location": "https://example.invalid/redirect"},
        json={"error": {"code": status, "message": "test error"}},
    )
    with pytest.raises(expected) as error:
        if streamed:
            list(transport.provider.stream(MESSAGES, timeout_seconds=6))
        else:
            transport.provider.generate_structured(
                MESSAGES, QueryPlanOutput, timeout_seconds=6, max_output_tokens=256
            )
    assert type(error.value) is expected
    assert error.value.__cause__ is not None
    assert len(transport.requests) == 1


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (httpx.ConnectError, TransientAIServiceException),
        (httpx.ReadTimeout, AIProviderTimeoutException),
        (httpx.LocalProtocolError, AIServiceException),
    ],
)
def test_transport_errors(
    transport: ProviderTransport,
    failure: type[httpx.RequestError],
    expected: type[AIServiceException],
) -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise failure("test transport failure", request=request)

    transport.handler = fail
    with pytest.raises(expected) as error:
        transport.provider.generate_structured(
            MESSAGES, QueryPlanOutput, timeout_seconds=6, max_output_tokens=256
        )
    assert type(error.value) is expected
    assert len(transport.requests) == 1


def test_groq_json_mode_error(monkeypatch: pytest.MonkeyPatch) -> None:
    transport = ProviderTransport("groq", monkeypatch)
    transport.handler = lambda _: httpx.Response(
        400, json={"error": {"code": "json_validate_failed", "message": "invalid JSON"}}
    )
    with pytest.raises(StructuredOutputException, match="valid JSON"):
        transport.provider.generate_structured(
            MESSAGES, QueryPlanOutput, timeout_seconds=6, max_output_tokens=256
        )
    assert len(transport.requests) == 1


def test_invalid_budgets_and_programming_errors(transport: ProviderTransport) -> None:
    with pytest.raises(AIProviderTimeoutException):
        transport.provider.generate_structured(
            MESSAGES, QueryPlanOutput, timeout_seconds=0, max_output_tokens=256
        )
    with pytest.raises(AIProviderTimeoutException):
        transport.provider.stream(MESSAGES, timeout_seconds=-1)
    with pytest.raises(ValueError):
        transport.provider.generate_structured(
            MESSAGES, QueryPlanOutput, timeout_seconds=6, max_output_tokens=0
        )
    assert not transport.requests

    class MisconfiguredSchema(BaseModel):
        @classmethod
        def model_json_schema(
            cls, *args: object, **kwargs: object
        ) -> dict[str, object]:
            raise TypeError("invalid schema configuration")

    with pytest.raises(TypeError, match="invalid schema configuration"):
        transport.provider.generate_structured(
            MESSAGES, MisconfiguredSchema, timeout_seconds=6, max_output_tokens=256
        )
    assert not transport.requests

    def fail(_request: httpx.Request) -> httpx.Response:
        raise TypeError("transport bug")

    transport.handler = fail
    with pytest.raises((TypeError, AIServiceException)) as error:
        transport.provider.generate_structured(
            MESSAGES, QueryPlanOutput, timeout_seconds=6, max_output_tokens=256
        )
    assert not isinstance(
        error.value, (StructuredOutputException, TransientAIServiceException)
    )
    assert len(transport.requests) == 1


class TrackedBody(httpx.SyncByteStream):
    def __init__(self, frames: Iterator[bytes]) -> None:
        self.frames = frames
        self.closes = 0

    def __iter__(self) -> Iterator[bytes]:
        yield from self.frames

    def close(self) -> None:
        self.closes += 1


class AsyncTestBody(httpx.AsyncByteStream):
    def __init__(self, body: httpx.SyncByteStream) -> None:
        self.body = body

    async def __aiter__(self) -> AsyncIterator[bytes]:
        chunks = iter(self.body)
        while (
            chunk := await to_thread.run_sync(
                lambda: next(chunks, None), abandon_on_cancel=True
            )
        ) is not None:
            yield chunk

    async def aclose(self) -> None:
        self.body.close()


@pytest.mark.parametrize("finish", ["stop", "length", "safety", None])
def test_bounded_stream_completion(
    transport: ProviderTransport, finish: str | None
) -> None:
    frames = iter(
        [
            transport.sse(),
            transport.sse(content="An"),
            transport.sse(content=" answer", finish=finish),
            transport.sse(usage=True),
        ]
    )
    body = TrackedBody(frames)
    transport.handler = lambda _: httpx.Response(200, stream=body)
    stream = transport.provider.stream(MESSAGES, timeout_seconds=1.375)
    assert list(stream) == [
        LLMStreamDelta("An"),
        LLMStreamDelta(" answer"),
        LLMStreamCompletion(transport.model, finish or "unknown", LLMUsage(8, 6, 14)),
    ]
    assert body.closes == 1
    stream.close()
    stream.close()
    assert body.closes == 1
    (request,) = transport.requests
    assert request.extensions["timeout"] == dict.fromkeys(
        ("connect", "read", "write", "pool"), 1.375
    )
    data = json.loads(request.content)
    if transport.vendor == "gemini":
        assert request.url.path.endswith(f"/{transport.model}:streamGenerateContent")
        assert data["generationConfig"]["maxOutputTokens"] == 411
        assert data["generationConfig"]["thinkingConfig"] == {"include_thoughts": False}
    else:
        assert data["stream"] is True
        assert data["max_completion_tokens"] == 411
        assert data["include_reasoning"] is False


@pytest.mark.parametrize("timeout_seconds", [None, 3])
def test_stream_close_before_first_read_and_between_deltas(
    transport: ProviderTransport, timeout_seconds: float | None
) -> None:
    body = TrackedBody(
        iter([transport.sse(content="First"), transport.sse(content="Second")])
    )
    transport.handler = lambda _: httpx.Response(200, stream=body)
    unopened = transport.provider.stream(MESSAGES, timeout_seconds=timeout_seconds)
    unopened.close()
    assert list(unopened) == []
    assert not transport.requests

    stream = transport.provider.stream(MESSAGES, timeout_seconds=timeout_seconds)
    assert next(stream) == LLMStreamDelta("First")
    stream.close()
    stream.close()
    assert list(stream) == []
    assert body.closes == 1
    assert len(transport.requests) == 1


@pytest.mark.parametrize("timeout_seconds", [None, 3])
def test_stream_does_not_retry_after_partial_failure(
    transport: ProviderTransport, timeout_seconds: float | None
) -> None:
    def frames() -> Iterator[bytes]:
        yield transport.sse(content="First")
        raise httpx.ReadTimeout("read failed")

    body = TrackedBody(frames())
    transport.handler = lambda _: httpx.Response(200, stream=body)
    stream = transport.provider.stream(MESSAGES, timeout_seconds=timeout_seconds)
    assert next(stream) == LLMStreamDelta("First")
    with pytest.raises(AIProviderTimeoutException):
        next(stream)
    assert body.closes == 1
    assert list(stream) == []
    assert len(transport.requests) == 1


@pytest.mark.parametrize("timeout_seconds", [None, 3])
def test_cross_thread_close_is_cooperative(
    transport: ProviderTransport, timeout_seconds: float | None
) -> None:
    reading, release = Event(), Event()

    def frames() -> Iterator[bytes]:
        reading.set()
        assert release.wait(3)
        yield transport.sse(content="Undeliverable")

    body = TrackedBody(frames())
    transport.handler = lambda _: httpx.Response(200, stream=body)
    stream = transport.provider.stream(MESSAGES, timeout_seconds=timeout_seconds)
    lifecycle = ChatStreamLifecycle()
    lifecycle.register_provider_stream(stream)
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(next, stream, None)
        try:
            assert reading.wait(2)
            assert lifecycle.request_cancel(ChatStreamCancelReason.CLIENT_DISCONNECT)
            if timeout_seconds is None:
                assert not pending.done()
            else:
                assert pending.result(timeout=1) is None
                assert body.closes == 1
        finally:
            release.set()
        assert pending.result(timeout=2) is None
    assert body.closes == 1
    assert list(stream) == []
    assert len(transport.requests) == 1


def test_bounded_settings_do_not_mutate_fast_or_title_client(
    transport: ProviderTransport,
) -> None:
    transport.provider.generate_structured(
        MESSAGES, QueryPlanOutput, timeout_seconds=2, max_output_tokens=256
    )
    transport.handler = lambda _: transport.complete("Title")
    assert transport.provider.generate(MESSAGES).content == "Title"
    _, fast_request = transport.requests
    assert fast_request.extensions["timeout"]["read"] == 9
    data = json.loads(fast_request.content)
    if transport.vendor == "gemini":
        assert data["generationConfig"]["maxOutputTokens"] == 411
        assert "responseJsonSchema" not in data["generationConfig"]
        assert isinstance(transport.provider, GeminiLLMProvider)
        assert transport.provider._client.max_retries != 1
    else:
        assert data["max_tokens"] == 411
        assert "response_format" not in data
        assert data["include_reasoning"] is False
        assert isinstance(transport.provider, GroqLLMProvider)
        assert transport.provider._client.max_retries > 0

    frames = iter(
        [
            transport.sse(),
            transport.sse(content="Fast", finish="stop"),
            transport.sse(usage=True),
        ]
    )
    transport.handler = lambda _: httpx.Response(200, stream=TrackedBody(frames))
    events = list(transport.provider.stream(MESSAGES))
    assert events[0] == LLMStreamDelta("Fast")
    assert isinstance(events[1], LLMStreamCompletion)
    assert events[1].finish_reason == "stop"
    assert len(events) == 2


def test_cancellation_propagates(transport: ProviderTransport) -> None:
    def cancel(_request: httpx.Request) -> httpx.Response:
        raise CancelledError

    transport.handler = cancel
    with pytest.raises(CancelledError):
        transport.provider.generate_structured(
            MESSAGES, QueryPlanOutput, timeout_seconds=6, max_output_tokens=256
        )
    assert len(transport.requests) == 1


def test_concurrent_requests_keep_independent_budgets(
    transport: ProviderTransport,
) -> None:
    start = Barrier(2, timeout=3)

    def plan(timeout_seconds: float, max_output_tokens: int) -> QueryPlanOutput:
        start.wait()
        return transport.provider.generate_structured(
            MESSAGES,
            QueryPlanOutput,
            timeout_seconds=timeout_seconds,
            max_output_tokens=max_output_tokens,
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(plan, 1.25, 128)
        second = executor.submit(plan, 2.5, 256)
        assert first.result().queries == second.result().queries == ["test"]
    budgets = set()
    for request in transport.requests:
        data = json.loads(request.content)
        tokens = (
            data["generationConfig"]["maxOutputTokens"]
            if transport.vendor == "gemini"
            else data["max_completion_tokens"]
        )
        budgets.add((request.extensions["timeout"]["read"], tokens))
    assert len(transport.requests) == 2
    assert budgets == {(1.25, 128), (2.5, 256)}


def test_stream_closes_http_response_if_opening_fails(
    transport: ProviderTransport,
) -> None:
    def frames() -> Iterator[bytes]:
        yield b""
        raise httpx.ReadTimeout("reading error response timed out")

    body = TrackedBody(frames())
    transport.handler = lambda _: httpx.Response(503, stream=body)
    stream = transport.provider.stream(MESSAGES, timeout_seconds=3)
    with pytest.raises(AIProviderTimeoutException):
        next(stream)
    assert body.closes == 1
    stream.close()
    assert len(transport.requests) == 1


def test_fast_answer_extraction_filters_complete_and_streamed_blocks(
    transport: ProviderTransport, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocks = [
        "a",
        {"text": "b"},
        {"type": "text", "text": "c", "thought": False},
        {"type": "thinking", "thinking": "private"},
        {"type": "thinking", "text": "private"},
        {"type": "reasoning", "text": "private"},
        {"type": "text", "thought": True, "text": "private"},
        {"thought": True, "text": "private"},
        {"thought": "false", "text": "private"},
        {"type": "image", "text": "private"},
        {"type": "text", "text": 42},
        {},
        None,
        False,
        "d",
    ]
    provider = transport.provider
    client_type = type(provider._client)
    finish = {"finish_reason": "stop"}
    monkeypatch.setattr(
        client_type,
        "invoke",
        lambda *_: SimpleNamespace(
            content=blocks, response_metadata=finish, usage_metadata=None
        ),
    )
    monkeypatch.setattr(
        client_type,
        "stream",
        lambda *_: iter(
            [
                SimpleNamespace(content=blocks, response_metadata={}),
                SimpleNamespace(
                    content=[{"type": "thinking", "text": "private"}],
                    response_metadata={},
                ),
                SimpleNamespace(content=None, response_metadata=finish),
            ]
        ),
    )
    assert provider.generate(MESSAGES).content == "abcd"
    assert list(provider.stream(MESSAGES)) == [
        LLMStreamDelta("abcd"),
        LLMStreamCompletion(transport.model, "stop", None),
    ]


@pytest.mark.parametrize(
    ("finish", "expected"),
    [("stop", "stop"), ("length", "length"), ("safety", "safety"), (None, "unknown")],
)
def test_fast_stream_finish_reason(
    transport: ProviderTransport, finish: str | None, expected: str
) -> None:
    if transport.vendor == "groq" and finish == "safety":
        finish = "content_filter"
    body = TrackedBody(iter([transport.sse(content="Answer", finish=finish)]))
    transport.handler = lambda _: httpx.Response(200, stream=body)

    assert list(transport.provider.stream(MESSAGES)) == [
        LLMStreamDelta("Answer"),
        LLMStreamCompletion(transport.model, expected, None),
    ]
    assert body.closes == 1


def test_malformed_provider_response_is_not_invalid_model_output(
    transport: ProviderTransport,
) -> None:
    transport.handler = lambda _: httpx.Response(
        200, headers={"content-type": "application/json"}, content=b"invalid JSON"
    )
    with pytest.raises(AIServiceException) as error:
        transport.provider.generate_structured(
            MESSAGES, QueryPlanOutput, timeout_seconds=3, max_output_tokens=256
        )
    assert type(error.value) is AIServiceException
    assert error.value.__cause__ is not None
    assert len(transport.requests) == 1


def test_bounded_stream_closes_after_malformed_sse_event(
    transport: ProviderTransport,
) -> None:
    body = TrackedBody(
        iter([transport.sse(content="Partial answer"), b"data: {invalid JSON}\n\n"])
    )
    transport.handler = lambda _: httpx.Response(200, stream=body)
    stream = transport.provider.stream(MESSAGES, timeout_seconds=3)

    assert next(stream) == LLMStreamDelta("Partial answer")
    with pytest.raises(AIServiceException) as error:
        next(stream)
    assert type(error.value) is AIServiceException
    assert error.value.__cause__ is not None
    assert body.closes == 1
    assert list(stream) == []
    assert len(transport.requests) == 1


class TricklingBody(httpx.AsyncByteStream):
    def __init__(self, frame: bytes) -> None:
        self.frame = frame
        self.started = Event()
        self.closed = Event()
        self.chunks = 0

    async def __aiter__(self) -> AsyncIterator[bytes]:
        while self.chunks < 150:
            await sleep(0.01)
            self.chunks += 1
            if self.chunks == 2:
                self.started.set()
            yield self.frame

    async def aclose(self) -> None:
        self.closed.set()


@pytest.mark.parametrize("streamed", [False, True])
def test_absolute_deadline_stops_trickling_response(
    transport: ProviderTransport, streamed: bool
) -> None:
    # A typical read timeout would allow this response to continue indefinitely.
    body = TricklingBody(b" ")

    async def respond(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={"content-type": "application/json"}, stream=body
        )

    transport.async_handler = respond
    with pytest.raises(AIProviderTimeoutException):
        if streamed:
            list(transport.provider.stream(MESSAGES, timeout_seconds=0.5))
        else:
            transport.provider.generate_structured(
                MESSAGES, QueryPlanOutput, timeout_seconds=0.5, max_output_tokens=256
            )
    assert body.chunks > 1
    assert body.closed.is_set()
    assert len(transport.requests) == 1


def test_cancel_while_waiting_for_response_headers(
    transport: ProviderTransport,
) -> None:
    requested, interrupted = Event(), Event()

    async def respond(_request: httpx.Request) -> httpx.Response:
        requested.set()
        try:
            await sleep(3)
            raise AssertionError("provider request continued after cancellation")
        finally:
            interrupted.set()

    transport.async_handler = respond
    stream = transport.provider.stream(MESSAGES, timeout_seconds=5)
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(next, stream, None)
        try:
            assert requested.wait(2)
        finally:
            stream.close()
        assert pending.result(timeout=1) is None
    assert interrupted.is_set()
    assert len(transport.requests) == 1


def test_cancel_during_trickling_stream_releases_worker(
    transport: ProviderTransport,
) -> None:
    # Groq consumes SSE comments internally. Gemini's line parser waits on a
    # delimiter for this partial frame, so both stay inside a single SDK read.
    body = TricklingBody(b": keep-alive\n\n" if transport.vendor == "groq" else b" ")
    lifecycle = ChatStreamLifecycle()

    async def respond(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=body)

    transport.async_handler = respond
    stream = transport.provider.stream(MESSAGES, timeout_seconds=5)
    lifecycle.register_provider_stream(stream)
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(next, stream, None)
        try:
            assert body.started.wait(2)
        finally:
            assert lifecycle.request_cancel(ChatStreamCancelReason.CLIENT_DISCONNECT)
        assert pending.result(timeout=1) is None
    assert body.closed.is_set()
    assert len(transport.requests) == 1


def graph_turn(
    transport: ProviderTransport, embedder: EmbeddingGenerator
) -> tuple[BalancedRagInput, BalancedWorkflowDependencies]:
    """Build inputs and real-provider workflow dependencies for integration graph tests."""

    inputs = BalancedRagInput(
        user_id=uuid4(),
        knowledge_base_id=uuid4(),
        conversation_id=uuid4(),
        model_id=transport.model,
        user_query="Original question",
        history=[],
    )
    deps = BalancedWorkflowDependencies(
        llm_provider=transport.provider,
        retrieve=detached.build_retriever(embedder),
        assistant_message_id=uuid4(),
        deadline=WorkflowDeadline.from_timeout(10),
        lifecycle=ChatStreamLifecycle(),
        config=BalancedWorkflowConfig.from_settings(settings),
    )

    return inputs, deps


def test_standalone_graph_counts_transport_attempts_and_filters_answer(
    transport: ProviderTransport, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise real provider adapters with planner fallback and answer streaming."""

    # Exercise both real provider adapters and the detached retrieval entry point.
    # The malformed planner response spends the first request on a fallback.
    body = TrackedBody(
        iter(
            [
                transport.sse(),
                transport.sse(content="Answer", finish="stop"),
                transport.sse(usage=True),
            ]
        )
    )

    def respond(_request: httpx.Request) -> httpx.Response:
        """Return malformed planner JSON first, then a valid SSE answer stream."""

        if len(transport.requests) == 1:
            return transport.complete("malformed JSON")

        return httpx.Response(200, stream=body)

    transport.handler = respond
    read = MagicMock(return_value=[])
    monkeypatch.setattr(detached, "run_bounded_read", read)

    embedder = MagicMock(spec=EmbeddingGenerator)
    embedder.embed_query.return_value = [1.0]

    inputs, deps = graph_turn(transport, embedder)
    deps = replace(deps, config=replace(deps.config, max_hops=0))
    parts = list(run_balanced_graph(build_balanced_graph(), inputs, deps))

    assert len(transport.requests) == 2
    assert body.closes == 1
    embedder.embed_query.assert_called_once()
    assert embedder.embed_query.call_args.args == ("Original question",)
    read.assert_called_once()

    events = [part["data"] for part in parts if part["type"] == "custom"]
    assert [e["delta"] for e in events if e["kind"] == "answer_delta"] == ["Answer"]
    assert [e["completion"] for e in events if e["kind"] == "completion"] == [
        LLMStreamCompletion(transport.model, "stop", LLMUsage(8, 6, 14))
    ]


@pytest.mark.parametrize("cancel", [True, False])
def test_inflight_planning_releases_transport_on_cancel_or_generation_expiry(
    transport: ProviderTransport, cancel: bool
) -> None:
    """Ensure in-flight planning closes its HTTP transport on cancel or budget expiry."""

    body = TricklingBody(b" ")

    async def respond(_request: httpx.Request) -> httpx.Response:
        """Serve an open trickling JSON stream to simulate an in-flight request."""

        return httpx.Response(
            200, headers={"content-type": "application/json"}, stream=body
        )

    transport.async_handler = respond
    embedder = MagicMock(spec=EmbeddingGenerator)
    inputs, deps = graph_turn(transport, embedder)
    graph = build_balanced_graph()

    # Cancellation must interrupt the request well before its stage timeout.
    if cancel:
        deps = replace(deps, config=replace(deps.config, planner_timeout_seconds=5))
    else:
        deps = replace(deps, deadline=WorkflowDeadline.from_timeout(0.6))

    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(list, run_balanced_graph(graph, inputs, deps))
        assert body.started.wait(2)

        if cancel:
            assert deps.lifecycle.request_cancel()

        with pytest.raises(CancelledError if cancel else TimeoutError):
            pending.result(timeout=1)

        assert pending.done() and body.closed.is_set()

    assert len(transport.requests) == 1
    embedder.embed_query.assert_not_called()


@pytest.mark.parametrize("refinement_fails", [False, True])
def test_one_hop_refinement_transport_attempts(
    transport: ProviderTransport,
    monkeypatch: pytest.MonkeyPatch,
    refinement_fails: bool,
) -> None:
    """Count exact HTTP attempts across planner, refiner, and synthesis for both vendors."""

    from app.core.ai.retrieval.models import ChunkProvenance, RetrievedChunkDTO

    body = TrackedBody(
        iter(
            [
                transport.sse(),
                transport.sse(content="Refined answer", finish="stop"),
                transport.sse(usage=True),
            ]
        )
    )

    def respond(_request: httpx.Request) -> httpx.Response:
        attempt = len(transport.requests)
        if attempt == 1:
            return transport.complete('{"queries":["initial topic"]}')
        if attempt == 2:
            if refinement_fails:
                return httpx.Response(
                    503, json={"error": {"code": 503, "message": "transient outage"}}
                )
            return transport.complete('{"query":"follow-up topic"}')
        return httpx.Response(200, stream=body)

    transport.handler = respond

    chunk_id = uuid4()
    doc_id = uuid4()
    pass0_dto = RetrievedChunkDTO(
        chunk_id=chunk_id,
        document_id=doc_id,
        document_title="Guide",
        chunk_index=0,
        content="Partial evidence from pass zero.",
        provenance=ChunkProvenance((0,), 1, 1),
        similarity=0.55,
    )
    read = MagicMock(return_value=[pass0_dto])
    monkeypatch.setattr(detached, "run_bounded_read", read)

    embedder = MagicMock(spec=EmbeddingGenerator)
    embedder.embed_query.return_value = [1.0]

    inputs, deps = graph_turn(transport, embedder)
    deps = replace(deps, config=replace(deps.config, max_hops=1))
    parts = list(run_balanced_graph(build_balanced_graph(), inputs, deps))

    # Exactly 3 provider HTTP attempts in both cases (no retries on failed refinement).
    assert len(transport.requests) == 3
    refiner_req = transport.requests[1]
    assert (
        refiner_req.extensions["timeout"]["read"] == deps.config.refiner_timeout_seconds
    )
    refiner_payload = json.loads(refiner_req.content)
    refiner_max_tokens = (
        refiner_payload["generationConfig"]["maxOutputTokens"]
        if transport.vendor == "gemini"
        else refiner_payload["max_completion_tokens"]
    )
    assert refiner_max_tokens == deps.config.refiner_max_output_tokens

    expected_searches = 1 if refinement_fails else 2
    assert embedder.embed_query.call_count == expected_searches
    assert read.call_count == expected_searches
    assert body.closes == 1

    events = [part["data"] for part in parts if part["type"] == "custom"]
    assert [e["delta"] for e in events if e["kind"] == "answer_delta"] == [
        "Refined answer"
    ]
    assert [e["completion"] for e in events if e["kind"] == "completion"] == [
        LLMStreamCompletion(transport.model, "stop", LLMUsage(8, 6, 14))
    ]
    (context,) = [e["context"] for e in events if e["kind"] == "citations"]
    assert [c.chunk_id for c in context.chunks] == [chunk_id]


def test_one_hop_refinement_failed_second_search_preserves_initial_hits(
    transport: ProviderTransport, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A transient second search keeps pass-0 hits and stays within 3 HTTP attempts."""

    from app.core.ai.retrieval.models import ChunkProvenance, RetrievedChunkDTO

    body = TrackedBody(
        iter(
            [
                transport.sse(),
                transport.sse(content="Fallback answer", finish="stop"),
                transport.sse(usage=True),
            ]
        )
    )

    def respond(_request: httpx.Request) -> httpx.Response:
        attempt = len(transport.requests)
        if attempt == 1:
            return transport.complete('{"queries":["initial topic"]}')
        if attempt == 2:
            return transport.complete('{"query":"second topic"}')
        return httpx.Response(200, stream=body)

    transport.handler = respond
    pass0_dto = RetrievedChunkDTO(
        chunk_id=uuid4(),
        document_id=uuid4(),
        document_title="Guide",
        chunk_index=0,
        content="Pass zero evidence.",
        provenance=ChunkProvenance((0,), 1, 1),
        similarity=0.55,
    )
    read = MagicMock(
        side_effect=[[pass0_dto], TransientAIServiceException("search down")]
    )
    monkeypatch.setattr(detached, "run_bounded_read", read)

    embedder = MagicMock(spec=EmbeddingGenerator)
    embedder.embed_query.return_value = [1.0]

    inputs, deps = graph_turn(transport, embedder)
    deps = replace(deps, config=replace(deps.config, max_hops=1))
    parts = list(run_balanced_graph(build_balanced_graph(), inputs, deps))

    assert len(transport.requests) == 3
    assert embedder.embed_query.call_count == 2
    assert read.call_count == 2
    events = [part["data"] for part in parts if part["type"] == "custom"]
    tool_results = [e["result"] for e in events if e["kind"] == "tool_call_result"]
    assert tool_results == [
        {"status": "ok", "matches": 1, "documents": ["Guide"]},
        {"status": "error", "code": "search_unavailable"},
    ]
    (context,) = [e["context"] for e in events if e["kind"] == "citations"]
    assert [c.chunk_id for c in context.chunks] == [pass0_dto.chunk_id]


@pytest.mark.parametrize(
    ("status", "expected_transient"),
    [(400, False), (401, False), (503, True)],
)
@pytest.mark.parametrize("streamed", [False, True])
def test_provider_failure_logs_accurate_is_transient(
    transport: ProviderTransport,
    caplog: pytest.LogCaptureFixture,
    status: int,
    expected_transient: bool,
    streamed: bool,
) -> None:
    transport.handler = lambda _: httpx.Response(
        status,
        json={"error": {"code": status, "message": "test error"}},
    )
    with caplog.at_level("WARNING"), pytest.raises(AIServiceException):
        if streamed:
            list(transport.provider.stream(MESSAGES, timeout_seconds=6))
        else:
            transport.provider.generate_structured(
                MESSAGES, QueryPlanOutput, timeout_seconds=6, max_output_tokens=256
            )
    records = [r for r in caplog.records if hasattr(r, "is_transient")]
    assert len(records) == 1
    assert records[0].is_transient is expected_transient  # type: ignore[attr-defined]


def test_groq_generate_structured_propagates_provider_request_cancelled(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from app.core.ai._deadline_transport import ProviderRequestCancelled

    transport = ProviderTransport("groq", monkeypatch)

    def cancel(_request: httpx.Request) -> httpx.Response:
        raise ProviderRequestCancelled

    transport.handler = cancel
    with caplog.at_level("WARNING"), pytest.raises(ProviderRequestCancelled):
        transport.provider.generate_structured(
            MESSAGES, QueryPlanOutput, timeout_seconds=6, max_output_tokens=256
        )
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


def test_deadline_http_transport_close_clears_references_and_is_synchronized() -> None:
    from app.core.ai._deadline_transport import DeadlineHTTPTransport

    transport = DeadlineHTTPTransport()
    portal, client = transport._connection()
    assert transport._portal is portal
    assert transport._client is client

    transport.close()
    assert transport._portal is None
    assert transport._client is None

    # Second close is safe and remains clear.
    transport.close()
    assert transport._portal is None
    assert transport._client is None

    # If a resource close callback fails, references are still cleared.
    def boom() -> None:
        raise RuntimeError("close failure")

    transport._connection()
    transport._resources.callback(boom)
    with pytest.raises(RuntimeError, match="close failure"):
        transport.close()
    assert transport._portal is None
    assert transport._client is None

    # Calling close() while holding the lock blocks until released (synchronized).
    entered = Event()
    release = Event()

    def close_in_worker() -> None:
        entered.set()
        transport.close()
        release.set()

    with ThreadPoolExecutor(max_workers=1) as executor:
        with transport._lock:
            future = executor.submit(close_in_worker)
            assert entered.wait(2)
            assert not release.wait(0.05)
        future.result(timeout=2)
    assert release.is_set()


def test_stream_langchain_chunks_handles_partial_and_none_usage_metadata() -> None:
    from langchain_core.messages import AIMessageChunk

    from app.core.ai.llm._bounded_stream import stream_langchain_chunks

    chunks = [
        AIMessageChunk.model_construct(
            content="a",
            response_metadata={},
            usage_metadata={"input_tokens": 5},  # type: ignore[arg-type]
        ),
        AIMessageChunk.model_construct(
            content="b",
            response_metadata={},
            usage_metadata={"input_tokens": None, "output_tokens": 3},  # type: ignore[arg-type]
        ),
        AIMessageChunk.model_construct(
            content="c",
            response_metadata={"finish_reason": "stop"},
            usage_metadata={"input_tokens": 6, "output_tokens": None},  # type: ignore[arg-type]
        ),
    ]
    events = list(
        stream_langchain_chunks(
            iter(chunks),
            model="test-model",
            message_count=1,
            normalize_finish_reason=lambda r: r,
        )
    )
    assert events[-1] == LLMStreamCompletion(
        model="test-model",
        finish_reason="stop",
        usage=LLMUsage(prompt_tokens=6, completion_tokens=3, total_tokens=9),
    )

    partial_only = [
        AIMessageChunk.model_construct(
            content="x",
            response_metadata={},
            usage_metadata={},  # type: ignore[arg-type]
        ),
        AIMessageChunk.model_construct(
            content="y",
            response_metadata={"finish_reason": "stop"},
            usage_metadata={"total_tokens": 4},  # type: ignore[arg-type]
        ),
    ]
    events_partial = list(
        stream_langchain_chunks(
            iter(partial_only),
            model="test-model",
            message_count=1,
            normalize_finish_reason=lambda r: r,
        )
    )
    assert events_partial[-1] == LLMStreamCompletion(
        model="test-model",
        finish_reason="stop",
        usage=LLMUsage(prompt_tokens=None, completion_tokens=None, total_tokens=4),
    )
