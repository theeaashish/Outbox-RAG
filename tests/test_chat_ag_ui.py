from __future__ import annotations

import asyncio
import json
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

import pytest
from ag_ui.core import PROTOCOL_VERSION
from ag_ui.core.events import Event as AGUIEvent
from ag_ui.encoder import EventEncoder
from fastapi.testclient import TestClient
from pydantic import TypeAdapter

from app.core.ai.context.models import AssembledContext, ContextChunk
from app.core.ai.llm.models import (
    ChatMessage,
    LLMUsage,
)
from app.core.ai.routing.models import (
    ConversationMode,
    QueryRoutingDecision,
    RoutingReason,
)
from app.core.ai.workflow.models import ChatEffort
from app.core.config import settings
from app.core.exceptions import (
    AIServiceException,
    CitationValidationException,
    DatabaseException,
)
from app.db.models import Message, MessageSource, User
from app.db.models.enums import MessageRole, UserStatus
from app.dependencies.auth import get_current_user
from app.dependencies.chat import get_chat_controller
from app.main import app
from app.modules.chat.controller import ChatController
from app.modules.chat.events import (
    ChatStreamCitations,
    ChatStreamComplete,
    ChatStreamEvent,
    ChatStreamEventType,
    ChatStreamMetadata,
    ChatStreamReasoningDelta,
    ChatStreamReasoningLifecycle,
    ChatStreamStep,
    ChatStreamToken,
    ChatStreamToolCallArgs,
    ChatStreamToolCallEnd,
    ChatStreamToolCallResult,
    ChatStreamToolCallStart,
)
from app.modules.chat.mapper import to_sse_event
from app.modules.chat.protocol.adapter import AGUIProtocolAdapter
from app.modules.chat.protocol.mapper import (
    to_citations_event,
    to_metadata_event,
    to_run_finished,
    to_sources_final_event,
)
from app.modules.chat.protocol.schemas import AGUIMessageInput, RunAgentInput
from app.modules.chat.service import (
    ChatEventStream,
    ChatService,
    PreparedChatTurn,
)
from app.modules.chat.streaming import ChatStreamCancelReason, ChatStreamLifecycle

_AGUI_EVENT_ADAPTER = TypeAdapter(AGUIEvent)


def _decode_ag_ui_frame(frame: bytes) -> dict[str, Any]:
    """Decode one SSE frame and validate it with the installed AG-UI SDK."""

    text = frame.decode("utf-8")
    assert text.startswith("data: ")
    assert text.endswith("\n\n")
    payload = json.loads(text[6:])
    validated = _AGUI_EVENT_ADAPTER.validate_python(payload)
    return validated.model_dump(mode="json", by_alias=True, exclude_none=True)


def _make_fake_user() -> User:
    return User(
        id=uuid4(),
        email="user@example.com",
        email_normalized="user@example.com",
        status=UserStatus.ACTIVE,
    )


def _to_text(frame: Any) -> str:
    if isinstance(frame, str):
        return frame
    if isinstance(frame, bytes):
        return frame.decode("utf-8")
    return bytes(frame).decode("utf-8")


# =====================================================================
# 1. Schemas & Wire Contract Tests
# =====================================================================


def test_ag_ui_message_input_schema():
    msg = AGUIMessageInput(role="user", content="Hello, world!", id="m-1")
    assert msg.role == "user"
    assert msg.content == "Hello, world!"
    assert msg.id == "m-1"

    # Forward compatible with extra fields
    msg2 = AGUIMessageInput.model_validate(
        {"role": "user", "content": "Hi", "extraField": 123}
    )
    assert msg2.content == "Hi"


def test_run_agent_input_wire_contract_aliases():
    payload = {
        "threadId": "11111111-1111-1111-1111-111111111111",
        "runId": "run-xyz",
        "protocolVersion": "1.0",
        "parentRunId": "parent-abc",
        "state": {"step": 1},
        "messages": [
            {"role": "user", "content": "First"},
            {"role": "assistant", "content": "Second"},
            {"role": "user", "content": "Third"},
        ],
        "tools": [],
        "context": [],
        "forwardedProps": {"model": "gemini"},
    }
    parsed = RunAgentInput.model_validate(payload)
    assert parsed.thread_id == "11111111-1111-1111-1111-111111111111"
    assert parsed.run_id == "run-xyz"
    assert parsed.protocol_version == "1.0"
    assert parsed.parent_run_id == "parent-abc"
    assert parsed.state == {"step": 1}
    assert len(parsed.messages) == 3
    assert parsed.messages[-1].content == "Third"
    assert parsed.forwarded_props == {"model": "gemini"}


# =====================================================================
# 2. Protocol Mapper Unit Tests
# =====================================================================


def test_mapper_usage_and_custom_payloads():
    # RUN_FINISHED with usage mapping
    usage = LLMUsage(prompt_tokens=15, completion_tokens=42, total_tokens=57)
    run_finished = to_run_finished(run_id="run-1", thread_id="thread-1", usage=usage)
    data_finished = run_finished.model_dump(mode="json", by_alias=True)
    assert data_finished["type"] == "RUN_FINISHED"
    assert data_finished["runId"] == "run-1"
    assert data_finished["threadId"] == "thread-1"
    assert "usage" in data_finished
    assert isinstance(data_finished["usage"], list)
    assert len(data_finished["usage"]) == 1
    assert data_finished["usage"][0] == {
        "inputTokens": 15,
        "outputTokens": 42,
        "totalTokens": 57,
    }

    # CUSTOM metadata & citations
    meta = to_metadata_event(conversation_id="conv-1", source_count=2)
    data_meta = meta.model_dump(mode="json", by_alias=True)
    assert data_meta["type"] == "CUSTOM"
    assert data_meta["name"] == "metadata"
    assert data_meta["value"] == {"conversationId": "conv-1", "sourceCount": 2}

    doc_id = uuid4()
    context = AssembledContext(
        query="test query",
        block="[1] test snippet",
        chunks=[
            ContextChunk(
                citation=1,
                chunk_id=uuid4(),
                document_id=doc_id,
                document_name="doc.pdf",
                chunk_index=0,
                content="test snippet",
                similarity=0.95,
            )
        ],
    )
    citations = to_citations_event(context=context)
    data_citations = citations.model_dump(mode="json", by_alias=True)
    assert data_citations["type"] == "CUSTOM"
    assert data_citations["name"] == "citations"
    assert len(data_citations["value"]["sources"]) == 1
    assert data_citations["value"]["sources"][0]["citation"] == 1
    assert data_citations["value"]["sources"][0]["document_id"] == str(doc_id)
    assert data_citations["value"]["sources"][0]["score"] == 0.95


# =====================================================================
# 3. Protocol Adapter Timing & Invariant Tests
# =====================================================================


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        (LLMUsage(5, 2, 99), {"inputTokens": 5, "outputTokens": 2, "totalTokens": 7}),
        (LLMUsage(5, None, 8), {"inputTokens": 5, "totalTokens": 8}),
        (LLMUsage(5, 0, None), {"inputTokens": 5, "outputTokens": 0, "totalTokens": 5}),
    ],
)
def test_run_usage_normalizes_totals_and_preserves_missing_counts(usage, expected):
    event = to_run_finished(run_id="run", thread_id="thread", usage=usage)
    assert event.model_dump(by_alias=True)["usage"] == [expected]


def test_adapter_defers_text_message_start_until_first_token():
    asst_id = uuid4()
    adapter = AGUIProtocolAdapter(
        run_id="run-1",
        thread_id="thread-1",
        assistant_message_id=asst_id,
    )

    # on_start
    start_frames = adapter.on_start()
    assert len(start_frames) == 1
    assert start_frames[0].startswith(b"data: ")
    assert start_frames[0].endswith(b"\n\n")
    assert json.loads(start_frames[0][6:]) == {
        "type": "RUN_STARTED",
        "protocolVersion": "1.0",
        "threadId": "thread-1",
        "runId": "run-1",
    }

    # metadata event: no TEXT_MESSAGE_START yet
    meta_frames = adapter.on_event(
        ChatStreamEvent(
            type=ChatStreamEventType.METADATA,
            payload=ChatStreamMetadata(conversation_id=uuid4(), source_count=1),
        )
    )
    assert len(meta_frames) == 1
    assert json.loads(meta_frames[0][6:].strip())["type"] == "CUSTOM"

    # citations event: no TEXT_MESSAGE_START yet
    cite_frames = adapter.on_event(
        ChatStreamEvent(
            type=ChatStreamEventType.CITATIONS,
            payload=ChatStreamCitations(context=None),
        )
    )
    assert len(cite_frames) == 1
    assert json.loads(cite_frames[0][6:].strip())["type"] == "CUSTOM"

    # First token event: TEXT_MESSAGE_START followed immediately by TEXT_MESSAGE_CONTENT
    token_frames = adapter.on_event(
        ChatStreamEvent(
            type=ChatStreamEventType.TOKEN,
            payload=ChatStreamToken(delta="Hello"),
        )
    )
    assert len(token_frames) == 2
    ev1 = json.loads(token_frames[0][6:].strip())
    ev2 = json.loads(token_frames[1][6:].strip())
    assert ev1["type"] == "TEXT_MESSAGE_START"
    assert ev1["messageId"] == str(asst_id)
    assert ev1["role"] == "assistant"
    assert ev2["type"] == "TEXT_MESSAGE_CONTENT"
    assert ev2["messageId"] == str(asst_id)
    assert ev2["delta"] == "Hello"

    # Second token event: ONLY TEXT_MESSAGE_CONTENT
    token2_frames = adapter.on_event(
        ChatStreamEvent(
            type=ChatStreamEventType.TOKEN,
            payload=ChatStreamToken(delta=" world!"),
        )
    )
    assert len(token2_frames) == 1
    ev3 = json.loads(token2_frames[0][6:].strip())
    assert ev3["type"] == "TEXT_MESSAGE_CONTENT"
    assert ev3["delta"] == " world!"

    # Complete event: TEXT_MESSAGE_END followed by RUN_FINISHED
    asst_msg = Message(
        id=asst_id,
        conversation_id=uuid4(),
        role=MessageRole.ASSISTANT,
        content="Hello world!",
    )
    complete_frames = adapter.on_event(
        ChatStreamEvent(
            type=ChatStreamEventType.COMPLETE,
            payload=ChatStreamComplete(
                assistant_message=asst_msg,
                context=None,
                model="test-model",
                finish_reason="stop",
                usage=LLMUsage(prompt_tokens=5, completion_tokens=2, total_tokens=7),
            ),
        )
    )
    assert len(complete_frames) == 3
    ev4 = json.loads(complete_frames[0][6:].strip())
    ev5 = json.loads(complete_frames[1][6:].strip())
    ev6 = json.loads(complete_frames[2][6:].strip())
    assert ev4["type"] == "CUSTOM"
    assert ev4["name"] == "sources.final"
    assert ev4["value"]["sources"] == []
    assert ev5["type"] == "TEXT_MESSAGE_END"
    assert ev5["messageId"] == str(asst_id)
    assert ev6["type"] == "RUN_FINISHED"
    assert ev6["usage"][0]["totalTokens"] == 7


@pytest.mark.parametrize("content", ["Saved answer π\nsecond line", ""])
def test_completion_without_tokens_never_emits_an_empty_text_message(content: str):
    message_id = uuid4()
    adapter = AGUIProtocolAdapter(
        run_id="run-1", thread_id="thread-1", assistant_message_id=message_id
    )
    adapter.on_start()
    completion = ChatStreamEvent(
        type=ChatStreamEventType.COMPLETE,
        payload=ChatStreamComplete(
            assistant_message=Message(
                id=message_id,
                conversation_id=uuid4(),
                role=MessageRole.ASSISTANT,
                content=content,
                sources=[],
            ),
            context=None,
            model="test",
            finish_reason="stop",
            usage=None,
        ),
    )
    events = [json.loads(frame[6:]) for frame in adapter.on_event(completion)]
    if content:
        assert [event["type"] for event in events] == [
            "TEXT_MESSAGE_START",
            "TEXT_MESSAGE_CONTENT",
            "CUSTOM",
            "TEXT_MESSAGE_END",
            "RUN_FINISHED",
        ]
        assert events[1]["delta"] == content
        assert events[2]["name"] == "sources.final"
    else:
        assert [event["type"] for event in events] == ["RUN_ERROR"]
    assert adapter.on_event(completion) == []
    assert adapter.on_error(code="PROVIDER_ERROR", message="late error") == []


def test_adapter_provider_error_before_first_token_emits_no_message_start():
    asst_id = uuid4()
    adapter = AGUIProtocolAdapter(
        run_id="run-1",
        thread_id="thread-1",
        assistant_message_id=asst_id,
    )

    adapter.on_start()
    adapter.on_event(
        ChatStreamEvent(
            type=ChatStreamEventType.METADATA,
            payload=ChatStreamMetadata(conversation_id=uuid4(), source_count=0),
        )
    )

    # Provider dies before first token
    err_frames = adapter.on_error(code="PROVIDER_ERROR", message="API failure")
    assert len(err_frames) == 1
    err = json.loads(err_frames[0][6:].strip())
    assert err["type"] == "RUN_ERROR"
    assert err["code"] == "PROVIDER_ERROR"
    assert err["message"] == "API failure"

    # Subsequent error calls emit nothing (terminal idempotency)
    assert adapter.on_error(code="PROVIDER_ERROR", message="Second error") == []


# =====================================================================
# 4. Controller & Streaming Loop Tests
# =====================================================================


def _make_dummy_prepared(assistant_id: UUID | None = None) -> PreparedChatTurn:
    conv_id = uuid4()
    return PreparedChatTurn(
        conversation_id=conv_id,
        knowledge_base_id=uuid4(),
        user_id=uuid4(),
        user_message_id=uuid4(),
        user_content="Hello",
        context=None,
        prompt=[ChatMessage(role=MessageRole.USER, content="Hello")],
        routing=QueryRoutingDecision(
            mode=ConversationMode.CASUAL,
            reason=RoutingReason.EXPLICIT_CASUAL,
        ),
        assistant_message_id=assistant_id or uuid4(),
    )


def test_controller_stream_ag_ui_message_success():
    async def _test():
        asst_id = uuid4()
        prepared = _make_dummy_prepared(asst_id)

        events = [
            ChatStreamEvent(
                type=ChatStreamEventType.METADATA,
                payload=ChatStreamMetadata(
                    conversation_id=prepared.conversation_id, source_count=0
                ),
            ),
            ChatStreamEvent(
                type=ChatStreamEventType.CITATIONS,
                payload=ChatStreamCitations(context=None),
            ),
            ChatStreamEvent(
                type=ChatStreamEventType.TOKEN,
                payload=ChatStreamToken(delta="Hi!"),
            ),
            ChatStreamEvent(
                type=ChatStreamEventType.COMPLETE,
                payload=ChatStreamComplete(
                    assistant_message=Message(
                        id=asst_id,
                        conversation_id=prepared.conversation_id,
                        role=MessageRole.ASSISTANT,
                        content="Hi!",
                    ),
                    context=None,
                    model="test-model",
                    finish_reason="stop",
                    usage=LLMUsage(
                        prompt_tokens=10, completion_tokens=5, total_tokens=15
                    ),
                ),
            ),
        ]
        lifecycle = ChatStreamLifecycle()
        chat_stream = ChatEventStream(events=iter(events), lifecycle=lifecycle)

        mock_service = MagicMock(spec=ChatService)
        mock_service.prepare_turn.return_value = prepared
        mock_service.stream_prepared_turn.return_value = chat_stream

        controller = ChatController(chat_service=mock_service)
        mock_request = AsyncMock()
        mock_request.is_disconnected.return_value = False

        response = await controller.stream_ag_ui_message(
            user_id=prepared.user_id,
            conversation_id=prepared.conversation_id,
            content="Hello",
            request=mock_request,
            client_run_id="client-run-123",
        )

        assert response.media_type == "text/event-stream"
        collected_frames: list[dict[str, Any]] = []
        async for frame in response.body_iterator:
            for line in _to_text(frame).strip().split("\n\n"):
                if line.startswith("data: "):
                    collected_frames.append(json.loads(line[6:]))

        types = [f["type"] for f in collected_frames]
        assert types == [
            "RUN_STARTED",
            "CUSTOM",  # metadata
            "CUSTOM",  # citations
            "TEXT_MESSAGE_START",
            "TEXT_MESSAGE_CONTENT",
            "CUSTOM",  # sources.final
            "TEXT_MESSAGE_END",
            "RUN_FINISHED",
        ]
        # Check client run ID preserved
        assert collected_frames[0]["runId"] == "client-run-123"
        assert collected_frames[-1]["runId"] == "client-run-123"
        # Check assistant message ID matches prepared.assistant_message_id
        assert collected_frames[3]["messageId"] == str(asst_id)
        assert collected_frames[4]["messageId"] == str(asst_id)
        assert collected_frames[5]["name"] == "sources.final"
        assert collected_frames[6]["messageId"] == str(asst_id)

    asyncio.run(_test())


def test_controller_stream_ag_ui_message_ttft_timeout():
    async def _test():
        prepared = _make_dummy_prepared()

        class _HangingStream:
            def __init__(self):
                self.snapshot = MagicMock()
                self.snapshot.cancel_reason = None

            def __iter__(self):
                return self

            def __next__(self):
                import time

                time.sleep(0.5)
                raise StopIteration

            def request_cancel(self, reason):
                self.snapshot.cancel_reason = reason
                return True

            def close(self):
                pass

        mock_service = MagicMock(spec=ChatService)
        mock_service.prepare_turn.return_value = prepared
        mock_service.stream_prepared_turn.return_value = _HangingStream()

        controller = ChatController(chat_service=mock_service)
        mock_request = AsyncMock()
        mock_request.is_disconnected.return_value = False

        with patch.object(settings, "chat_stream_first_token_timeout_seconds", 0.05):  # noqa: SIM117
            with patch.object(settings, "chat_stream_total_timeout_seconds", 10.0):
                response = await controller.stream_ag_ui_message(
                    user_id=prepared.user_id,
                    conversation_id=prepared.conversation_id,
                    content="Hello",
                    request=mock_request,
                )

                collected_frames = []
                async for frame in response.body_iterator:
                    for line in _to_text(frame).strip().split("\n\n"):
                        if line.startswith("data: "):
                            collected_frames.append(json.loads(line[6:]))

                assert len(collected_frames) == 2
                assert collected_frames[0]["type"] == "RUN_STARTED"
                assert collected_frames[1]["type"] == "RUN_ERROR"
                assert collected_frames[1]["code"] == "TTFT_TIMEOUT"

    asyncio.run(_test())


def test_controller_stream_ag_ui_message_idle_timeout():
    async def _test():
        prepared = _make_dummy_prepared()

        class _StalledAfterFirstTokenStream:
            def __init__(self):
                self._first = True
                self.snapshot = MagicMock()
                self.snapshot.cancel_reason = None

            def __iter__(self):
                return self

            def __next__(self):
                import time

                if self._first:
                    self._first = False
                    return ChatStreamEvent(
                        type=ChatStreamEventType.TOKEN,
                        payload=ChatStreamToken(delta="First token"),
                    )
                time.sleep(0.5)
                raise StopIteration

            def request_cancel(self, reason):
                self.snapshot.cancel_reason = reason
                return True

            def close(self):
                pass

        mock_service = MagicMock(spec=ChatService)
        mock_service.prepare_turn.return_value = prepared
        mock_service.stream_prepared_turn.return_value = _StalledAfterFirstTokenStream()

        controller = ChatController(chat_service=mock_service)
        mock_request = AsyncMock()
        mock_request.is_disconnected.return_value = False

        with patch.object(settings, "chat_stream_idle_timeout_seconds", 0.05):  # noqa: SIM117
            with patch.object(settings, "chat_stream_total_timeout_seconds", 10.0):
                response = await controller.stream_ag_ui_message(
                    user_id=prepared.user_id,
                    conversation_id=prepared.conversation_id,
                    content="Hello",
                    request=mock_request,
                )

                collected_frames = []
                async for frame in response.body_iterator:
                    for line in _to_text(frame).strip().split("\n\n"):
                        if line.startswith("data: "):
                            collected_frames.append(json.loads(line[6:]))

                types = [f["type"] for f in collected_frames]
                assert "RUN_STARTED" in types
                assert "TEXT_MESSAGE_START" in types
                assert "TEXT_MESSAGE_CONTENT" in types
                assert types[-1] == "RUN_ERROR"
                assert collected_frames[-1]["code"] == "IDLE_TIMEOUT"

    asyncio.run(_test())


@pytest.mark.parametrize("by_code", [True, False])
def test_controller_stream_ag_ui_message_output_limit(by_code: bool):
    async def _test():
        prepared = _make_dummy_prepared()

        class _OutputLimitStream:
            def __init__(self):
                self.snapshot = MagicMock()
                self.snapshot.cancel_reason = (
                    None if by_code else ChatStreamCancelReason.OUTPUT_LIMIT
                )

            def __iter__(self):
                return self

            def __next__(self):
                if by_code:
                    raise AIServiceException(
                        "LLM response exceeded output limit", code="OUTPUT_LIMIT"
                    )
                raise AIServiceException("LLM response exceeded output limit")

            def request_cancel(self, reason):
                return True

            def close(self):
                pass

        mock_service = MagicMock(spec=ChatService)
        mock_service.prepare_turn.return_value = prepared
        mock_service.stream_prepared_turn.return_value = _OutputLimitStream()

        controller = ChatController(chat_service=mock_service)
        mock_request = AsyncMock()
        mock_request.is_disconnected.return_value = False

        response = await controller.stream_ag_ui_message(
            user_id=prepared.user_id,
            conversation_id=prepared.conversation_id,
            content="Hello",
            request=mock_request,
        )

        collected_frames = []
        async for frame in response.body_iterator:
            for line in _to_text(frame).strip().split("\n\n"):
                if line.startswith("data: "):
                    collected_frames.append(json.loads(line[6:]))

        assert len(collected_frames) == 2
        assert collected_frames[0]["type"] == "RUN_STARTED"
        assert collected_frames[1]["type"] == "RUN_ERROR"
        assert collected_frames[1]["code"] == "OUTPUT_LIMIT"

    asyncio.run(_test())


def test_controller_stream_ag_ui_message_persistence_error():
    async def _test():
        prepared = _make_dummy_prepared()

        class _PersistenceErrorStream:
            def __init__(self):
                self.snapshot = MagicMock()
                self.snapshot.cancel_reason = None

            def __iter__(self):
                return self

            def __next__(self):
                raise DatabaseException("DB connection dropped")

            def request_cancel(self, reason):
                return True

            def close(self):
                pass

        mock_service = MagicMock(spec=ChatService)
        mock_service.prepare_turn.return_value = prepared
        mock_service.stream_prepared_turn.return_value = _PersistenceErrorStream()

        controller = ChatController(chat_service=mock_service)
        mock_request = AsyncMock()
        mock_request.is_disconnected.return_value = False

        response = await controller.stream_ag_ui_message(
            user_id=prepared.user_id,
            conversation_id=prepared.conversation_id,
            content="Hello",
            request=mock_request,
        )

        collected_frames = []
        async for frame in response.body_iterator:
            for line in _to_text(frame).strip().split("\n\n"):
                if line.startswith("data: "):
                    collected_frames.append(json.loads(line[6:]))

        assert len(collected_frames) == 2
        assert collected_frames[0]["type"] == "RUN_STARTED"
        assert collected_frames[1]["type"] == "RUN_ERROR"
        assert collected_frames[1]["code"] == "PERSISTENCE_ERROR"

    asyncio.run(_test())


def test_controller_stream_ag_ui_message_unexpected_stream_end():
    async def _test():
        prepared = _make_dummy_prepared()

        # Stream yields one token, but ends prematurely without COMPLETE
        events = [
            ChatStreamEvent(
                type=ChatStreamEventType.TOKEN,
                payload=ChatStreamToken(delta="Partial text..."),
            ),
        ]
        lifecycle = ChatStreamLifecycle()
        chat_stream = ChatEventStream(events=iter(events), lifecycle=lifecycle)

        mock_service = MagicMock(spec=ChatService)
        mock_service.prepare_turn.return_value = prepared
        mock_service.stream_prepared_turn.return_value = chat_stream

        controller = ChatController(chat_service=mock_service)
        mock_request = AsyncMock()
        mock_request.is_disconnected.return_value = False

        response = await controller.stream_ag_ui_message(
            user_id=prepared.user_id,
            conversation_id=prepared.conversation_id,
            content="Hello",
            request=mock_request,
        )

        collected_frames = []
        async for frame in response.body_iterator:
            for line in _to_text(frame).strip().split("\n\n"):
                if line.startswith("data: "):
                    collected_frames.append(json.loads(line[6:]))

        types = [f["type"] for f in collected_frames]
        assert "RUN_STARTED" in types
        assert "TEXT_MESSAGE_START" in types
        assert "TEXT_MESSAGE_CONTENT" in types
        assert types[-1] == "RUN_ERROR"
        assert collected_frames[-1]["code"] == "INTERNAL_ERROR"
        assert "before completion" in collected_frames[-1]["message"]

    asyncio.run(_test())


def test_controller_stream_ag_ui_message_client_disconnect():
    async def _test():
        prepared = _make_dummy_prepared()
        mock_stream = MagicMock()

        mock_service = MagicMock(spec=ChatService)
        mock_service.prepare_turn.return_value = prepared
        mock_service.stream_prepared_turn.return_value = mock_stream

        controller = ChatController(chat_service=mock_service)
        mock_request = AsyncMock()
        mock_request.is_disconnected.return_value = True

        response = await controller.stream_ag_ui_message(
            user_id=prepared.user_id,
            conversation_id=prepared.conversation_id,
            content="Hello",
            request=mock_request,
        )

        collected_frames = []
        async for frame in response.body_iterator:
            collected_frames.append(frame)

        # Disconnected before events: stream cancelled and aborts
        mock_stream.request_cancel.assert_called_with(
            ChatStreamCancelReason.CLIENT_DISCONNECT
        )

    asyncio.run(_test())


# =====================================================================
# 5. Route Integration Tests via TestClient
# =====================================================================


def test_v2_stream_route_validation_thread_id_mismatch():
    conv_id = uuid4()
    other_conv_id = uuid4()
    client = TestClient(app)

    fake_user = _make_fake_user()
    app.dependency_overrides[get_current_user] = lambda: fake_user

    try:
        payload = {
            "threadId": str(other_conv_id),
            "messages": [{"role": "user", "content": "Valid query"}],
        }
        res = client.post(
            f"/api/v2/conversations/{conv_id}/messages/stream",
            json=payload,
        )
        assert res.status_code == 400
        assert "threadId does not match" in res.json()["error"]["message"]
    finally:
        app.dependency_overrides.clear()


@pytest.mark.parametrize("bad_thread_id", ["not-a-uuid", ""])
def test_v2_stream_route_validation_thread_id_invalid_uuid(bad_thread_id: str):
    conv_id = uuid4()
    client = TestClient(app)

    fake_user = _make_fake_user()
    app.dependency_overrides[get_current_user] = lambda: fake_user

    try:
        payload = {
            "threadId": bad_thread_id,
            "messages": [{"role": "user", "content": "Valid query"}],
        }
        res = client.post(
            f"/api/v2/conversations/{conv_id}/messages/stream",
            json=payload,
        )
        assert res.status_code == 400
        assert "threadId must be a valid UUID" in res.json()["error"]["message"]
    finally:
        app.dependency_overrides.clear()


def test_v2_stream_route_validation_empty_messages():
    conv_id = uuid4()
    client = TestClient(app)

    fake_user = _make_fake_user()
    app.dependency_overrides[get_current_user] = lambda: fake_user

    try:
        payload = {
            "threadId": str(conv_id),
            "messages": [],
        }
        res = client.post(
            f"/api/v2/conversations/{conv_id}/messages/stream",
            json=payload,
        )
        assert res.status_code == 400
        assert "at least one message" in res.json()["error"]["message"]
    finally:
        app.dependency_overrides.clear()


def test_v2_stream_route_validation_last_message_not_user():
    conv_id = uuid4()
    client = TestClient(app)

    fake_user = _make_fake_user()
    app.dependency_overrides[get_current_user] = lambda: fake_user

    try:
        payload = {
            "threadId": str(conv_id),
            "messages": [
                {"role": "user", "content": "First"},
                {"role": "assistant", "content": "Second"},
            ],
        }
        res = client.post(
            f"/api/v2/conversations/{conv_id}/messages/stream",
            json=payload,
        )
        assert res.status_code == 400
        assert "must have role 'user'" in res.json()["error"]["message"]
    finally:
        app.dependency_overrides.clear()


def test_v2_stream_route_validation_blank_content():
    conv_id = uuid4()
    client = TestClient(app)

    fake_user = _make_fake_user()
    app.dependency_overrides[get_current_user] = lambda: fake_user

    try:
        payload = {
            "threadId": str(conv_id),
            "messages": [{"role": "user", "content": "   \n\t  "}],
        }
        res = client.post(
            f"/api/v2/conversations/{conv_id}/messages/stream",
            json=payload,
        )
        assert res.status_code == 400
        assert "content cannot be blank" in res.json()["error"]["message"]
    finally:
        app.dependency_overrides.clear()


def test_v2_stream_route_validation_content_too_long():
    conv_id = uuid4()
    client = TestClient(app)

    fake_user = _make_fake_user()
    app.dependency_overrides[get_current_user] = lambda: fake_user

    try:
        long_content = "a" * (settings.chat_max_message_characters + 1)
        payload = {
            "threadId": str(conv_id),
            "messages": [{"role": "user", "content": long_content}],
        }
        res = client.post(
            f"/api/v2/conversations/{conv_id}/messages/stream",
            json=payload,
        )
        assert res.status_code == 400
        assert "maximum length" in res.json()["error"]["message"]
    finally:
        app.dependency_overrides.clear()


def test_v2_stream_route_extracts_latest_user_message_and_streams():
    conv_id = uuid4()
    asst_id = uuid4()
    client = TestClient(app)

    fake_user = _make_fake_user()
    app.dependency_overrides[get_current_user] = lambda: fake_user

    mock_controller = MagicMock()

    async def _mock_stream_ag_ui(*args, **kwargs):
        from sse_starlette.sse import EventSourceResponse

        async def _gen():
            yield (
                'data: {"type":"RUN_STARTED","threadId":"'
                + str(conv_id)
                + '","runId":"test-run"}\n\n'
            ).encode("utf-8")
            yield (
                'data: {"type":"TEXT_MESSAGE_START","messageId":"'
                + str(asst_id)
                + '","role":"assistant"}\n\n'
            ).encode("utf-8")
            yield (
                'data: {"type":"TEXT_MESSAGE_CONTENT","messageId":"'
                + str(asst_id)
                + '","delta":"Answer"}\n\n'
            ).encode("utf-8")
            yield (
                'data: {"type":"TEXT_MESSAGE_END","messageId":"'
                + str(asst_id)
                + '"}\n\n'
            ).encode("utf-8")
            yield (
                'data: {"type":"RUN_FINISHED","threadId":"'
                + str(conv_id)
                + '","runId":"test-run"}\n\n'
            ).encode("utf-8")

        return EventSourceResponse(_gen())

    mock_controller.stream_ag_ui_message = AsyncMock(side_effect=_mock_stream_ag_ui)
    app.dependency_overrides[get_chat_controller] = lambda: mock_controller

    try:
        # Pass multi-message history: only the last message should be extracted and passed to controller
        payload = {
            "threadId": str(conv_id),
            "runId": "custom-run-id",
            "messages": [
                {"role": "user", "content": "Ignore this old query"},
                {"role": "assistant", "content": "Ignore this old response"},
                {"role": "user", "content": "What is the new policy?"},
            ],
        }
        res = client.post(
            f"/api/v2/conversations/{conv_id}/messages/stream",
            json=payload,
        )
        assert res.status_code == 200
        assert "text/event-stream" in res.headers["content-type"]

        # Verify controller was called with ONLY the latest user message
        mock_controller.stream_ag_ui_message.assert_called_once()
        call_kwargs = mock_controller.stream_ag_ui_message.call_args.kwargs
        assert call_kwargs["content"] == "What is the new policy?"
        assert call_kwargs["conversation_id"] == conv_id
        assert call_kwargs["client_run_id"] == "custom-run-id"

        lines = [
            line for line in res.text.strip().split("\n\n") if line.startswith("data: ")
        ]
        assert len(lines) == 5
    finally:
        app.dependency_overrides.clear()


def test_controller_stream_ag_ui_emits_ping_heartbeat():
    async def _test():
        prepared = _make_dummy_prepared()

        class _SlowStream:
            def __init__(self):
                self._yielded = False
                self.snapshot = MagicMock()
                self.snapshot.cancel_reason = None

            def __iter__(self):
                return self

            def __next__(self):
                import time

                if not self._yielded:
                    self._yielded = True
                    return ChatStreamEvent(
                        type=ChatStreamEventType.METADATA,
                        payload=ChatStreamMetadata(
                            conversation_id=prepared.conversation_id,
                            source_count=0,
                        ),
                    )
                time.sleep(0.15)
                raise StopIteration

            def request_cancel(self, reason):
                return True

            def close(self):
                pass

        mock_service = MagicMock(spec=ChatService)
        mock_service.prepare_turn.return_value = prepared
        mock_service.stream_prepared_turn.return_value = _SlowStream()

        controller = ChatController(chat_service=mock_service)
        mock_request = AsyncMock()
        mock_request.is_disconnected.return_value = False

        with patch.object(settings, "chat_stream_ping_interval_seconds", 0.05):
            response = await controller.stream_ag_ui_message(
                user_id=prepared.user_id,
                conversation_id=prepared.conversation_id,
                content="Hello",
                request=mock_request,
            )

            chunks: list[bytes] = []

            async def fake_send(msg: Any) -> None:
                if msg["type"] == "http.response.body" and msg.get("body"):
                    chunks.append(msg["body"])

            async def fake_receive() -> Any:
                await asyncio.sleep(10)
                return {"type": "http.disconnect"}

            await response({"type": "http", "method": "POST"}, fake_receive, fake_send)

            text_chunks = [c.decode("utf-8") for c in chunks]
            pings = [t for t in text_chunks if t.startswith(": ping - ")]
            assert len(pings) >= 1
            ag_ui_events = [t for t in text_chunks if t.startswith("data: ")]
            assert len(ag_ui_events) >= 1

    asyncio.run(_test())


def test_controller_stream_ag_ui_citation_validation_failure_emits_validation_error():
    async def _test():
        prepared = _make_dummy_prepared()

        class _CitationFailingStream:
            def __init__(self):
                self._yielded_delta = False
                self.snapshot = MagicMock()
                self.snapshot.cancel_reason = None

            def __iter__(self):
                return self

            def __next__(self):
                if not self._yielded_delta:
                    self._yielded_delta = True
                    return ChatStreamEvent(
                        type=ChatStreamEventType.TOKEN,
                        payload=ChatStreamToken(delta="Answer with [99]"),
                    )
                raise CitationValidationException(
                    "Assistant response failed citation validation",
                    invalid_citations=[99],
                )

            def request_cancel(self, reason):
                return True

            def close(self):
                pass

        mock_service = MagicMock(spec=ChatService)
        mock_service.prepare_turn.return_value = prepared
        mock_service.stream_prepared_turn.return_value = _CitationFailingStream()

        controller = ChatController(chat_service=mock_service)
        mock_request = AsyncMock()
        mock_request.is_disconnected.return_value = False

        response = await controller.stream_ag_ui_message(
            user_id=prepared.user_id,
            conversation_id=prepared.conversation_id,
            content="Hello",
            request=mock_request,
        )

        collected_frames = []
        async for frame in response.body_iterator:
            for line in _to_text(frame).strip().split("\n\n"):
                if line.startswith("data: "):
                    collected_frames.append(json.loads(line[6:]))

        types = [f["type"] for f in collected_frames]
        assert "RUN_STARTED" in types
        assert "TEXT_MESSAGE_START" in types
        assert "TEXT_MESSAGE_CONTENT" in types
        # Invariants:
        # 1. RUN_FINISHED and TEXT_MESSAGE_END must NEVER be emitted on failure
        assert "TEXT_MESSAGE_END" not in types
        assert "RUN_FINISHED" not in types
        # 2. RUN_ERROR is emitted with code="VALIDATION_ERROR"
        assert types[-1] == "RUN_ERROR"
        assert collected_frames[-1]["code"] == "VALIDATION_ERROR"
        assert "citation validation" in collected_frames[-1]["message"].lower()

    asyncio.run(_test())


def test_controller_stream_ag_ui_finalization_failure_emits_run_error():
    async def _test():
        prepared = _make_dummy_prepared()

        class _FinalizationFailingStream:
            def __init__(self):
                self._yielded_delta = False
                self.snapshot = MagicMock()
                self.snapshot.cancel_reason = None

            def __iter__(self):
                return self

            def __next__(self):
                if not self._yielded_delta:
                    self._yielded_delta = True
                    return ChatStreamEvent(
                        type=ChatStreamEventType.TOKEN,
                        payload=ChatStreamToken(delta="Valid content"),
                    )
                raise DatabaseException("Failed to finalize assistant turn")

            def request_cancel(self, reason):
                return True

            def close(self):
                pass

        mock_service = MagicMock(spec=ChatService)
        mock_service.prepare_turn.return_value = prepared
        mock_service.stream_prepared_turn.return_value = _FinalizationFailingStream()

        controller = ChatController(chat_service=mock_service)
        mock_request = AsyncMock()
        mock_request.is_disconnected.return_value = False

        response = await controller.stream_ag_ui_message(
            user_id=prepared.user_id,
            conversation_id=prepared.conversation_id,
            content="Hello",
            request=mock_request,
        )

        collected_frames = []
        async for frame in response.body_iterator:
            for line in _to_text(frame).strip().split("\n\n"):
                if line.startswith("data: "):
                    collected_frames.append(json.loads(line[6:]))

        types = [f["type"] for f in collected_frames]
        # Invariants:
        assert "TEXT_MESSAGE_END" not in types
        assert "RUN_FINISHED" not in types
        assert types[-1] == "RUN_ERROR"

    asyncio.run(_test())


# =====================================================================
# 8. Sources.final Event Tests (Backend Contract)
# =====================================================================


def test_sources_final_event_wire_contract_and_camel_case_keys():
    doc_id = uuid4()
    chunk_id = uuid4()
    sources = [
        MessageSource(
            id=uuid4(),
            message_id=uuid4(),
            citation_number=1,
            is_cited=True,
            source_order=0,
            document_id=doc_id,
            document_chunk_id=chunk_id,
            document_name_snapshot="policy.pdf",
            chunk_index_snapshot=3,
            retrieval_score=0.92,
        ),
        MessageSource(
            id=uuid4(),
            message_id=uuid4(),
            citation_number=2,
            is_cited=False,
            source_order=1,
            document_id=None,
            document_chunk_id=None,
            document_name_snapshot="archived.pdf",
            chunk_index_snapshot=0,
            retrieval_score=0.65,
        ),
    ]

    event = to_sources_final_event(sources=sources)
    encoded = EventEncoder().encode(event)
    data = json.loads(encoded[6:].strip())

    assert data["type"] == "CUSTOM"
    assert data["name"] == "sources.final"
    assert len(data["value"]["sources"]) == 2

    # Check camelCase wire keys and exact fields:
    # {citation, documentId, documentName, chunkIndex, score, isCited}
    s1 = data["value"]["sources"][0]
    assert s1["citation"] == 1
    assert s1["documentId"] == str(doc_id)
    assert s1["documentName"] == "policy.pdf"
    assert s1["chunkIndex"] == 3
    assert s1["score"] == 0.92
    assert s1["isCited"] is True

    s2 = data["value"]["sources"][1]
    assert s2["citation"] == 2
    assert s2["documentId"] is None
    assert s2["documentName"] == "archived.pdf"
    assert s2["chunkIndex"] == 0
    assert s2["score"] == 0.65
    assert s2["isCited"] is False


def test_adapter_emits_sources_final_before_text_message_end_matching_persisted():
    asst_id = uuid4()
    adapter = AGUIProtocolAdapter(
        run_id="run-src-test",
        thread_id="thread-src-test",
        assistant_message_id=asst_id,
    )
    adapter.on_start()
    adapter.on_event(
        ChatStreamEvent(
            type=ChatStreamEventType.TOKEN,
            payload=ChatStreamToken(delta="According to [1], answer."),
        )
    )

    doc_id = uuid4()
    persisted_source = MessageSource(
        id=uuid4(),
        message_id=asst_id,
        citation_number=1,
        is_cited=True,
        source_order=0,
        document_id=doc_id,
        document_chunk_id=uuid4(),
        document_name_snapshot="handbook.pdf",
        chunk_index_snapshot=0,
        retrieval_score=0.88,
    )
    asst_msg = Message(
        id=asst_id,
        conversation_id=uuid4(),
        role=MessageRole.ASSISTANT,
        content="According to [1], answer.",
        sources=[persisted_source],
    )

    frames = adapter.on_event(
        ChatStreamEvent(
            type=ChatStreamEventType.COMPLETE,
            payload=ChatStreamComplete(
                assistant_message=asst_msg,
                context=None,
                model="test-model",
                finish_reason="stop",
                usage=None,
            ),
        )
    )

    assert len(frames) == 3
    ev_sources = json.loads(frames[0][6:].strip())
    ev_end = json.loads(frames[1][6:].strip())
    ev_finished = json.loads(frames[2][6:].strip())

    # Invariant: sources.final is emitted exactly once, BEFORE TEXT_MESSAGE_END
    assert ev_sources["type"] == "CUSTOM"
    assert ev_sources["name"] == "sources.final"
    assert ev_sources["value"]["sources"][0]["citation"] == 1
    assert ev_sources["value"]["sources"][0]["isCited"] is True
    assert ev_sources["value"]["sources"][0]["documentName"] == "handbook.pdf"

    assert ev_end["type"] == "TEXT_MESSAGE_END"
    assert ev_end["messageId"] == str(asst_id)
    assert ev_finished["type"] == "RUN_FINISHED"


def test_adapter_sources_final_empty_when_no_sources():
    asst_id = uuid4()
    adapter = AGUIProtocolAdapter(
        run_id="run-casual",
        thread_id="thread-casual",
        assistant_message_id=asst_id,
    )
    adapter.on_start()
    adapter.on_event(
        ChatStreamEvent(
            type=ChatStreamEventType.TOKEN,
            payload=ChatStreamToken(delta="I am happy to help!"),
        )
    )

    asst_msg = Message(
        id=asst_id,
        conversation_id=uuid4(),
        role=MessageRole.ASSISTANT,
        content="I am happy to help!",
        sources=[],
    )

    frames = adapter.on_event(
        ChatStreamEvent(
            type=ChatStreamEventType.COMPLETE,
            payload=ChatStreamComplete(
                assistant_message=asst_msg,
                context=None,
                model="test-model",
                finish_reason="stop",
                usage=None,
            ),
        )
    )

    assert len(frames) == 3
    ev_sources = json.loads(frames[0][6:].strip())
    assert ev_sources["type"] == "CUSTOM"
    assert ev_sources["name"] == "sources.final"
    assert ev_sources["value"]["sources"] == []


# =====================================================================
# 6. V2 Effort Request Validation & Phase A Compatibility Tests
# =====================================================================


def _mock_ag_ui_controller(conv_id: UUID, *, run_id_override: str | None = None):
    mock_controller = MagicMock()

    async def _mock_stream_ag_ui(*args, **kwargs):
        from sse_starlette.sse import EventSourceResponse

        effective_run_id = (
            kwargs.get("client_run_id") or run_id_override or "server-run"
        )

        async def _gen():
            yield (
                'data: {"type":"RUN_STARTED","threadId":"'
                + str(conv_id)
                + '","runId":"'
                + effective_run_id
                + '"}\n\n'
            ).encode("utf-8")
            yield (
                'data: {"type":"RUN_FINISHED","threadId":"'
                + str(conv_id)
                + '","runId":"'
                + effective_run_id
                + '"}\n\n'
            ).encode("utf-8")

        return EventSourceResponse(_gen())

    mock_controller.stream_ag_ui_message = AsyncMock(side_effect=_mock_stream_ag_ui)
    return mock_controller


@pytest.mark.parametrize(
    "forwarded_props",
    [
        None,
        {},
        {"model": "gemini"},
        {"effort": "fast"},
        {"effort": " FAST "},
        {"effort": "fast", "model": "groq"},
    ],
)
def test_v2_stream_route_accepts_omitted_and_fast_effort(
    forwarded_props: dict[str, Any] | None,
):
    conv_id = uuid4()
    client = TestClient(app)
    fake_user = _make_fake_user()
    mock_controller = _mock_ag_ui_controller(conv_id, run_id_override="srv-run-123")

    app.dependency_overrides[get_current_user] = lambda: fake_user
    app.dependency_overrides[get_chat_controller] = lambda: mock_controller

    try:
        payload: dict[str, Any] = {
            "messages": [{"role": "user", "content": "What is our PTO policy?"}],
        }
        if forwarded_props is not None:
            payload["forwardedProps"] = forwarded_props

        res = client.post(
            f"/api/v2/conversations/{conv_id}/messages/stream",
            json=payload,
        )
        assert res.status_code == 200
        mock_controller.stream_ag_ui_message.assert_called_once()
        call_kwargs = mock_controller.stream_ag_ui_message.call_args.kwargs
        expected_model = (
            forwarded_props.get("model") if isinstance(forwarded_props, dict) else None
        )
        assert call_kwargs["model"] == expected_model
        assert call_kwargs["effort"] == ChatEffort.FAST
        assert call_kwargs["client_run_id"] is None
        assert call_kwargs["conversation_id"] == conv_id

        frames = [
            json.loads(line[6:].strip())
            for line in res.text.strip().split("\n\n")
            if line.startswith("data: ")
        ]
        assert frames[0]["type"] == "RUN_STARTED"
        assert frames[0]["threadId"] == str(conv_id)
        assert frames[0]["runId"] == "srv-run-123"
    finally:
        app.dependency_overrides.clear()


@pytest.mark.parametrize(
    ("effort_value", "model"),
    [
        ("balanced", None),
        (" BALANCED ", "gemini-3.5-flash-lite"),
    ],
)
def test_v2_stream_route_forwards_balanced_effort_to_controller(
    effort_value: str,
    model: str | None,
):
    conv_id = uuid4()
    client = TestClient(app)
    fake_user = _make_fake_user()
    mock_controller = _mock_ag_ui_controller(conv_id, run_id_override="srv-run-bal")

    app.dependency_overrides[get_current_user] = lambda: fake_user
    app.dependency_overrides[get_chat_controller] = lambda: mock_controller

    try:
        forwarded_props: dict[str, Any] = {"effort": effort_value}
        if model is not None:
            forwarded_props["model"] = model
        res = client.post(
            f"/api/v2/conversations/{conv_id}/messages/stream",
            json={
                "messages": [{"role": "user", "content": "Explain architecture"}],
                "forwardedProps": forwarded_props,
            },
        )
        assert res.status_code == 200
        mock_controller.stream_ag_ui_message.assert_called_once()
        call_kwargs = mock_controller.stream_ag_ui_message.call_args.kwargs
        assert call_kwargs["effort"] == ChatEffort.BALANCED
        assert call_kwargs["model"] == model
        assert call_kwargs["client_run_id"] is None
        assert call_kwargs["conversation_id"] == conv_id
    finally:
        app.dependency_overrides.clear()


def test_v2_stream_route_ignores_prior_tool_and_reasoning_messages():
    conv_id = uuid4()
    client = TestClient(app)
    fake_user = _make_fake_user()
    mock_controller = _mock_ag_ui_controller(conv_id)

    app.dependency_overrides[get_current_user] = lambda: fake_user
    app.dependency_overrides[get_chat_controller] = lambda: mock_controller

    try:
        res = client.post(
            f"/api/v2/conversations/{conv_id}/messages/stream",
            json={
                "threadId": str(conv_id),
                "messages": [
                    {"role": "reasoning", "content": "Do not enter prompt"},
                    {"role": "tool", "content": '{"status":"ok"}'},
                    {"role": "user", "content": "Actual question"},
                ],
                "forwardedProps": {"effort": "balanced"},
            },
        )
        assert res.status_code == 200
        mock_controller.stream_ag_ui_message.assert_called_once()
        call_kwargs = mock_controller.stream_ag_ui_message.call_args.kwargs
        assert call_kwargs["content"] == "Actual question"
        assert call_kwargs["effort"] == ChatEffort.BALANCED
    finally:
        app.dependency_overrides.clear()


def test_v2_stream_route_sets_server_protocol_version_when_omitted():
    asst_id = uuid4()
    adapter = AGUIProtocolAdapter(
        run_id="run-no-ver",
        thread_id=str(uuid4()),
        assistant_message_id=asst_id,
    )
    event = _decode_ag_ui_frame(adapter.on_start()[0])
    assert event["type"] == "RUN_STARTED"
    assert event["protocolVersion"] == PROTOCOL_VERSION


@pytest.mark.parametrize("effort_value", ["deep", " DEEP "])
def test_v2_stream_route_rejects_deep_with_expected_message(effort_value: str):
    conv_id = uuid4()
    client = TestClient(app)
    fake_user = _make_fake_user()
    mock_controller = _mock_ag_ui_controller(conv_id)

    app.dependency_overrides[get_current_user] = lambda: fake_user
    app.dependency_overrides[get_chat_controller] = lambda: mock_controller

    try:
        res = client.post(
            f"/api/v2/conversations/{conv_id}/messages/stream",
            json={
                "threadId": str(conv_id),
                "messages": [{"role": "user", "content": "Deep analysis"}],
                "forwardedProps": {"effort": effort_value},
            },
        )
        assert res.status_code == 400
        assert res.json()["error"]["message"] == "Deep research mode is not enabled yet"
        mock_controller.stream_ag_ui_message.assert_not_called()
    finally:
        app.dependency_overrides.clear()


@pytest.mark.parametrize(
    "invalid_effort",
    [
        "",
        "   ",
        "turbo",
        None,
        123,
        1.5,
        True,
        False,
        [],
        {},
    ],
)
def test_v2_stream_route_rejects_unsupported_effort_values_before_controller(
    invalid_effort: Any,
):
    conv_id = uuid4()
    client = TestClient(app)
    fake_user = _make_fake_user()
    mock_controller = _mock_ag_ui_controller(conv_id)

    app.dependency_overrides[get_current_user] = lambda: fake_user
    app.dependency_overrides[get_chat_controller] = lambda: mock_controller

    try:
        res = client.post(
            f"/api/v2/conversations/{conv_id}/messages/stream",
            json={
                "threadId": str(conv_id),
                "messages": [{"role": "user", "content": "Hello"}],
                "forwardedProps": {"effort": invalid_effort},
            },
        )
        assert res.status_code == 400
        mock_controller.stream_ag_ui_message.assert_not_called()
    finally:
        app.dependency_overrides.clear()


def test_v2_stream_route_rejects_unavailable_effort_before_persisting_user_turn(
    monkeypatch: pytest.MonkeyPatch,
):
    from sqlalchemy import Table, create_engine, select
    from sqlalchemy.orm import sessionmaker

    from app.core.ai.context.assembler import ContextAssembler
    from app.core.ai.prompting.conversational import ConversationalPromptBuilder
    from app.core.ai.prompting.rag import RAGPromptBuilder
    from app.core.ai.routing.router import QueryRouter
    from app.db.base import Base
    from app.db.models import Conversation, KnowledgeBase, MessageSource
    from app.repositories.conversation import ConversationRepository
    from app.repositories.message import MessageRepository

    engine = create_engine("sqlite+pysqlite:///:memory:")
    Base.metadata.create_all(
        engine,
        tables=[
            cast(Table, KnowledgeBase.__table__),
            cast(Table, Conversation.__table__),
            cast(Table, Message.__table__),
            cast(Table, MessageSource.__table__),
        ],
    )
    session = sessionmaker(bind=engine)()
    fake_user = _make_fake_user()
    kb_id = uuid4()
    conv_id = uuid4()
    project_id = uuid4()
    session.add(
        KnowledgeBase(
            id=kb_id,
            user_id=fake_user.id,
            project_id=project_id,
            name="Docs",
        )
    )
    session.add(
        Conversation(
            id=conv_id,
            user_id=fake_user.id,
            project_id=project_id,
            knowledge_base_id=kb_id,
        )
    )
    session.commit()

    chat_service = ChatService(
        db=session,
        conversation_repository=ConversationRepository(db=session),
        message_repository=MessageRepository(db=session),
        retrieval_service=MagicMock(),
        context_assembler=ContextAssembler(),
        prompt_builder=RAGPromptBuilder(),
        conversational_prompt_builder=ConversationalPromptBuilder(),
        query_router=QueryRouter(),
        llm_provider=MagicMock(),
        history_message_limit=20,
        retrieval_limit=5,
        similarity_threshold=0.5,
        stream_max_buffered_characters=65_536,
    )
    controller = ChatController(chat_service=chat_service)

    client = TestClient(app)
    app.dependency_overrides[get_current_user] = lambda: fake_user
    app.dependency_overrides[get_chat_controller] = lambda: controller

    try:
        # With flag disabled, balanced is rejected by ChatService before persistence.
        monkeypatch.setattr(settings, "balanced_enabled", False)
        for effort_val in ("balanced", " BALANCED "):
            res = client.post(
                f"/api/v2/conversations/{conv_id}/messages/stream",
                json={
                    "threadId": str(conv_id),
                    "messages": [{"role": "user", "content": "Should not persist"}],
                    "forwardedProps": {"effort": effort_val},
                },
            )
            assert res.status_code == 400
            assert res.json()["error"]["message"] == "Balanced mode is not enabled yet"

        # Even with flag enabled, deep and invalid values are rejected before persistence.
        monkeypatch.setattr(settings, "balanced_enabled", True)
        for effort_val in ("deep", 42, None):
            res = client.post(
                f"/api/v2/conversations/{conv_id}/messages/stream",
                json={
                    "threadId": str(conv_id),
                    "messages": [{"role": "user", "content": "Should not persist"}],
                    "forwardedProps": {"effort": effort_val},
                },
            )
            assert res.status_code == 400

        persisted_messages = list(
            session.scalars(select(Message).where(Message.conversation_id == conv_id))
        )
        assert persisted_messages == []
    finally:
        app.dependency_overrides.clear()
        session.close()


# =====================================================================
# 9. Balanced AG-UI Progress Mapping & Error Cleanup Tests
# =====================================================================


def test_adapter_maps_all_eleven_progress_events_via_sdk():
    asst_id = uuid4()
    conv_id = uuid4()
    adapter = AGUIProtocolAdapter(
        run_id="run-bal",
        thread_id=str(conv_id),
        assistant_message_id=asst_id,
        balanced=True,
    )

    events_in = [
        ChatStreamEvent(
            ChatStreamEventType.METADATA,
            ChatStreamMetadata(conversation_id=conv_id, source_count=None),
        ),
        ChatStreamEvent(
            ChatStreamEventType.STEP_STARTED,
            ChatStreamStep("planning"),
        ),
        ChatStreamEvent(
            ChatStreamEventType.REASONING_START,
            ChatStreamReasoningLifecycle("span-1"),
        ),
        ChatStreamEvent(
            ChatStreamEventType.REASONING_MESSAGE_START,
            ChatStreamReasoningLifecycle("rmsg-1"),
        ),
        ChatStreamEvent(
            ChatStreamEventType.REASONING_MESSAGE_CONTENT,
            ChatStreamReasoningDelta("rmsg-1", "Searching with two focused queries."),
        ),
        ChatStreamEvent(
            ChatStreamEventType.REASONING_MESSAGE_END,
            ChatStreamReasoningLifecycle("rmsg-1"),
        ),
        ChatStreamEvent(
            ChatStreamEventType.REASONING_END,
            ChatStreamReasoningLifecycle("span-1"),
        ),
        ChatStreamEvent(
            ChatStreamEventType.STEP_FINISHED,
            ChatStreamStep("planning"),
        ),
        ChatStreamEvent(
            ChatStreamEventType.STEP_STARTED,
            ChatStreamStep("retrieving"),
        ),
        ChatStreamEvent(
            ChatStreamEventType.TOOL_CALL_START,
            ChatStreamToolCallStart("tc-1", "search_sources"),
        ),
        ChatStreamEvent(
            ChatStreamEventType.TOOL_CALL_ARGS,
            ChatStreamToolCallArgs("tc-1", '{"query":"alpha","limit":4}'),
        ),
        ChatStreamEvent(
            ChatStreamEventType.TOOL_CALL_END,
            ChatStreamToolCallEnd("tc-1"),
        ),
        ChatStreamEvent(
            ChatStreamEventType.TOOL_CALL_RESULT,
            ChatStreamToolCallResult(
                "tr-1",
                "tc-1",
                '{"status":"ok","matches":0,"documents":[]}',
            ),
        ),
        ChatStreamEvent(
            ChatStreamEventType.STEP_FINISHED,
            ChatStreamStep("retrieving"),
        ),
        ChatStreamEvent(
            ChatStreamEventType.CITATIONS,
            ChatStreamCitations(context=None),
        ),
        ChatStreamEvent(
            ChatStreamEventType.STEP_STARTED,
            ChatStreamStep("synthesizing"),
        ),
        ChatStreamEvent(
            ChatStreamEventType.TOKEN,
            ChatStreamToken("No matching evidence was found."),
        ),
        ChatStreamEvent(
            ChatStreamEventType.STEP_FINISHED,
            ChatStreamStep("synthesizing"),
        ),
        ChatStreamEvent(
            ChatStreamEventType.COMPLETE,
            ChatStreamComplete(
                assistant_message=Message(
                    id=asst_id,
                    conversation_id=conv_id,
                    role=MessageRole.ASSISTANT,
                    content="No matching evidence was found.",
                    sources=[],
                ),
                context=None,
                model="test-model",
                finish_reason="stop",
                usage=LLMUsage(prompt_tokens=12, completion_tokens=6, total_tokens=18),
            ),
        ),
    ]

    decoded = [_decode_ag_ui_frame(f) for f in adapter.on_start()]
    for event in events_in:
        decoded.extend(_decode_ag_ui_frame(f) for f in adapter.on_event(event))

    types = [e["type"] for e in decoded]
    assert types == [
        "RUN_STARTED",
        "CUSTOM",  # metadata
        "STEP_STARTED",
        "REASONING_START",
        "REASONING_MESSAGE_START",
        "REASONING_MESSAGE_CONTENT",
        "REASONING_MESSAGE_END",
        "REASONING_END",
        "STEP_FINISHED",
        "STEP_STARTED",
        "TOOL_CALL_START",
        "TOOL_CALL_ARGS",
        "TOOL_CALL_END",
        "TOOL_CALL_RESULT",
        "STEP_FINISHED",
        "CUSTOM",  # citations
        "STEP_STARTED",
        "TEXT_MESSAGE_START",
        "TEXT_MESSAGE_CONTENT",
        "STEP_FINISHED",
        "CUSTOM",  # sources.final
        "TEXT_MESSAGE_END",
        "RUN_FINISHED",
    ]
    assert all(not t.startswith("THINKING_") for t in types)

    # Metadata omits sourceCount for Balanced knowledge turns
    assert decoded[1]["name"] == "metadata"
    assert decoded[1]["value"] == {
        "conversationId": str(conv_id),
        "effort": "balanced",
    }
    assert "sourceCount" not in decoded[1]["value"]

    # Distinct IDs across reasoning span, reasoning message, tool result, assistant message
    assert len({"span-1", "rmsg-1", "tr-1", str(asst_id)}) == 4
    assert decoded[3]["messageId"] == "span-1"
    assert decoded[4]["messageId"] == "rmsg-1"
    assert decoded[4]["role"] == "reasoning"
    assert decoded[10]["parentMessageId"] == str(asst_id)
    assert decoded[13]["role"] == "tool"
    assert decoded[13]["messageId"] == "tr-1"
    assert decoded[13]["toolCallId"] == "tc-1"
    assert decoded[15]["name"] == "citations"
    assert decoded[15]["value"] == {"sources": []}


def test_adapter_closes_open_reasoning_before_text_and_before_run_finished():
    asst_id = uuid4()
    adapter = AGUIProtocolAdapter(
        run_id="run-close-reasoning",
        thread_id="thread-1",
        assistant_message_id=asst_id,
        balanced=True,
    )
    adapter.on_start()
    adapter.on_event(
        ChatStreamEvent(
            ChatStreamEventType.REASONING_START, ChatStreamReasoningLifecycle("span-1")
        )
    )
    adapter.on_event(
        ChatStreamEvent(
            ChatStreamEventType.REASONING_MESSAGE_START,
            ChatStreamReasoningLifecycle("rmsg-1"),
        )
    )
    frames = adapter.on_event(
        ChatStreamEvent(ChatStreamEventType.TOKEN, ChatStreamToken("Answer"))
    )
    decoded = [_decode_ag_ui_frame(f) for f in frames]
    assert [e["type"] for e in decoded] == [
        "REASONING_MESSAGE_END",
        "REASONING_END",
        "TEXT_MESSAGE_START",
        "TEXT_MESSAGE_CONTENT",
    ]
    assert decoded[0]["messageId"] == "rmsg-1"
    assert decoded[1]["messageId"] == "span-1"

    # Also test open reasoning arriving after text started is closed before RUN_FINISHED.
    adapter.on_event(
        ChatStreamEvent(
            ChatStreamEventType.REASONING_START, ChatStreamReasoningLifecycle("span-2")
        )
    )
    adapter.on_event(
        ChatStreamEvent(
            ChatStreamEventType.REASONING_MESSAGE_START,
            ChatStreamReasoningLifecycle("rmsg-2"),
        )
    )
    complete_frames = adapter.on_event(
        ChatStreamEvent(
            ChatStreamEventType.COMPLETE,
            ChatStreamComplete(
                assistant_message=Message(
                    id=asst_id,
                    conversation_id=uuid4(),
                    role=MessageRole.ASSISTANT,
                    content="Answer",
                    sources=[],
                ),
                context=None,
                model="test",
                finish_reason="stop",
                usage=None,
            ),
        )
    )
    complete_decoded = [_decode_ag_ui_frame(f) for f in complete_frames]
    assert [e["type"] for e in complete_decoded] == [
        "REASONING_MESSAGE_END",
        "REASONING_END",
        "CUSTOM",  # sources.final
        "TEXT_MESSAGE_END",
        "RUN_FINISHED",
    ]


def test_adapter_on_error_cleanup_order_for_all_open_structures():
    asst_id = uuid4()
    adapter = AGUIProtocolAdapter(
        run_id="run-err",
        thread_id="thread-err",
        assistant_message_id=asst_id,
        balanced=True,
    )
    adapter.on_start()

    # Open nested steps
    for step in ("planning", "retrieving", "synthesizing"):
        adapter.on_event(
            ChatStreamEvent(ChatStreamEventType.STEP_STARTED, ChatStreamStep(step))
        )

    # Settled tool call (must NOT appear in cleanup)
    adapter.on_event(
        ChatStreamEvent(
            ChatStreamEventType.TOOL_CALL_START,
            ChatStreamToolCallStart("tc-settled", "search_sources"),
        )
    )
    adapter.on_event(
        ChatStreamEvent(
            ChatStreamEventType.TOOL_CALL_END, ChatStreamToolCallEnd("tc-settled")
        )
    )
    adapter.on_event(
        ChatStreamEvent(
            ChatStreamEventType.TOOL_CALL_RESULT,
            ChatStreamToolCallResult(
                "tr-settled",
                "tc-settled",
                '{"status":"ok","matches":1,"documents":["a"]}',
            ),
        )
    )

    # Tool waiting for result (past TOOL_CALL_END)
    adapter.on_event(
        ChatStreamEvent(
            ChatStreamEventType.TOOL_CALL_START,
            ChatStreamToolCallStart("tc-pending", "search_sources"),
        )
    )
    adapter.on_event(
        ChatStreamEvent(
            ChatStreamEventType.TOOL_CALL_END, ChatStreamToolCallEnd("tc-pending")
        )
    )

    # Tool still streaming args (before TOOL_CALL_END)
    adapter.on_event(
        ChatStreamEvent(
            ChatStreamEventType.TOOL_CALL_START,
            ChatStreamToolCallStart("tc-args-open", "search_sources"),
        )
    )
    adapter.on_event(
        ChatStreamEvent(
            ChatStreamEventType.TOOL_CALL_ARGS,
            ChatStreamToolCallArgs("tc-args-open", '{"query":"par'),
        )
    )

    # Open two reasoning spans & two reasoning messages
    for idx in (1, 2):
        adapter.on_event(
            ChatStreamEvent(
                ChatStreamEventType.REASONING_START,
                ChatStreamReasoningLifecycle(f"span-{idx}"),
            )
        )
        adapter.on_event(
            ChatStreamEvent(
                ChatStreamEventType.REASONING_MESSAGE_START,
                ChatStreamReasoningLifecycle(f"rmsg-{idx}"),
            )
        )

    # Start assistant text manually (bypassing auto-close to exercise simultaneous error cleanup)
    adapter._text_message_started = True

    err_frames = adapter.on_error(code="TOTAL_TIMEOUT", message="Timed out")
    decoded = [_decode_ag_ui_frame(f) for f in err_frames]

    assert [
        (
            e["type"],
            e.get("toolCallId")
            or e.get("messageId")
            or e.get("stepName")
            or e.get("code"),
        )
        for e in decoded
    ] == [
        ("TOOL_CALL_END", "tc-args-open"),
        ("TOOL_CALL_RESULT", "tc-pending"),
        ("TOOL_CALL_RESULT", "tc-args-open"),
        ("REASONING_MESSAGE_END", "rmsg-2"),
        ("REASONING_MESSAGE_END", "rmsg-1"),
        ("REASONING_END", "span-2"),
        ("REASONING_END", "span-1"),
        ("STEP_FINISHED", "synthesizing"),
        ("STEP_FINISHED", "retrieving"),
        ("STEP_FINISHED", "planning"),
        ("TEXT_MESSAGE_END", str(asst_id)),
        ("RUN_ERROR", "TOTAL_TIMEOUT"),
    ]

    pending_res, args_res = decoded[1], decoded[2]
    assert pending_res["role"] == "tool"
    assert args_res["role"] == "tool"
    assert pending_res["content"] == '{"status":"error","code":"search_unavailable"}'
    assert args_res["content"] == '{"status":"error","code":"search_unavailable"}'
    assert pending_res["messageId"] != args_res["messageId"]
    assert pending_res["messageId"] not in {"tc-pending", "tc-args-open", "tr-settled"}
    assert args_res["messageId"] not in {"tc-pending", "tc-args-open", "tr-settled"}

    # Terminal idempotency: no frames after RUN_ERROR
    assert adapter.on_error(code="INTERNAL_ERROR", message="second") == []
    assert (
        adapter.on_event(
            ChatStreamEvent(ChatStreamEventType.STEP_STARTED, ChatStreamStep("late"))
        )
        == []
    )


def test_adapter_error_mid_tool_args_and_after_tool_call_end_and_mid_summary():
    # Case A: interrupted before TOOL_CALL_END
    a = AGUIProtocolAdapter(
        run_id="r-a", thread_id="t", assistant_message_id=uuid4(), balanced=True
    )
    a.on_start()
    a.on_event(
        ChatStreamEvent(ChatStreamEventType.STEP_STARTED, ChatStreamStep("retrieving"))
    )
    a.on_event(
        ChatStreamEvent(
            ChatStreamEventType.TOOL_CALL_START,
            ChatStreamToolCallStart("tc-a", "search_sources"),
        )
    )
    a.on_event(
        ChatStreamEvent(
            ChatStreamEventType.TOOL_CALL_ARGS,
            ChatStreamToolCallArgs("tc-a", '{"q":"x'),
        )
    )
    dec_a = [
        _decode_ag_ui_frame(f)
        for f in a.on_error(code="IDLE_TIMEOUT", message="stalled")
    ]
    assert [e["type"] for e in dec_a] == [
        "TOOL_CALL_END",
        "TOOL_CALL_RESULT",
        "STEP_FINISHED",
        "RUN_ERROR",
    ]
    assert dec_a[1]["toolCallId"] == "tc-a"
    assert dec_a[1]["role"] == "tool"

    # Case B: interrupted after TOOL_CALL_END before TOOL_CALL_RESULT
    b = AGUIProtocolAdapter(
        run_id="r-b", thread_id="t", assistant_message_id=uuid4(), balanced=True
    )
    b.on_start()
    b.on_event(
        ChatStreamEvent(ChatStreamEventType.STEP_STARTED, ChatStreamStep("retrieving"))
    )
    b.on_event(
        ChatStreamEvent(
            ChatStreamEventType.TOOL_CALL_START,
            ChatStreamToolCallStart("tc-b", "search_sources"),
        )
    )
    b.on_event(
        ChatStreamEvent(
            ChatStreamEventType.TOOL_CALL_END, ChatStreamToolCallEnd("tc-b")
        )
    )
    dec_b = [
        _decode_ag_ui_frame(f)
        for f in b.on_error(code="PROVIDER_ERROR", message="boom")
    ]
    assert [e["type"] for e in dec_b] == [
        "TOOL_CALL_RESULT",
        "STEP_FINISHED",
        "RUN_ERROR",
    ]
    assert dec_b[0]["toolCallId"] == "tc-b"
    assert dec_b[0]["role"] == "tool"

    # Case C: interrupted mid-reasoning summary
    c = AGUIProtocolAdapter(
        run_id="r-c", thread_id="t", assistant_message_id=uuid4(), balanced=True
    )
    c.on_start()
    c.on_event(
        ChatStreamEvent(ChatStreamEventType.STEP_STARTED, ChatStreamStep("planning"))
    )
    c.on_event(
        ChatStreamEvent(
            ChatStreamEventType.REASONING_START, ChatStreamReasoningLifecycle("s-c")
        )
    )
    c.on_event(
        ChatStreamEvent(
            ChatStreamEventType.REASONING_MESSAGE_START,
            ChatStreamReasoningLifecycle("m-c"),
        )
    )
    c.on_event(
        ChatStreamEvent(
            ChatStreamEventType.REASONING_MESSAGE_CONTENT,
            ChatStreamReasoningDelta("m-c", "Thinking..."),
        )
    )
    dec_c = [
        _decode_ag_ui_frame(f)
        for f in c.on_error(code="TOTAL_TIMEOUT", message="timeout")
    ]
    assert [e["type"] for e in dec_c] == [
        "REASONING_MESSAGE_END",
        "REASONING_END",
        "STEP_FINISHED",
        "RUN_ERROR",
    ]


def test_v1_mapper_rejects_balanced_metadata_and_all_progress_events():
    with pytest.raises(ValueError, match="v1 metadata requires a source count"):
        to_sse_event(
            ChatStreamEvent(
                ChatStreamEventType.METADATA,
                ChatStreamMetadata(conversation_id=uuid4(), source_count=None),
            )
        )

    progress_events = [
        ChatStreamEvent(ChatStreamEventType.STEP_STARTED, ChatStreamStep("planning")),
        ChatStreamEvent(ChatStreamEventType.STEP_FINISHED, ChatStreamStep("planning")),
        ChatStreamEvent(
            ChatStreamEventType.REASONING_START, ChatStreamReasoningLifecycle("s")
        ),
        ChatStreamEvent(
            ChatStreamEventType.REASONING_MESSAGE_START,
            ChatStreamReasoningLifecycle("m"),
        ),
        ChatStreamEvent(
            ChatStreamEventType.REASONING_MESSAGE_CONTENT,
            ChatStreamReasoningDelta("m", "d"),
        ),
        ChatStreamEvent(
            ChatStreamEventType.REASONING_MESSAGE_END, ChatStreamReasoningLifecycle("m")
        ),
        ChatStreamEvent(
            ChatStreamEventType.REASONING_END, ChatStreamReasoningLifecycle("s")
        ),
        ChatStreamEvent(
            ChatStreamEventType.TOOL_CALL_START,
            ChatStreamToolCallStart("t", "search_sources"),
        ),
        ChatStreamEvent(
            ChatStreamEventType.TOOL_CALL_ARGS, ChatStreamToolCallArgs("t", "{}")
        ),
        ChatStreamEvent(ChatStreamEventType.TOOL_CALL_END, ChatStreamToolCallEnd("t")),
        ChatStreamEvent(
            ChatStreamEventType.TOOL_CALL_RESULT,
            ChatStreamToolCallResult("r", "t", "{}"),
        ),
    ]
    assert len(progress_events) == 11
    for event in progress_events:
        with pytest.raises(ValueError, match="cannot be sent over v1"):
            to_sse_event(event)


def test_adapter_balanced_error_mid_answer_closes_text_message_end():
    asst_id = uuid4()
    adapter = AGUIProtocolAdapter(
        run_id="run-mid-answer",
        thread_id="thread-mid-answer",
        assistant_message_id=asst_id,
        balanced=True,
    )
    adapter.on_start()
    adapter.on_event(
        ChatStreamEvent(
            ChatStreamEventType.STEP_STARTED, ChatStreamStep("synthesizing")
        )
    )
    adapter.on_event(
        ChatStreamEvent(ChatStreamEventType.TOKEN, ChatStreamToken("Partial"))
    )
    decoded = [
        _decode_ag_ui_frame(f)
        for f in adapter.on_error(code="FINALIZATION_TIMEOUT", message="save timed out")
    ]
    assert [e["type"] for e in decoded] == [
        "STEP_FINISHED",
        "TEXT_MESSAGE_END",
        "RUN_ERROR",
    ]
    assert decoded[1]["messageId"] == str(asst_id)
    assert decoded[2]["code"] == "FINALIZATION_TIMEOUT"
