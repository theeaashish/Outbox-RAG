"""End-to-end tests for the real v2 Balanced SSE endpoint on PostgreSQL/pgvector."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Callable, Generator, Iterator, MutableMapping, Sequence
from typing import Any
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID, uuid4

import pytest
from ag_ui.core import PROTOCOL_VERSION
from ag_ui.core.events import Event as AGUIEvent
from fastapi.testclient import TestClient
from pydantic import BaseModel, TypeAdapter
from sqlalchemy import select, text
from sqlalchemy.orm import sessionmaker

from app.core.ai._deadline_transport import ProviderRequestLifecycle
from app.core.ai.embeddings.base import EmbeddingGenerator
from app.core.ai.llm.base import LLMProvider
from app.core.ai.llm.models import (
    ChatMessage,
    LLMResponse,
    LLMStream,
    LLMStreamCompletion,
    LLMStreamDelta,
    LLMUsage,
)
from app.core.ai.title_generator import ConversationTitleGenerator
from app.core.ai.workflow.models import QueryPlanOutput, RefinementOutput
from app.core.config import settings
from app.core.constants import EMBEDDING_DIMENSION
from app.core.exceptions import (
    AIProviderTimeoutException,
    AIServiceException,
    StructuredOutputException,
)
from app.db.database import engine
from app.db.models import (
    Conversation,
    Document,
    DocumentChunk,
    KnowledgeBase,
    Message,
    MessageSource,
    Project,
    User,
)
from app.db.models.enums import DocumentStatus, MessageRole, UserStatus
from app.dependencies.auth import get_current_user
from app.dependencies.core import (
    get_conversation_title_generator,
    get_embedding_generator,
    get_llm_provider,
    get_llm_provider_registry,
)
from app.main import app
from app.modules.chat.controller import ChatController
from app.modules.chat.events import (
    ChatStreamEvent,
    ChatStreamEventType,
    ChatStreamMetadata,
    ChatStreamReasoningDelta,
    ChatStreamReasoningLifecycle,
    ChatStreamStep,
    ChatStreamToolCallArgs,
    ChatStreamToolCallEnd,
    ChatStreamToolCallStart,
)
from app.modules.chat.service import ChatEventStream, ChatService
from app.modules.chat.streaming import ChatStreamCancelReason, ChatStreamLifecycle

_EVENT_ADAPTER = TypeAdapter(AGUIEvent)
_SESSION_MAKER = sessionmaker(bind=engine, autoflush=False, autocommit=False)


def _basis_vector(index: int, scale: float = 1.0) -> list[float]:
    """Return a deterministic 768-dim vector concentrated on one basis axis."""
    vec = [0.0] * EMBEDDING_DIMENSION
    vec[index] = scale
    return vec


def _mix_vector(primary: int, secondary: int) -> list[float]:
    """Return a normalized vector close to two basis axes."""
    vec = [0.0] * EMBEDDING_DIMENSION
    vec[primary] = 0.70710678
    vec[secondary] = 0.70710678
    return vec


def _parse_sse_events(body: str) -> list[dict[str, Any]]:
    """Decode every SSE data frame with the installed AG-UI SDK."""
    events: list[dict[str, Any]] = []
    for raw_block in body.replace("\r\n", "\n").split("\n\n"):
        block = raw_block.strip()
        if not block or block.startswith(":"):
            continue
        for line in block.splitlines():
            if line.startswith("data: "):
                payload = json.loads(line[6:])
                validated = _EVENT_ADAPTER.validate_python(payload)
                events.append(
                    validated.model_dump(mode="json", by_alias=True, exclude_none=True)
                )
    return events


class _SyntheticEnv:
    """Isolated PostgreSQL/pgvector tenant with synthetic documents and chunks."""

    def __init__(self) -> None:
        self.user_id = uuid4()
        self.project_id = uuid4()
        self.kb_id = uuid4()
        self.conversation_id = uuid4()
        self.doc1_id = uuid4()
        self.doc2_id = uuid4()
        self.user_email = f"phase_f_{uuid4().hex[:8]}@example.com"
        self.user = User(
            id=self.user_id,
            email=self.user_email,
            email_normalized=self.user_email,
            name="Synthetic Phase F User",
            status=UserStatus.ACTIVE,
        )

    def seed(self, *, with_documents: bool = True) -> None:
        with _SESSION_MAKER() as session:
            session.add(
                User(
                    id=self.user_id,
                    email=self.user_email,
                    email_normalized=self.user_email,
                    name="Synthetic Phase F User",
                    status=UserStatus.ACTIVE,
                )
            )
            session.flush()
            session.add(
                Project(
                    id=self.project_id,
                    user_id=self.user_id,
                    name="Synthetic Project",
                )
            )
            session.flush()
            session.add(
                KnowledgeBase(
                    id=self.kb_id,
                    user_id=self.user_id,
                    project_id=self.project_id,
                    name="Synthetic KB",
                )
            )
            session.flush()
            session.add(
                Conversation(
                    id=self.conversation_id,
                    user_id=self.user_id,
                    project_id=self.project_id,
                    knowledge_base_id=self.kb_id,
                )
            )
            session.flush()

            if with_documents:
                doc1 = Document(
                    id=self.doc1_id,
                    knowledge_base_id=self.kb_id,
                    title="Indexing Guide",
                    filename="indexing-guide.pdf",
                    mime_type="application/pdf",
                    storage_path=f"synthetic/{self.doc1_id}.pdf",
                    sha256_hash=uuid4().hex + uuid4().hex,
                    file_size=128,
                    status=DocumentStatus.READY,
                )
                doc2 = Document(
                    id=self.doc2_id,
                    knowledge_base_id=self.kb_id,
                    title="Caching Notes",
                    filename="caching-notes.pdf",
                    mime_type="application/pdf",
                    storage_path=f"synthetic/{self.doc2_id}.pdf",
                    sha256_hash=uuid4().hex + uuid4().hex,
                    file_size=128,
                    status=DocumentStatus.READY,
                )
                session.add_all([doc1, doc2])
                session.flush()
                session.add_all(
                    [
                        DocumentChunk(
                            id=uuid4(),
                            document_id=self.doc1_id,
                            chunk_index=0,
                            content="B-tree indexes keep keys sorted for range lookups.",
                            embedding=_basis_vector(0),
                        ),
                        DocumentChunk(
                            id=uuid4(),
                            document_id=self.doc2_id,
                            chunk_index=1,
                            content="Read-through caches reduce database load on hot keys.",
                            embedding=_basis_vector(1),
                        ),
                    ]
                )
            session.commit()

    def cleanup(self) -> None:
        with _SESSION_MAKER() as session:
            session.execute(
                text("DELETE FROM users WHERE id = :uid"),
                {"uid": self.user_id},
            )
            session.commit()


class _ControlledEmbedder(EmbeddingGenerator):
    """Deterministic embedder with optional per-query failure injection."""

    def __init__(
        self,
        vector_for_query: Callable[[str], list[float]] | None = None,
    ) -> None:
        self._vector_for_query = vector_for_query
        self.calls: list[tuple[str, float | None]] = []

    def embed_query(
        self, text: str, *, timeout_seconds: float | None = None
    ) -> list[float]:
        self.calls.append((text, timeout_seconds))
        if self._vector_for_query is not None:
            return self._vector_for_query(text)
        lowered = text.casefold()
        if "index" in lowered:
            return _basis_vector(0)
        if "cache" in lowered:
            return _basis_vector(1)
        return _mix_vector(0, 1)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [_basis_vector(i % EMBEDDING_DIMENSION) for i in range(len(texts))]


class _ControlledStream(LLMStream):
    """Controllable synthesis stream that tracks closure and supports gates."""

    def __init__(
        self,
        items: Sequence[LLMStreamDelta | LLMStreamCompletion | Exception],
        *,
        on_next: Callable[[int], None] | None = None,
    ) -> None:
        self._items = list(items)
        self._index = 0
        self._on_next = on_next
        self.closed = False

    def __iter__(self) -> Iterator[LLMStreamDelta | LLMStreamCompletion]:
        return self

    def __next__(self) -> LLMStreamDelta | LLMStreamCompletion:
        if self.closed or self._index >= len(self._items):
            raise StopIteration
        if self._on_next is not None:
            self._on_next(self._index)
        item = self._items[self._index]
        self._index += 1
        if isinstance(item, Exception):
            raise item
        return item

    def close(self) -> None:
        self.closed = True


class _ControlledLLMProvider(LLMProvider):
    """Tracks workflow attempts, received prompts, and streams controlled answers."""

    def __init__(
        self,
        *,
        plan_fn: Callable[[list[ChatMessage]], QueryPlanOutput] | None = None,
        refine_fn: Callable[[list[ChatMessage]], RefinementOutput] | None = None,
        stream_factory: Callable[[list[ChatMessage]], _ControlledStream] | None = None,
    ) -> None:
        self._plan_fn = plan_fn
        self._refine_fn = refine_fn
        self._stream_factory = stream_factory
        self.structured_calls: list[list[ChatMessage]] = []
        self.structured_schemas: list[type[BaseModel]] = []
        self.stream_calls: list[list[ChatMessage]] = []
        self.last_stream: _ControlledStream | None = None
        self.generate_calls: list[list[ChatMessage]] = []

    def generate(self, messages: list[ChatMessage]) -> LLMResponse:
        self.generate_calls.append(messages)
        return LLMResponse(
            content="Title text",
            model="controlled-title",
            finish_reason="stop",
            usage=LLMUsage(prompt_tokens=999, completion_tokens=999, total_tokens=1998),
        )

    def generate_structured[T: BaseModel](
        self,
        messages: list[ChatMessage],
        schema: type[T],
        *,
        timeout_seconds: float,
        max_output_tokens: int,
        lifecycle: ProviderRequestLifecycle | None = None,
    ) -> T:
        del timeout_seconds, max_output_tokens, lifecycle
        self.structured_calls.append(messages)
        self.structured_schemas.append(schema)
        if schema is RefinementOutput:
            result: BaseModel = (
                self._refine_fn(messages)
                if self._refine_fn is not None
                else RefinementOutput(query=None)
            )
        elif self._plan_fn is not None:
            result = self._plan_fn(messages)
        else:
            result = QueryPlanOutput(
                queries=["B-tree indexing lookups", "read-through caching"]
            )
        return schema.model_validate(result.model_dump())

    def stream(
        self,
        messages: list[ChatMessage],
        *,
        timeout_seconds: float | None = None,
    ) -> LLMStream:
        del timeout_seconds
        self.stream_calls.append(messages)
        if self._stream_factory is not None:
            stream = self._stream_factory(messages)
        else:
            stream = _ControlledStream(
                [
                    LLMStreamDelta("Indexes keep keys sorted [1] "),
                    LLMStreamDelta("and caches absorb hot reads."),
                    LLMStreamCompletion(
                        model="controlled-synth",
                        finish_reason="stop",
                        usage=LLMUsage(
                            prompt_tokens=40, completion_tokens=12, total_tokens=52
                        ),
                    ),
                ]
            )
        self.last_stream = stream
        return stream


class _FakeRegistry:
    """Minimal registry returning the controlled provider."""

    def __init__(self, provider: LLMProvider) -> None:
        self._provider = provider
        self.default_model_id = "controlled-synth"

    def resolve(self, model_id: str | None = None) -> LLMProvider:
        del model_id
        return self._provider

    def get_available_models(self) -> list[dict[str, Any]]:
        return [
            {
                "id": "controlled-synth",
                "name": "Controlled",
                "provider": "test",
                "is_default": True,
            }
        ]


@pytest.fixture
def synthetic_env() -> Generator[_SyntheticEnv]:
    env = _SyntheticEnv()
    env.seed(with_documents=True)
    try:
        yield env
    finally:
        app.dependency_overrides.clear()
        env.cleanup()


def _install_overrides(
    env: _SyntheticEnv,
    provider: LLMProvider,
    embedder: EmbeddingGenerator,
    *,
    title_generator: ConversationTitleGenerator | None = None,
) -> None:
    app.dependency_overrides[get_current_user] = lambda: env.user
    app.dependency_overrides[get_llm_provider] = lambda: provider
    app.dependency_overrides[get_llm_provider_registry] = lambda: _FakeRegistry(
        provider
    )
    app.dependency_overrides[get_embedding_generator] = lambda: embedder
    if title_generator is None:
        title_generator = MagicMock(spec=ConversationTitleGenerator)
        title_generator.max_length = 60
        title_generator.generate.return_value = "Synthetic Title"
    app.dependency_overrides[get_conversation_title_generator] = lambda: title_generator


def test_v2_balanced_end_to_end_success_and_followup_canonical_history(
    synthetic_env: _SyntheticEnv,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "balanced_enabled", True)
    monkeypatch.setattr(settings, "balanced_max_hops", 0)
    monkeypatch.setattr(settings, "conversation_title_enabled", True)

    provider = _ControlledLLMProvider()
    embedder = _ControlledEmbedder()
    title_gen = MagicMock(spec=ConversationTitleGenerator)
    title_gen.max_length = 60
    title_gen.generate.return_value = "Indexing and Caching Overview"
    _install_overrides(synthetic_env, provider, embedder, title_generator=title_gen)

    client = TestClient(app)
    res = client.post(
        f"/api/v2/conversations/{synthetic_env.conversation_id}/messages/stream",
        json={
            "protocolVersion": "1.0",
            "threadId": str(synthetic_env.conversation_id),
            "runId": "phase-f-run-1",
            "messages": [
                {"role": "reasoning", "content": "MUST_NOT_ENTER_PROMPT"},
                {"role": "tool", "content": '{"status":"ok","matches":99}'},
                {
                    "id": "u-msg-1",
                    "role": "user",
                    "content": "Explain indexing and caching in this KB.",
                },
            ],
            "forwardedProps": {"effort": "balanced", "model": "controlled-synth"},
        },
    )
    assert res.status_code == 200
    events = _parse_sse_events(res.text)
    types = [e["type"] for e in events]

    # Exact §3.2 event ordering (title arrives after citations, before COMPLETE).
    assert types[0] == "RUN_STARTED"
    assert events[0]["protocolVersion"] == PROTOCOL_VERSION
    assert events[0]["threadId"] == str(synthetic_env.conversation_id)
    assert events[0]["runId"] == "phase-f-run-1"
    assert all(not t.startswith("THINKING_") for t in types)

    # Metadata emitted once with Balanced shape and no sourceCount.
    meta_events = [
        e for e in events if e["type"] == "CUSTOM" and e["name"] == "metadata"
    ]
    assert len(meta_events) == 1
    assert meta_events[0]["value"] == {
        "conversationId": str(synthetic_env.conversation_id),
        "effort": "balanced",
    }
    assert "sourceCount" not in meta_events[0]["value"]

    # Planning -> Retrieving -> Citations -> Synthesizing -> Title -> sources.final -> END -> RUN_FINISHED
    idx_citations = next(
        i
        for i, e in enumerate(events)
        if e["type"] == "CUSTOM" and e["name"] == "citations"
    )
    idx_title = next(
        i
        for i, e in enumerate(events)
        if e["type"] == "CUSTOM" and e["name"] == "conversation.title"
    )
    idx_text_start = types.index("TEXT_MESSAGE_START")
    idx_sources_final = next(
        i
        for i, e in enumerate(events)
        if e["type"] == "CUSTOM" and e["name"] == "sources.final"
    )
    idx_text_end = types.index("TEXT_MESSAGE_END")
    idx_finished = types.index("RUN_FINISHED")

    assert (
        len([e for e in events if e["type"] == "CUSTOM" and e["name"] == "citations"])
        == 1
    )
    assert idx_citations < idx_text_start
    assert idx_citations < idx_title < idx_sources_final < idx_text_end < idx_finished
    assert idx_finished == len(events) - 1

    # Step pairing & order
    step_events = [
        (e["type"], e["stepName"])
        for e in events
        if e["type"] in ("STEP_STARTED", "STEP_FINISHED")
    ]
    assert step_events == [
        ("STEP_STARTED", "planning"),
        ("STEP_FINISHED", "planning"),
        ("STEP_STARTED", "retrieving"),
        ("STEP_FINISHED", "retrieving"),
        ("STEP_STARTED", "synthesizing"),
        ("STEP_FINISHED", "synthesizing"),
    ]

    # Tool calls attached to assistant ID with two searches and distinct IDs
    asst_id = events[idx_text_start]["messageId"]
    reasoning_spans = [e["messageId"] for e in events if e["type"] == "REASONING_START"]
    reasoning_msgs = [
        e["messageId"] for e in events if e["type"] == "REASONING_MESSAGE_START"
    ]
    tool_starts = [e for e in events if e["type"] == "TOOL_CALL_START"]
    tool_results = [e for e in events if e["type"] == "TOOL_CALL_RESULT"]
    assert len(tool_starts) == 2
    assert len(tool_results) == 2
    for start in tool_starts:
        assert start["parentMessageId"] == asst_id
    for result in tool_results:
        assert result["role"] == "tool"
        parsed_result = json.loads(result["content"])
        assert parsed_result["status"] == "ok"
        assert parsed_result["matches"] >= 1
    all_ids = {
        asst_id,
        *reasoning_spans,
        *reasoning_msgs,
        *(r["messageId"] for r in tool_results),
    }
    assert len(all_ids) == 1 + len(reasoning_spans) + len(reasoning_msgs) + len(
        tool_results
    )

    # Zero-hop budget: 2 workflow LLM calls (planner + synthesis). Title is separate.
    assert len(provider.structured_calls) == 1
    assert len(provider.stream_calls) == 1
    assert len(provider.generate_calls) == 0

    # Synthesis-only usage in RUN_FINISHED
    assert events[idx_finished]["usage"] == [
        {"inputTokens": 40, "outputTokens": 12, "totalTokens": 52}
    ]

    # Persisted assistant & MessageSource rows match sources.final
    with _SESSION_MAKER() as session:
        persisted_msgs = list(
            session.scalars(
                select(Message)
                .where(Message.conversation_id == synthetic_env.conversation_id)
                .order_by(Message.created_at.asc(), Message.id.asc())
            )
        )
        assert [m.role for m in persisted_msgs] == [
            MessageRole.USER,
            MessageRole.ASSISTANT,
        ]
        assert str(persisted_msgs[1].id) == asst_id
        persisted_sources = list(
            session.scalars(
                select(MessageSource)
                .where(MessageSource.message_id == persisted_msgs[1].id)
                .order_by(MessageSource.source_order.asc())
            )
        )
        wire_sources = events[idx_sources_final]["value"]["sources"]
        assert len(persisted_sources) == 2
        assert len(wire_sources) == 2
        for db_s, wire_s in zip(persisted_sources, wire_sources, strict=True):
            assert wire_s["citation"] == db_s.citation_number
            assert wire_s["documentId"] == str(db_s.document_id)
            assert wire_s["documentName"] == db_s.document_name_snapshot
            assert wire_s["chunkIndex"] == db_s.chunk_index_snapshot
            assert wire_s["score"] == pytest.approx(db_s.retrieval_score)
            assert wire_s["isCited"] is db_s.is_cited
        assert sum(1 for s in persisted_sources if s.is_cited) == 1

    # Follow-up turn uses ONLY canonical user & assistant text
    provider_2 = _ControlledLLMProvider(
        plan_fn=lambda _msgs: QueryPlanOutput(queries=["B-tree indexing follow up"]),
        stream_factory=lambda _msgs: _ControlledStream(
            [
                LLMStreamDelta("Follow-up answer."),
                LLMStreamCompletion(
                    model="controlled-synth",
                    finish_reason="stop",
                    usage=LLMUsage(
                        prompt_tokens=20, completion_tokens=5, total_tokens=25
                    ),
                ),
            ]
        ),
    )
    _install_overrides(synthetic_env, provider_2, embedder, title_generator=title_gen)

    res2 = client.post(
        f"/api/v2/conversations/{synthetic_env.conversation_id}/messages/stream",
        json={
            "threadId": str(synthetic_env.conversation_id),
            "messages": [
                {"role": "reasoning", "content": "FORBIDDEN_REASONING"},
                {"role": "tool", "content": "FORBIDDEN_TOOL_RESULT"},
                {"role": "user", "content": "Can you summarize that?"},
            ],
            "forwardedProps": {"effort": "balanced"},
        },
    )
    assert res2.status_code == 200
    events2 = _parse_sse_events(res2.text)
    assert events2[-1]["type"] == "RUN_FINISHED"

    combined_planner_text = "\n".join(m.content for m in provider_2.structured_calls[0])
    combined_synth_text = "\n".join(m.content for m in provider_2.stream_calls[0])
    for leaked in (
        "FORBIDDEN_REASONING",
        "FORBIDDEN_TOOL_RESULT",
        "MUST_NOT_ENTER_PROMPT",
        "search_sources",
        "sources.final",
        "Searching your knowledge base",
    ):
        assert leaked not in combined_planner_text
        assert leaked not in combined_synth_text
    assert (
        "Indexes keep keys sorted [1] and caches absorb hot reads."
        in combined_planner_text
    )
    assert (
        "Indexes keep keys sorted [1] and caches absorb hot reads."
        in combined_synth_text
    )


def test_v2_balanced_incremental_progress_and_commit_before_run_finished(
    synthetic_env: _SyntheticEnv,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify progress streams before synthesis finishes and DB commits before RUN_FINISHED."""
    monkeypatch.setattr(settings, "balanced_enabled", True)
    monkeypatch.setattr(settings, "balanced_max_hops", 0)

    release_synthesis = threading.Event()
    saw_retrieval_before_release = False

    def gate_first_delta(idx: int) -> None:
        if idx == 0:
            assert release_synthesis.wait(timeout=5.0), "synthesis gate never released"

    provider = _ControlledLLMProvider(
        plan_fn=lambda _msgs: QueryPlanOutput(queries=["B-tree indexing"]),
        stream_factory=lambda _msgs: _ControlledStream(
            [
                LLMStreamDelta("Gated answer."),
                LLMStreamCompletion(
                    model="controlled-synth",
                    finish_reason="stop",
                    usage=LLMUsage(
                        prompt_tokens=10, completion_tokens=4, total_tokens=14
                    ),
                ),
            ],
            on_next=gate_first_delta,
        ),
    )
    embedder = _ControlledEmbedder()
    _install_overrides(synthetic_env, provider, embedder)

    async def _run() -> None:
        nonlocal saw_retrieval_before_release
        body = json.dumps(
            {
                "messages": [{"role": "user", "content": "Explain indexing"}],
                "forwardedProps": {"effort": "balanced"},
            }
        ).encode("utf-8")
        request_sent = False
        disconnect = asyncio.Event()
        status_code: int | None = None
        seen: list[dict[str, Any]] = []

        async def receive() -> dict[str, Any]:
            nonlocal request_sent
            if not request_sent:
                request_sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            await disconnect.wait()
            return {"type": "http.disconnect"}

        async def send(msg: MutableMapping[str, Any]) -> None:
            nonlocal status_code, saw_retrieval_before_release
            if msg["type"] == "http.response.start":
                status_code = msg["status"]
                return
            if msg["type"] == "http.response.body" and msg.get("body"):
                chunk = msg["body"].decode("utf-8")
                for event in _parse_sse_events(chunk):
                    seen.append(event)
                    if (
                        event["type"] == "TOOL_CALL_RESULT"
                        and not release_synthesis.is_set()
                    ):
                        saw_retrieval_before_release = True
                        release_synthesis.set()
                    if event["type"] == "RUN_FINISHED":
                        # Assistant must ALREADY be committed when RUN_FINISHED is observed.
                        with _SESSION_MAKER() as session:
                            assistants = list(
                                session.scalars(
                                    select(Message).where(
                                        Message.conversation_id
                                        == synthetic_env.conversation_id,
                                        Message.role == MessageRole.ASSISTANT,
                                    )
                                )
                            )
                            assert len(assistants) == 1
                            assert assistants[0].content == "Gated answer."

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": f"/api/v2/conversations/{synthetic_env.conversation_id}/messages/stream",
            "raw_path": f"/api/v2/conversations/{synthetic_env.conversation_id}/messages/stream".encode(),
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
            "server": ("testserver", 80),
        }
        await app(scope, receive, send)
        assert status_code == 200
        assert seen[-1]["type"] == "RUN_FINISHED"

    try:
        asyncio.run(_run())
    finally:
        release_synthesis.set()

    assert saw_retrieval_before_release


def test_v2_balanced_zero_matches_and_partial_degradation(
    synthetic_env: _SyntheticEnv,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "balanced_enabled", True)
    monkeypatch.setattr(settings, "balanced_max_hops", 0)

    # Zero-match search succeeds cleanly with empty citations.
    zero_provider = _ControlledLLMProvider(
        plan_fn=lambda _msgs: QueryPlanOutput(queries=["unrelated topic"]),
        stream_factory=lambda _msgs: _ControlledStream(
            [
                LLMStreamDelta("No relevant documents were found."),
                LLMStreamCompletion(
                    model="controlled-synth",
                    finish_reason="stop",
                    usage=LLMUsage(
                        prompt_tokens=8, completion_tokens=6, total_tokens=14
                    ),
                ),
            ]
        ),
    )
    zero_embedder = _ControlledEmbedder(vector_for_query=lambda _q: _basis_vector(200))
    _install_overrides(synthetic_env, zero_provider, zero_embedder)

    client = TestClient(app)
    res_zero = client.post(
        f"/api/v2/conversations/{synthetic_env.conversation_id}/messages/stream",
        json={
            "messages": [{"role": "user", "content": "Quantum gravity notes?"}],
            "forwardedProps": {"effort": "balanced"},
        },
    )
    assert res_zero.status_code == 200
    events_zero = _parse_sse_events(res_zero.text)
    tool_res_zero = next(e for e in events_zero if e["type"] == "TOOL_CALL_RESULT")
    assert json.loads(tool_res_zero["content"]) == {
        "status": "ok",
        "matches": 0,
        "documents": [],
    }
    citations_zero = next(
        e for e in events_zero if e["type"] == "CUSTOM" and e["name"] == "citations"
    )
    sources_final_zero = next(
        e for e in events_zero if e["type"] == "CUSTOM" and e["name"] == "sources.final"
    )
    assert citations_zero["value"] == {"sources": []}
    assert sources_final_zero["value"] == {"sources": []}
    assert events_zero[-1]["type"] == "RUN_FINISHED"

    # Degraded turn: planner invalid output fallback + partial search failure on 1 of 2 queries.
    def _fail_first_search(query: str) -> list[float]:
        if "index" in query.casefold():
            raise AIProviderTimeoutException("simulated embedding timeout")
        return _basis_vector(1)

    degraded_provider = _ControlledLLMProvider(
        plan_fn=lambda _msgs: QueryPlanOutput(
            queries=["B-tree indexing", "read-through caching"]
        ),
        stream_factory=lambda _msgs: _ControlledStream(
            [
                LLMStreamDelta("Caches reduce database load [1]."),
                LLMStreamCompletion(
                    model="controlled-synth",
                    finish_reason="stop",
                    usage=LLMUsage(
                        prompt_tokens=15, completion_tokens=7, total_tokens=22
                    ),
                ),
            ]
        ),
    )
    _install_overrides(
        synthetic_env,
        degraded_provider,
        _ControlledEmbedder(vector_for_query=_fail_first_search),
    )
    res_deg = client.post(
        f"/api/v2/conversations/{synthetic_env.conversation_id}/messages/stream",
        json={
            "messages": [{"role": "user", "content": "Compare indexing and caching"}],
            "forwardedProps": {"effort": "balanced"},
        },
    )
    assert res_deg.status_code == 200
    events_deg = _parse_sse_events(res_deg.text)
    tool_results_deg = [
        json.loads(e["content"]) for e in events_deg if e["type"] == "TOOL_CALL_RESULT"
    ]
    assert tool_results_deg[0] == {"status": "error", "code": "search_unavailable"}
    assert tool_results_deg[1]["status"] == "ok"
    assert tool_results_deg[1]["matches"] == 1
    assert events_deg[-1]["type"] == "RUN_FINISHED"


def test_v2_balanced_all_searches_failed_and_mid_answer_failure_no_assistant_saved(
    synthetic_env: _SyntheticEnv,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "balanced_enabled", True)
    monkeypatch.setattr(settings, "balanced_max_hops", 0)

    def _always_timeout(_query: str) -> list[float]:
        raise AIProviderTimeoutException("simulated total search outage")

    def _bad_plan(_msgs: list[ChatMessage]) -> QueryPlanOutput:
        raise StructuredOutputException("malformed plan")

    provider = _ControlledLLMProvider(plan_fn=_bad_plan)
    _install_overrides(
        synthetic_env,
        provider,
        _ControlledEmbedder(vector_for_query=_always_timeout),
    )
    client = TestClient(app)
    res_pre = client.post(
        f"/api/v2/conversations/{synthetic_env.conversation_id}/messages/stream",
        json={
            "messages": [{"role": "user", "content": "Explain indexing"}],
            "forwardedProps": {"effort": "balanced"},
        },
    )
    assert res_pre.status_code == 200
    events_pre = _parse_sse_events(res_pre.text)
    types_pre = [e["type"] for e in events_pre]
    assert "TEXT_MESSAGE_START" not in types_pre
    assert "RUN_FINISHED" not in types_pre
    assert types_pre[-1] == "RUN_ERROR"
    assert events_pre[-1]["code"] == "PROVIDER_ERROR"
    # Open retrieving step closed before RUN_ERROR
    assert sum(1 for e in events_pre if e["type"] == "STEP_STARTED") == sum(
        1 for e in events_pre if e["type"] == "STEP_FINISHED"
    )

    # Mid-answer failure closes synthesizing step and TEXT_MESSAGE_END, emits single RUN_ERROR, saves no assistant.
    mid_fail_provider = _ControlledLLMProvider(
        plan_fn=lambda _msgs: QueryPlanOutput(queries=["B-tree indexing"]),
        stream_factory=lambda _msgs: _ControlledStream(
            [
                LLMStreamDelta("Partial answer "),
                AIServiceException("provider dropped mid-stream"),
            ]
        ),
    )
    _install_overrides(synthetic_env, mid_fail_provider, _ControlledEmbedder())
    res_mid = client.post(
        f"/api/v2/conversations/{synthetic_env.conversation_id}/messages/stream",
        json={
            "messages": [{"role": "user", "content": "Explain indexing again"}],
            "forwardedProps": {"effort": "balanced"},
        },
    )
    assert res_mid.status_code == 200
    events_mid = _parse_sse_events(res_mid.text)
    types_mid = [e["type"] for e in events_mid]
    assert types_mid[-3:] == ["STEP_FINISHED", "TEXT_MESSAGE_END", "RUN_ERROR"]
    assert events_mid[-3]["stepName"] == "synthesizing"
    assert events_mid[-1]["code"] == "PROVIDER_ERROR"

    with _SESSION_MAKER() as session:
        assistants = list(
            session.scalars(
                select(Message).where(
                    Message.conversation_id == synthetic_env.conversation_id,
                    Message.role == MessageRole.ASSISTANT,
                )
            )
        )
        assert assistants == []


def test_v2_balanced_casual_bypass_and_fast_omitted_ids_and_flag_off(
    synthetic_env: _SyntheticEnv,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Flag off rejects balanced before persisting any user message.
    monkeypatch.setattr(settings, "balanced_enabled", False)
    provider = _ControlledLLMProvider()
    embedder = _ControlledEmbedder()
    _install_overrides(synthetic_env, provider, embedder)
    client = TestClient(app)

    res_off = client.post(
        f"/api/v2/conversations/{synthetic_env.conversation_id}/messages/stream",
        json={
            "messages": [{"role": "user", "content": "Blocked balanced query"}],
            "forwardedProps": {"effort": "balanced"},
        },
    )
    assert res_off.status_code == 400
    assert res_off.json()["error"]["message"] == "Balanced mode is not enabled yet"
    with _SESSION_MAKER() as session:
        assert (
            list(
                session.scalars(
                    select(Message).where(
                        Message.conversation_id == synthetic_env.conversation_id
                    )
                )
            )
            == []
        )

    # 2. Casual greeting with effort=balanced bypasses graph and emits legacy metadata.
    monkeypatch.setattr(settings, "balanced_enabled", True)
    res_casual = client.post(
        f"/api/v2/conversations/{synthetic_env.conversation_id}/messages/stream",
        json={
            "messages": [{"role": "user", "content": "hi"}],
            "forwardedProps": {"effort": "balanced"},
        },
    )
    assert res_casual.status_code == 200
    events_casual = _parse_sse_events(res_casual.text)
    types_casual = [e["type"] for e in events_casual]
    assert not any(
        t.startswith(("STEP_", "REASONING_", "TOOL_CALL_")) for t in types_casual
    )
    meta_casual = next(
        e for e in events_casual if e["type"] == "CUSTOM" and e["name"] == "metadata"
    )
    assert meta_casual["value"] == {
        "conversationId": str(synthetic_env.conversation_id),
        "sourceCount": 0,
    }
    assert events_casual[-1]["type"] == "RUN_FINISHED"
    assert provider.structured_calls == []

    # 3. Omitted IDs and omitted effort route to Fast with server-generated runId.
    res_fast = client.post(
        f"/api/v2/conversations/{synthetic_env.conversation_id}/messages/stream",
        json={"messages": [{"role": "user", "content": "Explain indexing"}]},
    )
    assert res_fast.status_code == 200
    events_fast = _parse_sse_events(res_fast.text)
    assert events_fast[0]["type"] == "RUN_STARTED"
    assert events_fast[0]["threadId"] == str(synthetic_env.conversation_id)
    assert UUID(events_fast[0]["runId"])
    meta_fast = next(
        e for e in events_fast if e["type"] == "CUSTOM" and e["name"] == "metadata"
    )
    assert meta_fast["value"]["sourceCount"] >= 1
    assert "effort" not in meta_fast["value"]
    assert events_fast[-1]["type"] == "RUN_FINISHED"


def test_controller_disconnect_during_pending_read_suppresses_frames_and_releases() -> (
    None
):
    async def _test() -> None:
        conv_id = uuid4()
        asst_id = uuid4()
        provider_stream = MagicMock()
        lifecycle = ChatStreamLifecycle(balanced=True)
        lifecycle.register_provider_stream(provider_stream)
        release_read = threading.Event()
        read_started = threading.Event()
        closed_flag = False

        def _gen() -> Iterator[ChatStreamEvent]:
            yield ChatStreamEvent(
                ChatStreamEventType.METADATA,
                ChatStreamMetadata(conversation_id=conv_id, source_count=None),
            )
            yield ChatStreamEvent(
                ChatStreamEventType.STEP_STARTED,
                ChatStreamStep("planning"),
            )
            read_started.set()
            release_read.wait(timeout=2.0)
            yield ChatStreamEvent(
                ChatStreamEventType.REASONING_START,
                ChatStreamReasoningLifecycle("span-1"),
            )
            yield ChatStreamEvent(
                ChatStreamEventType.REASONING_MESSAGE_START,
                ChatStreamReasoningLifecycle("rmsg-1"),
            )
            yield ChatStreamEvent(
                ChatStreamEventType.REASONING_MESSAGE_CONTENT,
                ChatStreamReasoningDelta("rmsg-1", "Should not emit"),
            )

        class _ClosableStream(ChatEventStream):
            def close(self) -> None:
                nonlocal closed_flag
                closed_flag = True
                release_read.set()
                super().close()

        chat_stream = _ClosableStream(events=_gen(), lifecycle=lifecycle)
        prepared = MagicMock()
        prepared.conversation_id = conv_id
        prepared.assistant_message_id = asst_id
        prepared.uses_graph = True

        service = MagicMock(spec=ChatService)
        service.prepare_turn.return_value = prepared
        service.stream_prepared_turn.return_value = chat_stream

        controller = ChatController(chat_service=service)
        disconnected = False

        async def _is_disconnected() -> bool:
            return disconnected

        request = AsyncMock()
        request.is_disconnected.side_effect = _is_disconnected

        response = await controller.stream_ag_ui_message(
            user_id=uuid4(),
            conversation_id=conv_id,
            content="Test disconnect",
            request=request,
        )

        emitted: list[dict[str, Any]] = []
        iterator = response.body_iterator.__aiter__()
        # Consume RUN_STARTED, metadata, STEP_STARTED
        for _ in range(3):
            frame = await iterator.__anext__()
            assert isinstance(frame, bytes)
            emitted.append(_parse_sse_events(frame.decode("utf-8"))[0])

        # Wait until the next pending read is blocked in worker thread, then disconnect.
        async def _pull_next() -> Any:
            return await iterator.__anext__()

        next_task = asyncio.create_task(_pull_next())
        while not read_started.is_set():
            await asyncio.sleep(0.01)
        disconnected = True
        release_read.set()

        with pytest.raises(StopAsyncIteration):
            await next_task

        assert [e["type"] for e in emitted] == [
            "RUN_STARTED",
            "CUSTOM",
            "STEP_STARTED",
        ]
        assert closed_flag is True
        provider_stream.close.assert_called_once()
        assert (
            lifecycle.snapshot.cancel_reason == ChatStreamCancelReason.CLIENT_DISCONNECT
        )

    asyncio.run(_test())


def test_controller_balanced_failure_after_open_tool_args_and_pending_result() -> None:
    async def _test() -> None:
        conv_id = uuid4()
        asst_id = uuid4()
        lifecycle = ChatStreamLifecycle(balanced=True)

        def _gen() -> Iterator[ChatStreamEvent]:
            yield ChatStreamEvent(
                ChatStreamEventType.METADATA,
                ChatStreamMetadata(conversation_id=conv_id, source_count=None),
            )
            yield ChatStreamEvent(
                ChatStreamEventType.STEP_STARTED,
                ChatStreamStep("retrieving"),
            )
            yield ChatStreamEvent(
                ChatStreamEventType.TOOL_CALL_START,
                ChatStreamToolCallStart("tc-1", "search_sources"),
            )
            yield ChatStreamEvent(
                ChatStreamEventType.TOOL_CALL_END,
                ChatStreamToolCallEnd("tc-1"),
            )
            yield ChatStreamEvent(
                ChatStreamEventType.TOOL_CALL_START,
                ChatStreamToolCallStart("tc-2", "search_sources"),
            )
            yield ChatStreamEvent(
                ChatStreamEventType.TOOL_CALL_ARGS,
                ChatStreamToolCallArgs("tc-2", '{"query":"half'),
            )
            raise AIServiceException("stream interrupted mid-tool")

        chat_stream = ChatEventStream(events=_gen(), lifecycle=lifecycle)
        prepared = MagicMock()
        prepared.conversation_id = conv_id
        prepared.assistant_message_id = asst_id
        prepared.uses_graph = True

        service = MagicMock(spec=ChatService)
        service.prepare_turn.return_value = prepared
        service.stream_prepared_turn.return_value = chat_stream

        controller = ChatController(chat_service=service)
        request = AsyncMock()
        request.is_disconnected.return_value = False

        response = await controller.stream_ag_ui_message(
            user_id=uuid4(),
            conversation_id=conv_id,
            content="Test tool cleanup",
            request=request,
        )

        emitted: list[dict[str, Any]] = []
        async for frame in response.body_iterator:
            assert isinstance(frame, bytes)
            emitted.extend(_parse_sse_events(frame.decode("utf-8")))

        # Cleanup closes tc-2 args, settles tc-1 and tc-2 with fresh IDs, closes step, emits RUN_ERROR.
        tail = emitted[-5:]
        assert [e["type"] for e in tail] == [
            "TOOL_CALL_END",
            "TOOL_CALL_RESULT",
            "TOOL_CALL_RESULT",
            "STEP_FINISHED",
            "RUN_ERROR",
        ]
        assert tail[0]["toolCallId"] == "tc-2"
        assert tail[1]["toolCallId"] == "tc-1"
        assert tail[2]["toolCallId"] == "tc-2"
        assert tail[1]["role"] == "tool"
        assert tail[2]["role"] == "tool"
        assert tail[1]["messageId"] != tail[2]["messageId"]
        assert tail[3]["stepName"] == "retrieving"
        assert tail[4]["code"] == "PROVIDER_ERROR"

    asyncio.run(_test())


def test_v2_balanced_one_hop_refinement_success_and_merged_sources(
    synthetic_env: _SyntheticEnv,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise full one-hop refinement through the real v2 endpoint and pgvector."""
    monkeypatch.setattr(settings, "balanced_enabled", True)
    monkeypatch.setattr(settings, "balanced_max_hops", 1)
    monkeypatch.setattr(settings, "balanced_min_sufficient_chunks", 2)
    monkeypatch.setattr(settings, "balanced_min_top_similarity", 0.62)
    monkeypatch.setattr(settings, "conversation_title_enabled", True)

    provider = _ControlledLLMProvider(
        plan_fn=lambda _msgs: QueryPlanOutput(queries=["B-tree indexing"]),
        refine_fn=lambda _msgs: RefinementOutput(query="read-through cache"),
        stream_factory=lambda _msgs: _ControlledStream(
            [
                LLMStreamDelta("Indexes sort keys [1] and caches reduce load [2]."),
                LLMStreamCompletion(
                    model="controlled-synth",
                    finish_reason="stop",
                    usage=LLMUsage(
                        prompt_tokens=50, completion_tokens=15, total_tokens=65
                    ),
                ),
            ]
        ),
    )
    embedder = _ControlledEmbedder()
    title_gen = MagicMock(spec=ConversationTitleGenerator)
    title_gen.max_length = 60
    title_gen.generate.return_value = "Refined Architecture Overview"
    _install_overrides(synthetic_env, provider, embedder, title_generator=title_gen)

    client = TestClient(app)
    res = client.post(
        f"/api/v2/conversations/{synthetic_env.conversation_id}/messages/stream",
        json={
            "protocolVersion": "1.0",
            "threadId": str(synthetic_env.conversation_id),
            "runId": "phase-g-run-1",
            "messages": [
                {
                    "id": "u-msg-g1",
                    "role": "user",
                    "content": "Explain indexing and caching together.",
                }
            ],
            "forwardedProps": {"effort": "balanced", "model": "controlled-synth"},
        },
    )
    assert res.status_code == 200
    events = _parse_sse_events(res.text)
    types = [e["type"] for e in events]

    # Exact step order: planning -> retrieving -> refining -> retrieving -> synthesizing
    step_events = [
        (e["type"], e["stepName"])
        for e in events
        if e["type"] in ("STEP_STARTED", "STEP_FINISHED")
    ]
    assert step_events == [
        ("STEP_STARTED", "planning"),
        ("STEP_FINISHED", "planning"),
        ("STEP_STARTED", "retrieving"),
        ("STEP_FINISHED", "retrieving"),
        ("STEP_STARTED", "refining"),
        ("STEP_FINISHED", "refining"),
        ("STEP_STARTED", "retrieving"),
        ("STEP_FINISHED", "retrieving"),
        ("STEP_STARTED", "synthesizing"),
        ("STEP_FINISHED", "synthesizing"),
    ]

    # Exactly 1 citation batch before text, 1 title after citations, 3 workflow calls.
    citations_events = [
        e for e in events if e["type"] == "CUSTOM" and e["name"] == "citations"
    ]
    assert len(citations_events) == 1
    idx_citations = events.index(citations_events[0])
    idx_title = next(
        i
        for i, e in enumerate(events)
        if e["type"] == "CUSTOM" and e["name"] == "conversation.title"
    )
    idx_text_start = types.index("TEXT_MESSAGE_START")
    idx_sources_final = next(
        i
        for i, e in enumerate(events)
        if e["type"] == "CUSTOM" and e["name"] == "sources.final"
    )
    assert idx_citations < idx_text_start
    assert idx_citations < idx_title < idx_sources_final
    assert events[-1]["type"] == "RUN_FINISHED"
    assert events[-1]["usage"] == [
        {"inputTokens": 50, "outputTokens": 15, "totalTokens": 65}
    ]
    assert provider.structured_schemas == [QueryPlanOutput, RefinementOutput]
    assert len(provider.stream_calls) == 1
    assert len(embedder.calls) == 2

    tool_results = [
        json.loads(e["content"]) for e in events if e["type"] == "TOOL_CALL_RESULT"
    ]
    assert len(tool_results) == 2
    assert all(r["status"] == "ok" and r["matches"] == 1 for r in tool_results)

    with _SESSION_MAKER() as session:
        assistants = list(
            session.scalars(
                select(Message).where(
                    Message.conversation_id == synthetic_env.conversation_id,
                    Message.role == MessageRole.ASSISTANT,
                )
            )
        )
        assert len(assistants) == 1
        persisted_sources = list(
            session.scalars(
                select(MessageSource)
                .where(MessageSource.message_id == assistants[0].id)
                .order_by(MessageSource.source_order.asc())
            )
        )
        wire_sources = events[idx_sources_final]["value"]["sources"]
        assert len(persisted_sources) == 2
        assert len(wire_sources) == 2
        assert {s.document_id for s in persisted_sources} == {
            synthetic_env.doc1_id,
            synthetic_env.doc2_id,
        }


def test_v2_balanced_one_hop_failed_second_search_preserves_initial_sources(
    synthetic_env: _SyntheticEnv,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A transient hop-1 search failure keeps pass-0 hits and finishes cleanly."""
    monkeypatch.setattr(settings, "balanced_enabled", True)
    monkeypatch.setattr(settings, "balanced_max_hops", 1)
    monkeypatch.setattr(settings, "balanced_min_sufficient_chunks", 2)
    monkeypatch.setattr(settings, "balanced_min_top_similarity", 0.62)

    def _fail_cache_search(query: str) -> list[float]:
        if "cache" in query.casefold():
            raise AIProviderTimeoutException("simulated hop-1 timeout")
        return _basis_vector(0)

    provider = _ControlledLLMProvider(
        plan_fn=lambda _msgs: QueryPlanOutput(queries=["B-tree indexing"]),
        refine_fn=lambda _msgs: RefinementOutput(query="cache lookups"),
        stream_factory=lambda _msgs: _ControlledStream(
            [
                LLMStreamDelta("Indexes keep keys sorted [1]."),
                LLMStreamCompletion(
                    model="controlled-synth",
                    finish_reason="stop",
                    usage=LLMUsage(
                        prompt_tokens=20, completion_tokens=8, total_tokens=28
                    ),
                ),
            ]
        ),
    )
    _install_overrides(
        synthetic_env,
        provider,
        _ControlledEmbedder(vector_for_query=_fail_cache_search),
    )

    client = TestClient(app)
    res = client.post(
        f"/api/v2/conversations/{synthetic_env.conversation_id}/messages/stream",
        json={
            "messages": [{"role": "user", "content": "Explain indexing and caching"}],
            "forwardedProps": {"effort": "balanced"},
        },
    )
    assert res.status_code == 200
    events = _parse_sse_events(res.text)
    assert events[-1]["type"] == "RUN_FINISHED"
    tool_results = [
        json.loads(e["content"]) for e in events if e["type"] == "TOOL_CALL_RESULT"
    ]
    assert tool_results[0]["status"] == "ok"
    assert tool_results[0]["matches"] == 1
    assert tool_results[1] == {"status": "error", "code": "search_unavailable"}

    sources_final = next(
        e for e in events if e["type"] == "CUSTOM" and e["name"] == "sources.final"
    )
    assert len(sources_final["value"]["sources"]) == 1
    assert sources_final["value"]["sources"][0]["documentId"] == str(
        synthetic_env.doc1_id
    )


@pytest.mark.parametrize("stage", ["before_end", "after_end"])
def test_controller_timeout_before_and_after_tool_call_end(
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
) -> None:
    """Idle timeout mid-tool emits one sanitized error result and single RUN_ERROR."""
    monkeypatch.setattr(settings, "chat_stream_idle_timeout_seconds", 0.05)
    monkeypatch.setattr(settings, "chat_stream_first_token_timeout_seconds", 5)
    monkeypatch.setattr(settings, "chat_stream_total_timeout_seconds", 5)

    async def _test() -> None:
        conv_id = uuid4()
        asst_id = uuid4()
        lifecycle = ChatStreamLifecycle(balanced=True)
        released = threading.Event()
        provider_stream = MagicMock()
        provider_stream.close.side_effect = released.set
        lifecycle.register_provider_stream(provider_stream)

        def _gen() -> Iterator[ChatStreamEvent]:
            yield ChatStreamEvent(
                ChatStreamEventType.METADATA,
                ChatStreamMetadata(conversation_id=conv_id, source_count=None),
            )
            yield ChatStreamEvent(
                ChatStreamEventType.STEP_STARTED,
                ChatStreamStep("retrieving"),
            )
            yield ChatStreamEvent(
                ChatStreamEventType.TOOL_CALL_START,
                ChatStreamToolCallStart("tc-1", "search_sources"),
            )
            yield ChatStreamEvent(
                ChatStreamEventType.TOOL_CALL_ARGS,
                ChatStreamToolCallArgs("tc-1", '{"query":"partial'),
            )
            if stage == "after_end":
                yield ChatStreamEvent(
                    ChatStreamEventType.TOOL_CALL_END,
                    ChatStreamToolCallEnd("tc-1"),
                )
            assert released.wait(timeout=1.5)
            yield ChatStreamEvent(
                ChatStreamEventType.STEP_FINISHED,
                ChatStreamStep("retrieving"),
            )

        chat_stream = ChatEventStream(events=_gen(), lifecycle=lifecycle)
        prepared = MagicMock()
        prepared.conversation_id = conv_id
        prepared.assistant_message_id = asst_id
        prepared.uses_graph = True

        service = MagicMock(spec=ChatService)
        service.prepare_turn.return_value = prepared
        service.stream_prepared_turn.return_value = chat_stream

        controller = ChatController(chat_service=service)
        request = AsyncMock()
        request.is_disconnected.return_value = False

        response = await controller.stream_ag_ui_message(
            user_id=uuid4(),
            conversation_id=conv_id,
            content="Timeout test",
            request=request,
        )

        emitted: list[dict[str, Any]] = []
        async for frame in response.body_iterator:
            assert isinstance(frame, bytes)
            emitted.extend(_parse_sse_events(frame.decode("utf-8")))

        if stage == "before_end":
            assert [e["type"] for e in emitted[-4:]] == [
                "TOOL_CALL_END",
                "TOOL_CALL_RESULT",
                "STEP_FINISHED",
                "RUN_ERROR",
            ]
            result_event = emitted[-3]
        else:
            assert [e["type"] for e in emitted[-3:]] == [
                "TOOL_CALL_RESULT",
                "STEP_FINISHED",
                "RUN_ERROR",
            ]
            result_event = emitted[-3]
            assert sum(1 for e in emitted if e["type"] == "TOOL_CALL_END") == 1

        assert result_event["toolCallId"] == "tc-1"
        assert result_event["role"] == "tool"
        assert json.loads(result_event["content"]) == {
            "status": "error",
            "code": "search_unavailable",
        }
        assert emitted[-2]["stepName"] == "retrieving"
        assert emitted[-1]["code"] == "IDLE_TIMEOUT"
        assert sum(1 for e in emitted if e["type"] == "RUN_ERROR") == 1
        assert lifecycle.snapshot.cancel_reason == ChatStreamCancelReason.IDLE_TIMEOUT
        provider_stream.close.assert_called_once()

    asyncio.run(_test())


def test_controller_total_timeout_stops_continuous_progress_and_closes_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Continuous progress events cannot extend the absolute generation deadline."""
    monkeypatch.setattr(settings, "chat_stream_total_timeout_seconds", 0.12)
    monkeypatch.setattr(settings, "chat_stream_idle_timeout_seconds", 5)
    monkeypatch.setattr(settings, "chat_stream_first_token_timeout_seconds", 5)

    async def _test() -> None:
        from app.modules.chat.events import ChatStreamToken

        conv_id = uuid4()
        asst_id = uuid4()
        lifecycle = ChatStreamLifecycle(balanced=True)
        closed = threading.Event()
        provider_stream = MagicMock()
        provider_stream.close.side_effect = closed.set
        lifecycle.register_provider_stream(provider_stream)

        def _gen() -> Iterator[ChatStreamEvent]:
            yield ChatStreamEvent(
                ChatStreamEventType.METADATA,
                ChatStreamMetadata(conversation_id=conv_id, source_count=None),
            )
            yield ChatStreamEvent(
                ChatStreamEventType.STEP_STARTED,
                ChatStreamStep("synthesizing"),
            )
            while not closed.wait(timeout=0.03):
                yield ChatStreamEvent(
                    ChatStreamEventType.TOKEN,
                    ChatStreamToken("keep-streaming "),
                )

        chat_stream = ChatEventStream(events=_gen(), lifecycle=lifecycle)
        prepared = MagicMock()
        prepared.conversation_id = conv_id
        prepared.assistant_message_id = asst_id
        prepared.uses_graph = True

        service = MagicMock(spec=ChatService)
        service.prepare_turn.return_value = prepared
        service.stream_prepared_turn.return_value = chat_stream

        controller = ChatController(chat_service=service)
        request = AsyncMock()
        request.is_disconnected.return_value = False

        response = await controller.stream_ag_ui_message(
            user_id=uuid4(),
            conversation_id=conv_id,
            content="Long generation test",
            request=request,
        )

        emitted: list[dict[str, Any]] = []
        async for frame in response.body_iterator:
            assert isinstance(frame, bytes)
            emitted.extend(_parse_sse_events(frame.decode("utf-8")))

        assert [e["type"] for e in emitted[-3:]] == [
            "STEP_FINISHED",
            "TEXT_MESSAGE_END",
            "RUN_ERROR",
        ]
        assert emitted[-1]["code"] == "TOTAL_TIMEOUT"
        assert sum(1 for e in emitted if e["type"] == "RUN_ERROR") == 1
        assert lifecycle.snapshot.cancel_reason == ChatStreamCancelReason.TOTAL_TIMEOUT
        provider_stream.close.assert_called_once()

    asyncio.run(_test())


@pytest.mark.parametrize("disconnected", [False, True])
def test_controller_finalization_timeout_emits_error_and_disconnect_suppresses(
    monkeypatch: pytest.MonkeyPatch,
    disconnected: bool,
) -> None:
    """FINALIZATION_TIMEOUT closes text and suppresses frames when disconnected."""
    monkeypatch.setattr(settings, "balanced_finalization_timeout_seconds", 0.05)

    async def _test() -> None:
        from app.modules.chat.events import ChatStreamCitations, ChatStreamToken

        conv_id = uuid4()
        asst_id = uuid4()
        lifecycle = ChatStreamLifecycle(balanced=True)
        release = threading.Event()
        is_disc = False

        def _gen() -> Iterator[ChatStreamEvent]:
            nonlocal is_disc
            yield ChatStreamEvent(
                ChatStreamEventType.METADATA,
                ChatStreamMetadata(conversation_id=conv_id, source_count=None),
            )
            yield ChatStreamEvent(
                ChatStreamEventType.CITATIONS,
                ChatStreamCitations(None),
            )
            yield ChatStreamEvent(
                ChatStreamEventType.STEP_STARTED,
                ChatStreamStep("synthesizing"),
            )
            yield ChatStreamEvent(
                ChatStreamEventType.TOKEN,
                ChatStreamToken("Answer text"),
            )
            yield ChatStreamEvent(
                ChatStreamEventType.STEP_FINISHED,
                ChatStreamStep("synthesizing"),
            )
            assert lifecycle.accept_provider_completion()
            if disconnected:
                is_disc = True
            release.wait(timeout=1.0)

        chat_stream = ChatEventStream(events=_gen(), lifecycle=lifecycle)
        prepared = MagicMock()
        prepared.conversation_id = conv_id
        prepared.assistant_message_id = asst_id
        prepared.uses_graph = True

        service = MagicMock(spec=ChatService)
        service.prepare_turn.return_value = prepared
        service.stream_prepared_turn.return_value = chat_stream

        controller = ChatController(chat_service=service)
        request = AsyncMock()
        request.is_disconnected.side_effect = lambda: is_disc

        response = await controller.stream_ag_ui_message(
            user_id=uuid4(),
            conversation_id=conv_id,
            content="Finalization timeout test",
            request=request,
        )

        emitted: list[dict[str, Any]] = []
        try:
            async for frame in response.body_iterator:
                assert isinstance(frame, bytes)
                emitted.extend(_parse_sse_events(frame.decode("utf-8")))
        finally:
            release.set()

        types = [e["type"] for e in emitted]
        assert "RUN_FINISHED" not in types
        assert not any(
            e["type"] == "CUSTOM" and e["name"] == "sources.final" for e in emitted
        )
        if disconnected:
            assert "RUN_ERROR" not in types
        else:
            assert types[-2:] == ["TEXT_MESSAGE_END", "RUN_ERROR"]
            assert emitted[-1]["code"] == "FINALIZATION_TIMEOUT"

    asyncio.run(_test())


def test_v2_balanced_releases_db_connections_across_all_external_calls(
    synthetic_env: _SyntheticEnv,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No pooled DB connection is checked out during LLM or embedding calls."""
    from sqlalchemy.pool import QueuePool

    from app.db import async_pool

    monkeypatch.setattr(settings, "balanced_enabled", True)
    monkeypatch.setattr(settings, "balanced_max_hops", 1)
    monkeypatch.setattr(settings, "balanced_min_sufficient_chunks", 2)
    monkeypatch.setattr(settings, "balanced_min_top_similarity", 0.62)

    observed: list[tuple[str, int, int]] = []

    def _record_checkedout(stage: str) -> None:
        sync_pool = engine.pool
        async_eng_pool = async_pool.async_engine.pool
        assert isinstance(sync_pool, QueuePool)
        assert isinstance(async_eng_pool, QueuePool)
        observed.append((stage, sync_pool.checkedout(), async_eng_pool.checkedout()))

    def _plan(_msgs: list[ChatMessage]) -> QueryPlanOutput:
        _record_checkedout("plan")
        return QueryPlanOutput(queries=["B-tree indexing"])

    def _refine(_msgs: list[ChatMessage]) -> RefinementOutput:
        _record_checkedout("refine")
        return RefinementOutput(query="cache lookups")

    def _embed(query: str) -> list[float]:
        _record_checkedout("embed")
        return _basis_vector(1 if "cache" in query.casefold() else 0)

    def _stream(_msgs: list[ChatMessage]) -> _ControlledStream:
        _record_checkedout("synthesize")
        return _ControlledStream(
            [
                LLMStreamDelta("Indexing [1] and caching [2]."),
                LLMStreamCompletion(
                    model="controlled-synth",
                    finish_reason="stop",
                    usage=LLMUsage(
                        prompt_tokens=20, completion_tokens=8, total_tokens=28
                    ),
                ),
            ]
        )

    provider = _ControlledLLMProvider(
        plan_fn=_plan, refine_fn=_refine, stream_factory=_stream
    )
    _install_overrides(
        synthetic_env,
        provider,
        _ControlledEmbedder(vector_for_query=_embed),
    )

    client = TestClient(app)
    res = client.post(
        f"/api/v2/conversations/{synthetic_env.conversation_id}/messages/stream",
        json={
            "messages": [{"role": "user", "content": "Explain indexing and caching"}],
            "forwardedProps": {"effort": "balanced"},
        },
    )
    assert res.status_code == 200
    events = _parse_sse_events(res.text)
    assert events[-1]["type"] == "RUN_FINISHED"
    assert [stage for stage, _, _ in observed] == [
        "plan",
        "embed",
        "refine",
        "embed",
        "synthesize",
    ]
    assert all(sync_n == 0 and async_n == 0 for _, sync_n, async_n in observed)
