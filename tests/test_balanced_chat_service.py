"""Tests for Balanced LangGraph integration inside ChatService."""

from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest

from app.core.ai.context.models import AssembledContext
from app.core.ai.llm.models import LLMStreamCompletion, LLMStreamDelta, LLMUsage
from app.core.ai.routing.router import QueryRouter
from app.core.ai.workflow.models import ChatEffort, QueryPlanOutput
from app.core.config import settings
from app.core.exceptions import AIServiceException, ValidationException
from app.db.models import Message
from app.db.models.enums import MessageRole
from app.modules.chat.events import (
    ChatStreamComplete,
    ChatStreamMetadata,
    ChatStreamStep,
)
from app.modules.chat.events import (
    ChatStreamEventType as EventType,
)
from app.modules.chat.mapper import to_sse_event
from app.modules.chat.service import ChatService
from app.modules.chat.streaming import ChatStreamState

COMPLETION = LLMStreamCompletion("answer", "stop", LLMUsage(10, 3, 13))


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch):
    """Build a ChatService wired with mocked provider, retrieval, and persistence."""

    monkeypatch.setattr(settings, "balanced_enabled", True)
    monkeypatch.setattr(settings, "balanced_max_hops", 0)

    messages = MagicMock()
    messages.list_recent_by_conversation.return_value = [
        Message(role=MessageRole.USER, content="First question"),
        Message(role=MessageRole.ASSISTANT, content="First answer"),
    ]

    provider = MagicMock()
    provider.generate_structured.return_value = QueryPlanOutput(queries=["one"])
    provider.stream.return_value.__next__.side_effect = [
        LLMStreamDelta("Answer"),
        COMPLETION,
    ]

    chat = ChatService(
        db=MagicMock(),
        conversation_repository=MagicMock(),
        message_repository=messages,
        retrieval_service=MagicMock(),
        context_assembler=MagicMock(),
        prompt_builder=MagicMock(),
        conversational_prompt_builder=MagicMock(),
        query_router=QueryRouter(),
        llm_provider=provider,
        workflow_retriever=MagicMock(return_value=[]),
        history_message_limit=20,
        retrieval_limit=5,
        similarity_threshold=None,
        stream_max_buffered_characters=256,
    )
    monkeypatch.setattr(chat, "_persist_user_message", MagicMock(return_value=uuid4()))
    monkeypatch.setattr(
        chat, "_finalize_assistant_turn", MagicMock(return_value=Message(sources=[]))
    )

    return chat


def prepare(service: ChatService, content: str = "Explain database indexing"):
    """Prepare a Balanced chat turn with generated IDs."""

    return service.prepare_turn(
        user_id=uuid4(),
        conversation_id=uuid4(),
        content=content,
        effort=ChatEffort.BALANCED,
    )


def test_disabled_effort_rejected_before_persistence(service, monkeypatch):
    """Reject Balanced turns before persisting the user message when disabled."""

    monkeypatch.setattr(settings, "balanced_enabled", False)

    with pytest.raises(ValidationException, match="Balanced mode"):
        prepare(service)

    service._persist_user_message.assert_not_called()


def test_balanced_casual_bypasses_graph(service):
    """Keep casual Balanced turns on the direct conversational path."""

    turn = prepare(service, "Hello")

    assert not turn.uses_graph

    service._llm_provider.stream.return_value.__iter__.return_value = iter(
        [LLMStreamDelta("Hello"), COMPLETION]
    )

    events = list(service.stream_prepared_turn(prepared=turn))

    assert events[0].payload == ChatStreamMetadata(turn.conversation_id, 0)
    assert events[-1].type == EventType.COMPLETE
    service._llm_provider.generate_structured.assert_not_called()
    service._workflow_retriever.assert_not_called()


def test_balanced_turn_defers_retrieval_and_finishes_after_exhaustion(service):
    """Defer retrieval during prep and persist only after graph exhaustion."""

    turn = prepare(service)

    assert turn.uses_graph and turn.prompt == [] and turn.context is None
    assert [m.content for m in turn.history] == ["First question", "First answer"]
    service._db.rollback.assert_called_once()
    service._retrieval_service.retrieve.assert_not_called()
    service._workflow_retriever.assert_not_called()

    stream = service.stream_prepared_turn(prepared=turn)
    metadata = next(stream)

    assert metadata.payload == ChatStreamMetadata(turn.conversation_id, None)

    with pytest.raises(ValueError, match="source count"):
        to_sse_event(metadata)

    events = []

    for event in stream:
        events.append(event)

        if event.type == EventType.STEP_FINISHED and event.payload == ChatStreamStep(
            "synthesizing"
        ):
            assert stream.snapshot.state == ChatStreamState.STREAMING
            service._finalize_assistant_turn.assert_not_called()

    kinds = [e.type for e in events]

    assert kinds.index(EventType.REASONING_END) < kinds.index(EventType.TOOL_CALL_START)
    assert kinds.index(EventType.TOOL_CALL_RESULT) < kinds.index(EventType.CITATIONS)
    assert kinds[-3:] == [EventType.TOKEN, EventType.STEP_FINISHED, EventType.COMPLETE]

    result = events[-1].payload

    assert isinstance(result, ChatStreamComplete)
    assert result.usage == COMPLETION.usage
    service._finalize_assistant_turn.assert_called_once()

    saved = service._finalize_assistant_turn.call_args.kwargs

    assert saved["assistant_content"] == "Answer"
    assert saved["context"] is result.context
    assert saved["message_id"] == turn.assistant_message_id


@pytest.mark.parametrize(
    "failure",
    [
        "missing_step",
        "duplicate",
        "after_marker",
        "empty",
        "bad_finish",
        "missing_marker",
    ],
)
def test_invalid_graph_never_saves_an_answer(service, failure):
    """Ensure malformed or incomplete graph streams never persist an answer."""

    def graph(*args):
        """Yield a graph event sequence triggering the requested failure mode."""

        def part(kind, **data):
            """Wrap custom event fields in a LangGraph custom envelope."""

            return {"type": "custom", "data": {"kind": kind, **data}}

        yield part("citations", context=AssembledContext("query", "", []))
        yield part("answer_delta", delta=" " if failure == "empty" else "answer")

        if failure != "missing_step":
            yield part("step_finished", step_name="synthesizing")

        if failure == "missing_marker":
            return

        completion = (
            LLMStreamCompletion("model", "error", None)
            if failure == "bad_finish"
            else COMPLETION
        )

        yield part("completion", completion=completion)

        if failure == "duplicate":
            yield part("completion", completion=completion)

        if failure == "after_marker":
            raise AIServiceException("Graph failed after synthesis")

    with (
        patch("app.modules.chat.balanced.run_balanced_graph", graph),
        pytest.raises(AIServiceException),
    ):
        list(service.stream_prepared_turn(prepared=prepare(service)))

    service._finalize_assistant_turn.assert_not_called()


@pytest.mark.parametrize("stage", ["planning", "retrieval", "synthesis"])
def test_cancellation_stops_new_work_and_persistence(service, stage):
    """Verify cancelling at any Balanced stage halts downstream work and saving."""

    stream = service.stream_prepared_turn(prepared=prepare(service))
    provider = service._llm_provider

    def cancel(*args, **kwargs):
        """Cancel the stream after planning finishes."""

        stream.lifecycle.request_cancel()

        return QueryPlanOutput(queries=["one"])

    if stage == "planning":
        provider.generate_structured.side_effect = cancel

    elif stage == "retrieval":

        def cancel_search(**kwargs):
            """Cancel the stream during detached retrieval."""

            stream.lifecycle.request_cancel()

            return []

        service._workflow_retriever.side_effect = cancel_search

    else:

        def cancel_answer():
            """Cancel the stream as synthesis yields output."""

            stream.lifecycle.request_cancel()

            return LLMStreamDelta("late output")

        provider.stream.return_value.__next__.side_effect = cancel_answer

    assert not any(event.type == EventType.TOKEN for event in stream)

    if stage == "planning":
        service._workflow_retriever.assert_not_called()

    if stage != "synthesis":
        provider.stream.assert_not_called()
    else:
        provider.stream.return_value.close.assert_called_once()

    service._finalize_assistant_turn.assert_not_called()


def test_title_wait_cannot_restart_expired_budget(service, monkeypatch):
    """Verify title waiting honors the shared finalization budget."""

    from concurrent.futures import Future
    from time import monotonic

    from app.core.exceptions import FinalizationTimeout
    from app.db.bounded_finalization import FinalizationBudget

    future = Future()
    budget = FinalizationBudget(monotonic() + 0.1)
    monkeypatch.setattr(service, "_title_generator", MagicMock(max_length=40))

    with patch("app.modules.chat.service.run_finalization") as save:
        with pytest.raises(FinalizationTimeout):
            list(
                service._title_events(
                    prepare(service), (future, monotonic() + 10), budget
                )
            )

        save.assert_not_called()


def test_balanced_output_limit_stops_before_persistence(service):
    """Verify output-limit breaches abort Balanced turns without persisting."""

    service._llm_provider.stream.return_value.__next__.side_effect = [
        LLMStreamDelta("x" * 257),
        COMPLETION,
    ]
    stream = service.stream_prepared_turn(prepared=prepare(service))

    with pytest.raises(AIServiceException) as error:
        list(stream)

    assert error.value.code == "OUTPUT_LIMIT"
    service._finalize_assistant_turn.assert_not_called()


def test_first_token_timing_excludes_planning_and_search_events(service, monkeypatch):
    """Verify TTFT logging fires only when the first answer token arrives."""

    log = MagicMock()
    monkeypatch.setattr(service, "_log_first_token", log)
    stream = service.stream_prepared_turn(prepared=prepare(service))

    for event in stream:
        if event.type == EventType.TOKEN:
            log.assert_called_once()
            break

        log.assert_not_called()
    else:
        pytest.fail("Expected an answer token")

    stream.close()
    service._finalize_assistant_turn.assert_not_called()


def test_idle_deadline_expires_as_graph_closes(service, monkeypatch):
    """Verify an expired idle deadline prevents persistence after synthesis closes."""

    from app.modules.chat import streaming
    from app.modules.chat.streaming import ChatStreamCancelReason

    stream = service.stream_prepared_turn(prepared=prepare(service))

    for event in stream:
        if event.type == EventType.STEP_FINISHED and event.payload == ChatStreamStep(
            "synthesizing"
        ):
            break

    watchdog = stream.snapshot.watchdog

    assert watchdog is not None

    monkeypatch.setattr(streaming, "monotonic", lambda: watchdog.deadline)

    assert list(stream) == []
    assert stream.snapshot.cancel_reason == ChatStreamCancelReason.IDLE_TIMEOUT
    service._finalize_assistant_turn.assert_not_called()


@pytest.mark.parametrize("stage", ["embedding", "retrieval_sql", "refinement"])
def test_cancellation_during_embedding_retrieval_and_refiner(
    service, monkeypatch, stage
):
    """Verify disconnect/cancel mid-embedding, mid-SQL, or mid-refiner halts I/O."""

    from app.core.ai.embeddings.base import EmbeddingGenerator
    from app.core.ai.retrieval.models import ChunkProvenance, RetrievedChunkDTO
    from app.core.ai.workflow.models import RefinementOutput
    from app.modules.retrieval import detached

    monkeypatch.setattr(settings, "balanced_max_hops", 1)
    monkeypatch.setattr(settings, "balanced_min_sufficient_chunks", 3)
    monkeypatch.setattr(settings, "balanced_min_top_similarity", 0.62)

    stream = service.stream_prepared_turn(prepared=prepare(service))
    embedder = MagicMock(spec=EmbeddingGenerator)
    search_similar = MagicMock(return_value=[])
    monkeypatch.setattr(
        detached.DocumentChunkRepository, "search_similar", search_similar
    )

    refinement_retriever: MagicMock | None = None
    if stage == "embedding":

        def cancel_embed(query: str, *, timeout_seconds: float | None = None):
            stream.lifecycle.request_cancel()
            return [0.1] * 4

        embedder.embed_query.side_effect = cancel_embed
        service._workflow_retriever = detached.build_retriever(embedder)
    elif stage == "retrieval_sql":
        embedder.embed_query.return_value = [0.1] * 4

        def cancel_sql(**kwargs):
            stream.lifecycle.request_cancel()
            return []

        search_similar.side_effect = cancel_sql

        def run_read_inline(callback, **kwargs):
            return callback(MagicMock())

        monkeypatch.setattr(detached, "run_bounded_read", run_read_inline)
        service._workflow_retriever = detached.build_retriever(embedder)
    else:
        one_hit = RetrievedChunkDTO(
            chunk_id=uuid4(),
            document_id=uuid4(),
            document_title="Doc",
            chunk_index=0,
            content="Partial evidence.",
            provenance=ChunkProvenance(),
            similarity=0.55,
        )
        embedder.embed_query.return_value = [0.1] * 4
        refinement_retriever = MagicMock(return_value=[one_hit])
        service._workflow_retriever = refinement_retriever

        def structured(messages, schema, **kwargs):
            if schema is RefinementOutput:
                stream.lifecycle.request_cancel()
                return RefinementOutput(query="second query")
            return QueryPlanOutput(queries=["one"])

        service._llm_provider.generate_structured.side_effect = structured

    events = list(stream)
    types = [e.type for e in events]

    assert types.count(EventType.TOOL_CALL_RESULT) == (
        1 if stage == "refinement" else 0
    )
    assert EventType.CITATIONS not in types
    assert EventType.TOKEN not in types
    if stage == "embedding":
        embedder.embed_query.assert_called_once()
        search_similar.assert_not_called()
        assert service._llm_provider.generate_structured.call_count == 1
    elif stage == "retrieval_sql":
        embedder.embed_query.assert_called_once()
        search_similar.assert_called_once()
        assert service._llm_provider.generate_structured.call_count == 1
    else:
        assert refinement_retriever is not None
        assert refinement_retriever.call_count == 1
        assert service._llm_provider.generate_structured.call_count == 2
        assert ChatStreamStep("refining") not in [
            e.payload for e in events if e.type == EventType.STEP_FINISHED
        ]

    service._llm_provider.stream.assert_not_called()
    service._finalize_assistant_turn.assert_not_called()


def test_post_durability_title_timeout_still_completes_stream(service, monkeypatch):
    """Verify title FinalizationTimeout after commit logs warning and emits COMPLETE."""

    from concurrent.futures import Future

    from app.core.ai.llm.validation import AnswerStreamValidator
    from app.db import bounded_finalization
    from app.modules.chat import streaming
    from app.modules.chat.service import _StreamAnswer
    from app.modules.chat.streaming import ChatStreamLifecycle

    now = 50.0
    monkeypatch.setattr(streaming, "monotonic", lambda: now)
    monkeypatch.setattr(bounded_finalization, "monotonic", lambda: now)
    monkeypatch.setattr(service, "_title_generator", MagicMock(max_length=40))

    lifecycle = ChatStreamLifecycle(balanced=True)
    lifecycle.start_generation()

    def persist_and_expire(**kwargs):
        """Simulate commit completing right as the finalization budget expires."""

        nonlocal now
        assert lifecycle.snapshot.budget is not None
        now = lifecycle.snapshot.budget.deadline + 1.0
        return Message(sources=[])

    service._finalize_assistant_turn.side_effect = persist_and_expire

    turn = prepare(service)
    validator = AnswerStreamValidator(256)
    validator.add_delta("Durable answer")
    validator.add_completion(COMPLETION)
    answer = _StreamAnswer(
        context=AssembledContext("q", "", []),
        validator=validator,
        started_at=now,
        parts=["Durable answer"],
    )

    with patch("app.modules.chat.service.run_finalization") as save:
        events = list(service._finish_stream(turn, lifecycle, answer, (Future(), 60.0)))
        save.assert_not_called()

    assert [e.type for e in events] == [EventType.COMPLETE]
    assert lifecycle.snapshot.state == ChatStreamState.DONE
    service._finalize_assistant_turn.assert_called_once()


def test_post_durability_budget_expiry_before_mark_done_still_completes(
    service, monkeypatch
):
    """Verify budget expiry during completion logging does not fail a durable turn."""

    from app.core.ai.llm.validation import AnswerStreamValidator
    from app.db import bounded_finalization
    from app.modules.chat import streaming
    from app.modules.chat.service import _StreamAnswer
    from app.modules.chat.streaming import ChatStreamLifecycle

    now = 50.0
    monkeypatch.setattr(streaming, "monotonic", lambda: now)
    monkeypatch.setattr(bounded_finalization, "monotonic", lambda: now)

    lifecycle = ChatStreamLifecycle(balanced=True)
    lifecycle.start_generation()

    def expire_during_log(*args, **kwargs):
        """Advance clock past budget while logging completion."""

        nonlocal now
        assert lifecycle.snapshot.budget is not None
        now = lifecycle.snapshot.budget.deadline + 1.0

    monkeypatch.setattr(service, "_log_completion", expire_during_log)

    turn = prepare(service)
    validator = AnswerStreamValidator(256)
    validator.add_delta("Durable answer")
    validator.add_completion(COMPLETION)
    answer = _StreamAnswer(
        context=AssembledContext("q", "", []),
        validator=validator,
        started_at=now,
        parts=["Durable answer"],
    )

    events = list(service._finish_stream(turn, lifecycle, answer, None))

    assert [e.type for e in events] == [EventType.COMPLETE]
    assert lifecycle.snapshot.state == ChatStreamState.DONE
    service._finalize_assistant_turn.assert_called_once()


def test_jina_embedding_model_default_matches_env_example():
    """Verify Settings default for JINA_EMBEDDING_MODEL matches .env.example."""

    from pathlib import Path

    from app.core.config import Settings

    env_lines = Path(".env.example").read_text(encoding="utf-8").splitlines()
    env_value = next(
        line.split("=", 1)[1]
        for line in env_lines
        if line.startswith("JINA_EMBEDDING_MODEL=")
    )

    assert Settings.model_fields["jina_embedding_model"].default == env_value
    assert env_value == "jina-embeddings-v5-text-small"
