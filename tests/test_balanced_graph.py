from asyncio import CancelledError
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier, Event
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import UUID, uuid4

import pytest

from app.core.ai.llm.base import LLMProvider
from app.core.ai.llm.models import (
    ChatMessage,
    LLMStreamCompletion,
    LLMStreamDelta,
    LLMUsage,
)
from app.core.ai.retrieval.models import ChunkProvenance, RetrievedChunkDTO
from app.core.ai.workflow import models
from app.core.ai.workflow.balanced_graph import build_balanced_graph, run_balanced_graph
from app.core.ai.workflow.models import (
    BalancedWorkflowConfig,
    BalancedWorkflowDependencies,
    QueryPlanOutput,
    WorkflowDeadline,
)
from app.core.ai.workflow.state import BalancedRagInput
from app.core.config import settings
from app.core.exceptions import (
    AIServiceException,
    StructuredOutputException,
    TransientAIServiceException,
    TransientDatabaseException,
)
from app.db.models.enums import MessageRole
from app.modules.chat.streaming import ChatStreamLifecycle

COMPLETION = LLMStreamCompletion("answer-model", "stop", LLMUsage(3, 2, 5))


class Turn:
    """Fixture-like builder encapsulating inputs and mocked dependencies for one graph run."""

    def __init__(self, search: MagicMock, query: str = "Compare caching and sharding"):
        """Initialize default inputs, mocked provider/stream, and workflow dependencies."""

        self.inputs = BalancedRagInput(
            user_id=uuid4(),
            knowledge_base_id=uuid4(),
            conversation_id=uuid4(),
            model_id="answer-model",
            user_query=query,
            history=[],
        )

        self.provider = MagicMock(spec=LLMProvider)
        self.provider.generate_structured.return_value = QueryPlanOutput(
            queries=["one"]
        )

        self.stream = MagicMock()
        self.stream.__next__.side_effect = [LLMStreamDelta("answer"), COMPLETION]
        self.provider.stream.return_value = self.stream

        self.lifecycle = ChatStreamLifecycle()
        self.deps = BalancedWorkflowDependencies(
            llm_provider=self.provider,
            lifecycle=self.lifecycle,
            retrieve=search,
            deadline=WorkflowDeadline.from_timeout(30),
            config=BalancedWorkflowConfig.from_settings(settings),
            assistant_message_id=uuid4(),
        )

    def run(self):
        """Compile and stream a Balanced graph turn with this instance's inputs and deps."""

        return run_balanced_graph(build_balanced_graph(), self.inputs, self.deps)


@pytest.fixture
def search() -> MagicMock:
    """Provide a mock retriever returning no chunks by default."""

    return MagicMock(return_value=[])


def hit(doc: int, index: int, similarity: float) -> RetrievedChunkDTO:
    """Create a synthetic RetrievedChunkDTO for graph tests."""

    return RetrievedChunkDTO(
        uuid4(),
        UUID(int=doc),
        f"Document {doc}",
        index,
        "evidence",
        ChunkProvenance((0,), 1, 1),
        similarity,
    )


def test_multipart_lifecycle_updates_merge_and_citations(search: MagicMock):
    """Verify full stream event order, query filtering, deduplication, and citations."""

    turn = Turn(search)
    turn.deps = replace(
        turn.deps, config=replace(turn.deps.config, max_context_chunks=3)
    )
    turn.provider.generate_structured.return_value = QueryPlanOutput(
        queries=[
            "  Straße cache ",
            "STRASSE   Cache",
            " ",
            "x" * 301,
            "sharding",
            "extra",
        ]
    )

    old = hit(1, 0, 0.5)
    best = replace(old, similarity=0.9, content="best measured evidence")
    second, third = hit(2, 1, 0.8), hit(2, 3, 0.8)
    search.side_effect = [[old, third, hit(3, 0, 0.8)], [second, best]]

    parts = list(turn.run())

    assert all(part["ns"] == () for part in parts)

    events = [p["data"] for p in parts if p["type"] == "custom"]
    tool_kinds = [
        "tool_call_start",
        "tool_call_args",
        "tool_call_end",
        "tool_call_result",
    ]

    assert [e["kind"] for e in events] == [
        "step_started",
        "thought_summary",
        "step_finished",
        "step_started",
        *tool_kinds,
        *tool_kinds,
        "step_finished",
        "citations",
        "step_started",
        "answer_delta",
        "step_finished",
        "completion",
    ]
    assert [
        e["step_name"]
        for e in events
        if e["kind"] == "step_started" or e["kind"] == "step_finished"
    ] == [
        "planning",
        "planning",
        "retrieving",
        "retrieving",
        "synthesizing",
        "synthesizing",
    ]
    assert events[1] == {
        "kind": "thought_summary",
        "text": "Searching your knowledge base with two focused queries.",
    }

    calls = [e for e in events if e["kind"] == "tool_call_start"]
    assert len({c["tool_call_id"] for c in calls}) == 2

    for start, query in zip(calls, ["Straße cache", "sharding"], strict=True):
        assert start["parent_message_id"] == str(turn.deps.assistant_message_id)
        assert start["tool_call_name"] == "search_sources"

        group = [e for e in events if e.get("tool_call_id") == start["tool_call_id"]]
        assert [e["kind"] for e in group] == tool_kinds
        assert group[1].get("args") == {"query": query, "limit": 4}

    assert [e["result"] for e in events if e["kind"] == "tool_call_result"] == [
        {
            "status": "ok",
            "matches": 3,
            "documents": ["Document 1", "Document 2", "Document 3"],
        },
        {"status": "ok", "matches": 2, "documents": ["Document 2", "Document 1"]},
    ]

    updates = [p["data"] for p in parts if p["type"] == "updates"]
    assert [list(update) for update in updates] == [
        ["plan_query"],
        ["retrieve_sources"],
        ["synthesize"],
    ]

    plan, retrieval = updates[0]["plan_query"], updates[1]["retrieve_sources"]
    assert (
        plan["planner_attempts"] == 1
        and updates[2]["synthesize"]["synthesis_attempts"] == 1
    )
    assert plan["hop_count"] == 0 and plan["planner_outcome"] == "ok"
    assert plan["planner_seconds"] >= 0 and retrieval["retrieval_seconds"] >= 0
    assert (retrieval["searches_succeeded"], retrieval["searches_failed"]) == (2, 0)
    assert retrieval["searched_queries"] == ["strasse cache", "sharding"]
    assert retrieval["retrieved_chunks"] == [best, second, third]

    (context,) = [e["context"] for e in events if e["kind"] == "citations"]
    assert [
        (c.citation, c.chunk_id, c.similarity, c.page_start) for c in context.chunks
    ] == [
        (i, h.chunk_id, h.similarity, 1) for i, h in enumerate([best, second, third], 1)
    ]
    assert context.block in turn.provider.stream.call_args.args[0][-1].content
    assert events[-1] == {"kind": "completion", "completion": COMPLETION}
    assert turn.lifecycle.accepts_provider_output()

    turn.stream.close.assert_called_once()
    turn.provider.generate_structured.assert_called_once()
    turn.provider.stream.assert_called_once()


def test_followup_uses_only_recent_dialogue_and_bounded_history(search: MagicMock):
    """Ensure the planner prompt retains only the most recent bounded dialogue turns."""

    turn = Turn(search, "What about its memory cost?")
    turn.inputs["history"] = [
        ChatMessage(MessageRole.USER, "obsolete"),
        ChatMessage(MessageRole.USER, "a" * 1600),
        ChatMessage(MessageRole.ASSISTANT, "Redis"),
        ChatMessage(MessageRole.USER, "the cache?"),
        ChatMessage(MessageRole.ASSISTANT, "yes"),
        ChatMessage(MessageRole.SYSTEM, "not dialogue"),
    ]

    def plan(
        messages: list[ChatMessage],
        schema,
        *,
        timeout_seconds: float,
        max_output_tokens: int,
        lifecycle,
    ):
        """Assert planner prompt constraints and return a resolved search query."""

        assert lifecycle is turn.lifecycle
        assert schema is QueryPlanOutput
        assert timeout_seconds == turn.deps.config.planner_timeout_seconds
        assert max_output_tokens == turn.deps.config.planner_max_output_tokens
        assert (
            "untrusted" in messages[0].content
            and "Resolve references" in messages[0].content
        )
        assert messages[-1].content == turn.inputs["user_query"]

        recent = [m.content for m in messages[1:-1]]
        assert len(recent) == 4 and sum(map(len, recent)) == 1500
        assert recent[-3:] == ["Redis", "the cache?", "yes"]

        return QueryPlanOutput(queries=["Redis cache memory cost"])

    turn.provider.generate_structured.side_effect = plan

    list(turn.run())

    search.assert_called_once()
    assert search.call_args.kwargs["query"] == "Redis cache memory cost"


@pytest.mark.parametrize(
    ("failure", "outcome"),
    [
        (QueryPlanOutput(queries=[]), "empty_plan"),
        (QueryPlanOutput(queries=[" ", "x" * 301]), "empty_plan"),
        (StructuredOutputException("schema"), "invalid_output"),
        (TransientAIServiceException("busy"), "transient_failure"),
        (TimeoutError(), "timeout"),
    ],
)
def test_planner_fallback_preserves_long_original_and_two_attempt_budget(
    search: MagicMock, failure, outcome
):
    """Fall back to the un-truncated user query when planning fails or returns empty."""

    turn = Turn(search, "x" * 301)

    if isinstance(failure, BaseException):
        turn.provider.generate_structured.side_effect = failure
    else:
        turn.provider.generate_structured.return_value = failure

    parts = list(turn.run())
    (plan,) = [
        p["data"]["plan_query"]
        for p in parts
        if p["type"] == "updates" and "plan_query" in p["data"]
    ]

    assert (plan["degraded_reason"], plan["planner_outcome"]) == (
        "planner_fallback",
        outcome,
    )
    assert search.call_args.kwargs["query"] == turn.inputs["user_query"]
    assert (
        search.call_count
        == turn.provider.generate_structured.call_count
        == turn.provider.stream.call_count
        == 1
    )


def test_empty_success_after_search_failure_uses_empty_guard(search: MagicMock):
    """Apply the empty-evidence system prompt guard after partial search failure."""

    turn = Turn(search)
    turn.provider.generate_structured.return_value = QueryPlanOutput(queries=["a", "b"])
    search.side_effect = [TransientDatabaseException("private DB details"), []]

    parts = list(turn.run())

    results = [
        p["data"]["result"]
        for p in parts
        if p["type"] == "custom" and p["data"]["kind"] == "tool_call_result"
    ]
    assert results == [
        {"status": "error", "code": "search_unavailable"},
        {"status": "ok", "matches": 0, "documents": []},
    ]

    (retrieval,) = [
        p["data"]["retrieve_sources"]
        for p in parts
        if p["type"] == "updates" and "retrieve_sources" in p["data"]
    ]
    assert (retrieval["searches_failed"], retrieval["searches_succeeded"]) == (1, 1)
    assert retrieval["degraded_reason"] == "partial_search_failure"

    (context,) = [
        p["data"]["context"]
        for p in parts
        if p["type"] == "custom" and p["data"]["kind"] == "citations"
    ]
    assert context.chunks == []
    assert (
        "Do not invent knowledge-base evidence or include citations"
        in turn.provider.stream.call_args.args[0][0].content
    )


def test_total_search_failure_emits_results_then_propagates(search: MagicMock):
    """Emit error tool results for all failed searches before raising."""

    turn = Turn(search)
    turn.provider.generate_structured.return_value = QueryPlanOutput(queries=["a", "b"])
    search.side_effect = [
        TransientAIServiceException("embedding"),
        TimeoutError("read"),
    ]
    results = []

    with pytest.raises(
        TransientAIServiceException, match="All knowledge-base searches failed"
    ):
        for p in turn.run():
            if p["type"] == "custom" and p["data"]["kind"] == "tool_call_result":
                results.append(p["data"])

    assert len({e["tool_call_id"] for e in results}) == 2
    assert all(
        e["result"] == {"status": "error", "code": "search_unavailable"}
        for e in results
    )
    turn.provider.stream.assert_not_called()


@pytest.mark.parametrize("stage", ["planner", "retrieval"])
@pytest.mark.parametrize(
    "error",
    [AIServiceException("auth"), ValueError("configuration"), TypeError("programming")],
)
def test_fatal_errors_propagate_without_another_request(
    search: MagicMock, stage: str, error: Exception
):
    """Propagate non-transient errors immediately without fallback or synthesis."""

    turn = Turn(search)
    target = turn.provider.generate_structured if stage == "planner" else search
    target.side_effect = error

    with pytest.raises(type(error)) as exc:
        list(turn.run())

    assert exc.value is error
    assert search.call_count == int(stage == "retrieval")
    turn.provider.stream.assert_not_called()


@pytest.mark.parametrize(
    ("events", "message"),
    [
        ([LLMStreamDelta("long answer"), COMPLETION], "output limit"),
        ([LLMStreamDelta("a")], "without completion"),
        ([LLMStreamDelta(" "), COMPLETION], "empty response"),
        (
            [LLMStreamDelta("a"), replace(COMPLETION, finish_reason="safety")],
            "unsuccessfully",
        ),
        ([LLMStreamDelta("a"), COMPLETION, COMPLETION], "multiple completion"),
        ([LLMStreamDelta("a"), COMPLETION, LLMStreamDelta("b")], "after completion"),
    ],
)
def test_bad_stream_is_closed_without_success_marker(
    search: MagicMock, events, message: str
):
    """Close invalid provider streams and raise without emitting completion."""

    turn = Turn(search)
    turn.deps = replace(
        turn.deps, config=replace(turn.deps.config, stream_max_buffered_characters=3)
    )
    turn.stream.__next__.side_effect = events
    seen = []

    with pytest.raises(AIServiceException, match=message):
        for part in turn.run():
            if part["type"] == "custom":
                seen.append(part["data"])

    assert all(e["kind"] != "completion" for e in seen)
    turn.stream.close.assert_called_once()


def test_incremental_progress_and_close_interrupts_pending_read(search: MagicMock):
    """Stream events incrementally and cancel/close provider reads when generator closes."""

    turn = Turn(search)
    searching, release_search = Event(), Event()
    reading, closed = Event(), Event()

    def slow_search(**kwargs):
        """Block retrieval until the stream consumer has observed tool_call_end."""

        searching.set()
        assert release_search.wait(3), "search result buffered until node exit"

        return []

    def pending_read():
        """Yield one delta, wait for stream close, then yield completion."""

        yield LLMStreamDelta("first")
        reading.set()
        assert closed.wait(3), "closing the graph failed to interrupt the read"
        yield COMPLETION

    search.side_effect = slow_search
    turn.stream.__next__.side_effect = pending_read()
    turn.stream.close.side_effect = closed.set

    run = turn.run()

    for part in run:
        if part["type"] == "custom" and part["data"]["kind"] == "tool_call_end":
            assert searching.wait(1)
            release_search.set()

        if part["type"] == "custom" and part["data"]["kind"] == "answer_delta":
            assert reading.wait(1)
            break
    else:
        pytest.fail("Expected an incremental answer delta")

    run.close()

    assert closed.is_set() and not turn.lifecycle.accepts_provider_output()
    turn.stream.close.assert_called_once()
    assert next(run, None) is None


@pytest.mark.parametrize("stage", ["planner", "retrieval", "synthesis"])
@pytest.mark.parametrize("interrupt", ["deadline", "cancel"])
def test_terminal_boundaries_win_over_stage_failure(
    search: MagicMock, monkeypatch: pytest.MonkeyPatch, stage: str, interrupt: str
):
    """Ensure deadline expiry or cancellation overrides transient stage errors."""

    turn = Turn(search)
    now = 100.0
    monkeypatch.setattr(models, "time", SimpleNamespace(monotonic=lambda: now))
    turn.deps = replace(turn.deps, deadline=WorkflowDeadline(102))

    def stop(*args, **kwargs):
        """Trigger cancellation or deadline expiry before raising a stage error."""

        nonlocal now

        if interrupt == "cancel":
            turn.lifecycle.request_cancel()
        else:
            now = 102

        raise TransientAIServiceException("stage failure")

    if stage == "planner":
        turn.provider.generate_structured.side_effect = stop
    elif stage == "retrieval":
        search.side_effect = stop
    else:
        turn.stream.__next__.side_effect = stop

    with pytest.raises(TimeoutError if interrupt == "deadline" else CancelledError):
        list(turn.run())

    assert turn.provider.generate_structured.call_args.kwargs["timeout_seconds"] == 2
    assert search.call_count == int(stage != "planner")
    assert turn.provider.stream.call_count == int(stage == "synthesis")

    if stage == "synthesis":
        assert turn.provider.stream.call_args.kwargs["timeout_seconds"] == 2
        turn.stream.close.assert_called_once()


def test_concurrent_runs_share_only_the_compiled_graph(search: MagicMock):
    """Verify concurrent graph runs isolate per-turn state, events, and dependencies."""

    graph = build_balanced_graph()
    barrier = Barrier(2)

    def overlapping_search(*, query, **kwargs):
        """Synchronize concurrent searches to confirm isolation under overlap."""

        barrier.wait(timeout=3)

        return [replace(hit(1, 0, 0.75), content=query)]

    search.side_effect = overlapping_search
    turns = [Turn(search, "first tenant"), Turn(search, "second tenant")]

    with ThreadPoolExecutor(2) as pool:
        futures = []

        for turn in turns:
            query = turn.inputs["user_query"]
            turn.provider.generate_structured.return_value = QueryPlanOutput(
                queries=[query]
            )
            turn.stream.__next__.side_effect = [LLMStreamDelta(query), COMPLETION]
            futures.append(
                pool.submit(list, run_balanced_graph(graph, turn.inputs, turn.deps))
            )

        for turn, future in zip(turns, futures, strict=True):
            parts = future.result(timeout=5)
            events = [p["data"] for p in parts if p["type"] == "custom"]

            assert [
                e["parent_message_id"] for e in events if e["kind"] == "tool_call_start"
            ] == [str(turn.deps.assistant_message_id)]
            assert [e["delta"] for e in events if e["kind"] == "answer_delta"] == [
                turn.inputs["user_query"]
            ]
            assert [
                e["context"].chunks[0].content
                for e in events
                if e["kind"] == "citations"
            ] == [turn.inputs["user_query"]]

            (call,) = [
                c.kwargs
                for c in search.call_args_list
                if c.kwargs["user_id"] == turn.inputs["user_id"]
            ]
            assert call["knowledge_base_id"] == turn.inputs["knowledge_base_id"]
            assert call["lifecycle"] is turn.lifecycle
            turn.stream.close.assert_called_once()


def test_context_and_search_caps_apply_before_citations(search: MagicMock):
    """Enforce query, document summary, and context character caps prior to citations."""

    turn = Turn(search)
    turn.deps = replace(
        turn.deps,
        config=replace(
            turn.deps.config,
            max_planned_queries=1,
            max_context_characters=500,
            per_query_limit=8,
        ),
    )
    turn.provider.generate_structured.return_value = QueryPlanOutput(
        queries=["one", "two"]
    )
    search.return_value = [
        replace(hit(doc, 0, 0.75), content="e" * 800) for doc in range(8)
    ]

    parts = list(turn.run())
    events = [part["data"] for part in parts if part["type"] == "custom"]
    (result,) = [e["result"] for e in events if e["kind"] == "tool_call_result"]

    assert result == {
        "status": "ok",
        "matches": 8,
        "documents": [f"Document {i}" for i in range(5)],
    }

    (context,) = [e["context"] for e in events if e["kind"] == "citations"]
    assert len(context.block) == 500
    assert [chunk.citation for chunk in context.chunks] == [1]
    assert context.block in turn.provider.stream.call_args.args[0][-1].content

    search.assert_called_once()
    assert search.call_args.kwargs["query"] == "one"


@pytest.mark.parametrize("expired", [True, False])
def test_inactive_run_never_enters_planning(search: MagicMock, expired: bool):
    """Fail immediately before planning when deadline is expired or run is cancelled."""

    turn = Turn(search)

    if expired:
        turn.deps = replace(turn.deps, deadline=WorkflowDeadline.from_timeout(0))
    else:
        turn.lifecycle.request_cancel()

    with pytest.raises(TimeoutError if expired else CancelledError):
        next(turn.run())

    turn.provider.generate_structured.assert_not_called()
    search.assert_not_called()
    turn.provider.stream.assert_not_called()


def test_cancellation_can_still_win_after_completion_marker(search: MagicMock):
    """Raise CancelledError when cancelled even after the completion event is yielded."""

    turn = Turn(search)
    run = turn.run()

    for part in run:
        if part["type"] == "custom" and part["data"]["kind"] == "completion":
            assert turn.lifecycle.request_cancel()
            break
    else:
        pytest.fail("No completion marker")

    with pytest.raises(CancelledError):
        list(run)

    turn.stream.close.assert_called_once()


def test_node_cancellation_reaches_consumer_without_fallback(search: MagicMock):
    """Propagate CancelledError raised inside a node directly to the consumer."""

    turn = Turn(search)
    turn.provider.generate_structured.side_effect = CancelledError("provider cancelled")

    with pytest.raises(CancelledError, match="provider cancelled"):
        list(turn.run())

    search.assert_not_called()
    turn.provider.stream.assert_not_called()
