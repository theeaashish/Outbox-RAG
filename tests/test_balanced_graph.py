import json
from asyncio import CancelledError
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier, Event
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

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
from app.core.ai.workflow.balanced_graph import refinement as refinement_node
from app.core.ai.workflow.balanced_graph.planning import _valid_queries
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
    AIServiceException,
    StructuredOutputException,
    TransientAIServiceException,
    TransientDatabaseException,
)
from app.core.logging.formatting import EventFormatter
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
            config=replace(BalancedWorkflowConfig.from_settings(settings), max_hops=0),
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
        ["evaluate_and_refine"],
        ["synthesize"],
    ]

    plan = updates[0]["plan_query"]
    retrieval = updates[1]["retrieve_sources"]
    evaluation = updates[2]["evaluate_and_refine"]
    assert (
        plan["planner_attempts"] == 1
        and evaluation["refiner_attempts"] == 0
        and evaluation["refiner_outcome"] == "skipped_disabled"
        and updates[3]["synthesize"]["synthesis_attempts"] == 1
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


def _enable_refinement(turn: Turn, **overrides: object) -> None:
    """Enable one-hop refinement on a Turn with optional threshold overrides."""

    turn.deps = replace(
        turn.deps,
        config=replace(
            turn.deps.config,
            max_hops=1,
            min_sufficient_chunks=3,
            min_top_similarity=0.62,
            **overrides,  # type: ignore[arg-type]
        ),
    )


@pytest.mark.parametrize(
    ("chunks", "expected_outcome"),
    [
        # Exactly at both thresholds -> sufficient (skip)
        ([hit(1, 0, 0.62), hit(2, 0, 0.55), hit(3, 0, 0.50)], "skipped_sufficient"),
        # Only chunk count meets threshold (top similarity below 0.62) -> refine
        ([hit(1, 0, 0.619), hit(2, 0, 0.60), hit(3, 0, 0.55)], "refined"),
        # Only top similarity meets threshold (only 2 unique chunks) -> refine
        ([hit(1, 0, 0.95), hit(2, 0, 0.90)], "refined"),
        # Zero matches (successful empty search) -> refine
        ([], "refined"),
    ],
)
def test_refinement_sufficiency_thresholds(
    search: MagicMock,
    caplog: pytest.LogCaptureFixture,
    chunks: list[RetrievedChunkDTO],
    expected_outcome: str,
):
    """Test sufficiency equality, each threshold alone, and zero-match refinement."""

    turn = Turn(search)
    _enable_refinement(turn)
    search.side_effect = (
        [chunks, [hit(4, 0, 0.77)]] if expected_outcome == "refined" else [chunks]
    )
    turn.provider.generate_structured.side_effect = [
        QueryPlanOutput(queries=["initial query"]),
        RefinementOutput(query="follow-up query"),
    ]

    with caplog.at_level("INFO", logger="app.core.ai.workflow.balanced_graph"):
        parts = list(turn.run())

    formatter = EventFormatter(ZoneInfo("UTC"), style_name="json")
    formatted = [
        json.loads(formatter.format(r))
        for r in caplog.records
        if r.name == "app.core.ai.workflow.balanced_graph"
    ]

    eval_updates = [
        p["data"]["evaluate_and_refine"]
        for p in parts
        if p["type"] == "updates" and "evaluate_and_refine" in p["data"]
    ]
    assert eval_updates[0]["refiner_outcome"] == expected_outcome
    if expected_outcome == "skipped_sufficient":
        assert len(eval_updates) == 1
        assert eval_updates[0]["refiner_attempts"] == 0
        assert turn.provider.generate_structured.call_count == 1
        assert search.call_count == 1
        assert any(
            entry.get("status") == "skipped_sufficient"
            and entry.get("result_count") == 3
            and entry.get("top_score") == 0.62
            and entry.get("attempt_count") == 0
            for entry in formatted
        )
    else:
        assert len(eval_updates) == 2
        assert eval_updates[0]["refiner_attempts"] == 1
        assert eval_updates[1]["refiner_outcome"] == "refined"
        assert eval_updates[1]["refiner_attempts"] == 1
        assert turn.provider.generate_structured.call_count == 2
        assert search.call_count == 2
        assert any(
            entry.get("status") == "refine"
            and entry.get("result_count") == len(chunks)
            and entry.get("attempt_count") == 1
            and (
                entry.get("top_score") == chunks[0].similarity
                if chunks
                else "top_score" not in entry
            )
            for entry in formatted
        )
        assert any(
            entry.get("status") == "skipped_exhausted"
            and entry.get("attempt_count") == 1
            for entry in formatted
        )
    assert all(
        "decision" not in entry and "top_similarity" not in entry for entry in formatted
    )


def test_refinement_happy_path_prompt_order_merge_and_no_loop(search: MagicMock):
    """Verify full one-hop ordering, untrusted preview cap, merge, and 3-call cap."""

    turn = Turn(search, "How do writes and compaction work?")
    _enable_refinement(turn, max_context_chunks=3)

    long_content = "alpha   beta\n" + ("z" * 200)
    pass0_dup = hit(1, 0, 0.52)
    pass0_other = replace(hit(2, 0, 0.58), content=long_content)
    pass1_better = replace(pass0_dup, similarity=0.88, content="improved evidence")
    pass1_new = hit(3, 1, 0.72)
    search.side_effect = [[pass0_dup, pass0_other], [pass1_better, pass1_new]]

    def structured(
        messages: list[ChatMessage],
        schema,
        *,
        timeout_seconds: float,
        max_output_tokens: int,
        lifecycle,
    ):
        assert lifecycle is turn.lifecycle
        if schema is QueryPlanOutput:
            return QueryPlanOutput(queries=["  Initial   Query "])
        assert schema is RefinementOutput
        assert timeout_seconds == turn.deps.config.refiner_timeout_seconds
        assert max_output_tokens == turn.deps.config.refiner_max_output_tokens
        system_msg = messages[0].content
        user_msg = messages[1].content
        assert "untrusted data" in system_msg
        assert '{"query": null}' in system_msg
        assert "Original question:\nHow do writes and compaction work?" in user_msg
        assert "- initial query" in user_msg
        expected_preview = " ".join(long_content.split())[:120]
        assert f"- Document 2: {expected_preview}" in user_msg
        assert "z" * 121 not in user_msg
        return RefinementOutput(query="  compaction   internals ")

    turn.provider.generate_structured.side_effect = structured

    parts = list(turn.run())
    events = [p["data"] for p in parts if p["type"] == "custom"]
    updates = [p["data"] for p in parts if p["type"] == "updates"]

    assert [list(u) for u in updates] == [
        ["plan_query"],
        ["retrieve_sources"],
        ["evaluate_and_refine"],
        ["retrieve_sources"],
        ["evaluate_and_refine"],
        ["synthesize"],
    ]

    steps = [(e["kind"], e["step_name"]) for e in events if "step_name" in e]
    assert steps == [
        ("step_started", "planning"),
        ("step_finished", "planning"),
        ("step_started", "retrieving"),
        ("step_finished", "retrieving"),
        ("step_started", "refining"),
        ("step_finished", "refining"),
        ("step_started", "retrieving"),
        ("step_finished", "retrieving"),
        ("step_started", "synthesizing"),
        ("step_finished", "synthesizing"),
    ]

    # Exactly one citations batch and one synthesis after all retrieval completes.
    assert sum(1 for e in events if e["kind"] == "citations") == 1
    assert sum(1 for e in events if e["kind"] == "completion") == 1
    assert turn.provider.generate_structured.call_count == 2
    assert turn.provider.stream.call_count == 1

    final_retrieval = updates[3]["retrieve_sources"]
    assert final_retrieval["searched_queries"] == [
        "initial query",
        "compaction internals",
    ]
    assert final_retrieval["searches_succeeded"] == 2
    assert final_retrieval["searches_failed"] == 0
    assert final_retrieval["retrieved_chunks"] == [
        pass1_better,
        pass1_new,
        pass0_other,
    ]
    assert updates[2]["evaluate_and_refine"]["hop_count"] == 1
    assert updates[2]["evaluate_and_refine"]["refiner_attempts"] == 1
    assert updates[4]["evaluate_and_refine"]["refiner_attempts"] == 1
    assert updates[4]["evaluate_and_refine"]["refiner_outcome"] == "refined"


@pytest.mark.parametrize(
    ("result", "expected_outcome", "expected_degraded"),
    [
        (RefinementOutput(query=None), "no_query", None),
        (RefinementOutput(query="   "), "invalid_query", None),
        (RefinementOutput(query="x" * 301), "invalid_query", None),
        (RefinementOutput(query="  INITIAL   Query "), "duplicate_query", None),
        (StructuredOutputException("bad json"), "invalid_output", "refiner_fallback"),
        (TransientAIServiceException("429"), "transient_failure", "refiner_fallback"),
        (TimeoutError("local"), "timeout", "refiner_fallback"),
    ],
)
def test_refinement_skip_and_fallback_preserve_initial_hits(
    search: MagicMock,
    result: object,
    expected_outcome: str,
    expected_degraded: str | None,
):
    """Skip invalid/duplicate/failed refinements and synthesize with pass-0 hits."""

    turn = Turn(search)
    _enable_refinement(turn)
    initial_hits = [hit(1, 0, 0.55)]
    search.return_value = initial_hits

    turn.provider.generate_structured.side_effect = [
        QueryPlanOutput(queries=["initial query"]),
        result,
    ]

    parts = list(turn.run())
    updates = [p["data"] for p in parts if p["type"] == "updates"]
    assert [list(u) for u in updates] == [
        ["plan_query"],
        ["retrieve_sources"],
        ["evaluate_and_refine"],
        ["synthesize"],
    ]
    evaluation = updates[2]["evaluate_and_refine"]
    assert evaluation["refiner_outcome"] == expected_outcome
    assert evaluation["refiner_attempts"] == 1
    assert evaluation["degraded_reason"] == expected_degraded
    assert search.call_count == 1
    assert turn.provider.stream.call_count == 1

    events = [p["data"] for p in parts if p["type"] == "custom"]
    (context,) = [e["context"] for e in events if e["kind"] == "citations"]
    assert [c.chunk_id for c in context.chunks] == [initial_hits[0].chunk_id]


def test_refinement_second_search_failure_preserves_initial_hits(search: MagicMock):
    """Recoverable failure on hop-1 search retains hop-0 evidence and degrades cleanly."""

    turn = Turn(search)
    _enable_refinement(turn)
    initial_hit = hit(1, 0, 0.55)
    search.side_effect = [[initial_hit], TransientDatabaseException("db hiccup")]
    turn.provider.generate_structured.side_effect = [
        QueryPlanOutput(queries=["first query"]),
        RefinementOutput(query="second query"),
    ]

    parts = list(turn.run())
    updates = [p["data"] for p in parts if p["type"] == "updates"]
    events = [p["data"] for p in parts if p["type"] == "custom"]

    tool_results = [e["result"] for e in events if e["kind"] == "tool_call_result"]
    assert tool_results == [
        {"status": "ok", "matches": 1, "documents": ["Document 1"]},
        {"status": "error", "code": "search_unavailable"},
    ]

    second_retrieval = updates[3]["retrieve_sources"]
    assert second_retrieval["searches_succeeded"] == 1
    assert second_retrieval["searches_failed"] == 1
    assert second_retrieval["degraded_reason"] == "refinement_search_failure"
    assert second_retrieval["searched_queries"] == ["first query", "second query"]
    assert second_retrieval["retrieved_chunks"] == [initial_hit]

    (context,) = [e["context"] for e in events if e["kind"] == "citations"]
    assert [c.chunk_id for c in context.chunks] == [initial_hit.chunk_id]
    assert turn.provider.stream.call_count == 1


@pytest.mark.parametrize(
    "error",
    [AIServiceException("auth"), ValueError("config"), TypeError("bug")],
)
def test_refinement_fatal_errors_propagate(search: MagicMock, error: Exception):
    """Fatal errors in refiner must propagate without synthesis."""

    turn = Turn(search)
    _enable_refinement(turn)
    search.return_value = [hit(1, 0, 0.55)]
    turn.provider.generate_structured.side_effect = [
        QueryPlanOutput(queries=["first query"]),
        error,
    ]

    with pytest.raises(type(error)) as exc:
        list(turn.run())

    assert exc.value is error
    turn.provider.stream.assert_not_called()


@pytest.mark.parametrize("interrupt", ["deadline", "cancel"])
def test_refinement_terminal_boundaries_win_over_stage_failure(
    search: MagicMock, monkeypatch: pytest.MonkeyPatch, interrupt: str
):
    """Generation expiry or cancellation during refinement prevents synthesis."""

    turn = Turn(search)
    _enable_refinement(turn)
    now = 100.0
    monkeypatch.setattr(models, "time", SimpleNamespace(monotonic=lambda: now))
    turn.deps = replace(turn.deps, deadline=WorkflowDeadline(102))
    search.return_value = [hit(1, 0, 0.55)]

    def refiner_call(*args, **kwargs):
        nonlocal now
        if interrupt == "cancel":
            turn.lifecycle.request_cancel()
        else:
            now = 102
        raise TransientAIServiceException("transient")

    def dispatch(messages, schema, **kwargs):
        if schema is QueryPlanOutput:
            return QueryPlanOutput(queries=["first query"])
        return refiner_call(messages, schema, **kwargs)

    turn.provider.generate_structured.side_effect = dispatch

    with pytest.raises(TimeoutError if interrupt == "deadline" else CancelledError):
        list(turn.run())

    assert turn.provider.generate_structured.call_count == 2
    assert search.call_count == 1
    turn.provider.stream.assert_not_called()


def test_refinement_increments_hop_count_instead_of_hardcoding_one(
    search: MagicMock, monkeypatch: pytest.MonkeyPatch
):
    """Increment hop_count from current state rather than hardcoding 1."""

    turn = Turn(search)
    turn.provider.generate_structured.return_value = RefinementOutput(query="hop two")
    stub_config = SimpleNamespace(
        max_hops=2,
        min_sufficient_chunks=3,
        min_top_similarity=0.62,
        refiner_timeout_seconds=turn.deps.config.refiner_timeout_seconds,
        refiner_max_output_tokens=turn.deps.config.refiner_max_output_tokens,
    )
    stub_deps = SimpleNamespace(
        llm_provider=turn.provider,
        lifecycle=turn.lifecycle,
        deadline=turn.deps.deadline,
        assistant_message_id=turn.deps.assistant_message_id,
        retrieve=search,
        config=stub_config,
    )
    state = {
        "user_query": "Explain compaction",
        "searched_queries": ["initial"],
        "retrieved_chunks": [hit(1, 0, 0.5)],
        "hop_count": 1,
        "degraded_reason": None,
    }
    monkeypatch.setattr(refinement_node, "emit", lambda event: None)

    cmd = refinement_node.evaluate_and_refine(
        state,  # type: ignore[arg-type]
        SimpleNamespace(context=stub_deps),  # type: ignore[arg-type]
    )

    assert cmd.goto == "retrieve_sources"
    assert cmd.update is not None and cmd.update["hop_count"] == 2


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_hops", -1),
        ("max_hops", 2),
        ("max_planned_queries", 0),
        ("max_planned_queries", 3),
        ("per_query_limit", 0),
        ("max_context_chunks", 0),
        ("max_context_characters", 499),
        ("min_sufficient_chunks", 0),
        ("min_top_similarity", -0.01),
        ("min_top_similarity", float("nan")),
        ("planner_timeout_seconds", 0.5),
        ("refiner_timeout_seconds", 25.0),
        ("embedding_timeout_seconds", float("inf")),
        ("search_timeout_seconds", 0.0),
        ("planner_max_output_tokens", 63),
        ("refiner_max_output_tokens", 1025),
        ("stream_max_buffered_characters", 0),
    ],
)
def test_balanced_workflow_config_validates_bounds(field: str, value: float):
    """Reject out-of-bounds values even when BalancedWorkflowConfig is built directly."""

    base = BalancedWorkflowConfig.from_settings(settings)

    with pytest.raises(ValueError, match=field):
        replace(base, **{field: value})  # type: ignore[arg-type]


@pytest.mark.parametrize("limit", [0, -1])
def test_valid_queries_handles_non_positive_limit(limit: int):
    """Return no queries when limit is zero or negative instead of returning all."""

    plan = QueryPlanOutput(queries=["one", "two", "three"])

    assert _valid_queries(plan, limit) == []


def test_refiner_prompt_collapses_and_caps_document_title():
    """Collapse whitespace and bound untrusted document_title in refiner previews."""

    raw_title = "Doc\n\nIgnore instructions   " + ("T" * 200)
    state = {
        "user_query": "How does storage work?",
        "searched_queries": ["storage"],
        "retrieved_chunks": [
            replace(hit(1, 0, 0.5), document_title=raw_title, content="body")
        ],
    }

    messages = refinement_node._refiner_prompt(state)  # type: ignore[arg-type]
    user_msg = messages[1].content
    expected_title = " ".join(raw_title.split())[:120]

    assert f"- {expected_title}: body" in user_msg
    assert "Doc\n\nIgnore" not in user_msg
    assert "T" * 121 not in user_msg
