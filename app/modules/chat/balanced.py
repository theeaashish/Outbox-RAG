"""Translate the Balanced graph stream at the chat boundary."""

import json
from collections.abc import Generator, Iterator
from contextlib import closing
from functools import cache
from uuid import uuid4

from app.core.ai.llm.models import LLMStreamCompletion, LLMStreamDelta
from app.core.ai.workflow.balanced_graph import build_balanced_graph, run_balanced_graph
from app.core.ai.workflow.models import BalancedWorkflowDependencies
from app.core.ai.workflow.state import BalancedRagInput
from app.core.exceptions import AIServiceException
from app.modules.chat.events import (
    ChatStreamCitations,
    ChatStreamEvent,
    ChatStreamReasoningDelta,
    ChatStreamReasoningLifecycle,
    ChatStreamStep,
    ChatStreamToolCallArgs,
    ChatStreamToolCallEnd,
    ChatStreamToolCallResult,
    ChatStreamToolCallStart,
)
from app.modules.chat.events import (
    ChatStreamEventType as EventType,
)

# Only the compiled graph is shared. Inputs and dependencies belong to one turn.
_get_graph = cache(build_balanced_graph)


def _summary_events(text: str) -> Iterator[ChatStreamEvent]:
    """Emit a complete reasoning lifecycle span for one thought summary."""

    span = ChatStreamReasoningLifecycle(str(uuid4()))
    message = ChatStreamReasoningLifecycle(str(uuid4()))

    yield ChatStreamEvent(EventType.REASONING_START, span)
    yield ChatStreamEvent(EventType.REASONING_MESSAGE_START, message)
    yield ChatStreamEvent(
        EventType.REASONING_MESSAGE_CONTENT,
        ChatStreamReasoningDelta(message.message_id, text),
    )
    yield ChatStreamEvent(EventType.REASONING_MESSAGE_END, message)
    yield ChatStreamEvent(EventType.REASONING_END, span)


def balanced_events(
    inputs: BalancedRagInput, deps: BalancedWorkflowDependencies
) -> Generator[ChatStreamEvent | LLMStreamDelta | LLMStreamCompletion]:
    """Forward progress and normalize synthesis into the direct provider format."""

    synthesis_closed = False

    with closing(run_balanced_graph(_get_graph(), inputs, deps)) as parts:
        for part in parts:
            if part["type"] != "custom":
                continue

            event = part["data"]

            if "step_name" in event:
                finished = event["kind"] == "step_finished"

                if finished and event["step_name"] == "synthesizing":
                    synthesis_closed = True

                yield ChatStreamEvent(
                    EventType.STEP_FINISHED if finished else EventType.STEP_STARTED,
                    ChatStreamStep(event["step_name"]),
                )

            elif event["kind"] == "thought_summary":
                yield from _summary_events(event["text"])

            elif event["kind"] == "tool_call_start":
                yield ChatStreamEvent(
                    EventType.TOOL_CALL_START,
                    ChatStreamToolCallStart(
                        event["tool_call_id"], event["tool_call_name"]
                    ),
                )

            elif event["kind"] == "tool_call_args":
                yield ChatStreamEvent(
                    EventType.TOOL_CALL_ARGS,
                    ChatStreamToolCallArgs(
                        event["tool_call_id"], json.dumps(event["args"])
                    ),
                )

            elif event["kind"] == "tool_call_end":
                yield ChatStreamEvent(
                    EventType.TOOL_CALL_END,
                    ChatStreamToolCallEnd(event["tool_call_id"]),
                )

            elif event["kind"] == "tool_call_result":
                yield ChatStreamEvent(
                    EventType.TOOL_CALL_RESULT,
                    ChatStreamToolCallResult(
                        str(uuid4()), event["tool_call_id"], json.dumps(event["result"])
                    ),
                )

            elif event["kind"] == "citations":
                yield ChatStreamEvent(
                    EventType.CITATIONS, ChatStreamCitations(event["context"])
                )

            elif event["kind"] == "answer_delta":
                yield LLMStreamDelta(event["delta"])

            elif event["kind"] == "completion":
                if not synthesis_closed:
                    raise AIServiceException(
                        "Synthesis did not close before completion"
                    )

                yield event["completion"]
