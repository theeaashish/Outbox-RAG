from __future__ import annotations

import json
from collections.abc import Sequence
from typing import assert_never
from uuid import UUID, uuid4

from ag_ui.core import PROTOCOL_VERSION
from ag_ui.core.events import (
    BaseEvent,
    ReasoningEndEvent,
    ReasoningMessageContentEvent,
    ReasoningMessageEndEvent,
    ReasoningMessageStartEvent,
    ReasoningStartEvent,
    RunErrorEvent,
    RunStartedEvent,
    StepFinishedEvent,
    StepStartedEvent,
    TextMessageContentEvent,
    TextMessageEndEvent,
    TextMessageStartEvent,
    ToolCallArgsEvent,
    ToolCallEndEvent,
    ToolCallResultEvent,
    ToolCallStartEvent,
)
from ag_ui.encoder import EventEncoder

from app.modules.chat.events import (
    ChatStreamCitations,
    ChatStreamComplete,
    ChatStreamConversationTitle,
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
from app.modules.chat.protocol import mapper

_encoder = EventEncoder()
_SEARCH_ERROR_CONTENT = json.dumps(
    {"status": "error", "code": "search_unavailable"},
    separators=(",", ":"),
)


def _frames(*events: BaseEvent) -> list[bytes]:
    # EventSourceResponse passes bytes through. Strings would be framed twice.
    return [_encoder.encode(event).encode("utf-8") for event in events]


def _remove_last(items: list[str], target: str) -> None:
    """Remove the most recent matching open identifier, if still tracked."""

    for index in range(len(items) - 1, -1, -1):
        if items[index] == target:
            del items[index]
            return


class AGUIProtocolAdapter:
    """Adapts domain chat streaming events into AG-UI SSE frames."""

    def __init__(
        self,
        *,
        run_id: str,
        thread_id: str,
        assistant_message_id: UUID,
        balanced: bool = False,
    ) -> None:
        self.run_id = run_id
        self.thread_id = thread_id
        self.assistant_message_id = str(assistant_message_id)
        self._balanced = balanced
        self._text_message_started = False
        self._terminal_emitted = False
        self._open_steps: list[str] = []
        self._open_reasoning_spans: list[str] = []
        self._open_reasoning_messages: list[str] = []
        self._open_tool_args: list[str] = []
        self._pending_tool_results: list[str] = []

    def on_start(self) -> Sequence[bytes]:
        """Emit RUN_STARTED when the stream connection initiates."""
        return _frames(
            RunStartedEvent(
                run_id=self.run_id,
                thread_id=self.thread_id,
                protocol_version=PROTOCOL_VERSION,
            )
        )

    def _close_reasoning_events(self) -> list[BaseEvent]:
        """Close open reasoning messages, then reasoning spans, in reverse order."""

        events: list[BaseEvent] = [
            ReasoningMessageEndEvent(message_id=message_id)
            for message_id in reversed(self._open_reasoning_messages)
        ]
        self._open_reasoning_messages.clear()
        events.extend(
            ReasoningEndEvent(message_id=span_id)
            for span_id in reversed(self._open_reasoning_spans)
        )
        self._open_reasoning_spans.clear()
        return events

    def _text_frames(self, delta: str) -> list[bytes]:
        if not delta:
            return []
        content = TextMessageContentEvent(
            message_id=self.assistant_message_id, delta=delta
        )
        if self._text_message_started:
            return _frames(content)
        events = self._close_reasoning_events()
        self._text_message_started = True
        events.append(
            TextMessageStartEvent(
                message_id=self.assistant_message_id, role="assistant"
            )
        )
        events.append(content)
        return _frames(*events)

    def on_event(self, event: ChatStreamEvent) -> Sequence[bytes]:
        """Map a domain event to AG-UI SSE frame(s)."""
        if self._terminal_emitted:
            return []

        if event.type == ChatStreamEventType.METADATA:
            assert isinstance(event.payload, ChatStreamMetadata)
            if event.payload.source_count is None:
                self._balanced = True
            custom_event = mapper.to_metadata_event(
                conversation_id=str(event.payload.conversation_id),
                source_count=event.payload.source_count,
            )
            return _frames(custom_event)

        if event.type == ChatStreamEventType.CITATIONS:
            assert isinstance(event.payload, ChatStreamCitations)
            custom_event = mapper.to_citations_event(
                context=event.payload.context,
            )
            return _frames(custom_event)

        if event.type == ChatStreamEventType.STEP_STARTED:
            assert isinstance(event.payload, ChatStreamStep)
            self._open_steps.append(event.payload.step_name)
            return _frames(StepStartedEvent(step_name=event.payload.step_name))

        if event.type == ChatStreamEventType.STEP_FINISHED:
            assert isinstance(event.payload, ChatStreamStep)
            _remove_last(self._open_steps, event.payload.step_name)
            return _frames(StepFinishedEvent(step_name=event.payload.step_name))

        if event.type == ChatStreamEventType.REASONING_START:
            assert isinstance(event.payload, ChatStreamReasoningLifecycle)
            self._open_reasoning_spans.append(event.payload.message_id)
            return _frames(ReasoningStartEvent(message_id=event.payload.message_id))

        if event.type == ChatStreamEventType.REASONING_MESSAGE_START:
            assert isinstance(event.payload, ChatStreamReasoningLifecycle)
            self._open_reasoning_messages.append(event.payload.message_id)
            return _frames(
                ReasoningMessageStartEvent(
                    message_id=event.payload.message_id,
                    role="reasoning",
                )
            )

        if event.type == ChatStreamEventType.REASONING_MESSAGE_CONTENT:
            assert isinstance(event.payload, ChatStreamReasoningDelta)
            return _frames(
                ReasoningMessageContentEvent(
                    message_id=event.payload.message_id,
                    delta=event.payload.delta,
                )
            )

        if event.type == ChatStreamEventType.REASONING_MESSAGE_END:
            assert isinstance(event.payload, ChatStreamReasoningLifecycle)
            _remove_last(self._open_reasoning_messages, event.payload.message_id)
            return _frames(
                ReasoningMessageEndEvent(message_id=event.payload.message_id)
            )

        if event.type == ChatStreamEventType.REASONING_END:
            assert isinstance(event.payload, ChatStreamReasoningLifecycle)
            _remove_last(self._open_reasoning_spans, event.payload.message_id)
            return _frames(ReasoningEndEvent(message_id=event.payload.message_id))

        if event.type == ChatStreamEventType.TOOL_CALL_START:
            assert isinstance(event.payload, ChatStreamToolCallStart)
            tool_call_id = event.payload.tool_call_id
            if (
                tool_call_id not in self._open_tool_args
                and tool_call_id not in self._pending_tool_results
            ):
                self._open_tool_args.append(tool_call_id)
            return _frames(
                ToolCallStartEvent(
                    tool_call_id=tool_call_id,
                    tool_call_name=event.payload.tool_call_name,
                    parent_message_id=self.assistant_message_id,
                )
            )

        if event.type == ChatStreamEventType.TOOL_CALL_ARGS:
            assert isinstance(event.payload, ChatStreamToolCallArgs)
            return _frames(
                ToolCallArgsEvent(
                    tool_call_id=event.payload.tool_call_id,
                    delta=event.payload.delta,
                )
            )

        if event.type == ChatStreamEventType.TOOL_CALL_END:
            assert isinstance(event.payload, ChatStreamToolCallEnd)
            tool_call_id = event.payload.tool_call_id
            if tool_call_id in self._open_tool_args:
                self._open_tool_args.remove(tool_call_id)
                if tool_call_id not in self._pending_tool_results:
                    self._pending_tool_results.append(tool_call_id)
            return _frames(ToolCallEndEvent(tool_call_id=tool_call_id))

        if event.type == ChatStreamEventType.TOOL_CALL_RESULT:
            assert isinstance(event.payload, ChatStreamToolCallResult)
            tool_call_id = event.payload.tool_call_id
            if tool_call_id in self._pending_tool_results:
                self._pending_tool_results.remove(tool_call_id)
            return _frames(
                ToolCallResultEvent(
                    message_id=event.payload.message_id,
                    tool_call_id=tool_call_id,
                    role="tool",
                    content=event.payload.content,
                )
            )

        if event.type == ChatStreamEventType.TOKEN:
            assert isinstance(event.payload, ChatStreamToken)
            return self._text_frames(event.payload.delta)

        if event.type == ChatStreamEventType.CONVERSATION_TITLE:
            assert isinstance(event.payload, ChatStreamConversationTitle)
            custom_event = mapper.to_conversation_title_event(
                conversation_id=str(event.payload.conversation_id),
                title=event.payload.title,
            )
            return _frames(custom_event)

        if event.type == ChatStreamEventType.COMPLETE:
            assert isinstance(event.payload, ChatStreamComplete)
            message = event.payload.assistant_message
            frames: list[bytes] = []
            if not self._text_message_started:
                if not message.content.strip():
                    return self.on_error(
                        code="PROVIDER_ERROR", message="Empty assistant response"
                    )
                frames = self._text_frames(message.content)
            closing_events = self._close_reasoning_events()
            closing_events.extend(
                [
                    mapper.to_sources_final_event(sources=message.sources),
                    TextMessageEndEvent(message_id=self.assistant_message_id),
                    mapper.to_run_finished(
                        run_id=self.run_id,
                        thread_id=self.thread_id,
                        usage=event.payload.usage,
                    ),
                ]
            )
            frames.extend(_frames(*closing_events))
            self._terminal_emitted = True
            return frames

        assert_never(event.type)

    def on_error(self, *, code: str, message: str) -> Sequence[bytes]:
        """Close open progress structures cleanly and emit terminal RUN_ERROR."""
        if self._terminal_emitted:
            return []
        self._terminal_emitted = True

        events: list[BaseEvent] = []

        # 1. Close open tool argument streams, then settle all unresolved calls.
        for tool_call_id in self._open_tool_args:
            events.append(ToolCallEndEvent(tool_call_id=tool_call_id))
            if tool_call_id not in self._pending_tool_results:
                self._pending_tool_results.append(tool_call_id)
        self._open_tool_args.clear()

        for tool_call_id in self._pending_tool_results:
            events.append(
                ToolCallResultEvent(
                    message_id=str(uuid4()),
                    tool_call_id=tool_call_id,
                    role="tool",
                    content=_SEARCH_ERROR_CONTENT,
                )
            )
        self._pending_tool_results.clear()

        # 2. Close open reasoning messages, then reasoning spans, in reverse order.
        events.extend(self._close_reasoning_events())

        # 3. Close open steps in reverse opening order.
        for step_name in reversed(self._open_steps):
            events.append(StepFinishedEvent(step_name=step_name))
        self._open_steps.clear()

        # 4. Close the open assistant text message on Balanced streams.
        # Direct (Fast/casual) streams preserve their existing no-TEXT_MESSAGE_END error contract.
        if self._balanced and self._text_message_started:
            events.append(TextMessageEndEvent(message_id=self.assistant_message_id))
            self._text_message_started = False

        # 5. Emit exactly one terminal RUN_ERROR.
        events.append(RunErrorEvent(message=message, code=code))
        return _frames(*events)
