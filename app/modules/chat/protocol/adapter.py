from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID

from ag_ui.core import PROTOCOL_VERSION
from ag_ui.core.events import (
    BaseEvent,
    RunErrorEvent,
    RunStartedEvent,
    TextMessageContentEvent,
    TextMessageEndEvent,
    TextMessageStartEvent,
)
from ag_ui.encoder import EventEncoder

from app.modules.chat.protocol import mapper
from app.modules.chat.service import (
    ChatStreamCitations,
    ChatStreamComplete,
    ChatStreamConversationTitle,
    ChatStreamEvent,
    ChatStreamEventType,
    ChatStreamMetadata,
    ChatStreamToken,
)

_encoder = EventEncoder()


def _frames(*events: BaseEvent) -> list[bytes]:
    # EventSourceResponse passes bytes through. Strings would be framed twice.
    return [_encoder.encode(event).encode("utf-8") for event in events]


class AGUIProtocolAdapter:
    """Adapts domain chat streaming events into AG-UI SSE frames."""

    def __init__(
        self,
        *,
        run_id: str,
        thread_id: str,
        assistant_message_id: UUID,
    ) -> None:
        self.run_id = run_id
        self.thread_id = thread_id
        self.assistant_message_id = str(assistant_message_id)
        self._text_message_started = False
        self._terminal_emitted = False

    def on_start(self) -> Sequence[bytes]:
        """Emit RUN_STARTED when the stream connection initiates."""
        return _frames(
            RunStartedEvent(
                run_id=self.run_id,
                thread_id=self.thread_id,
                protocol_version=PROTOCOL_VERSION,
            )
        )

    def _text_frames(self, delta: str) -> list[bytes]:
        if not delta:
            return []
        content = TextMessageContentEvent(
            message_id=self.assistant_message_id, delta=delta
        )
        if self._text_message_started:
            return _frames(content)
        self._text_message_started = True
        return _frames(
            TextMessageStartEvent(
                message_id=self.assistant_message_id, role="assistant"
            ),
            content,
        )

    def on_event(self, event: ChatStreamEvent) -> Sequence[bytes]:
        """Map a domain event to AG-UI SSE frame(s)."""
        if self._terminal_emitted:
            return []

        if event.type == ChatStreamEventType.METADATA:
            assert isinstance(event.payload, ChatStreamMetadata)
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
            frames.extend(
                _frames(
                    mapper.to_sources_final_event(sources=message.sources),
                    TextMessageEndEvent(message_id=self.assistant_message_id),
                    mapper.to_run_finished(
                        run_id=self.run_id,
                        thread_id=self.thread_id,
                        usage=event.payload.usage,
                    ),
                )
            )
            self._terminal_emitted = True
            return frames

        return []

    def on_error(self, *, code: str, message: str) -> Sequence[bytes]:
        """Emit RUN_ERROR as the terminal error event if not already finished."""
        if self._terminal_emitted:
            return []
        self._terminal_emitted = True
        return _frames(RunErrorEvent(message=message, code=code))
