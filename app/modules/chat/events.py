"""Protocol-independent events emitted by the chat service."""

from dataclasses import dataclass
from enum import StrEnum
from uuid import UUID

from app.core.ai.context.models import AssembledContext
from app.core.ai.llm.models import LLMUsage
from app.db.models import Message


@dataclass(frozen=True, slots=True)
class ChatStreamMetadata:
    """Turn metadata emitted before retrieval or generation begins."""

    conversation_id: UUID
    source_count: int | None


@dataclass(frozen=True, slots=True)
class ChatStreamCitations:
    """Assembled evidence context emitted before answer streaming."""

    context: AssembledContext | None


@dataclass(frozen=True, slots=True)
class ChatStreamToken:
    """Incremental answer text delta from the assistant model."""

    delta: str


@dataclass(frozen=True, slots=True)
class ChatStreamComplete:
    """Terminal payload emitted after durable assistant persistence."""

    assistant_message: Message
    context: AssembledContext | None
    model: str
    finish_reason: str
    usage: LLMUsage | None


@dataclass(frozen=True, slots=True)
class ChatStreamConversationTitle:
    """Persisted title update emitted for first-turn conversations."""

    conversation_id: UUID
    title: str


@dataclass(frozen=True, slots=True)
class ChatStreamStep:
    """Start or completion marker for one Balanced workflow step."""

    step_name: str


@dataclass(frozen=True, slots=True)
class ChatStreamReasoningLifecycle:
    """Identifier payload for reasoning span and message boundary events."""

    message_id: str


@dataclass(frozen=True, slots=True)
class ChatStreamReasoningDelta:
    """Incremental summary text emitted inside a reasoning message."""

    message_id: str
    delta: str


@dataclass(frozen=True, slots=True)
class ChatStreamToolCallStart:
    """Start marker for one retrieval tool invocation."""

    tool_call_id: str
    tool_call_name: str


@dataclass(frozen=True, slots=True)
class ChatStreamToolCallArgs:
    """Serialized arguments payload for a retrieval tool call."""

    tool_call_id: str
    delta: str


@dataclass(frozen=True, slots=True)
class ChatStreamToolCallEnd:
    """End-of-arguments marker for a retrieval tool call."""

    tool_call_id: str


@dataclass(frozen=True, slots=True)
class ChatStreamToolCallResult:
    """Serialized result summary paired with a retrieval tool call."""

    message_id: str
    tool_call_id: str
    content: str


class ChatStreamEventType(StrEnum):
    """Domain-level streaming event kinds shared across chat protocols."""

    METADATA = "metadata"
    CITATIONS = "citations"
    STEP_STARTED = "step_started"
    STEP_FINISHED = "step_finished"
    REASONING_START = "reasoning_start"
    REASONING_MESSAGE_START = "reasoning_message_start"
    REASONING_MESSAGE_CONTENT = "reasoning_message_content"
    REASONING_MESSAGE_END = "reasoning_message_end"
    REASONING_END = "reasoning_end"
    TOOL_CALL_START = "tool_call_start"
    TOOL_CALL_ARGS = "tool_call_args"
    TOOL_CALL_END = "tool_call_end"
    TOOL_CALL_RESULT = "tool_call_result"
    TOKEN = "token"
    CONVERSATION_TITLE = "conversation.title"
    COMPLETE = "complete"


type ChatStreamPayload = (
    ChatStreamMetadata
    | ChatStreamCitations
    | ChatStreamStep
    | ChatStreamReasoningLifecycle
    | ChatStreamReasoningDelta
    | ChatStreamToolCallStart
    | ChatStreamToolCallArgs
    | ChatStreamToolCallEnd
    | ChatStreamToolCallResult
    | ChatStreamToken
    | ChatStreamConversationTitle
    | ChatStreamComplete
)


@dataclass(frozen=True, slots=True)
class ChatStreamEvent:
    """Envelope pairing a stream event type with its typed payload."""

    type: ChatStreamEventType
    payload: ChatStreamPayload

    @property
    def is_progress(self) -> bool:
        """Return True when this event counts as meaningful generation progress."""

        if isinstance(self.payload, ChatStreamToken):
            return bool(self.payload.delta)

        return isinstance(
            self.payload,
            (
                ChatStreamStep,
                ChatStreamReasoningLifecycle,
                ChatStreamReasoningDelta,
                ChatStreamToolCallStart,
                ChatStreamToolCallArgs,
                ChatStreamToolCallEnd,
                ChatStreamToolCallResult,
            ),
        )
