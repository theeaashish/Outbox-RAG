"""Internal graph events. The service owns their translation to public events."""

from typing import Literal, TypedDict

from app.core.ai.context.models import AssembledContext
from app.core.ai.llm.models import LLMStreamCompletion


class Step(TypedDict):
    """Lifecycle marker emitted when a workflow step starts or finishes."""

    kind: Literal["step_started", "step_finished"]
    step_name: Literal["planning", "retrieving", "refining", "synthesizing"]


class ThoughtSummary(TypedDict):
    """User-facing summary of the workflow's current planning decision."""

    kind: Literal["thought_summary"]
    text: str


class ToolCallStart(TypedDict):
    """Start envelope for a knowledge-base search tool invocation."""

    kind: Literal["tool_call_start"]
    tool_call_id: str
    tool_call_name: Literal["search_sources"]
    parent_message_id: str


class SearchArguments(TypedDict):
    """Query text and per-query result limit passed to source search."""

    query: str
    limit: int


class ToolCallArgs(TypedDict):
    """Arguments envelope attached to an active search tool call."""

    kind: Literal["tool_call_args"]
    tool_call_id: str
    args: SearchArguments


class ToolCallEnd(TypedDict):
    """End-of-arguments marker for a search tool call."""

    kind: Literal["tool_call_end"]
    tool_call_id: str


class SearchSuccess(TypedDict):
    """Summary payload for a successful source search call."""

    status: Literal["ok"]
    matches: int
    documents: list[str]


class SearchError(TypedDict):
    """Error payload for a failed recoverable source search call."""

    status: Literal["error"]
    code: Literal["search_unavailable"]


class ToolCallResult(TypedDict):
    """Result envelope pairing a tool call ID with its search outcome."""

    kind: Literal["tool_call_result"]
    tool_call_id: str
    result: SearchSuccess | SearchError


class Citations(TypedDict):
    """Assembled evidence context emitted before answer streaming begins."""

    kind: Literal["citations"]
    context: AssembledContext


class AnswerDelta(TypedDict):
    """Incremental text chunk streamed during answer synthesis."""

    kind: Literal["answer_delta"]
    delta: str


class Completion(TypedDict):
    """Validated completion metadata emitted after answer streaming ends."""

    kind: Literal["completion"]
    completion: LLMStreamCompletion


type WorkflowCustomEvent = (
    Step
    | ThoughtSummary
    | ToolCallStart
    | ToolCallArgs
    | ToolCallEnd
    | ToolCallResult
    | Citations
    | AnswerDelta
    | Completion
)


class WorkflowCustomPart(TypedDict):
    """LangGraph v2 custom envelope emitted by this graph."""

    type: Literal["custom"]
    ns: tuple[str, ...]
    data: WorkflowCustomEvent
