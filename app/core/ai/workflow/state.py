"""State schemas for the standalone Balanced RAG LangGraph workflow."""

from typing import Literal, TypedDict
from uuid import UUID

from app.core.ai.llm.models import ChatMessage
from app.core.ai.retrieval.models import RetrievedChunkDTO


class BalancedRagInput(TypedDict):
    """Turn-scoped inputs passed into the Balanced RAG workflow."""

    user_id: UUID
    knowledge_base_id: UUID
    conversation_id: UUID
    model_id: str | None
    user_query: str
    history: list[ChatMessage]


type PlannerOutcome = Literal[
    "ok", "empty_plan", "invalid_output", "timeout", "transient_failure"
]


class Degradation(TypedDict):
    """Optional degradation marker recorded when a node falls back."""

    degraded_reason: str | None


class PlanUpdate(Degradation):
    """State patch emitted by the query-planning node."""

    planned_queries: list[str]
    hop_count: int
    planner_attempts: int
    planner_outcome: PlannerOutcome
    planner_seconds: float


class RetrievalUpdate(Degradation):
    """State patch emitted by the source-retrieval node."""

    searched_queries: list[str]
    retrieved_chunks: list[RetrievedChunkDTO]
    retrieval_seconds: float
    searches_succeeded: int
    searches_failed: int


class SynthesisUpdate(TypedDict):
    """State patch emitted by the answer-synthesis node."""

    synthesis_attempts: int


class BalancedRagState(BalancedRagInput, PlanUpdate, RetrievalUpdate, SynthesisUpdate):
    """Detached turn input and the outputs of the three sequential nodes."""
