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

type RefinerOutcome = Literal[
    "skipped_disabled",
    "skipped_exhausted",
    "skipped_sufficient",
    "refined",
    "no_query",
    "invalid_query",
    "duplicate_query",
    "invalid_output",
    "timeout",
    "transient_failure",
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


class RefinementUpdate(Degradation):
    """State patch emitted by the refinement-evaluation node."""

    refiner_attempts: int
    refiner_outcome: RefinerOutcome
    refiner_seconds: float


class SynthesisUpdate(TypedDict):
    """State patch emitted by the answer-synthesis node."""

    synthesis_attempts: int


class BalancedRagState(
    BalancedRagInput, PlanUpdate, RetrievalUpdate, RefinementUpdate, SynthesisUpdate
):
    """Detached turn input and the outputs of the Balanced RAG graph nodes."""
