from __future__ import annotations

import time
from asyncio import CancelledError
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol
from uuid import UUID

from pydantic import BaseModel

from app.core.ai.llm.base import LLMProvider
from app.core.ai.retrieval.models import RetrievedChunkDTO
from app.core.config import Settings


class ChatEffort(StrEnum):
    """User-selectable reasoning and retrieval effort levels."""

    FAST = "fast"
    BALANCED = "balanced"
    DEEP = "deep"


class QueryPlanOutput(BaseModel):
    """Proposed standalone retrieval queries, which may be empty."""

    queries: list[str]


class RefinementOutput(BaseModel):
    """Optional query for one additional retrieval."""

    query: str | None = None


class WorkflowLifecycle(Protocol):
    """
    Minimal lifecycle contract exposed to workflow nodes.

    Matches the cooperative cancellation and stream-ownership surface of
    ``ChatStreamLifecycle`` without coupling the workflow layer to FastAPI or
    controller internals.
    """

    def accepts_provider_output(self) -> bool: ...

    def register_provider_stream(self, provider_stream: object) -> None: ...

    def close_provider_stream(self) -> None: ...

    def request_cancel(self) -> bool:
        """Request cooperative cancellation for the active workflow turn."""
        ...


@dataclass(frozen=True, slots=True)
class WorkflowDeadline:
    """
    Absolute generation deadline anchored to ``time.monotonic()``.

    All workflow stages and controller watchdogs for Balanced turns must derive
    timestamps from ``time.monotonic()`` so remaining budgets are comparable
    across threads and async boundaries.
    """

    generation_deadline: float

    @classmethod
    def from_timeout(
        cls,
        timeout_seconds: float,
        *,
        now: float | None = None,
    ) -> WorkflowDeadline:
        """Create a deadline ``timeout_seconds`` ahead of ``now`` (or monotonic now)."""
        base = time.monotonic() if now is None else now

        return cls(generation_deadline=base + max(0.0, timeout_seconds))

    def remaining_seconds(self, *, now: float | None = None) -> float:
        """Return remaining generation budget in seconds, clamped at zero."""
        current = time.monotonic() if now is None else now

        return max(0.0, self.generation_deadline - current)

    def is_expired(self, *, now: float | None = None) -> bool:
        """Return True when the generation deadline has elapsed."""
        return self.remaining_seconds(now=now) <= 0.0

    def require_remaining(self, lifecycle: WorkflowLifecycle) -> float:
        """Return remaining budget in seconds or raise on cancellation or expiry."""

        if not lifecycle.accepts_provider_output():
            raise CancelledError("Workflow turn was cancelled")

        remaining = self.remaining_seconds()

        if remaining <= 0:
            raise TimeoutError("Workflow exhausted the generation budget")

        return remaining

    def cap_timeout(
        self,
        stage_timeout_seconds: float,
        *,
        now: float | None = None,
    ) -> float:
        """Bound a stage-local timeout to the remaining generation budget."""
        if stage_timeout_seconds <= 0.0:
            return 0.0

        return min(stage_timeout_seconds, self.remaining_seconds(now=now))


@dataclass(frozen=True, slots=True)
class BalancedWorkflowConfig:
    """Immutable snapshot of Balanced workflow configuration for a single run."""

    max_hops: int
    max_planned_queries: int
    per_query_limit: int
    max_context_chunks: int
    max_context_characters: int
    min_sufficient_chunks: int
    min_top_similarity: float
    planner_timeout_seconds: float
    refiner_timeout_seconds: float
    embedding_timeout_seconds: float
    search_timeout_seconds: float
    planner_max_output_tokens: int
    refiner_max_output_tokens: int
    stream_max_buffered_characters: int

    def __post_init__(self) -> None:
        """Validate workflow bounds even when constructed outside ``Settings``."""
        bounds: tuple[tuple[str, int | float, int | float, int | float], ...] = (
            ("max_hops", self.max_hops, 0, 1),
            ("max_planned_queries", self.max_planned_queries, 1, 2),
            ("per_query_limit", self.per_query_limit, 1, 10),
            ("max_context_chunks", self.max_context_chunks, 1, 20),
            ("max_context_characters", self.max_context_characters, 500, 64_000),
            ("min_sufficient_chunks", self.min_sufficient_chunks, 1, 10),
            ("min_top_similarity", self.min_top_similarity, 0.0, 1.0),
            ("planner_timeout_seconds", self.planner_timeout_seconds, 1.0, 20.0),
            ("refiner_timeout_seconds", self.refiner_timeout_seconds, 1.0, 20.0),
            ("embedding_timeout_seconds", self.embedding_timeout_seconds, 1.0, 20.0),
            ("search_timeout_seconds", self.search_timeout_seconds, 1.0, 20.0),
            ("planner_max_output_tokens", self.planner_max_output_tokens, 64, 1024),
            ("refiner_max_output_tokens", self.refiner_max_output_tokens, 64, 1024),
        )
        for name, value, low, high in bounds:
            if not (low <= value <= high):
                raise ValueError(f"{name} must be between {low} and {high}")

        if self.stream_max_buffered_characters < 1:
            raise ValueError("stream_max_buffered_characters must be at least 1")

    @classmethod
    def from_settings(cls, app_settings: Settings) -> BalancedWorkflowConfig:
        """Build a run-scoped configuration snapshot from application settings."""
        return cls(
            stream_max_buffered_characters=app_settings.chat_stream_max_buffered_characters,
            max_hops=app_settings.balanced_max_hops,
            max_planned_queries=app_settings.balanced_max_planned_queries,
            per_query_limit=app_settings.balanced_per_query_limit,
            max_context_chunks=app_settings.balanced_max_context_chunks,
            max_context_characters=app_settings.balanced_max_context_characters,
            min_sufficient_chunks=app_settings.balanced_min_sufficient_chunks,
            min_top_similarity=app_settings.balanced_min_top_similarity,
            planner_timeout_seconds=app_settings.balanced_planner_timeout_seconds,
            refiner_timeout_seconds=app_settings.balanced_refiner_timeout_seconds,
            embedding_timeout_seconds=app_settings.balanced_embedding_timeout_seconds,
            search_timeout_seconds=app_settings.balanced_search_timeout_seconds,
            planner_max_output_tokens=app_settings.balanced_planner_max_output_tokens,
            refiner_max_output_tokens=app_settings.balanced_refiner_max_output_tokens,
        )


class WorkflowRetriever(Protocol):
    """A tenant-scoped search returning detached evidence."""

    def __call__(
        self,
        *,
        user_id: UUID,
        knowledge_base_id: UUID,
        query: str,
        config: BalancedWorkflowConfig,
        deadline: WorkflowDeadline,
        lifecycle: WorkflowLifecycle,
    ) -> list[RetrievedChunkDTO]:
        """Execute one tenant-scoped search and return detached chunk DTOs."""
        ...


@dataclass(frozen=True, slots=True)
class BalancedWorkflowDependencies:
    """
    Per-run dependencies injected into the Balanced workflow outside graph state.

    Keeping providers, lifecycle coordination, deadlines, and retrieval clients
    out of graph state preserves state serializability and avoids leaking ORM or
    HTTP abstractions into LangGraph nodes.
    """

    llm_provider: LLMProvider
    lifecycle: WorkflowLifecycle
    deadline: WorkflowDeadline
    assistant_message_id: UUID
    retrieve: WorkflowRetriever
    config: BalancedWorkflowConfig
