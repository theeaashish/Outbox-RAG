"""Shared event emission and query normalization helpers for the Balanced graph."""

from langgraph.config import get_stream_writer

from app.core.ai.workflow.events import WorkflowCustomEvent


def emit(event: WorkflowCustomEvent) -> None:
    """Write a custom workflow event to the active LangGraph stream writer."""

    get_stream_writer()(event)


def query_key(query: str) -> str:
    """Normalize a query string into a case-folded whitespace-collapsed key."""

    return " ".join(query.casefold().split())


def normalize_candidate(candidate: str) -> tuple[str, str] | None:
    """Trim and validate a generated query, returning ``(query, key)`` if usable."""

    query = candidate.strip()
    key = query_key(query)

    if not key or len(query) > 300:
        return None

    return query, key
