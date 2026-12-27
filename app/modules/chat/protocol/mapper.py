from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ag_ui.core.events import (
    CustomEvent,
    RunFinishedEvent,
    TokenUsage,
)

from app.core.ai.context.models import AssembledContext
from app.core.ai.llm.models import LLMUsage


def to_run_finished(
    *, run_id: str, thread_id: str, usage: LLMUsage | None = None
) -> RunFinishedEvent:
    """Create RUN_FINISHED AG-UI event mapping internal LLMUsage to TokenUsage[]."""
    token_usage: list[TokenUsage] | None = None
    if usage is not None:
        total = usage.total_tokens
        if usage.prompt_tokens is not None and usage.completion_tokens is not None:
            total = usage.prompt_tokens + usage.completion_tokens
        token_usage = [
            TokenUsage(
                input_tokens=usage.prompt_tokens,
                output_tokens=usage.completion_tokens,
                total_tokens=total,
            )
        ]
    return RunFinishedEvent(
        run_id=run_id,
        thread_id=thread_id,
        usage=token_usage,
    )


def to_metadata_event(*, conversation_id: str, source_count: int | None) -> CustomEvent:
    """Create CUSTOM metadata event."""

    if source_count is None:
        return CustomEvent(
            name="metadata",
            value={"conversationId": conversation_id, "effort": "balanced"},
        )

    return CustomEvent(
        name="metadata",
        value={
            "conversationId": conversation_id,
            "sourceCount": source_count,
        },
    )


def to_conversation_title_event(*, conversation_id: str, title: str) -> CustomEvent:
    """Create CUSTOM conversation.title event."""
    return CustomEvent(
        name="conversation.title",
        value={
            "conversationId": conversation_id,
            "title": title,
        },
    )


def to_citations_event(*, context: AssembledContext | None) -> CustomEvent:
    """
    Create CUSTOM citations event.

    Note:
        Inline citation pills use this lookup while text streams. Only the
        final persisted sources determine the cited count and drawer.
    """
    sources = (
        [
            {
                "citation": chunk.citation,
                "document_id": str(chunk.document_id),
                "document_name": chunk.document_name,
                "chunk_index": chunk.chunk_index,
                "score": chunk.similarity,
            }
            for chunk in context.chunks
        ]
        if context is not None
        else []
    )
    return CustomEvent(
        name="citations",
        value={"sources": sources},
    )


def to_sources_final_event(*, sources: Sequence[Any]) -> CustomEvent:
    """
    Create CUSTOM sources.final event.

    Emitted before TEXT_MESSAGE_END to provide the final settled source set
    with isCited status derived from persisted message sources.
    """
    return CustomEvent(
        name="sources.final",
        value={
            "sources": [
                {
                    "citation": s.citation_number,
                    "documentId": str(s.document_id)
                    if s.document_id is not None
                    else None,
                    "documentName": s.document_name_snapshot,
                    "chunkIndex": s.chunk_index_snapshot,
                    "score": s.retrieval_score,
                    "isCited": s.is_cited,
                }
                for s in sources
            ]
        },
    )
