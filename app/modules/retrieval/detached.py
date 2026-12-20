from __future__ import annotations

from functools import partial
from time import monotonic
from uuid import UUID

from sqlalchemy.orm import Session

from app.core.ai.embeddings.base import EmbeddingGenerator
from app.core.ai.retrieval.models import RetrievedChunkDTO
from app.core.ai.workflow.models import (
    BalancedWorkflowConfig,
    WorkflowDeadline,
    WorkflowLifecycle,
    WorkflowRetriever,
)
from app.core.config import settings
from app.core.exceptions import ValidationException
from app.db.bounded_read import run_bounded_read
from app.repositories.document_chunk import DocumentChunkRepository


def build_retriever(embedding_generator: EmbeddingGenerator) -> WorkflowRetriever:
    """Bind the embedding client outside the graph."""
    return partial(retrieve_detached, embedding_generator=embedding_generator)


def retrieve_detached(
    *,
    user_id: UUID,
    knowledge_base_id: UUID,
    query: str,
    embedding_generator: EmbeddingGenerator,
    config: BalancedWorkflowConfig,
    deadline: WorkflowDeadline,
    lifecycle: WorkflowLifecycle,
) -> list[RetrievedChunkDTO]:
    """Run one Balanced search for an already prepared knowledge-base scope."""

    if not isinstance(query, str) or not (query := query.strip()):
        raise ValidationException("Query must not be empty or whitespace-only")

    remaining = deadline.require_remaining(lifecycle)

    try:
        embedding = embedding_generator.embed_query(
            query,
            timeout_seconds=min(config.embedding_timeout_seconds, remaining),
        )
    finally:
        deadline.require_remaining(lifecycle)

    def search(db: Session) -> list[RetrievedChunkDTO]:
        """Execute similarity search and detach chunk records into DTOs."""

        deadline.require_remaining(lifecycle)
        hits = DocumentChunkRepository(db=db).search_similar(
            user_id=user_id,
            knowledge_base_id=knowledge_base_id,
            embedding=embedding,
            limit=config.per_query_limit,
            threshold=settings.similarity_threshold,
        )

        return [RetrievedChunkDTO.from_retrieved_chunk(hit) for hit in hits]

    try:
        now = monotonic()

        return run_bounded_read(
            search,
            before_execute=lambda: deadline.require_remaining(lifecycle),
            deadline=now + deadline.cap_timeout(config.search_timeout_seconds, now=now),
        )
    finally:
        deadline.require_remaining(lifecycle)
