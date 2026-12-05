from __future__ import annotations

from asyncio import CancelledError
from time import monotonic
from uuid import UUID

from sqlalchemy.orm import Session

from app.core.ai.embeddings.base import EmbeddingGenerator
from app.core.ai.retrieval.models import RetrievedChunkDTO
from app.core.ai.workflow.models import (
    BalancedWorkflowConfig,
    WorkflowDeadline,
    WorkflowLifecycle,
)
from app.core.config import settings
from app.core.exceptions import ValidationException
from app.db.bounded_read import run_bounded_read
from app.repositories.document_chunk import DocumentChunkRepository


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

    def check_turn() -> None:
        if not lifecycle.accepts_provider_output():
            raise CancelledError("Retrieval turn was cancelled")
        if deadline.is_expired():
            raise TimeoutError("Retrieval exhausted the generation budget")

    check_turn()

    try:
        embedding = embedding_generator.embed_query(
            query,
            timeout_seconds=deadline.cap_timeout(config.embedding_timeout_seconds),
        )
    finally:
        check_turn()

    def search(db: Session) -> list[RetrievedChunkDTO]:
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
            deadline=now + deadline.cap_timeout(config.search_timeout_seconds, now=now),
        )
    finally:
        check_turn()
