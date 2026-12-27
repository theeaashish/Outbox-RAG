"""Retrieval node for the Balanced RAG workflow."""

import logging
from time import monotonic
from uuid import uuid4

from langgraph.runtime import Runtime

from app.core.ai.retrieval.models import RetrievedChunkDTO, deduplicate_chunks
from app.core.ai.workflow.balanced_graph.common import emit, query_key
from app.core.ai.workflow.models import BalancedWorkflowDependencies
from app.core.ai.workflow.state import BalancedRagState, RetrievalUpdate
from app.core.exceptions import (
    TransientAIServiceException,
    TransientDatabaseException,
)

logger = logging.getLogger(__package__)


def _search(
    state: BalancedRagState, deps: BalancedWorkflowDependencies, query: str
) -> list[RetrievedChunkDTO] | None:
    """Execute one detached source search and emit matching tool-call events."""

    call_id = str(uuid4())
    started = monotonic()

    emit(
        {
            "kind": "tool_call_start",
            "tool_call_id": call_id,
            "tool_call_name": "search_sources",
            "parent_message_id": str(deps.assistant_message_id),
        }
    )
    emit(
        {
            "kind": "tool_call_args",
            "tool_call_id": call_id,
            "args": {"query": query, "limit": deps.config.per_query_limit},
        }
    )
    emit({"kind": "tool_call_end", "tool_call_id": call_id})

    deps.deadline.require_remaining(deps.lifecycle)

    try:
        hits = deps.retrieve(
            query=query,
            user_id=state["user_id"],
            knowledge_base_id=state["knowledge_base_id"],
            config=deps.config,
            lifecycle=deps.lifecycle,
            deadline=deps.deadline,
        )
    except Exception as exc:
        deps.deadline.require_remaining(deps.lifecycle)
        emit(
            {
                "kind": "tool_call_result",
                "tool_call_id": call_id,
                "result": {"status": "error", "code": "search_unavailable"},
            }
        )

        elapsed_ms = round((monotonic() - started) * 1000, 2)
        transient = isinstance(
            exc, (TransientAIServiceException, TransientDatabaseException, TimeoutError)
        )

        if transient:
            logger.warning(
                "Planned knowledge base search failed; skipping query",
                extra={
                    "error_type": type(exc).__name__,
                    "is_transient": True,
                    "duration_ms": elapsed_ms,
                },
            )
            return None

        logger.error(
            "Planned knowledge base search failed unexpectedly",
            extra={
                "error_type": type(exc).__name__,
                "is_transient": False,
                "duration_ms": elapsed_ms,
            },
            exc_info=exc,
        )
        raise

    deps.deadline.require_remaining(deps.lifecycle)

    elapsed_ms = round((monotonic() - started) * 1000, 2)
    titles = list(dict.fromkeys(hit.document_title for hit in hits))[:5]
    emit(
        {
            "kind": "tool_call_result",
            "tool_call_id": call_id,
            "result": {"status": "ok", "matches": len(hits), "documents": titles},
        }
    )

    logger.debug(
        "Planned knowledge base search completed",
        extra={"result_count": len(hits), "duration_ms": elapsed_ms},
    )

    return hits


def retrieve_sources(
    state: BalancedRagState, runtime: Runtime[BalancedWorkflowDependencies]
) -> RetrievalUpdate:
    """Search planned queries, deduplicate chunks, and rank top evidence."""

    deps = runtime.context
    deps.deadline.require_remaining(deps.lifecycle)

    emit({"kind": "step_started", "step_name": "retrieving"})

    started = monotonic()
    is_refinement = state["hop_count"] > 0
    prior_searched = state.get("searched_queries", ())
    prior_succeeded = state.get("searches_succeeded", 0)
    prior_failed = state.get("searches_failed", 0)
    prior_seconds = state.get("retrieval_seconds", 0.0)

    hits: list[RetrievedChunkDTO] = list(state.get("retrieved_chunks", ()))
    searched: list[str] = []
    succeeded = 0

    for query in state["planned_queries"]:
        deps.deadline.require_remaining(deps.lifecycle)
        searched.append(query_key(query))
        result = _search(state, deps, query)

        if result is not None:
            succeeded += 1
            hits.extend(result)

    elapsed_ms = round((monotonic() - started) * 1000, 2)
    failed = len(searched) - succeeded

    if not succeeded and not is_refinement:
        logger.error(
            "All planned knowledge base searches failed",
            extra={"count": len(searched), "duration_ms": elapsed_ms},
        )
        raise TransientAIServiceException("All knowledge-base searches failed")

    ranked = sorted(
        deduplicate_chunks(hits),
        key=lambda hit: (-hit.similarity, hit.document_id, hit.chunk_index),
    )

    if is_refinement and failed:
        degraded_reason: str | None = "refinement_search_failure"
        logger.warning(
            "Refinement knowledge base search failed; keeping initial evidence",
            extra={
                "count": len(searched),
                "error_count": failed,
                "result_count": len(ranked),
                "duration_ms": elapsed_ms,
            },
        )
    elif failed:
        degraded_reason = "partial_search_failure"
        logger.warning(
            "Some planned knowledge base searches failed",
            extra={
                "count": len(searched),
                "error_count": failed,
                "result_count": len(ranked),
                "duration_ms": elapsed_ms,
            },
        )
    else:
        degraded_reason = state["degraded_reason"]
        logger.info(
            "Balanced retrieval completed",
            extra={
                "phase": "success",
                "count": len(searched),
                "result_count": len(ranked),
                "duration_ms": elapsed_ms,
            },
        )

    emit({"kind": "step_finished", "step_name": "retrieving"})

    return {
        "searched_queries": [*prior_searched, *searched],
        "retrieved_chunks": ranked[: deps.config.max_context_chunks],
        "degraded_reason": degraded_reason,
        "searches_failed": prior_failed + failed,
        "searches_succeeded": prior_succeeded + succeeded,
        "retrieval_seconds": prior_seconds + (monotonic() - started),
    }
