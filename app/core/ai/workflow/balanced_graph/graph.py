"""Graph builder and synchronous streaming runner for the Balanced RAG workflow."""

import logging
from asyncio import CancelledError
from collections.abc import Generator
from typing import cast

from langgraph.errors import NodeCancelledError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import UpdatesStreamPart

from app.core.ai.workflow.balanced_graph.planning import plan_query
from app.core.ai.workflow.balanced_graph.refinement import evaluate_and_refine
from app.core.ai.workflow.balanced_graph.retrieval import retrieve_sources
from app.core.ai.workflow.balanced_graph.synthesis import synthesize
from app.core.ai.workflow.events import WorkflowCustomPart
from app.core.ai.workflow.models import BalancedWorkflowDependencies
from app.core.ai.workflow.state import BalancedRagInput, BalancedRagState

logger = logging.getLogger(__package__)

type BalancedGraph = CompiledStateGraph[
    BalancedRagState, BalancedWorkflowDependencies, BalancedRagInput, BalancedRagState
]


def build_balanced_graph() -> BalancedGraph:
    """Compile the Balanced RAG LangGraph with conditional one-hop refinement."""

    builder = StateGraph(
        BalancedRagState,
        context_schema=BalancedWorkflowDependencies,
        input_schema=BalancedRagInput,
    )
    builder.add_node("plan_query", plan_query)
    builder.add_node("retrieve_sources", retrieve_sources)
    builder.add_node("evaluate_and_refine", evaluate_and_refine)
    builder.add_node("synthesize", synthesize)
    builder.add_edge(START, "plan_query")
    builder.add_edge("plan_query", "retrieve_sources")
    builder.add_edge("retrieve_sources", "evaluate_and_refine")
    builder.add_edge("synthesize", END)

    return builder.compile()


def run_balanced_graph(
    graph: BalancedGraph, inputs: BalancedRagInput, deps: BalancedWorkflowDependencies
) -> Generator[WorkflowCustomPart | UpdatesStreamPart]:
    """Stream v2 envelopes. Exhaustion leaves completion ownership with the caller."""

    deps.deadline.require_remaining(deps.lifecycle)

    parts = graph.stream(
        inputs, context=deps, stream_mode=["updates", "custom"], version="v2"
    )

    try:
        for part in parts:
            deps.deadline.require_remaining(deps.lifecycle)

            if part["type"] == "custom":
                yield cast(WorkflowCustomPart, part)
            elif part["type"] == "updates":
                yield part

        deps.deadline.require_remaining(deps.lifecycle)
    except NodeCancelledError as exc:
        logger.warning(
            "Balanced workflow cancelled during execution",
            extra={"error_type": type(exc).__name__},
        )

        # LangGraph wraps cancellation raised inside a synchronous node.
        if isinstance(exc.__cause__, CancelledError):
            raise exc.__cause__ from None

        raise
    except GeneratorExit:
        logger.debug("Balanced workflow stream closed early by caller")

        # Interrupt a pending provider read before LangGraph joins its worker.
        deps.lifecycle.request_cancel()
        raise
    finally:
        deps.lifecycle.close_provider_stream()
        cast(Generator, parts).close()
