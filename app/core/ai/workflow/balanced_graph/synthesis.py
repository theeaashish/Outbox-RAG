"""Answer synthesis node for the Balanced RAG workflow."""

import logging
from time import monotonic

from langgraph.runtime import Runtime

from app.core.ai.context.assembler import ContextAssembler
from app.core.ai.llm.models import ChatMessage, LLMStreamCompletion, LLMStreamDelta
from app.core.ai.llm.validation import AnswerStreamValidator
from app.core.ai.prompting.rag import RAGPromptBuilder
from app.core.ai.workflow.balanced_graph.common import emit
from app.core.ai.workflow.models import BalancedWorkflowDependencies
from app.core.ai.workflow.state import BalancedRagState, SynthesisUpdate
from app.db.models.enums import MessageRole

logger = logging.getLogger(__package__)


def _stream_answer(
    messages: list[ChatMessage], deps: BalancedWorkflowDependencies
) -> LLMStreamCompletion:
    """Stream answer deltas from the provider while enforcing limits and completion."""

    remaining = deps.deadline.require_remaining(deps.lifecycle)

    try:
        stream = deps.llm_provider.stream(messages, timeout_seconds=remaining)
        deps.lifecycle.register_provider_stream(stream)

        validator = AnswerStreamValidator(deps.config.stream_max_buffered_characters)
        while True:
            deps.deadline.require_remaining(deps.lifecycle)
            event = next(stream, None)
            deps.deadline.require_remaining(deps.lifecycle)

            if event is None:
                break

            if isinstance(event, LLMStreamDelta):
                if not event.content:
                    continue

                validator.add_delta(event.content)
                emit({"kind": "answer_delta", "delta": event.content})
            else:
                validator.add_completion(event)
    finally:
        deps.lifecycle.close_provider_stream()
        deps.deadline.require_remaining(deps.lifecycle)

    return validator.finish()


def synthesize(
    state: BalancedRagState, runtime: Runtime[BalancedWorkflowDependencies]
) -> SynthesisUpdate:
    """Assemble retrieved context, stream the grounded answer, and emit citations."""

    deps = runtime.context
    deps.deadline.require_remaining(deps.lifecycle)

    context = ContextAssembler(
        max_characters=deps.config.max_context_characters
    ).assemble(
        query=state["user_query"],
        retrieved_chunks=state["retrieved_chunks"],
    )
    messages = RAGPromptBuilder().build(
        context=context, conversation=state["history"], user_query=state["user_query"]
    )

    if not context.has_evidence:
        logger.info(
            "No matching sources found; synthesizing answer without citations",
            extra={"context_count": 0},
        )
        messages[0] = ChatMessage(
            MessageRole.SYSTEM,
            messages[0].content
            + "\nNo sources were retrieved for this turn. State that the available documents do not supply "
            "the requested information. Do not invent knowledge-base evidence or include citations.",
        )

    emit({"kind": "citations", "context": context})
    emit({"kind": "step_started", "step_name": "synthesizing"})

    started = monotonic()
    logger.info(
        "Synthesizing grounded answer",
        extra={"phase": "start", "context_count": len(context.chunks)},
    )

    completion = _stream_answer(messages, deps)

    logger.info(
        "Answer synthesis completed",
        extra={
            "phase": "success",
            "finish_reason": completion.finish_reason,
            "duration_ms": round((monotonic() - started) * 1000, 2),
        },
    )

    emit({"kind": "step_finished", "step_name": "synthesizing"})
    emit({"kind": "completion", "completion": completion})

    return {"synthesis_attempts": 1}
