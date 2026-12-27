"""Shared single-attempt structured LLM call helper for Balanced graph nodes."""

from dataclasses import dataclass
from time import monotonic
from typing import Literal

from pydantic import BaseModel

from app.core.ai.llm.models import ChatMessage
from app.core.ai.workflow.models import BalancedWorkflowDependencies
from app.core.exceptions import (
    AIProviderTimeoutException,
    StructuredOutputException,
    TransientAIServiceException,
)

type StructuredFailureReason = Literal[
    "timeout",
    "invalid_output",
    "transient_failure",
]


@dataclass(frozen=True, slots=True)
class StructuredCallSuccess[T: BaseModel]:
    """Validated structured output returned within the stage timeout."""

    value: T
    started: float


@dataclass(frozen=True, slots=True)
class StructuredCallFailure:
    """Recoverable failure classification for a structured LLM call."""

    reason: StructuredFailureReason
    started: float


type StructuredCallResult[T: BaseModel] = (
    StructuredCallSuccess[T] | StructuredCallFailure
)


def call_structured[T: BaseModel](
    *,
    deps: BalancedWorkflowDependencies,
    messages: list[ChatMessage],
    schema: type[T],
    timeout_seconds: float,
    max_output_tokens: int,
) -> StructuredCallResult[T]:
    """Run one deadline-bounded structured call and classify recoverable failures."""

    started = monotonic()
    timeout = min(deps.deadline.require_remaining(deps.lifecycle), timeout_seconds)
    result: StructuredCallResult[T]

    try:
        output = deps.llm_provider.generate_structured(
            messages,
            schema,
            lifecycle=deps.lifecycle,
            timeout_seconds=timeout,
            max_output_tokens=max_output_tokens,
        )
    except (TimeoutError, AIProviderTimeoutException):
        result = StructuredCallFailure(reason="timeout", started=started)
    except StructuredOutputException:
        result = StructuredCallFailure(reason="invalid_output", started=started)
    except TransientAIServiceException:
        result = StructuredCallFailure(reason="transient_failure", started=started)
    else:
        deps.deadline.require_remaining(deps.lifecycle)

        if monotonic() - started >= timeout:
            result = StructuredCallFailure(reason="timeout", started=started)
        else:
            result = StructuredCallSuccess(value=output, started=started)
    finally:
        deps.deadline.require_remaining(deps.lifecycle)

    return result
