from __future__ import annotations

import math

from pydantic import BaseModel, ValidationError

from app.core.exceptions import (
    AIProviderTimeoutException,
    AIServiceException,
    StructuredOutputException,
)


def extract_answer_text(content: object) -> str:
    """Read only strings and explicitly answer-text content blocks."""

    if isinstance(content, str):
        return content

    if not isinstance(content, list):
        return ""

    parts: list[str] = []

    for block in content:
        if isinstance(block, str):
            parts.append(block)

        elif (
            isinstance(block, dict)
            and block.get("type", "text") == "text"
            and block.get("thought", False) is False
        ):
            answer = block.get("text")
            if isinstance(answer, str):
                parts.append(answer)

    return "".join(parts)


def validate_request_budget(timeout_seconds: float, max_output_tokens: int) -> None:
    if not math.isfinite(timeout_seconds):
        raise ValueError("Provider timeout must be finite")

    if timeout_seconds <= 0:
        raise AIProviderTimeoutException("Provider time budget is exhausted")

    if max_output_tokens <= 0:
        raise ValueError("Provider output token budget must be positive")


def validate_structured_answer[T: BaseModel](
    schema: type[T], answer: str, finish_reason: str | None
) -> T:
    if finish_reason == "length":
        raise StructuredOutputException("Structured answer was truncated")

    if finish_reason not in {None, "stop"}:
        raise AIServiceException("Structured generation ended unsuccessfully")

    if not answer.strip():
        raise StructuredOutputException(
            "Structured generation returned an empty answer"
        )

    if finish_reason is None:
        raise StructuredOutputException(
            "Structured generation is missing its finish reason"
        )

    try:
        return schema.model_validate_json(answer, strict=True)

    except ValidationError as exc:
        raise StructuredOutputException("Structured answer failed validation") from exc
