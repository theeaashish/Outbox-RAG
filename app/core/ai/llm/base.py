from __future__ import annotations

from abc import ABC, abstractmethod

from pydantic import BaseModel

from app.core.ai.llm.models import ChatMessage, LLMResponse, LLMStream


class LLMProvider(ABC):
    """Abstract interface for chat language models."""

    @abstractmethod
    def generate(
        self,
        messages: list[ChatMessage],
    ) -> LLMResponse:
        """
        Generate an assistant response for the supplied chat messages.
        """
        raise NotImplementedError

    @abstractmethod
    def generate_structured[T: BaseModel](
        self,
        messages: list[ChatMessage],
        schema: type[T],
        *,
        timeout_seconds: float,
        max_output_tokens: int,
    ) -> T:
        """Validate a structured response from a single bounded provider attempt."""
        raise NotImplementedError

    @abstractmethod
    def stream(
        self,
        messages: list[ChatMessage],
        *,
        timeout_seconds: float | None = None,
    ) -> LLMStream:
        """Stream an answer, using one attempt and bounded I/O if given a timeout."""
        raise NotImplementedError
