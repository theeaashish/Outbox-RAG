"""Streaming answer validation shared by chat and Balanced RAG workflows."""

from app.core.ai.llm.models import LLMStreamCompletion
from app.core.exceptions import AIServiceException


class AnswerStreamValidator:
    """Validate one provider stream without buffering text or claiming the turn."""

    def __init__(self, max_characters: int) -> None:
        """Initialize character limits and stream completion tracking state."""

        self._max_characters = max_characters
        self.characters = 0
        self._has_answer = False
        self.completion: LLMStreamCompletion | None = None

    def add_delta(self, content: str) -> None:
        """Validate a delta from the LLM stream."""

        if self.completion is not None:
            raise AIServiceException("LLM emitted content after completion")

        if self.characters + len(content) > self._max_characters:
            raise AIServiceException(
                "LLM response exceeded output limit", code="OUTPUT_LIMIT"
            )

        self.characters += len(content)
        self._has_answer = self._has_answer or bool(content.strip())

    def add_completion(self, completion: LLMStreamCompletion) -> None:
        """Validate a completion event from the LLM stream."""

        if self.completion is not None:
            raise AIServiceException("LLM emitted multiple completion events")

        self.completion = completion

    def finish(self) -> LLMStreamCompletion:
        """Finalize the stream validation and return the completion."""

        if self.completion is None:
            raise AIServiceException("LLM stream ended without completion")

        if not self.completion.successful:
            raise AIServiceException("LLM stream ended unsuccessfully")

        if not self._has_answer:
            raise AIServiceException("LLM returned an empty response")

        return self.completion
