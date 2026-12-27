from __future__ import annotations

import contextlib
import logging
from collections.abc import Generator
from itertools import chain
from json import JSONDecodeError
from threading import Lock
from time import perf_counter
from typing import Any, ClassVar

import httpx
from google import genai
from google.genai import types
from google.genai.errors import APIError, UnknownApiResponseError
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, SecretStr

from app.core.ai._deadline_transport import (
    ProviderRequestDeadline,
    ProviderRequestLifecycle,
)
from app.core.ai._gemini_transport import (
    create_bounded_gemini_client,
    gemini_request_http_options,
)
from app.core.ai.classification import classify_ai_exception
from app.core.ai.llm._bounded_stream import (
    AnswerChunk,
    ProviderLLMStream,
    capture_stream_response,
    register_stream_response,
    stream_langchain_chunks,
)
from app.core.ai.llm._responses import (
    extract_answer_text,
    validate_request_budget,
    validate_structured_answer,
)
from app.core.ai.llm.base import LLMProvider
from app.core.ai.llm.models import (
    ChatMessage,
    LLMResponse,
    LLMStream,
    LLMUsage,
)
from app.core.config import settings
from app.core.exceptions import AIServiceException, TransientAIServiceException
from app.db.models.enums import MessageRole

logger = logging.getLogger(__name__)


class GeminiLLMProvider(LLMProvider):
    """Gemini implementation of the LLMProvider interface."""

    _ROLE_MAPPING: ClassVar[dict[MessageRole, type[BaseMessage]]] = {
        MessageRole.SYSTEM: SystemMessage,
        MessageRole.USER: HumanMessage,
        MessageRole.ASSISTANT: AIMessage,
    }

    _FINISH_REASON_MAP: ClassVar[dict[str, str]] = {
        "STOP": "stop",
        "LENGTH": "length",
        "MAX_TOKENS": "length",
        "SAFETY": "safety",
        "RECITATION": "safety",
        "BLOCKLIST": "safety",
        "PROHIBITED_CONTENT": "safety",
        "SPII": "safety",
        "LANGUAGE": "error",
        "MALFORMED_FUNCTION_CALL": "error",
        "UNEXPECTED_TOOL_CALL": "error",
        "OTHER": "error",
        "FINISH_REASON_UNSPECIFIED": "unknown",
    }

    def __init__(
        self,
        model_name: str | None = None,
        *,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        timeout: float | None = None,
    ) -> None:
        self._model_name = model_name or settings.gemini_chat_model
        self._api_key = SecretStr(settings.google_api_key)
        self._temperature = (
            settings.gemini_chat_temperature if temperature is None else temperature
        )
        self._max_output_tokens = (
            settings.gemini_chat_max_output_tokens
            if max_output_tokens is None
            else max_output_tokens
        )
        self._bounded_client_lock = Lock()
        self._bounded_sdk: genai.Client | None = None

        self._client = ChatGoogleGenerativeAI(
            model=self._model_name,
            api_key=self._api_key,
            temperature=self._temperature,
            max_output_tokens=self._max_output_tokens,
            timeout=timeout,
            client_args={"event_hooks": {"response": [register_stream_response]}},
        )

    @property
    def _bounded_client(self) -> genai.Client:
        with self._bounded_client_lock:
            if self._bounded_sdk is None:
                self._bounded_sdk = create_bounded_gemini_client(
                    self._api_key.get_secret_value(),
                    response_hook=register_stream_response,
                )
            return self._bounded_sdk

    def _bounded_request(
        self,
        messages: list[ChatMessage],
        timeout_seconds: float,
        max_output_tokens: int,
    ) -> tuple[list[types.Content], types.GenerateContentConfig]:
        validate_request_budget(timeout_seconds, max_output_tokens)
        http_options = gemini_request_http_options(timeout_seconds)

        instructions: list[types.Part] = []
        contents: list[types.Content] = []
        for message in messages:
            part = types.Part(text=message.content)
            if message.role == MessageRole.SYSTEM:
                instructions.append(part)
            else:
                role = "model" if message.role == MessageRole.ASSISTANT else "user"
                contents.append(types.Content(role=role, parts=[part]))

        model_id = self._model_name.removeprefix("models/")
        return contents, types.GenerateContentConfig(
            system_instruction=types.Content(parts=instructions)
            if instructions
            else None,
            # These models use fixed sampling settings.
            temperature=None
            if model_id in {"gemini-3.5-flash-lite", "gemini-3.6-flash"}
            else self._temperature,
            max_output_tokens=max_output_tokens,
            thinking_config=types.ThinkingConfig(include_thoughts=False)
            if model_id.startswith(("gemini-2.5", "gemini-3"))
            else None,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                disable=True
            ),
            http_options=http_options,
        )

    def generate_structured[T: BaseModel](
        self,
        messages: list[ChatMessage],
        schema: type[T],
        *,
        timeout_seconds: float,
        max_output_tokens: int,
        lifecycle: ProviderRequestLifecycle | None = None,
    ) -> T:
        """Generate and validate a structured JSON response within a deadline."""

        logger.info(
            "Generating structured response",
            extra={"phase": "start", "model": self._model_name},
        )
        started = perf_counter()

        contents, config = self._bounded_request(
            messages, timeout_seconds, max_output_tokens
        )

        config.response_mime_type = "application/json"
        config.response_json_schema = schema.model_json_schema()

        try:
            with ProviderRequestDeadline(timeout_seconds).activate(lifecycle):
                response = self._bounded_client.models.generate_content(
                    model=self._model_name, contents=contents, config=config
                )

        except (
            APIError,
            httpx.RequestError,
            JSONDecodeError,
            UnknownApiResponseError,
        ) as exc:
            classified = classify_ai_exception(exc)

            logger.warning(
                "Structured LLM request failed",
                extra={
                    "model": self._model_name,
                    "error_type": type(exc).__name__,
                    "is_transient": isinstance(classified, TransientAIServiceException),
                    "duration_ms": round((perf_counter() - started) * 1000, 2),
                },
            )
            raise classified from exc

        answer, finish_reason, _ = self._answer_chunk(response)
        result = validate_structured_answer(schema, answer, finish_reason)

        logger.info(
            "Structured response generated",
            extra={
                "phase": "success",
                "model": self._model_name,
                "finish_reason": finish_reason,
                "duration_ms": round((perf_counter() - started) * 1000, 2),
            },
        )

        return result

    def generate(self, messages: list[ChatMessage]) -> LLMResponse:
        """Generate an assistant response."""

        logger.info(
            "Generating response", extra={"phase": "start", "model": self._model_name}
        )
        started = perf_counter()
        try:
            langchain_messages = self._to_langchain_messages(messages)

            response = self._client.invoke(langchain_messages)

        except AIServiceException:
            raise

        except Exception as exc:
            logger.exception(
                "LLM generation failed.",
                extra={"model": self._model_name, "message_count": len(messages)},
            )
            raise classify_ai_exception(
                exc,
                transient_message="LLM generation temporarily unavailable",
                permanent_message="Failed to generate LLM response",
            ) from exc

        llm_response = self._to_response(response)

        if llm_response.finish_reason == "safety":
            logger.warning(
                "LLM generation blocked by safety filters",
                extra={"model": self._model_name, "message_count": len(messages)},
            )
            raise AIServiceException("LLM generation blocked by safety filters")

        if llm_response.finish_reason == "error":
            logger.error(
                "LLM generation ended with error finish reason",
                extra={"model": self._model_name, "message_count": len(messages)},
            )
            raise AIServiceException("LLM generation failed")

        if llm_response.finish_reason not in {"stop", "length"}:
            logger.error(
                "LLM generation ended with unexpected finish reason",
                extra={
                    "model": self._model_name,
                    "message_count": len(messages),
                    "finish_reason": llm_response.finish_reason,
                },
            )
            raise AIServiceException(
                "LLM generation completed with unaccepted finish reason"
            )

        logger.info(
            "LLM response generated",
            extra={
                **self._response_log_extra(llm_response, len(messages)),
                "phase": "success",
                "duration_ms": round((perf_counter() - started) * 1000, 2),
            },
        )

        return llm_response

    def stream(
        self, messages: list[ChatMessage], *, timeout_seconds: float | None = None
    ) -> LLMStream:
        """Stream Gemini output as normalized provider-neutral events."""

        logger.info(
            "Streaming response", extra={"phase": "start", "model": self._model_name}
        )
        if timeout_seconds is not None:
            contents, config = self._bounded_request(
                messages, timeout_seconds, self._max_output_tokens
            )
            return ProviderLLMStream(
                self._bounded_chunks(contents, config),
                model=self._model_name,
                deadline=ProviderRequestDeadline(timeout_seconds),
            )

        try:
            langchain_messages = self._to_langchain_messages(messages)
            source = self._client.stream(langchain_messages)
        except AIServiceException:
            raise
        except Exception as exc:
            logger.exception(
                "LLM stream initialization failed",
                extra={"model": self._model_name, "message_count": len(messages)},
            )
            raise classify_ai_exception(
                exc,
                transient_message="LLM stream temporarily unavailable",
                permanent_message="Failed to start LLM stream",
            ) from exc

        return stream_langchain_chunks(
            source,
            model=self._model_name,
            message_count=len(messages),
            normalize_finish_reason=self._normalize_finish_reason,
        )

    def _bounded_chunks(
        self, contents: list[types.Content], config: types.GenerateContentConfig
    ) -> Generator[AnswerChunk, None, None]:
        try:
            with contextlib.ExitStack() as cleanup:
                chunks = self._bounded_client.models.generate_content_stream(
                    model=self._model_name, contents=contents, config=config
                )
                close = getattr(chunks, "close", None)
                if callable(close):
                    cleanup.callback(close)

                # The locked SDK's iterator does not close its HTTP response on
                # early exit. Capture that response while the first read opens it.
                with capture_stream_response(cleanup):
                    first = next(chunks, None)

                if first is not None:
                    for response in chain((first,), chunks):
                        yield self._answer_chunk(response)
        except (
            APIError,
            httpx.RequestError,
            JSONDecodeError,
            UnknownApiResponseError,
        ) as exc:
            classified = classify_ai_exception(exc)

            logger.error(
                "Bounded LLM stream failed",
                extra={
                    "model": self._model_name,
                    "error_type": type(exc).__name__,
                    "is_transient": isinstance(classified, TransientAIServiceException),
                },
            )
            raise classified from exc

    def _answer_chunk(self, response: types.GenerateContentResponse) -> AnswerChunk:
        candidate = response.candidates[0] if response.candidates else None
        feedback = response.prompt_feedback
        reason = None
        answer = ""
        if feedback and feedback.block_reason not in {
            None,
            types.BlockedReason.BLOCKED_REASON_UNSPECIFIED,
        }:
            reason = "safety"
        elif candidate:
            if candidate.finish_reason:
                reason = self._normalize_finish_reason(candidate.finish_reason.value)
            parts = candidate.content.parts if candidate.content else None
            answer = "".join(
                part.text
                for part in parts or ()
                if isinstance(part.text, str)
                and (part.thought is None or part.thought is False)
            )
        metadata = response.usage_metadata
        usage = None
        if metadata is not None:
            output = metadata.candidates_token_count
            if metadata.thoughts_token_count is not None:
                output = (output or 0) + metadata.thoughts_token_count
            usage = LLMUsage(
                prompt_tokens=metadata.prompt_token_count,
                completion_tokens=output,
                total_tokens=metadata.total_token_count,
            )
        return answer, reason, usage

    def _to_langchain_messages(self, messages: list[ChatMessage]) -> list[BaseMessage]:
        """Convert domain messages into LangChain messages."""

        converted: list[BaseMessage] = []

        for message in messages:
            message_cls = self._ROLE_MAPPING.get(message.role)

            if message_cls is None:
                raise AIServiceException(f"Unsupported message role: {message.role}")

            converted.append(message_cls(content=message.content))

        return converted

    @staticmethod
    def _to_usage(usage_metadata: dict[str, Any] | None) -> LLMUsage | None:
        """Convert Gemini usage metadata into the domain model."""

        if usage_metadata is None:
            return None

        return LLMUsage(
            prompt_tokens=usage_metadata.get("input_tokens"),
            completion_tokens=usage_metadata.get("output_tokens"),
            total_tokens=usage_metadata.get("total_tokens"),
        )

    def _to_response(self, response: AIMessage) -> LLMResponse:
        """Convert a LangChain response into the domain response."""

        return LLMResponse(
            content=self._extract_text(response.content),
            model=self._model_name,
            finish_reason=self._normalize_finish_reason(
                self._extract_finish_reason(
                    getattr(response, "response_metadata", None)
                )
            ),
            usage=self._to_usage(getattr(response, "usage_metadata", None)),
        )

    def _response_log_extra(
        self, response: LLMResponse, message_count: int
    ) -> dict[str, Any]:
        """Build structured log context for a generated response."""

        extra: dict[str, Any] = {
            "model": self._model_name,
            "message_count": message_count,
            "finish_reason": response.finish_reason,
        }

        if response.usage:
            extra.update(
                prompt_tokens=response.usage.prompt_tokens,
                completion_tokens=response.usage.completion_tokens,
                total_tokens=response.usage.total_tokens,
            )

        return extra

    @staticmethod
    def _extract_finish_reason(metadata: dict[str, Any] | None) -> str:
        """Extract the finish reason from LangChain response metadata."""

        return str((metadata or {}).get("finish_reason", "unknown"))

    @classmethod
    def _normalize_finish_reason(cls, finish_reason: str) -> str:
        """Map vendor finish reasons onto the controlled stream vocabulary."""

        return cls._FINISH_REASON_MAP.get(finish_reason.upper(), "unknown")

    _extract_text = staticmethod(extract_answer_text)
