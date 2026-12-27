from __future__ import annotations

import contextlib
import json
import logging
from collections.abc import Generator
from threading import Lock
from time import perf_counter
from typing import Any, ClassVar, Literal
from weakref import finalize

import groq
import httpx
from groq.types.chat import ChatCompletionMessageParam
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel, SecretStr

from app.core.ai._deadline_transport import (
    DeadlineHTTPTransport,
    ProviderRequestCancelled,
    ProviderRequestDeadline,
    ProviderRequestLifecycle,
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
from app.core.exceptions import (
    AIServiceException,
    StructuredOutputException,
    TransientAIServiceException,
)
from app.db.models.enums import MessageRole

logger = logging.getLogger(__name__)


class GroqLLMProvider(LLMProvider):
    """Groq implementation of the LLMProvider interface."""

    _ROLE_MAPPING: ClassVar[dict[MessageRole, type[BaseMessage]]] = {
        MessageRole.SYSTEM: SystemMessage,
        MessageRole.USER: HumanMessage,
        MessageRole.ASSISTANT: AIMessage,
    }

    _FINISH_REASON_MAP: ClassVar[dict[str, str]] = {
        "stop": "stop",
        "STOP": "stop",
        "length": "length",
        "MAX_TOKENS": "length",
        "max_tokens": "length",
        "content_filter": "safety",
        "safety": "safety",
        "OTHER": "error",
        "other": "error",
        "error": "error",
    }

    def __init__(
        self,
        model_name: str | None = None,
        *,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        timeout: float | None = None,
    ) -> None:
        self._model_name = model_name or settings.groq_chat_model
        self._api_key = SecretStr(settings.groq_api_key)
        self._temperature = (
            settings.groq_chat_temperature if temperature is None else temperature
        )
        self._max_output_tokens = (
            settings.groq_chat_max_output_tokens
            if max_output_tokens is None
            else max_output_tokens
        )
        self._bounded_client_lock = Lock()
        self._bounded_sdk: groq.Groq | None = None
        is_gpt_oss = self._model_name.startswith("openai/gpt-oss-")
        # GPT-OSS uses a separate reasoning field and rejects reasoning_format.
        self._include_reasoning = False if is_gpt_oss else groq.omit
        self._reasoning_format: Literal["hidden"] | None = (
            "hidden"
            if self._model_name.startswith(("qwen/qwen3", "deepseek-r1"))
            else None
        )

        http_client = groq.DefaultHttpxClient(
            event_hooks={"response": [register_stream_response]},
        )
        try:
            self._client = ChatGroq(
                model=self._model_name,
                api_key=self._api_key,
                temperature=self._temperature,
                max_tokens=self._max_output_tokens,
                reasoning_format=self._reasoning_format,
                model_kwargs=({"include_reasoning": False} if is_gpt_oss else {}),
                timeout=timeout,
                http_client=http_client,
            )
        except BaseException:
            http_client.close()
            raise
        finalize(self._client, http_client.close)

    @property
    def _bounded_client(self) -> groq.Groq:
        with self._bounded_client_lock:
            if self._bounded_sdk is not None:
                return self._bounded_sdk

            http_client = groq.DefaultHttpxClient(
                follow_redirects=False,
                event_hooks={"response": [register_stream_response]},
                transport=DeadlineHTTPTransport(),
            )
            try:
                client = groq.Groq(
                    api_key=self._api_key.get_secret_value(),
                    max_retries=0,
                    http_client=http_client,
                )
            except BaseException:
                http_client.close()
                raise
            finalize(client, http_client.close)
            self._bounded_sdk = client
            return client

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

        validate_request_budget(timeout_seconds, max_output_tokens)
        instructions: ChatCompletionMessageParam = {
            "role": "system",
            "content": (
                "Return only a JSON object conforming to this JSON Schema. "
                "Do not include Markdown or additional commentary.\n"
                + json.dumps(schema.model_json_schema())
            ),
        }

        try:
            with ProviderRequestDeadline(timeout_seconds).activate(lifecycle):
                response = self._bounded_client.chat.completions.create(
                    model=self._model_name,
                    messages=[instructions, *self._to_groq_messages(messages)],
                    temperature=self._temperature,
                    max_completion_tokens=max_output_tokens,
                    timeout=timeout_seconds,
                    response_format={"type": "json_object"},
                    include_reasoning=self._include_reasoning,
                    reasoning_format=self._reasoning_format
                    if self._reasoning_format is not None
                    else groq.omit,
                    reasoning_effort="low"
                    if self._include_reasoning is False
                    else groq.omit,
                )
        except groq.BadRequestError as exc:
            error = exc.body.get("error") if isinstance(exc.body, dict) else None

            if isinstance(error, dict) and error.get("code") == "json_validate_failed":
                logger.warning(
                    "Structured LLM request returned invalid JSON",
                    extra={
                        "model": self._model_name,
                        "error_code": "json_validate_failed",
                        "duration_ms": round((perf_counter() - started) * 1000, 2),
                    },
                )
                raise StructuredOutputException(
                    "Groq could not generate valid JSON"
                ) from exc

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
        except (groq.GroqError, httpx.RequestError, json.JSONDecodeError) as exc:
            if isinstance(exc.__cause__, ProviderRequestCancelled):
                logger.debug(
                    "Structured LLM request cancelled",
                    extra={"model": self._model_name},
                )
                raise exc.__cause__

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

        choice = response.choices[0] if response.choices else None
        finish_reason = (
            self._normalize_finish_reason(choice.finish_reason) if choice else None
        )
        result = validate_structured_answer(
            schema,
            extract_answer_text(choice.message.content) if choice else "",
            finish_reason,
        )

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
        """Stream Groq output as normalized provider-neutral events."""
        logger.info(
            "Streaming response", extra={"phase": "start", "model": self._model_name}
        )
        if timeout_seconds is not None:
            validate_request_budget(timeout_seconds, self._max_output_tokens)
            return ProviderLLMStream(
                self._bounded_chunks(self._to_groq_messages(messages), timeout_seconds),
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
        self, messages: list[ChatCompletionMessageParam], timeout_seconds: float
    ) -> Generator[AnswerChunk, None, None]:
        try:
            with contextlib.ExitStack() as cleanup:
                # The raw response may be open before the SDK returns its stream.
                with capture_stream_response(cleanup):
                    stream = self._bounded_client.chat.completions.create(
                        model=self._model_name,
                        messages=messages,
                        temperature=self._temperature,
                        max_completion_tokens=self._max_output_tokens,
                        timeout=timeout_seconds,
                        include_reasoning=self._include_reasoning,
                        reasoning_format=self._reasoning_format
                        if self._reasoning_format is not None
                        else groq.omit,
                        stream=True,
                    )
                for chunk in cleanup.enter_context(stream):
                    choice = chunk.choices[0] if chunk.choices else None
                    metadata = chunk.usage or (
                        chunk.x_groq.usage if chunk.x_groq else None
                    )
                    usage = (
                        LLMUsage(
                            prompt_tokens=metadata.prompt_tokens,
                            completion_tokens=metadata.completion_tokens,
                            total_tokens=metadata.total_tokens,
                        )
                        if metadata is not None
                        else None
                    )
                    answer = extract_answer_text(choice.delta.content) if choice else ""
                    reason = (
                        self._normalize_finish_reason(choice.finish_reason)
                        if choice and choice.finish_reason is not None
                        else None
                    )
                    yield answer, reason, usage
        except (groq.GroqError, httpx.RequestError, json.JSONDecodeError) as exc:
            if isinstance(exc.__cause__, ProviderRequestCancelled):
                logger.debug(
                    "Bounded LLM stream cancelled",
                    extra={"model": self._model_name},
                )
                raise exc.__cause__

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

    @staticmethod
    def _to_groq_messages(
        messages: list[ChatMessage],
    ) -> list[ChatCompletionMessageParam]:
        converted: list[ChatCompletionMessageParam] = []
        for message in messages:
            match message.role:
                case MessageRole.SYSTEM:
                    converted.append({"role": "system", "content": message.content})
                case MessageRole.USER:
                    converted.append({"role": "user", "content": message.content})
                case MessageRole.ASSISTANT:
                    converted.append({"role": "assistant", "content": message.content})
        return converted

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
        """Convert Groq usage metadata into the domain model."""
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
        return cls._FINISH_REASON_MAP.get(finish_reason, "unknown")

    _extract_text = staticmethod(extract_answer_text)
