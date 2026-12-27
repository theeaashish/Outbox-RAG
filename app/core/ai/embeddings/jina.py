from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from contextlib import ExitStack
from threading import Lock
from time import perf_counter
from typing import Any, Final
from weakref import finalize

import httpx
from pydantic import SecretStr

from app.core.ai._deadline_transport import (
    DeadlineHTTPTransport,
    ProviderRequestDeadline,
)
from app.core.ai.classification import classify_ai_exception
from app.core.ai.embeddings.base import EmbeddingGenerator, validate_embedding_vector
from app.core.config import settings
from app.core.constants import EMBEDDING_DIMENSION
from app.core.exceptions import (
    AIProviderTimeoutException,
    AIServiceException,
    ValidationException,
)

logger = logging.getLogger(__name__)

_DEFAULT_BASE_URL: Final[str] = "https://api.jina.ai/v1/embeddings"
_DEFAULT_BATCH_SIZE: Final[int] = 64
_DEFAULT_TIMEOUT_SECONDS: Final[float] = 60.0


def _validate_request_timeout(timeout_seconds: float) -> None:
    if not math.isfinite(timeout_seconds):
        raise ValueError("Provider timeout must be finite")
    if timeout_seconds <= 0:
        raise AIProviderTimeoutException("Provider time budget is exhausted")


class _OwnedClients:
    """Own lazily created HTTP clients without retaining the generator in atexit."""

    def __init__(self, *, owns_client: bool, client: httpx.Client | None) -> None:
        self.lock = Lock()
        self.owns_client = owns_client
        self.client = client
        self.bounded_client: httpx.Client | None = None
        self.bounded_transport: DeadlineHTTPTransport | None = None

    def close(self) -> None:
        with self.lock:
            client = self.client if self.owns_client else None
            if self.owns_client:
                self.client = None
            bounded_client = self.bounded_client
            self.bounded_client = None
            bounded_transport = self.bounded_transport
            self.bounded_transport = None

            with ExitStack() as stack:
                if bounded_transport is not None:
                    stack.callback(bounded_transport.close)
                if bounded_client is not None:
                    stack.callback(bounded_client.close)
                if client is not None:
                    stack.callback(client.close)


class JinaEmbeddingGenerator(EmbeddingGenerator):
    """Embedding generator backed by the Jina AI embeddings REST API."""

    def __init__(
        self,
        *,
        api_key: SecretStr | str | None = None,
        model_name: str | None = None,
        base_url: str = _DEFAULT_BASE_URL,
        batch_size: int = _DEFAULT_BATCH_SIZE,
        timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS,
        client: httpx.Client | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be a finite positive number")

        self._model_name = model_name or settings.jina_embedding_model
        if api_key is None:
            self._api_key = settings.jina_api_key
        elif isinstance(api_key, SecretStr):
            self._api_key = api_key
        else:
            self._api_key = SecretStr(api_key)
        self._base_url = base_url
        self._batch_size = batch_size
        self._timeout_seconds = timeout_seconds

        self._clients = _OwnedClients(owns_client=client is None, client=client)

        if self._clients.owns_client:
            finalize(self, self._clients.close)

    def close(self) -> None:
        """Close any lazily-initialized HTTP clients owned by this generator."""
        self._clients.close()

    def _get_client(self) -> httpx.Client:
        with self._clients.lock:
            if self._clients.client is None:
                self._clients.client = httpx.Client(
                    timeout=httpx.Timeout(self._timeout_seconds)
                )
            return self._clients.client

    def _get_bounded_client(self) -> httpx.Client:
        with self._clients.lock:
            if self._clients.bounded_client is None:
                transport = DeadlineHTTPTransport()
                try:
                    client = httpx.Client(transport=transport)
                except BaseException:
                    transport.close()
                    raise
                self._clients.bounded_transport = transport
                self._clients.bounded_client = client
            return self._clients.bounded_client

    def _log_completion(self, started: float, count: int) -> None:
        """Log embedding completion duration and escalate to WARNING when slow."""
        duration = round((perf_counter() - started) * 1000, 2)
        slow = duration >= settings.log_slow_embedding_ms

        logger.log(
            logging.WARNING if slow else logging.INFO,
            "Embeddings generated slowly" if slow else "Embeddings generated",
            extra={
                "phase": "success",
                "model": self._model_name,
                "count": count,
                "duration_ms": duration,
            },
        )

    def _parse_response(self, payload: Any, expected_count: int) -> list[list[float]]:
        if not isinstance(payload, dict):
            raise AIServiceException("Provider returned invalid embedding response")

        data = payload.get("data")
        if not isinstance(data, list):
            raise AIServiceException("Provider returned invalid embedding batch format")

        if len(data) != expected_count:
            raise AIServiceException(
                f"Embedding batch cardinality mismatch: expected {expected_count} embeddings, "
                f"got {len(data)}"
            )

        ordered: list[list[float] | None] = [None] * expected_count
        for item in data:
            if not isinstance(item, dict):
                raise AIServiceException("Provider returned malformed embedding item")
            idx = item.get("index")
            if (
                isinstance(idx, bool)
                or not isinstance(idx, int)
                or not (0 <= idx < expected_count)
                or ordered[idx] is not None
            ):
                raise AIServiceException(
                    f"Provider returned invalid embedding index: {idx!r}"
                )
            ordered[idx] = validate_embedding_vector(item.get("embedding"))

        if any(vec is None for vec in ordered):
            raise AIServiceException("Provider returned incomplete embedding batch")

        return [vec for vec in ordered if vec is not None]

    def _request_batch(
        self,
        texts: list[str],
        *,
        task: str,
        timeout_seconds: float | None = None,
    ) -> list[list[float]]:
        api_key = self._api_key.get_secret_value().strip()
        if not api_key:
            raise AIServiceException("Jina API key is not configured")

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        body: dict[str, Any] = {
            "model": self._model_name,
            "task": task,
            "dimensions": EMBEDDING_DIMENSION,
            "input": texts,
        }

        if timeout_seconds is None:
            response = self._get_client().post(
                self._base_url, headers=headers, json=body
            )
        else:
            _validate_request_timeout(timeout_seconds)
            deadline = ProviderRequestDeadline(timeout_seconds)
            client = self._get_bounded_client()
            request_timeout = httpx.Timeout(max(timeout_seconds, 0.001))
            with deadline.activate():
                response = client.post(
                    self._base_url,
                    headers=headers,
                    json=body,
                    timeout=request_timeout,
                )

        response.raise_for_status()
        try:
            payload = response.json()
        except ValueError as exc:
            raise AIServiceException(
                "Provider returned invalid JSON embedding response"
            ) from exc

        return self._parse_response(payload, len(texts))

    def embed_query(
        self, text: str, *, timeout_seconds: float | None = None
    ) -> list[float]:
        """Generate an embedding for a single query text."""
        if not isinstance(text, str):
            raise ValidationException("Query text must be a string")
        if not text.strip():
            raise ValidationException("Query text cannot be empty")
        if timeout_seconds is not None:
            _validate_request_timeout(timeout_seconds)

        logger.info(
            "Generating embeddings",
            extra={"phase": "start", "model": self._model_name, "count": 1},
        )
        started = perf_counter()

        try:
            [result] = self._request_batch(
                [text],
                task="retrieval.query",
                timeout_seconds=timeout_seconds,
            )
        except (ValidationException, AIServiceException):
            raise
        except Exception as exc:
            logger.exception(
                "Embedding generation failed",
                extra={"model": self._model_name, "count": 1},
            )
            raise classify_ai_exception(
                exc,
                transient_message="Embedding service temporarily unavailable",
                permanent_message="Embedding generation failed",
            ) from exc

        self._log_completion(started, 1)
        return result

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate embeddings for multiple document chunks in batch.

        Guarantees input order preservation: output[i] corresponds to texts[i].
        """
        if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
            raise ValidationException("Document batch must be a sequence of strings")
        if not texts:
            raise ValidationException("Document batch cannot be empty")

        for idx, text in enumerate(texts):
            if not isinstance(text, str):
                raise ValidationException(f"Document at index {idx} must be a string")
            if not text.strip():
                raise ValidationException(f"Document at index {idx} cannot be empty")

        text_list = list(texts)

        logger.info(
            "Generating embeddings",
            extra={
                "phase": "start",
                "model": self._model_name,
                "count": len(text_list),
            },
        )
        started = perf_counter()

        try:
            results: list[list[float]] = []
            for start in range(0, len(text_list), self._batch_size):
                batch = text_list[start : start + self._batch_size]
                results.extend(self._request_batch(batch, task="retrieval.passage"))
        except (ValidationException, AIServiceException):
            raise
        except Exception as exc:
            logger.exception(
                "Embedding generation failed",
                extra={"model": self._model_name, "count": len(text_list)},
            )
            raise classify_ai_exception(
                exc,
                transient_message="Embedding service temporarily unavailable",
                permanent_message="Embedding generation failed",
            ) from exc

        self._log_completion(started, len(text_list))
        return results
