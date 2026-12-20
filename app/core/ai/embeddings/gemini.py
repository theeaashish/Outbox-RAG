from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from threading import Lock
from time import perf_counter
from typing import Any

from google import genai
from google.genai import types
from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pydantic import SecretStr

from app.core.ai._deadline_transport import ProviderRequestDeadline
from app.core.ai._gemini_transport import (
    create_bounded_gemini_client,
    gemini_request_http_options,
)
from app.core.ai.classification import classify_ai_exception
from app.core.ai.embeddings.base import EmbeddingGenerator
from app.core.config import settings
from app.core.constants import EMBEDDING_DIMENSION
from app.core.exceptions import AIServiceException, ValidationException

logger = logging.getLogger(__name__)


class GeminiEmbeddingGenerator(EmbeddingGenerator):
    """Embedding generator backed by Google Gemini embedding model."""

    def __init__(
        self,
        *,
        embeddings: Embeddings | None = None,
        model_name: str | None = None,
    ) -> None:
        self._model_name = model_name or settings.gemini_embedding_model
        self._api_key = SecretStr(settings.google_api_key)
        self._bounded_client_lock = Lock()
        self._bounded_sdk: genai.Client | None = None
        if embeddings is not None:
            self._embeddings = embeddings
        else:
            self._embeddings = GoogleGenerativeAIEmbeddings(
                model=self._model_name,
                api_key=self._api_key,
                output_dimensionality=EMBEDDING_DIMENSION,
            )

    @staticmethod
    def _validate_vector(embedding: Any) -> list[float]:
        """Validate embedding vector structure, dimension, and numeric finiteness.

        Treats missing, non-numeric, wrong-dimension, or non-finite values
        as permanent contract violations.
        """
        if (
            embedding is None
            or not isinstance(embedding, Sequence)
            or isinstance(embedding, (str, bytes))
        ):
            raise AIServiceException(
                "Provider returned malformed non-sequence embedding vector"
            )

        if len(embedding) != EMBEDDING_DIMENSION:
            raise AIServiceException(
                f"Embedding dimension mismatch: expected {EMBEDDING_DIMENSION}, "
                f"got {len(embedding)}"
            )

        validated: list[float] = []
        for val in embedding:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise AIServiceException(
                    f"Embedding vector contains non-numeric value: {val!r}"
                )
            fval = float(val)
            if not math.isfinite(fval):
                raise AIServiceException(
                    f"Embedding vector contains non-finite value: {fval}"
                )
            validated.append(fval)

        return validated

    def _embed_bounded_query(self, text: str, timeout_seconds: float) -> list[float]:
        deadline = ProviderRequestDeadline(timeout_seconds)
        options = gemini_request_http_options(timeout_seconds)
        with self._bounded_client_lock:
            if self._bounded_sdk is None:
                self._bounded_sdk = create_bounded_gemini_client(
                    self._api_key.get_secret_value()
                )
            client = self._bounded_sdk

        with deadline.activate():
            response = client.models.embed_content(
                model=self._model_name,
                contents=text,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_QUERY",
                    output_dimensionality=EMBEDDING_DIMENSION,
                    http_options=options,
                ),
            )

        if not response.embeddings or len(response.embeddings) != 1:
            raise AIServiceException("Provider must return one query embedding")
        return self._validate_vector(response.embeddings[0].values)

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

    def embed_query(
        self, text: str, *, timeout_seconds: float | None = None
    ) -> list[float]:
        """Generate an embedding for a single query text."""
        if not isinstance(text, str):
            raise ValidationException("Query text must be a string")
        if not text.strip():
            raise ValidationException("Query text cannot be empty")

        logger.info(
            "Generating embeddings",
            extra={"phase": "start", "model": self._model_name, "count": 1},
        )
        started = perf_counter()

        try:
            if timeout_seconds is None:
                result = self._validate_vector(self._embeddings.embed_query(text))
            else:
                result = self._embed_bounded_query(text, timeout_seconds)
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
        if not isinstance(texts, Sequence) or isinstance(texts, (str, bytes)):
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
            raw_embeddings = self._embeddings.embed_documents(text_list)
            if (
                raw_embeddings is None
                or not isinstance(raw_embeddings, Sequence)
                or isinstance(raw_embeddings, (str, bytes))
            ):
                raise AIServiceException(
                    "Provider returned invalid embedding batch format"
                )

            if len(raw_embeddings) != len(text_list):
                raise AIServiceException(
                    f"Embedding batch cardinality mismatch: expected {len(text_list)} embeddings, "
                    f"got {len(raw_embeddings)}"
                )

            result = [self._validate_vector(emb) for emb in raw_embeddings]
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
        return result
