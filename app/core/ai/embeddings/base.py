from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from app.core.constants import EMBEDDING_DIMENSION
from app.core.exceptions import AIServiceException


def validate_embedding_vector(embedding: Any) -> list[float]:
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


class EmbeddingGenerator(ABC):
    """Abstract base class for embedding generators.

    Invariants:
    - Queries and documents share the same embedding dimension (EMBEDDING_DIMENSION).
    - Query and document embeddings are semantically distinct entry points.
    - Batches must be non-empty and preserve input order: output[i] corresponds to texts[i].
    - Exactly one output embedding vector is returned per input text.
    """

    @abstractmethod
    def embed_query(
        self, text: str, *, timeout_seconds: float | None = None
    ) -> list[float]:
        """Generate an embedding for a single query text.

        Args:
            text: Non-empty query string.
            timeout_seconds: Optional request budget in seconds. Bounded
                requests make at most one provider attempt.

        Returns:
            A list of floats with length equal to EMBEDDING_DIMENSION.

        Raises:
            ValidationException: If text is not a non-empty string.
            TransientAIServiceException: If a transient/retryable provider failure occurs.
            AIServiceException: If a permanent failure or output contract violation occurs.
        """
        raise NotImplementedError

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate embeddings for a non-empty batch of document texts.

        Preserves input order: output[i] corresponds to texts[i].

        Args:
            texts: Non-empty sequence of non-empty strings.

        Returns:
            A list of float lists, each with length equal to EMBEDDING_DIMENSION,
            where len(output) == len(texts).

        Raises:
            ValidationException: If texts is empty or contains non-strings or empty strings.
            TransientAIServiceException: If a transient/retryable provider failure occurs.
            AIServiceException: If a permanent failure, output cardinality mismatch, or
                output contract violation occurs.
        """
        raise NotImplementedError
