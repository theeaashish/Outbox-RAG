from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from anyio import sleep

from app.core.ai.embeddings.gemini import GeminiEmbeddingGenerator
from app.core.ai.embeddings.jina import JinaEmbeddingGenerator
from app.core.config import EmbeddingProvider, settings
from app.core.constants import EMBEDDING_DIMENSION
from app.core.exceptions import (
    AIProviderTimeoutException,
    AIRateLimitException,
    AIServiceException,
    TransientAIServiceException,
    ValidationException,
)
from app.dependencies.core import get_embedding_generator


def _make_vector(dim: int = EMBEDDING_DIMENSION, val: float = 0.05) -> list[float]:
    return [val] * dim


def _jina_payload(
    vectors: list[list[float]], *, indices: list[int] | None = None
) -> dict[str, Any]:
    if indices is None:
        indices = list(range(len(vectors)))
    return {
        "data": [
            {"object": "embedding", "index": idx, "embedding": vec}
            for idx, vec in zip(indices, vectors, strict=True)
        ]
    }


def _mock_client(handler: Any) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_jina_embed_query_request_and_response():
    captured: list[httpx.Request] = []
    vector = _make_vector(val=0.42)

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json=_jina_payload([vector]))

    generator = JinaEmbeddingGenerator(
        api_key="jina-test-key",
        model_name="jina-embeddings-v3",
        client=_mock_client(handler),
    )
    result = generator.embed_query("search term")

    assert result == vector
    [req] = captured
    assert str(req.url) == "https://api.jina.ai/v1/embeddings"
    assert req.headers["Authorization"] == "Bearer jina-test-key"
    body = json.loads(req.content)
    assert body == {
        "model": "jina-embeddings-v3",
        "task": "retrieval.query",
        "dimensions": EMBEDDING_DIMENSION,
        "input": ["search term"],
    }


def test_jina_embed_documents_batches_and_sorts_by_index():
    captured_batches: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["task"] == "retrieval.passage"
        assert body["dimensions"] == EMBEDDING_DIMENSION
        batch = body["input"]
        captured_batches.append(batch)
        # Return out-of-order indices to confirm index-based ordering.
        vectors = [_make_vector(val=float(text.split("_")[1])) for text in batch]
        reversed_indices = list(reversed(range(len(batch))))
        reversed_vectors = list(reversed(vectors))
        return httpx.Response(
            200, json=_jina_payload(reversed_vectors, indices=reversed_indices)
        )

    texts = [f"chunk_{i}" for i in range(5)]
    generator = JinaEmbeddingGenerator(
        api_key="jina-test-key",
        batch_size=2,
        client=_mock_client(handler),
    )
    results = generator.embed_documents(texts)

    assert len(captured_batches) == 3
    assert [len(b) for b in captured_batches] == [2, 2, 1]
    assert [vec[0] for vec in results] == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_jina_missing_api_key_raises_permanent_error():
    generator = JinaEmbeddingGenerator(
        api_key="", client=_mock_client(lambda _: httpx.Response(200))
    )
    with pytest.raises(
        AIServiceException, match="Jina API key is not configured"
    ) as exc:
        generator.embed_query("hello")
    assert not isinstance(exc.value, TransientAIServiceException)


@pytest.mark.parametrize(
    ("status", "expected_error"),
    [
        (429, AIRateLimitException),
        (503, TransientAIServiceException),
        (408, AIProviderTimeoutException),
        (401, AIServiceException),
        (400, AIServiceException),
    ],
)
def test_jina_http_error_classification(status: int, expected_error: type[Exception]):
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"detail": "failure"})

    generator = JinaEmbeddingGenerator(
        api_key="jina-test-key",
        client=_mock_client(handler),
    )
    with pytest.raises(expected_error) as exc:
        generator.embed_query("hello")
    assert type(exc.value) is expected_error
    assert isinstance(exc.value.__cause__, httpx.HTTPStatusError)


@pytest.mark.parametrize(
    "payload",
    [
        "not a dict",
        {"data": "not a list"},
        {"data": []},
        {"data": [{"index": 0, "embedding": _make_vector(dim=512)}]},
        {"data": [{"index": 1, "embedding": _make_vector()}]},
        {"data": [{"index": True, "embedding": _make_vector()}]},
        {"data": [{"index": 0, "embedding": _make_vector()} for _ in range(2)]},
    ],
)
def test_jina_rejects_malformed_responses(payload: Any):
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    generator = JinaEmbeddingGenerator(
        api_key="jina-test-key",
        client=_mock_client(handler),
    )
    expected_texts = (
        ["doc1", "doc2"]
        if isinstance(payload, dict)
        and isinstance(payload.get("data"), list)
        and len(payload["data"]) == 2
        else ["doc1"]
    )
    with pytest.raises(AIServiceException):
        generator.embed_documents(expected_texts)


@pytest.mark.parametrize("invalid_query", ["", "   ", "\t\n"])
def test_jina_rejects_empty_query(invalid_query: str):
    generator = JinaEmbeddingGenerator(api_key="jina-test-key")
    with pytest.raises(ValidationException, match="Query text cannot be empty"):
        generator.embed_query(invalid_query)


def test_jina_rejects_invalid_document_batch():
    generator = JinaEmbeddingGenerator(api_key="jina-test-key")
    with pytest.raises(ValidationException, match="Document batch cannot be empty"):
        generator.embed_documents([])
    with pytest.raises(
        ValidationException, match="Document at index 1 cannot be empty"
    ):
        generator.embed_documents(["ok", "  "])


def test_jina_bounded_query_timeout_enforces_deadline(
    monkeypatch: pytest.MonkeyPatch,
):
    requests: list[httpx.Request] = []
    vector = _make_vector()

    class DripBody(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self) -> AsyncIterator[bytes]:
            for _ in range(100):
                yield b" "
                await sleep(0.01)

        async def aclose(self) -> None:
            self.closed = True

    body = DripBody()

    async def respond(
        _transport: httpx.AsyncHTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            raw = json.dumps(_jina_payload([vector])).encode()
            return httpx.Response(
                200,
                stream=httpx.ByteStream(raw),
                headers={"Content-Type": "application/json"},
            )
        return httpx.Response(200, stream=body)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", respond)
    generator = JinaEmbeddingGenerator(api_key="jina-test-key")
    try:
        assert generator.embed_query("ok", timeout_seconds=2) == vector
        with pytest.raises(AIProviderTimeoutException):
            generator.embed_query("slow", timeout_seconds=0.15)
        assert body.closed
        with pytest.raises(AIProviderTimeoutException):
            generator.embed_query("expired", timeout_seconds=0)
        assert len(requests) == 2
    finally:
        generator.close()


def test_get_embedding_generator_switches_by_provider(
    monkeypatch: pytest.MonkeyPatch,
):
    get_embedding_generator.cache_clear()
    try:
        monkeypatch.setattr(settings, "embedding_provider", EmbeddingProvider.JINA)
        assert isinstance(get_embedding_generator(), JinaEmbeddingGenerator)

        get_embedding_generator.cache_clear()
        monkeypatch.setattr(settings, "embedding_provider", EmbeddingProvider.GEMINI)
        assert isinstance(get_embedding_generator(), GeminiEmbeddingGenerator)
    finally:
        get_embedding_generator.cache_clear()


@pytest.mark.parametrize(
    "bad_timeout",
    [0, -1, float("nan"), float("inf"), float("-inf")],
)
def test_jina_init_rejects_invalid_timeout_seconds(bad_timeout: float):
    with pytest.raises(ValueError, match="finite positive"):
        JinaEmbeddingGenerator(api_key="jina-test-key", timeout_seconds=bad_timeout)


@pytest.mark.parametrize(
    ("bad_timeout", "expected_error"),
    [
        (0, AIProviderTimeoutException),
        (-0.5, AIProviderTimeoutException),
        (float("nan"), ValueError),
        (float("inf"), ValueError),
        (float("-inf"), ValueError),
    ],
)
def test_jina_embed_query_validates_timeout_before_spawning_transport(
    monkeypatch: pytest.MonkeyPatch,
    bad_timeout: float,
    expected_error: type[Exception],
):
    spawned = False

    def fail_transport(*args: Any, **kwargs: Any) -> Any:
        nonlocal spawned
        spawned = True
        raise AssertionError("DeadlineHTTPTransport should not be created")

    monkeypatch.setattr(
        "app.core.ai.embeddings.jina.DeadlineHTTPTransport", fail_transport
    )
    generator = JinaEmbeddingGenerator(api_key="jina-test-key")
    with pytest.raises(expected_error):
        generator.embed_query("hello", timeout_seconds=bad_timeout)
    assert not spawned
    assert generator._clients.bounded_client is None
    assert generator._clients.bounded_transport is None


def test_jina_close_cleans_up_remaining_clients_on_partial_failure():
    from unittest.mock import MagicMock

    generator = JinaEmbeddingGenerator(api_key="jina-test-key")
    primary = MagicMock()
    primary.close.side_effect = RuntimeError("primary close failed")
    bounded_client = MagicMock()
    bounded_transport = MagicMock()

    generator._clients.client = primary
    generator._clients.bounded_client = bounded_client
    generator._clients.bounded_transport = bounded_transport

    with pytest.raises(RuntimeError, match="primary close failed"):
        generator.close()

    primary.close.assert_called_once()
    bounded_client.close.assert_called_once()
    bounded_transport.close.assert_called_once()
    assert generator._clients.client is None
    assert generator._clients.bounded_client is None
    assert generator._clients.bounded_transport is None


def test_jina_generator_is_not_retained_by_atexit():
    import gc
    import weakref

    generator = JinaEmbeddingGenerator(api_key="jina-test-key")
    ref = weakref.ref(generator)
    del generator
    gc.collect()
    assert ref() is None
