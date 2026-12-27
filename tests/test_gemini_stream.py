from unittest.mock import MagicMock

import pytest
from google.genai import types
from langchain_core.messages import AIMessageChunk

from app.core.ai.llm._bounded_stream import stream_langchain_chunks
from app.core.ai.llm.gemini import GeminiLLMProvider
from app.core.ai.llm.models import ChatMessage, LLMStreamCompletion, LLMStreamDelta
from app.core.exceptions import AIServiceException
from app.db.models.enums import MessageRole


@pytest.mark.parametrize(
    ("candidates", "thoughts", "expected"),
    [
        (None, None, None),
        (0, None, 0),
        (2, 3, 5),
        (None, 2, 2),
    ],
)
def test_gemini_output_usage_distinguishes_missing_from_zero(
    candidates, thoughts, expected
):
    response = types.GenerateContentResponse(
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            candidates_token_count=candidates,
            thoughts_token_count=thoughts,
        )
    )
    _, _, usage = GeminiLLMProvider._answer_chunk(MagicMock(), response)
    assert usage is not None
    assert usage.completion_tokens == expected


def test_extract_text_from_string_and_content_blocks():
    assert GeminiLLMProvider._extract_text("plain") == "plain"
    assert (
        GeminiLLMProvider._extract_text(["a", {"text": "b"}, {"type": "image"}, "c"])
        == "abc"
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("STOP", "stop"),
        ("stop", "stop"),
        ("MAX_TOKENS", "length"),
        ("length", "length"),
        ("SAFETY", "safety"),
        ("RECITATION", "safety"),
        ("BLOCKLIST", "safety"),
        ("prohibited_content", "safety"),
        ("SPII", "safety"),
        ("LANGUAGE", "error"),
        ("MALFORMED_FUNCTION_CALL", "error"),
        ("UNEXPECTED_TOOL_CALL", "error"),
        ("OTHER", "error"),
        ("weird", "unknown"),
    ],
)
def test_normalize_finish_reason(raw: str, expected: str):
    assert GeminiLLMProvider._normalize_finish_reason(raw) == expected


def test_gemini_stream_emits_deltas_and_single_completion():
    chunks = [
        AIMessageChunk(content="Hel", response_metadata={}, usage_metadata=None),
        AIMessageChunk(
            content=[{"text": "lo"}],
            response_metadata={"finish_reason": "STOP"},
            usage_metadata={
                "input_tokens": 4,
                "output_tokens": 2,
                "total_tokens": 6,
            },
        ),
    ]
    stream = stream_langchain_chunks(
        source=iter(chunks),
        model="gemini-test",
        message_count=1,
        normalize_finish_reason=GeminiLLMProvider._normalize_finish_reason,
    )

    events = list(stream)

    assert events == [
        LLMStreamDelta(content="Hel"),
        LLMStreamDelta(content="lo"),
        LLMStreamCompletion(
            model="gemini-test",
            finish_reason="stop",
            usage=events[-1].usage,  # type: ignore[union-attr]
        ),
    ]
    assert events[-1].usage is not None  # type: ignore[union-attr]
    assert events[-1].usage.total_tokens == 6  # type: ignore[union-attr]


def test_gemini_stream_close_is_idempotent_and_closes_source():
    source = MagicMock()
    source_iter = iter(
        [
            AIMessageChunk(
                content="x",
                response_metadata={"finish_reason": "STOP"},
                usage_metadata=None,
            )
        ]
    )
    source.__iter__ = MagicMock(return_value=source_iter)
    # Use a custom iterator with close
    closed = {"value": False}

    class ClosableSource:
        def __iter__(self):
            return self

        def __next__(self):
            raise StopIteration

        def close(self):
            closed["value"] = True

    stream = stream_langchain_chunks(
        source=ClosableSource(),
        model="gemini-test",
        message_count=1,
        normalize_finish_reason=GeminiLLMProvider._normalize_finish_reason,
    )
    list(stream)
    stream.close()
    stream.close()
    assert closed["value"] is True


def test_gemini_stream_wraps_provider_errors():
    class FailingSource:
        def __iter__(self):
            return self

        def __next__(self):
            raise RuntimeError("network down")

        def close(self):
            return None

    stream = stream_langchain_chunks(
        source=FailingSource(),
        model="gemini-test",
        message_count=1,
        normalize_finish_reason=GeminiLLMProvider._normalize_finish_reason,
    )

    with pytest.raises(AIServiceException, match="LLM stream failed"):
        list(stream)


def test_gemini_provider_stream_initializes_client_stream():
    provider = object.__new__(GeminiLLMProvider)
    provider._model_name = "gemini-test"
    provider._client = MagicMock()
    provider._client.stream.return_value = iter(
        [
            AIMessageChunk(
                content="ok",
                response_metadata={"finish_reason": "STOP"},
                usage_metadata=None,
            )
        ]
    )

    stream = GeminiLLMProvider.stream(
        provider,
        [ChatMessage(role=MessageRole.USER, content="hi")],
    )
    events = list(stream)
    assert isinstance(events[0], LLMStreamDelta)
    assert isinstance(events[1], LLMStreamCompletion)


def test_gemini_stream_handles_trailing_empty_chunk_with_empty_metadata():
    chunks = [
        AIMessageChunk(
            content="Hello",
            response_metadata={"finish_reason": "STOP"},
            usage_metadata={"input_tokens": 5, "output_tokens": 3, "total_tokens": 8},
        ),
        AIMessageChunk(
            content="",
            response_metadata={},
            usage_metadata=None,
        ),
    ]
    stream = stream_langchain_chunks(
        source=iter(chunks),
        model="gemini-test",
        message_count=1,
        normalize_finish_reason=GeminiLLMProvider._normalize_finish_reason,
    )
    events = list(stream)
    assert len(events) == 2
    assert events[0] == LLMStreamDelta(content="Hello")
    assert isinstance(events[1], LLMStreamCompletion)
    assert events[1].finish_reason == "stop"
    assert events[1].usage is not None
    assert events[1].usage.total_tokens == 8
