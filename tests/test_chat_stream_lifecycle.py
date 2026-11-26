from __future__ import annotations

from unittest.mock import MagicMock

from app.modules.chat.streaming import (
    ChatStreamCancelReason,
    ChatStreamLifecycle,
    ChatStreamState,
)


def test_register_after_cancel_closes_stream_and_does_not_retain_it() -> None:
    lifecycle = ChatStreamLifecycle()
    assert lifecycle.request_cancel(ChatStreamCancelReason.CLIENT_DISCONNECT) is True

    mock_stream = MagicMock()
    lifecycle.register_provider_stream(mock_stream)

    mock_stream.close.assert_called_once()
    assert lifecycle._provider_stream is None
    assert lifecycle.snapshot.state is ChatStreamState.CANCELLED

    # The rejected stream must not be retained for a later double close.
    lifecycle.close_provider_stream()
    mock_stream.close.assert_called_once()


def test_request_cancel_survives_provider_stream_close_failure() -> None:
    lifecycle = ChatStreamLifecycle()
    mock_stream = MagicMock()
    mock_stream.close.side_effect = RuntimeError("cross-thread socket failure")
    lifecycle.register_provider_stream(mock_stream)

    cancelled = lifecycle.request_cancel(ChatStreamCancelReason.TTFT_TIMEOUT)

    assert cancelled is True
    assert lifecycle.snapshot.state is ChatStreamState.CANCELLED
    assert lifecycle.snapshot.cancel_reason is ChatStreamCancelReason.TTFT_TIMEOUT
    assert lifecycle._provider_stream is None
    mock_stream.close.assert_called_once()


def test_register_while_streaming_retains_stream_for_cancel() -> None:
    lifecycle = ChatStreamLifecycle()
    mock_stream = MagicMock()

    lifecycle.register_provider_stream(mock_stream)

    mock_stream.close.assert_not_called()
    assert lifecycle._provider_stream is mock_stream

    assert lifecycle.request_cancel(ChatStreamCancelReason.IDLE_TIMEOUT) is True
    mock_stream.close.assert_called_once()
    assert lifecycle._provider_stream is None


def test_close_provider_stream_swallows_close_failure() -> None:
    lifecycle = ChatStreamLifecycle()
    mock_stream = MagicMock()
    mock_stream.close.side_effect = RuntimeError("already closed")
    lifecycle.register_provider_stream(mock_stream)

    lifecycle.close_provider_stream()

    mock_stream.close.assert_called_once()
    assert lifecycle._provider_stream is None
    assert lifecycle.snapshot.state is ChatStreamState.STREAMING


def test_register_after_provider_completion_closes_late_stream() -> None:
    lifecycle = ChatStreamLifecycle()
    assert lifecycle.accept_provider_completion() is True

    mock_stream = MagicMock()
    lifecycle.register_provider_stream(mock_stream)

    mock_stream.close.assert_called_once()
    assert lifecycle._provider_stream is None


def test_request_cancel_without_registered_stream_still_cancels() -> None:
    lifecycle = ChatStreamLifecycle()

    assert lifecycle.request_cancel(ChatStreamCancelReason.TOTAL_TIMEOUT) is True
    assert lifecycle.snapshot.state is ChatStreamState.CANCELLED
    assert lifecycle.request_cancel(ChatStreamCancelReason.TOTAL_TIMEOUT) is False


def test_register_after_cancel_tolerates_close_failure() -> None:
    lifecycle = ChatStreamLifecycle()
    assert lifecycle.request_cancel(ChatStreamCancelReason.CLIENT_DISCONNECT) is True

    mock_stream = MagicMock()
    mock_stream.close.side_effect = RuntimeError("close failed")
    lifecycle.register_provider_stream(mock_stream)

    mock_stream.close.assert_called_once()
    assert lifecycle._provider_stream is None
    assert lifecycle.snapshot.state is ChatStreamState.CANCELLED
