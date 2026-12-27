"""Tests for Balanced stream watchdogs, cancellation, and timeout races."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from time import monotonic
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.core.config import settings
from app.core.exceptions import FinalizationTimeout
from app.modules.chat import controller, streaming
from app.modules.chat.events import (
    ChatStreamEvent,
    ChatStreamEventType,
    ChatStreamMetadata,
    ChatStreamStep,
    ChatStreamToken,
)
from app.modules.chat.service import ChatEventStream
from app.modules.chat.streaming import (
    ChatStreamCancelReason,
    ChatStreamLifecycle,
    ChatStreamState,
)

STEP = ChatStreamEvent(ChatStreamEventType.STEP_STARTED, ChatStreamStep("planning"))
TOKEN = ChatStreamEvent(ChatStreamEventType.TOKEN, ChatStreamToken("answer"))


@pytest.mark.parametrize(
    ("progress", "expiry", "reason"),
    [
        ([], 20, ChatStreamCancelReason.TTFT_TIMEOUT),
        ([19], 49, ChatStreamCancelReason.IDLE_TIMEOUT),
        ([19, 45, 70, 95], 120, ChatStreamCancelReason.TOTAL_TIMEOUT),
    ],
)
def test_completion_rechecks_active_deadline(monkeypatch, progress, expiry, reason):
    """Verify completion fails when TTFT, idle, or total deadlines have elapsed."""

    now = 0
    monkeypatch.setattr(streaming, "monotonic", lambda: now)

    lifecycle = ChatStreamLifecycle(balanced=True)
    watchdog = lifecycle.start_generation()

    for now in progress:
        lifecycle.record_progress()

    assert lifecycle.start_generation().generation == watchdog.generation

    now = expiry
    lifecycle.record_progress()

    assert not lifecycle.accept_provider_completion()
    assert lifecycle.snapshot.cancel_reason == reason
    assert lifecycle.snapshot.finalization_deadline is None


def test_progress_excludes_metadata_and_empty_tokens():
    """Verify metadata and empty deltas do not count as generation progress."""

    from uuid import uuid4

    metadata = ChatStreamEvent(
        ChatStreamEventType.METADATA, ChatStreamMetadata(uuid4(), None)
    )
    empty = ChatStreamEvent(ChatStreamEventType.TOKEN, ChatStreamToken(""))

    assert not metadata.is_progress and not empty.is_progress
    assert STEP.is_progress and TOKEN.is_progress


def test_cancellation_and_completion_have_one_winner():
    """Verify concurrent cancellation and completion cannot both claim ownership."""

    lifecycle = ChatStreamLifecycle(balanced=True)
    lifecycle.start_generation()
    barrier = Barrier(2)

    def cancel():
        """Attempt cancellation simultaneously with completion."""

        barrier.wait(timeout=2)

        return lifecycle.request_cancel()

    with ThreadPoolExecutor() as executor:
        cancellation = executor.submit(cancel)
        barrier.wait(timeout=2)
        completed = lifecycle.accept_provider_completion()

        assert completed != cancellation.result(timeout=2)

    assert (lifecycle.snapshot.finalization_deadline is not None) == completed


@pytest.mark.parametrize("precheck", [False, True])
def test_completion_wins_both_timeout_branches_without_a_second_read(
    monkeypatch, precheck
):
    """Verify completion winning either timeout branch reuses the pending read."""

    async def run():
        """Exercise the pre-check or wait timeout race against completion."""

        lifecycle = ChatStreamLifecycle(balanced=True)
        events = iter([TOKEN, STEP])
        stream = ChatEventStream(events=events, lifecycle=lifecycle)
        reader = controller._StreamReader(stream)

        # Schedule completion precisely between the clock check and cancellation.
        def lose_race(reason):
            """Claim completion right before cancellation runs."""

            assert lifecycle.accept_provider_completion()

            return lifecycle.request_cancel(reason)

        monkeypatch.setattr(stream, "request_cancel", lose_race)

        if precheck:
            times = iter([reader.watchdog.deadline, monotonic()])
            monkeypatch.setattr(controller, "monotonic", lambda: next(times))
        else:
            monkeypatch.setattr(asyncio, "wait", AsyncMock(return_value=(set(), set())))

        assert await reader.next_event() == TOKEN
        assert lifecycle.snapshot.state == ChatStreamState.PROVIDER_COMPLETE
        assert lifecycle.snapshot.finalization_deadline is not None
        assert next(events) == STEP

    asyncio.run(run())


def test_completion_wakes_controller_while_worker_is_still_saving(monkeypatch):
    """Verify the controller transitions to finalization timeout while saving blocks."""

    monkeypatch.setattr(settings, "balanced_finalization_timeout_seconds", 0.05)

    lifecycle = ChatStreamLifecycle(balanced=True)
    release = Event()

    def events():
        """Claim completion and block to simulate a slow finalization write."""

        assert lifecycle.accept_provider_completion()
        release.wait(timeout=2)

        yield TOKEN

    async def run():
        """Confirm next_event raises FinalizationTimeout while retaining the read."""

        reader = controller._StreamReader(
            ChatEventStream(events=events(), lifecycle=lifecycle)
        )

        try:
            with pytest.raises(FinalizationTimeout):
                await asyncio.wait_for(reader.next_event(), timeout=1)

            assert reader.pending is not None and not reader.pending.cancelled()
        finally:
            release.set()
            await reader.close()

    asyncio.run(run())


def test_stalled_workflow_stops_and_closes_registered_stream(monkeypatch):
    """Verify an idle timeout cancels the workflow and closes its provider stream."""

    monkeypatch.setattr(settings, "chat_stream_idle_timeout_seconds", 0.05)

    lifecycle = ChatStreamLifecycle(balanced=True)
    closed = Event()
    provider = MagicMock()
    provider.close.side_effect = closed.set

    def events():
        """Emit one progress step, then block until cancellation closes the stream."""

        yield STEP
        lifecycle.register_provider_stream(provider)
        assert closed.wait(timeout=1)

        yield TOKEN

    async def run():
        """Run the stream loop and confirm IDLE_TIMEOUT closes the provider."""

        request = AsyncMock()
        request.is_disconnected.return_value = False

        sink = MagicMock()
        sink.on_start.return_value = []
        sink.on_event.return_value = ["step"]
        sink.on_error.side_effect = lambda code, message: [code]

        stream = ChatEventStream(events=events(), lifecycle=lifecycle)
        output = [
            frame async for frame in controller._stream_loop(stream, request, sink)
        ]

        assert output == ["step", "IDLE_TIMEOUT"]
        assert lifecycle.snapshot.cancel_reason == ChatStreamCancelReason.IDLE_TIMEOUT
        provider.close.assert_called_once()

    asyncio.run(run())
