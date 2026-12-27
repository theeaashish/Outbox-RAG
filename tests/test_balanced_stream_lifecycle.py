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


def test_watchdog_expiry_race_with_mark_failed_preserves_error_code(monkeypatch):
    """Verify timeout racing mark_failed awaits pending failure instead of masking it."""

    from app.core.exceptions import AIServiceException

    lifecycle = ChatStreamLifecycle(balanced=True)
    mark_failed_done = Event()
    release_raise = Event()

    def events():
        """Mark failed, then pause briefly before propagating AIServiceException."""

        lifecycle.mark_failed()
        mark_failed_done.set()
        assert release_raise.wait(timeout=1)
        raise AIServiceException("provider boom")
        yield TOKEN  # pragma: no cover - makes this function a generator

    async def run():
        """Simulate watchdog expiry between mark_failed and task completion."""

        original_wait = asyncio.wait
        timed_out_once = False

        async def fake_wait(fs, *args, timeout=None, **kwargs):
            """Force the first generation wait to time out after mark_failed runs."""

            nonlocal timed_out_once

            if not timed_out_once:
                timed_out_once = True
                assert await asyncio.to_thread(mark_failed_done.wait, 1)
                return set(), set(fs)

            release_raise.set()
            return await original_wait(fs, *args, timeout=timeout, **kwargs)

        monkeypatch.setattr(asyncio, "wait", fake_wait)

        request = AsyncMock()
        request.is_disconnected.return_value = False

        sink = MagicMock()
        sink.on_start.return_value = []
        sink.on_event.return_value = []
        sink.on_error.side_effect = lambda code, message: [code]

        stream = ChatEventStream(events=events(), lifecycle=lifecycle)
        output = [
            frame async for frame in controller._stream_loop(stream, request, sink)
        ]

        assert output == ["PROVIDER_ERROR"]
        assert lifecycle.snapshot.state == ChatStreamState.FAILED

    asyncio.run(run())


def test_watchdog_expiry_with_stalled_failed_pending_falls_back_to_internal_error(
    monkeypatch,
):
    """Verify a failed stream that never finishes pending read still times out safely."""

    monkeypatch.setattr(controller, "CLEANUP_SECONDS", 0.03)

    lifecycle = ChatStreamLifecycle(balanced=True)
    mark_failed_done = Event()
    release = Event()

    def events():
        """Mark failed and block until test cleanup releases the worker."""

        lifecycle.mark_failed()
        mark_failed_done.set()
        release.wait(timeout=2)
        yield TOKEN

    async def run():
        """Force timeout after mark_failed and confirm bounded INTERNAL_ERROR fallback."""

        original_wait = asyncio.wait
        timed_out_once = False

        async def fake_wait(fs, *args, timeout=None, **kwargs):
            """Force only the initial generation wait to expire."""

            nonlocal timed_out_once

            if not timed_out_once:
                timed_out_once = True
                assert await asyncio.to_thread(mark_failed_done.wait, 1)
                return set(), set(fs)

            return await original_wait(fs, *args, timeout=timeout, **kwargs)

        monkeypatch.setattr(asyncio, "wait", fake_wait)

        request = AsyncMock()
        request.is_disconnected.return_value = False

        sink = MagicMock()
        sink.on_start.return_value = []
        sink.on_event.return_value = []
        sink.on_error.side_effect = lambda code, message: [code]

        stream = ChatEventStream(events=events(), lifecycle=lifecycle)
        try:
            output = [
                frame async for frame in controller._stream_loop(stream, request, sink)
            ]
        finally:
            release.set()

        assert output == ["INTERNAL_ERROR"]

    asyncio.run(run())


@pytest.mark.parametrize(
    "state",
    [ChatStreamState.ASSISTANT_DURABLE, ChatStreamState.DONE],
)
def test_post_durability_budget_expiry_still_delivers_event(monkeypatch, state):
    """Verify expired budget does not drop events once assistant is durable or done."""

    from uuid import uuid4

    from app.db import bounded_finalization
    from app.modules.chat.events import (
        ChatStreamComplete,
        ChatStreamConversationTitle,
    )

    now = 100.0
    monkeypatch.setattr(controller, "monotonic", lambda: now)
    monkeypatch.setattr(bounded_finalization, "monotonic", lambda: now)

    lifecycle = ChatStreamLifecycle(balanced=True)
    emitted_event = (
        ChatStreamEvent(
            ChatStreamEventType.CONVERSATION_TITLE,
            ChatStreamConversationTitle(uuid4(), "Title"),
        )
        if state == ChatStreamState.ASSISTANT_DURABLE
        else ChatStreamEvent(
            ChatStreamEventType.COMPLETE,
            ChatStreamComplete(MagicMock(), None, "model", "stop", None),
        )
    )

    def events():
        """Claim completion, advance to durable/done, and expire budget before return."""

        nonlocal now
        assert lifecycle.accept_provider_completion()
        lifecycle.begin_validation()
        lifecycle.begin_finalization()
        lifecycle.mark_assistant_durable()

        if state == ChatStreamState.DONE:
            lifecycle.mark_done()

        now = 100.0 + settings.balanced_finalization_timeout_seconds + 1.0
        yield emitted_event

    async def run():
        """Confirm next_event returns the post-durability event without timing out."""

        reader = controller._StreamReader(
            ChatEventStream(events=events(), lifecycle=lifecycle)
        )
        assert await reader.next_event() == emitted_event

    asyncio.run(run())


def test_close_pool_synchronizes_and_resets_portal(monkeypatch):
    """Verify _close_pool holds _portal_lock, clears _portal, and is idempotent."""

    from app.db import async_pool

    portal = MagicMock()
    resources = MagicMock()

    def dispose_under_lock(coro):
        """Assert _portal_lock is held during engine disposal."""

        assert async_pool._portal_lock.locked()

    portal.call.side_effect = dispose_under_lock

    monkeypatch.setattr(async_pool, "_portal", portal)
    monkeypatch.setattr(async_pool, "_resources", resources)

    async_pool._close_pool()
    async_pool._close_pool()

    assert async_pool._portal is None
    portal.call.assert_called_once_with(async_pool.async_engine.dispose)
    resources.close.assert_called_once_with()


def test_database_pools_use_explicit_settings():
    """Verify sync and async engines honor explicit pool size settings."""

    from sqlalchemy.pool import QueuePool

    from app.db import async_pool, database

    for pool in (database.engine.pool, async_pool.async_engine.pool):
        assert isinstance(pool, QueuePool)
        assert pool.size() == settings.database_pool_size
        assert pool._max_overflow == settings.database_max_overflow
