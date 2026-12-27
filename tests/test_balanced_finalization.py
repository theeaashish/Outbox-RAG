"""PostgreSQL and controller tests for bounded Balanced finalization."""

import asyncio
from threading import Event
from time import monotonic
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection, create_async_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import QueuePool

from app.core.config import settings
from app.core.exceptions import FinalizationTimeout
from app.db import async_pool, bounded_finalization
from app.db.bounded_finalization import FinalizationBudget, run_finalization
from app.modules.chat.controller import _stream_loop
from app.modules.chat.events import (
    ChatStreamEvent,
    ChatStreamEventType,
    ChatStreamToken,
)
from app.modules.chat.service import ChatEventStream
from app.modules.chat.streaming import ChatStreamLifecycle


def test_finalization_checkout_cannot_outlive_budget(monkeypatch):
    """Ensure pooled connection checkout stops when the finalization budget expires."""

    engine = create_async_engine(
        async_pool.async_engine.url, pool_size=1, max_overflow=0, pool_timeout=5
    )
    monkeypatch.setattr(async_pool, "async_engine", engine)

    portal = async_pool.database_portal()
    held = portal.call(engine.connect().start)
    write = MagicMock()

    try:
        start = monotonic()

        with pytest.raises(FinalizationTimeout):
            run_finalization(write, FinalizationBudget(start + 0.15), write=True)

        assert monotonic() - start < 1
        write.assert_not_called()
    finally:
        portal.call(held.close)
        portal.call(engine.dispose)


def test_transaction_local_limits_shrink_for_reload():
    """Verify statement_timeout and lock_timeout shrink across write and reload."""

    def limits(db: Session) -> tuple[int, int]:
        """Read transaction-local statement and lock timeouts in milliseconds."""

        row = db.execute(
            text(
                "SELECT current_setting('statement_timeout'), current_setting('lock_timeout')"
            )
        ).one()

        return int(row[0].removesuffix("ms")), int(row[1].removesuffix("ms"))

    budget = FinalizationBudget(monotonic() + 0.9)
    first, first_lock = run_finalization(limits, budget, write=True)
    second, second_lock = run_finalization(limits, budget, write=False)

    assert 0 < first_lock < first <= 900
    assert 0 < second_lock < second <= first


@pytest.mark.parametrize("write", [False, True])
def test_slow_statement_is_bounded_and_releases_connection(write):
    """Verify slow SQL aborts within budget and returns its pooled connection."""

    start = monotonic()

    with pytest.raises(FinalizationTimeout):
        run_finalization(
            lambda db: db.execute(text("SELECT pg_sleep(4)")),
            FinalizationBudget(start + 0.25),
            write=write,
        )

    assert monotonic() - start < 1.5

    pool = async_pool.async_engine.pool

    assert isinstance(pool, QueuePool) and pool.checkedout() == 0
    assert (
        run_finalization(
            lambda db: db.scalar(text("SELECT 1")),
            FinalizationBudget(monotonic() + 1),
            write=False,
        )
        == 1
    )


def test_expired_before_commit_rolls_back(monkeypatch):
    """Ensure budget expiry before commit skips commit and rolls back writes."""

    now = monotonic()
    budget = FinalizationBudget(now + 2)
    monkeypatch.setattr(bounded_finalization, "monotonic", lambda: now)

    commit = AsyncMock()
    monkeypatch.setattr(AsyncConnection, "commit", commit)

    def write(db: Session) -> None:
        """Create a temp table and advance the fake clock to budget expiry."""

        nonlocal now
        db.execute(text("CREATE TEMP TABLE rollback_probe (id int) ON COMMIT DROP"))
        now = budget.deadline

    with pytest.raises(FinalizationTimeout):
        run_finalization(write, budget, write=True)

    commit.assert_not_called()


@pytest.mark.parametrize("outcome", ["settles", "lost", "unknown"])
def test_terminal_timeout_observes_one_commit_and_shares_cleanup(monkeypatch, outcome):
    """Verify commit settlement handles settling, lost, and unknown outcomes."""

    monkeypatch.setattr(settings, "balanced_finalization_timeout_seconds", 0.25)
    monkeypatch.setattr(bounded_finalization, "CLEANUP_SECONDS", 0.35)

    lifecycle = ChatStreamLifecycle(balanced=True)
    original_commit = AsyncConnection.commit
    committed = Event()
    attempts = 0

    async def commit(connection):
        """Simulate a settling, disconnected, or stalled commit."""

        nonlocal attempts
        attempts += 1

        if outcome == "lost":
            raise ConnectionError("lost transport")

        await asyncio.sleep(0.35 if outcome == "settles" else 4)
        await original_commit(connection)
        committed.set()

    monkeypatch.setattr(AsyncConnection, "commit", commit)

    def events():
        """Claim completion and run a bounded write using the recorded budget."""

        assert lifecycle.accept_provider_completion()

        budget = lifecycle.snapshot.budget

        assert budget is not None

        run_finalization(lambda db: db.execute(text("SELECT 1")), budget, write=True)

        yield ChatStreamEvent(ChatStreamEventType.TOKEN, ChatStreamToken("late"))

    async def run():
        """Drive the stream loop and verify terminal error timing and attempts."""

        stream = ChatEventStream(events=events(), lifecycle=lifecycle)
        request = AsyncMock()
        request.is_disconnected.return_value = False

        sink = MagicMock()
        sink.on_start.return_value = []
        sink.on_error.side_effect = lambda code, message: [code]

        start = monotonic()
        frames = []

        async for frame in _stream_loop(stream, request, sink):
            assert committed.is_set() == (outcome == "settles")
            frames.append(frame)

        assert frames == ["FINALIZATION_TIMEOUT"]
        assert attempts == 1

        elapsed = monotonic() - start

        if outcome == "unknown":
            assert 0.55 <= elapsed < 0.9
        elif outcome == "lost":
            assert elapsed < 0.5
        else:
            assert 0.34 <= elapsed < 0.75

    asyncio.run(run())

    pool = async_pool.async_engine.pool

    assert isinstance(pool, QueuePool) and pool.checkedout() == 0


def test_lock_timeout_releases_waiter_before_statement_deadline():
    """Verify lock_timeout aborts lock waiters before statement_timeout expires."""

    from uuid import uuid4

    from app.db.database import engine

    key = uuid4().int % (2**63)
    lock = text("SELECT pg_advisory_xact_lock(:key)")

    with engine.begin() as holder:
        holder.execute(lock, {"key": key})
        budget = FinalizationBudget(monotonic() + 1)

        with pytest.raises(FinalizationTimeout) as error:
            run_finalization(
                lambda db: db.execute(lock, {"key": key}), budget, write=True
            )

        assert budget.remaining() > 0
        assert (
            getattr(getattr(error.value.__cause__, "orig", None), "sqlstate", None)
            == "55P03"
        )
