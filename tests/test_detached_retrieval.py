from asyncio import CancelledError
from socketserver import BaseRequestHandler, TCPServer
from threading import Event, Thread
from time import monotonic
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from anyio import Event as AsyncEvent
from anyio.abc import TaskStatus
from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import NullPool, QueuePool

from app.core.ai.embeddings.base import EmbeddingGenerator
from app.core.ai.workflow import models
from app.core.ai.workflow.models import BalancedWorkflowConfig, WorkflowDeadline
from app.core.config import settings
from app.core.exceptions import TransientDatabaseException
from app.db import async_pool, bounded_read
from app.modules.chat.streaming import ChatStreamCancelReason, ChatStreamLifecycle
from app.modules.retrieval import detached


def test_detached_retrieval_caps_both_operations_to_remaining_generation_budget(
    monkeypatch: pytest.MonkeyPatch,
):
    now = 10.0
    monkeypatch.setattr(models, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(detached, "monotonic", lambda: now)
    config = BalancedWorkflowConfig.from_settings(settings)
    generator = MagicMock(spec=EmbeddingGenerator)
    run_read = MagicMock(return_value=[])
    monkeypatch.setattr(detached, "run_bounded_read", run_read)

    def embed(query: str, *, timeout_seconds: float) -> list[float]:
        nonlocal now
        assert query == "search"
        assert timeout_seconds == 2.5
        run_read.assert_not_called()
        now += 1.25
        return [1.0]

    generator.embed_query.side_effect = embed
    assert (
        detached.retrieve_detached(
            user_id=uuid4(),
            knowledge_base_id=uuid4(),
            query=" search ",
            embedding_generator=generator,
            config=config,
            lifecycle=ChatStreamLifecycle(),
            deadline=WorkflowDeadline(generation_deadline=12.5),
        )
        == []
    )
    generator.embed_query.assert_called_once()
    run_read.assert_called_once()
    assert run_read.call_args.kwargs["deadline"] == 12.5


@pytest.mark.parametrize("interruption", ["expired", "cancelled"])
@pytest.mark.parametrize("before_embedding", [False, True])
def test_detached_retrieval_stops_before_next_io(
    monkeypatch: pytest.MonkeyPatch, interruption: str, before_embedding: bool
):
    now = 10.0
    monkeypatch.setattr(models, "time", SimpleNamespace(monotonic=lambda: now))
    generator = MagicMock(spec=EmbeddingGenerator)
    run_read = MagicMock()
    monkeypatch.setattr(detached, "run_bounded_read", run_read)
    lifecycle = ChatStreamLifecycle()

    def interrupt() -> list[float]:
        nonlocal now
        if interruption == "expired":
            now = 12.0
        else:
            lifecycle.request_cancel(ChatStreamCancelReason.TOTAL_TIMEOUT)
        return [1.0]

    if before_embedding:
        interrupt()
    else:
        generator.embed_query.side_effect = lambda *_args, **_kwargs: interrupt()

    error = TimeoutError if interruption == "expired" else CancelledError
    with pytest.raises(error):
        detached.retrieve_detached(
            user_id=uuid4(),
            knowledge_base_id=uuid4(),
            query="search",
            embedding_generator=generator,
            config=BalancedWorkflowConfig.from_settings(settings),
            lifecycle=lifecycle,
            deadline=WorkflowDeadline(generation_deadline=12.0),
        )

    assert generator.embed_query.call_count == (0 if before_embedding else 1)
    run_read.assert_not_called()


@pytest.mark.parametrize("server_timeout_enabled", [True, False])
def test_bounded_read_limits_postgres_statements_and_recovers(
    server_timeout_enabled: bool,
):
    def slow_read(db: Session) -> None:
        timeout = db.scalar(text("SHOW statement_timeout"))
        assert isinstance(timeout, str) and timeout.endswith("ms")
        assert 0 < int(timeout.removesuffix("ms")) <= 400
        if not server_timeout_enabled:
            # Exercise the client-side deadline independently of PostgreSQL's timer.
            db.execute(text("SET LOCAL statement_timeout = 0"))
        db.execute(text("SELECT pg_sleep(5)"))

    started = monotonic()
    with pytest.raises(TransientDatabaseException):
        bounded_read.run_bounded_read(slow_read, deadline=started + 0.4)
    assert monotonic() - started < 1.5
    pool = async_pool.async_engine.pool
    assert isinstance(pool, QueuePool)
    assert pool.checkedout() == 0
    assert (
        bounded_read.run_bounded_read(
            lambda db: db.scalar(text("SELECT 42")), deadline=monotonic() + 2
        )
        == 42
    )


def test_bounded_read_caps_pool_checkout(monkeypatch: pytest.MonkeyPatch):
    test_engine = create_async_engine(
        async_pool.async_engine.url, pool_size=1, max_overflow=0, pool_timeout=5
    )
    monkeypatch.setattr(async_pool, "async_engine", test_engine)

    async def occupy_connection(*, task_status: TaskStatus[AsyncEvent]) -> None:
        async with test_engine.connect():
            release = AsyncEvent()
            task_status.started(release)
            await release.wait()

    portal = async_pool.database_portal()
    holder, release = portal.start_task(occupy_connection)
    read = MagicMock()
    try:
        started = monotonic()
        with pytest.raises(TransientDatabaseException):
            bounded_read.run_bounded_read(read, deadline=started + 0.2)
        assert monotonic() - started < 1.5
        read.assert_not_called()
    finally:
        portal.call(release.set)
        holder.result(timeout=2)
        portal.call(test_engine.dispose)


def test_bounded_read_interrupts_stalled_database_handshake(
    monkeypatch: pytest.MonkeyPatch,
):
    connected = Event()
    release = Event()

    class SilentDatabase(BaseRequestHandler):
        def handle(self) -> None:
            connected.set()
            release.wait(timeout=3)

    with TCPServer(("127.0.0.1", 0), SilentDatabase) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        test_engine = create_async_engine(
            f"postgresql+psycopg://user@127.0.0.1:{server.server_address[1]}/db",
            poolclass=NullPool,
        )
        monkeypatch.setattr(async_pool, "async_engine", test_engine)
        read = MagicMock()
        try:
            started = monotonic()
            with pytest.raises(TransientDatabaseException):
                bounded_read.run_bounded_read(read, deadline=started + 0.4)
            assert monotonic() - started < 1.5
            assert connected.is_set()
            read.assert_not_called()
        finally:
            release.set()
            server.shutdown()
            thread.join()
            async_pool.database_portal().call(test_engine.dispose)


def test_cancel_after_checkout_skips_vector_query(monkeypatch: pytest.MonkeyPatch):
    """Ensure cancellation right after connection checkout skips vector search."""
    lifecycle = ChatStreamLifecycle()
    search = MagicMock(return_value=[])
    monkeypatch.setattr(detached.DocumentChunkRepository, "search_similar", search)

    def read(callback, **kwargs):
        # Simulate disconnect after checkout while setting the statement timeout.
        lifecycle.request_cancel()
        return callback(MagicMock(spec=Session))

    monkeypatch.setattr(detached, "run_bounded_read", read)
    retrieve = detached.build_retriever(MagicMock(spec=EmbeddingGenerator))
    with pytest.raises(CancelledError):
        retrieve(
            user_id=uuid4(),
            knowledge_base_id=uuid4(),
            query="search",
            config=BalancedWorkflowConfig.from_settings(settings),
            lifecycle=lifecycle,
            deadline=WorkflowDeadline.from_timeout(10),
        )
    search.assert_not_called()


def test_cancel_during_checkout_skips_statement_setup():
    """Ensure cancellation during connection checkout skips statement timeout SQL."""
    lifecycle = ChatStreamLifecycle()
    engine = async_pool.async_engine.sync_engine
    statements = MagicMock()

    def cancel_on_checkout(*args):
        lifecycle.request_cancel()

    event.listen(engine, "checkout", cancel_on_checkout)
    event.listen(engine, "before_cursor_execute", statements)
    try:
        with pytest.raises(CancelledError):
            detached.retrieve_detached(
                user_id=uuid4(),
                knowledge_base_id=uuid4(),
                query="search",
                embedding_generator=MagicMock(spec=EmbeddingGenerator),
                config=BalancedWorkflowConfig.from_settings(settings),
                lifecycle=lifecycle,
                deadline=WorkflowDeadline.from_timeout(5),
            )
    finally:
        event.remove(engine, "checkout", cancel_on_checkout)
        event.remove(engine, "before_cursor_execute", statements)
    statements.assert_not_called()
