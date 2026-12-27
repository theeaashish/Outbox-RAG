"""Tests for structured logging formatting, rotation, routing, and trace propagation."""

from __future__ import annotations

import asyncio
import gzip
import json
import logging
import os
from datetime import UTC, datetime, timedelta
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

import httpx
from fastapi import Depends
from starlette.responses import StreamingResponse

from app.core.config import settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging
from app.core.logging.context import Trace, current_trace, trace_headers, upload_flow
from app.core.logging.files import LogFile
from app.core.logging.formatting import EventFormatter
from app.core.logging.middleware import LoggedAPI, log_request_start
from app.db.models.enums import OutboxEventType
from app.worker.logging_setup import enter_task, exit_task
from app.worker.tasks import outbox_tasks

ZONE = ZoneInfo("Asia/Kolkata")
logger = logging.getLogger("app.modules.retrieval.service")


def record(level: int = logging.INFO) -> logging.LogRecord:
    """Build a deterministic retrieval log record with mixed public and private fields."""

    event = logger.makeRecord(
        logger.name,
        level,
        "service.py",
        42,
        "Search completed",
        (),
        None,
        extra={
            "phase": "success",
            "duration_ms": 2410,
            "top_score": 0.94,
            "query_length": 121,
            "token": "SECRET",
            "content": "PRIVATE",
        },
    )
    event.created = datetime(2026, 12, 20, 9, 2, 1, 124000, tzinfo=UTC).timestamp()

    return event


def test_console_and_file_views(monkeypatch):
    """Verify pretty, plain, and JSON output views respect allowlists and symbols."""

    monkeypatch.setattr(logging.getLogger("app"), "level", logging.INFO)
    logging.getLogger("app").setLevel(logging.INFO)

    rid = str(uuid4())
    token = current_trace.set(Trace(flow_id=rid, request_id=rid))

    try:
        formatter = EventFormatter(ZONE, style_name="pretty", color=True)
        pretty = formatter.format(record())
        plain = EventFormatter(ZONE, file=True).format(record())
        data = json.loads(EventFormatter(ZONE, style_name="json").format(record()))
        stamp = "20 Dec 2026 02:32:01.124 PM IST"

        assert pretty.index(rid[:8]) < pretty.index(stamp) < pretty.index("INFO")
        assert plain.startswith(f"request_id={rid} | {stamp} | INFO")
        assert "\n" not in pretty and "\n" not in plain

        long_event = record(logging.DEBUG)
        long_event.__dict__["model"] = "example-model-" * 12

        assert "\n" not in formatter.format(long_event)
        assert list(data)[:3] == ["request_id", "timestamp", "level"]
        assert "✓" in pretty and "2.41s" in pretty and "RETRIEVAL" in pretty
        assert rid[:8] in pretty and rid not in pretty
        assert "20 Dec 2026 02:32:01.124 PM IST" in plain
        assert rid in plain and "\x1b" not in plain and "top_score=0.94" in plain
        assert data["request_id"] == rid and data["duration_ms"] == 2410
        assert data["timestamp"].endswith("+05:30")

        for text in (pretty, plain, str(data)):
            assert "PRIVATE" not in text and "SECRET" not in text
            assert "query_length" not in text

        assert "query_length" in formatter.format(record(logging.DEBUG))

        for level, symbol, code in [
            (logging.WARNING, "⚠", "33"),
            (logging.ERROR, "✗", "31"),
            (logging.CRITICAL, "✗", "1;35"),
        ]:
            line = formatter.format(record(level))
            assert symbol in line and f"\x1b[{code}m" in line

    finally:
        current_trace.reset(token)


def test_sensitive_messages_and_exception_text(monkeypatch):
    """Verify URLs, secrets, and raw exception messages are redacted from log lines."""

    output = StringIO()
    handler = logging.StreamHandler(output)
    handler.setFormatter(EventFormatter(ZONE, file=True))

    test_logger = logging.getLogger("app.test")
    monkeypatch.setattr(test_logger, "handlers", [handler])
    monkeypatch.setattr(test_logger, "propagate", False)

    test_logger.warning("Failed https://storage.example/?signature=SECRET")
    test_logger.warning("Authentication failed password=SECRET")

    try:
        raise ValueError("SECRET raw provider input")
    except ValueError:
        test_logger.exception(
            "Generation failed", extra={"error": "SECRET", "file_name": "SECRET"}
        )

    text = output.getvalue()

    assert len(text.splitlines()) == 3
    assert "ValueError" in text and "test_logging.py:" in text
    assert "SECRET" not in text


def test_file_rotation_by_day_size_and_retention(tmp_path):
    """Verify LogFile rotates by date and size, compresses archives, and prunes stale files."""

    path = tmp_path / "app.log"
    path.write_text("yesterday")

    previous = (datetime.now(ZONE) - timedelta(days=1)).timestamp()
    os.utime(path, (previous, previous))

    handler = LogFile(path, ZONE, 24, 14, True)
    stale = handler.archive / f"app.2000-01-01.{uuid4().hex}.log.gz"
    stale.touch()

    handler.emit(record())
    handler.emit(record())

    assert not stale.exists()

    archives = list(handler.archive.glob("*.log.gz"))

    assert len(archives) == 2
    assert {gzip.decompress(p.read_bytes()).strip() for p in archives} == {
        b"yesterday",
        b"Search completed",
    }
    assert path.read_text().strip() == "Search completed"


def test_app_worker_error_routing(tmp_path: Path, monkeypatch):
    """Verify app, worker, and error records are routed to their respective log files."""

    # Isolate root handler installation from pytest's own capture handlers.
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    monkeypatch.setattr(root, "level", logging.WARNING)

    for name in ("app", "uvicorn", "uvicorn.error", "uvicorn.access", "celery"):
        instance = logging.getLogger(name)

        for key in ("level", "propagate", "handlers"):
            monkeypatch.setattr(
                instance, key, [] if key == "handlers" else getattr(instance, key)
            )

    monkeypatch.setattr(settings, "log_directory", str(tmp_path))
    monkeypatch.setattr(settings, "log_level", "INFO")
    monkeypatch.setattr(settings, "log_file_enabled", True)

    configure_logging()
    logger.info("API started")
    logger.debug("Internal details")
    logger.error("API failed")

    configure_logging(worker=True)
    logger.info("Worker started")
    logger.error("Worker failed")

    app = (tmp_path / "app.log").read_text()
    worker = (tmp_path / "worker.log").read_text()
    errors = (tmp_path / "error.log").read_text()

    assert (
        "API started" in app and "Internal details" not in app and "Worker" not in app
    )
    assert "Worker started" in worker and "API" not in worker
    assert (
        "started" not in errors and "API failed" in errors and "Worker failed" in errors
    )


def test_requests_streaming_and_errors(monkeypatch):
    """Verify per-request trace isolation across streaming, failures, 404s, and uploads."""

    output = StringIO()
    handler = logging.StreamHandler(output)
    handler.setFormatter(EventFormatter(ZONE, file=True))

    api = logging.getLogger("app.core.logging.middleware")
    monkeypatch.setattr(api, "handlers", [handler])
    monkeypatch.setattr(api, "propagate", False)
    monkeypatch.setattr(settings, "log_requests_enabled", True)

    app = LoggedAPI(dependencies=[Depends(log_request_start)])
    register_exception_handlers(app)

    @app.get("/stream")
    async def stream():
        """Return a two-chunk SSE response echoing the active request ID."""

        async def body():
            """Yield the request ID twice across an async context switch."""

            yield trace_headers()["request_id"]
            await asyncio.sleep(0)
            yield trace_headers()["request_id"]

        return StreamingResponse(body(), media_type="text/event-stream")

    @app.get("/failed")
    async def failed():
        """Raise an unhandled exception containing sensitive text."""

        raise ValueError("PRIVATE")

    @app.get("/upload/{document_id}")
    def upload(document_id: UUID):
        """Return active trace headers after upload flow binding."""

        return trace_headers()

    async def run():
        """Exercise concurrent streams, error routes, 404s, and upload flow IDs."""

        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)

        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            responses = await asyncio.gather(
                *(
                    client.get("/stream", headers={"X-Request-ID": "spoof"})
                    for _ in range(6)
                )
            )

            assert len({r.headers["X-Request-ID"] for r in responses}) == 6

            for r in responses:
                rid = r.headers["X-Request-ID"]
                assert UUID(rid).version == 4 and r.text == rid * 2
                assert r.headers["X-Flow-ID"] == rid

            failed = await client.get("/failed")
            assert failed.status_code == 500 and UUID(failed.headers["X-Request-ID"])

            missing = await client.get("/missing?password=PRIVATE")
            assert missing.status_code == 404 and UUID(missing.headers["X-Request-ID"])

            document_id = uuid4()
            response = await client.get(f"/upload/{document_id}")
            assert (
                response.json()["flow_id"]
                == response.headers["X-Flow-ID"]
                == str(document_id)
            )
            assert current_trace.get() is None

    asyncio.run(run())

    lines = output.getvalue()

    assert "PRIVATE" not in lines
    assert "ValueError" in lines and lines.count("GET /failed failed") == 1
    assert "status_code=500" in lines and "duration_ms=" in lines


def test_outbox_and_celery_task_propagation(monkeypatch):
    """Verify trace headers propagate from outbox publishing into Celery task execution."""

    parent = Trace(flow_id=str(uuid4()), request_id=str(uuid4()))
    token = current_trace.set(parent)

    try:
        document_id = uuid4()
        upload_flow(document_id)

        event = SimpleNamespace(
            id=uuid4(),
            aggregate_id=document_id,
            event_type=OutboxEventType.DOCUMENT_PROCESS,
            payload={"document_id": str(document_id), **trace_headers()},
        )

        repo = MagicMock()
        repo.claim_batch.return_value = (uuid4(), [event])
        repo.dead_letter_stale_exhausted.return_value = 0

        monkeypatch.setattr(outbox_tasks, "SessionLocal", MagicMock())
        monkeypatch.setattr(
            outbox_tasks, "OutboxEventRepository", MagicMock(return_value=repo)
        )

        send = MagicMock()
        monkeypatch.setattr(outbox_tasks.celery_app, "send_task", send)

        outbox_tasks.publish_outbox_events()

        headers = send.call_args.kwargs["headers"]

        assert headers == {"flow_id": str(document_id), "request_id": parent.request_id}
        assert current_trace.get() is parent

        @outbox_tasks.celery_app.task(name="test.capture_trace", ignore_result=True)
        def capture():
            """Return the trace active inside the executed Celery task."""

            return current_trace.get()

        result = outbox_tasks.celery_app.tasks["test.capture_trace"].apply(
            headers=headers, throw=True
        )

        assert result.result == Trace(str(document_id), parent.request_id, result.id)
        assert current_trace.get() is parent

    finally:
        current_trace.reset(token)


def test_exit_task_handles_missing_or_reused_trace_token():
    """Skip reset safely when task_prerun did not set a token or postrun repeats."""

    outer = Trace(flow_id=str(uuid4()), request_id=str(uuid4()))
    token = current_trace.set(outer)

    try:
        exit_task(
            SimpleNamespace(name="no_token", request=SimpleNamespace()), "FAILURE"
        )
        assert current_trace.get() is outer

        exit_task(SimpleNamespace(name="no_request", request=None), "FAILURE")
        assert current_trace.get() is outer

        request = SimpleNamespace(headers={"flow_id": str(uuid4())})
        task = SimpleNamespace(name="repeat", request=request)
        enter_task(task, str(uuid4()))
        assert current_trace.get() is not outer

        exit_task(task, "SUCCESS")
        assert current_trace.get() is outer

        exit_task(task, "SUCCESS")
        assert current_trace.get() is outer
    finally:
        current_trace.reset(token)
