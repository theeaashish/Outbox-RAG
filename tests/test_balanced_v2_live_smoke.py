"""Opt-in live smoke test for real configured Gemini and Groq via v2 Balanced SSE.

Run explicitly with network access and a disposable local PostgreSQL/pgvector DB:

    RUN_LIVE_BALANCED_SMOKE=1 \\
    DATABASE_URL='postgresql+psycopg://<user>@localhost:5432/<disposable_db>' \\
    APP_ENV=testing \\
    uv run pytest tests/test_balanced_v2_live_smoke.py -s

Use ``-k hops0`` or ``-k hops1`` to run a single hop variant explicitly, and
``-k gemini`` or ``-k groq`` to select a provider. Optionally set
``BALANCED_SMOKE_TRACE_DIR`` to write sanitized JSONL traces.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from ag_ui.core.events import Event as AGUIEvent
from fastapi.testclient import TestClient
from pydantic import TypeAdapter
from sqlalchemy import select, text
from sqlalchemy.orm import sessionmaker

from app.core.config import settings
from app.db.database import engine
from app.db.models import (
    Conversation,
    Document,
    DocumentChunk,
    KnowledgeBase,
    Message,
    MessageSource,
    Project,
    User,
)
from app.db.models.enums import DocumentStatus, MessageRole, UserStatus
from app.dependencies.auth import get_current_user
from app.dependencies.core import get_embedding_generator
from app.main import app

_EVENT_ADAPTER = TypeAdapter(AGUIEvent)
_SESSION_MAKER = sessionmaker(bind=engine, autoflush=False, autocommit=False)
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def _is_local_host(value: str) -> bool:
    """Return True for loopback hostnames or direct /tmp socket directories."""
    normalized = value.strip()
    if not normalized:
        return False
    if normalized.lower() in _LOOPBACK_HOSTS:
        return True
    path = Path(normalized)
    return (
        path.is_absolute()
        and ".." not in path.parts
        and len(path.parts) >= 2
        and path.parts[:2] == ("/", "tmp")
    )


def _assert_disposable_db() -> None:
    """Refuse to run synthetic live smoke writes against a non-local database."""
    url = engine.url
    hosts: list[str] = []
    if url.host:
        hosts.append(url.host)
    query_host = url.query.get("host")
    if isinstance(query_host, str):
        hosts.extend(query_host.split(","))
    elif query_host:
        for item in query_host:
            hosts.extend(item.split(","))

    if not hosts or not all(_is_local_host(host) for host in hosts):
        pytest.skip("Refusing to run live smoke test against a non-local database URL.")


def _sanitize_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip answer deltas before printing or saving sanitized traces."""
    sanitized: list[dict[str, Any]] = []
    for event in events:
        item = dict(event)
        if item.get("type") == "TEXT_MESSAGE_CONTENT":
            item["delta"] = f"<{len(str(item.get('delta', '')))} chars>"
        sanitized.append(item)
    return sanitized


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_BALANCED_SMOKE") != "1",
    reason="Opt-in live provider smoke test (set RUN_LIVE_BALANCED_SMOKE=1).",
)
@pytest.mark.parametrize(
    "max_hops",
    [
        pytest.param(0, id="hops0"),
        pytest.param(1, id="hops1"),
    ],
)
@pytest.mark.parametrize(
    "model_env",
    [
        pytest.param("gemini", id="gemini"),
        pytest.param("groq", id="groq"),
    ],
)
def test_live_v2_balanced_smoke(
    model_env: str,
    max_hops: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _assert_disposable_db()
    monkeypatch.setattr(settings, "balanced_enabled", True)
    monkeypatch.setattr(settings, "balanced_max_hops", max_hops)

    model_id = (
        settings.gemini_chat_model
        if model_env == "gemini"
        else settings.groq_chat_model
    )
    embedder = get_embedding_generator()

    user_id = uuid4()
    project_id = uuid4()
    kb_id = uuid4()
    conv_id = uuid4()
    doc_id = uuid4()
    user_email = f"live_smoke_{model_env}_h{max_hops}_{uuid4().hex[:8]}@example.com"
    user = User(
        id=user_id,
        email=user_email,
        email_normalized=user_email,
        name="Synthetic Smoke User",
        status=UserStatus.ACTIVE,
    )
    chunk_texts = [
        "Outbox pattern writes domain records and integration events in one database transaction.",
        "Exponential backoff with jitter reduces retry storms during transient outages.",
    ]
    embeddings = embedder.embed_documents(chunk_texts)

    with _SESSION_MAKER() as session:
        session.add(
            User(
                id=user_id,
                email=user_email,
                email_normalized=user_email,
                name="Synthetic Smoke User",
                status=UserStatus.ACTIVE,
            )
        )
        session.flush()
        session.add(Project(id=project_id, user_id=user_id, name="Smoke Project"))
        session.flush()
        session.add(
            KnowledgeBase(
                id=kb_id,
                user_id=user_id,
                project_id=project_id,
                name="Synthetic Architecture Notes",
            )
        )
        session.flush()
        session.add(
            Conversation(
                id=conv_id,
                user_id=user_id,
                project_id=project_id,
                knowledge_base_id=kb_id,
            )
        )
        session.flush()
        session.add(
            Document(
                id=doc_id,
                knowledge_base_id=kb_id,
                title="Synthetic Reliability Guide",
                filename="synthetic-reliability.md",
                mime_type="text/markdown",
                storage_path=f"synthetic/{doc_id}.md",
                sha256_hash=uuid4().hex + uuid4().hex,
                file_size=256,
                status=DocumentStatus.READY,
            )
        )
        session.flush()
        for idx, (chunk_text, vector) in enumerate(
            zip(chunk_texts, embeddings, strict=True)
        ):
            session.add(
                DocumentChunk(
                    id=uuid4(),
                    document_id=doc_id,
                    chunk_index=idx,
                    content=chunk_text,
                    embedding=vector,
                )
            )
        session.commit()

    app.dependency_overrides[get_current_user] = lambda: user
    try:
        client = TestClient(app)
        res = client.post(
            f"/api/v2/conversations/{conv_id}/messages/stream",
            json={
                "protocolVersion": "1.0",
                "threadId": str(conv_id),
                "runId": f"smoke-{model_env}-h{max_hops}-{uuid4().hex[:8]}",
                "messages": [
                    {
                        "id": f"smoke-msg-{uuid4().hex[:8]}",
                        "role": "user",
                        "content": (
                            "How does the outbox pattern work and how does backoff "
                            "help during transient outages?"
                        ),
                    }
                ],
                "forwardedProps": {
                    "model": model_id,
                    "effort": "balanced",
                },
            },
        )
        assert res.status_code == 200

        events: list[dict[str, Any]] = []
        for raw_block in res.text.replace("\r\n", "\n").split("\n\n"):
            block = raw_block.strip()
            if not block or block.startswith(":"):
                continue
            for line in block.splitlines():
                if line.startswith("data: "):
                    validated = _EVENT_ADAPTER.validate_python(json.loads(line[6:]))
                    events.append(
                        validated.model_dump(
                            mode="json", by_alias=True, exclude_none=True
                        )
                    )

        assert events[0]["type"] == "RUN_STARTED"
        assert events[-1]["type"] == "RUN_FINISHED"
        types = [e["type"] for e in events]
        assert all(not t.startswith("THINKING_") for t in types)

        citations = [
            e for e in events if e["type"] == "CUSTOM" and e["name"] == "citations"
        ]
        assert len(citations) == 1
        assert events.index(citations[0]) < types.index("TEXT_MESSAGE_START")

        steps = [
            (e["type"], e["stepName"])
            for e in events
            if e["type"] in ("STEP_STARTED", "STEP_FINISHED")
        ]
        tool_results = [
            json.loads(e["content"]) for e in events if e["type"] == "TOOL_CALL_RESULT"
        ]
        assert any(r["status"] == "ok" and r["matches"] >= 1 for r in tool_results)

        if max_hops == 0:
            assert ("STEP_STARTED", "refining") not in steps
            assert ("STEP_FINISHED", "refining") not in steps
            assert steps == [
                ("STEP_STARTED", "planning"),
                ("STEP_FINISHED", "planning"),
                ("STEP_STARTED", "retrieving"),
                ("STEP_FINISHED", "retrieving"),
                ("STEP_STARTED", "synthesizing"),
                ("STEP_FINISHED", "synthesizing"),
            ]
        else:
            # Only 2 synthetic chunks exist (< default sufficiency threshold of 3),
            # so evaluate_and_refine must open and close the refining step.
            assert ("STEP_STARTED", "refining") in steps
            assert ("STEP_FINISHED", "refining") in steps
            idx_first_ret_end = steps.index(("STEP_FINISHED", "retrieving"))
            idx_ref_start = steps.index(("STEP_STARTED", "refining"))
            idx_ref_end = steps.index(("STEP_FINISHED", "refining"))
            idx_synth_start = steps.index(("STEP_STARTED", "synthesizing"))
            assert idx_first_ret_end < idx_ref_start < idx_ref_end < idx_synth_start
            # Optional second retrieval step is present iff the model emitted a valid untried query.
            remaining_steps = steps[idx_ref_end + 1 : idx_synth_start]
            assert remaining_steps in (
                [],
                [("STEP_STARTED", "retrieving"), ("STEP_FINISHED", "retrieving")],
            )
            assert all(r["status"] == "ok" for r in tool_results)

        with _SESSION_MAKER() as session:
            assistants = list(
                session.scalars(
                    select(Message).where(
                        Message.conversation_id == conv_id,
                        Message.role == MessageRole.ASSISTANT,
                    )
                )
            )
            assert len(assistants) == 1
            sources = list(
                session.scalars(
                    select(MessageSource).where(
                        MessageSource.message_id == assistants[0].id
                    )
                )
            )
            sources_final = next(
                e
                for e in events
                if e["type"] == "CUSTOM" and e["name"] == "sources.final"
            )
            assert len(sources_final["value"]["sources"]) == len(sources)
            assert len(sources) >= 1

        trace_dir = os.getenv("BALANCED_SMOKE_TRACE_DIR")
        sanitized = _sanitize_events(events)
        if trace_dir:
            out_path = (
                Path(trace_dir) / f"balanced_v2_live_{model_env}_hops{max_hops}.jsonl"
            )
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                "\n".join(json.dumps(e) for e in sanitized) + "\n",
                encoding="utf-8",
            )
        print(
            f"\n[smoke:{model_env} hops={max_hops} model={model_id}] "
            f"events={len(events)} steps={steps}"
        )
    finally:
        app.dependency_overrides.clear()
        with _SESSION_MAKER() as session:
            session.execute(text("DELETE FROM users WHERE id = :uid"), {"uid": user_id})
            session.commit()
