from datetime import UTC, datetime
from typing import cast
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Table, create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.core.pagination import CursorCodec
from app.db.models import Conversation, User
from app.db.session import get_db
from app.dependencies.auth import get_current_user
from app.dependencies.core import get_cursor_codec
from app.main import app

PATH = "/api/v2/conversations/search"


@pytest.fixture
def search_client(monkeypatch):
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    cast(Table, Conversation.__table__).create(engine)
    user = User(id=uuid4())
    with Session(engine) as db:
        bases = [uuid4(), uuid4()]
        for n, title in enumerate(
            ["old Plan", "PLAN", "new plan", "100%_done", None, "private plan"], 1
        ):
            db.add(
                Conversation(
                    id=UUID(int=n),
                    user_id=user.id if n < 6 else uuid4(),
                    project_id=uuid4(),
                    knowledge_base_id=bases[n % 2],
                    title=title,
                    created_at=datetime(2025, 1, 1, tzinfo=UTC),
                )
            )
        # Matches are outside the former 50 most recent chats per project.
        for n in range(110):
            db.add(
                Conversation(
                    user_id=user.id,
                    project_id=uuid4(),
                    knowledge_base_id=bases[n % 2],
                    title=f"Unrelated {n}",
                    created_at=datetime(2025, 2, 1, tzinfo=UTC),
                )
            )
        db.commit()
        monkeypatch.setitem(app.dependency_overrides, get_db, lambda: db)
        monkeypatch.setitem(app.dependency_overrides, get_current_user, lambda: user)
        monkeypatch.setitem(
            app.dependency_overrides,
            get_cursor_codec,
            lambda: CursorCodec(signing_key="search-test"),
        )
        with TestClient(app) as client:
            yield client, user
    engine.dispose()


def test_search_across_projects_and_signed_cursor_scope(search_client):
    client, user = search_client
    params = {"q": " plan ", "page_size": 2}
    first = client.get(PATH, params=params).json()
    assert [row["title"] for row in first["items"]] == ["new plan", "PLAN"]
    assert len({row["knowledge_base_id"] for row in first["items"]}) == 2
    cursor = first["page_info"]["next_cursor"]
    second = client.get(PATH, params={**params, "after": cursor}).json()
    assert [row["title"] for row in second["items"]] == ["old Plan"]
    assert second["page_info"]["next_cursor"] is None
    back = client.get(
        PATH, params={**params, "before": second["page_info"]["previous_cursor"]}
    ).json()
    assert back["items"] == first["items"]
    assert client.get(PATH, params={"q": "other", "after": cursor}).status_code in (
        400,
        422,
    )
    user.id = uuid4()
    assert client.get(PATH, params={**params, "after": cursor}).status_code in (
        400,
        422,
    )


def test_literal_titles_and_empty_search(search_client):
    client, _ = search_client
    for q, expected in [("%", "100%_done"), ("_", "100%_done"), ("New chat", None)]:
        result = client.get(PATH, params={"q": q}).json()
        assert [item["title"] for item in result["items"]] == [expected]
    assert client.get(PATH, params={"q": "   "}).status_code in (400, 422)
    assert client.get(PATH, params={"q": "plan", "page_size": 101}).status_code == 422
