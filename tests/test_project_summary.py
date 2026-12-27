from datetime import UTC, datetime, timedelta
from typing import cast
from uuid import uuid4

from sqlalchemy import Table, create_engine
from sqlalchemy.orm import Session
from sqlalchemy.schema import CreateTable

from app.db.models import Document, KnowledgeBase
from app.repositories.project import ProjectRepository


def test_summary_limits_recent_documents_and_excludes_other_users() -> None:
    user_id = uuid4()
    engine = create_engine("sqlite://")
    with Session(engine) as db:
        # Exercise the ORM queries without PostgreSQL-specific DDL constraints.
        for model in (KnowledgeBase, Document):
            ddl = str(
                CreateTable(cast(Table, model.__table__)).compile(engine)
            ).replace("status::text", "status")
            db.connection().exec_driver_sql(ddl)
        projects = [uuid4() for _ in range(4)]
        bases = [uuid4() for _ in projects]
        for i, project_id in enumerate(projects):
            db.add(
                KnowledgeBase(
                    id=bases[i],
                    project_id=project_id,
                    name=str(i),
                    user_id=uuid4() if i == 2 else user_id,
                )
            )
        start = datetime.now(UTC)
        for i in range(10):
            db.add(
                Document(
                    knowledge_base_id=bases[0 if i < 8 else i - 6],
                    title=str(i),
                    filename=str(i),
                    mime_type="application/pdf",
                    file_size=10,
                    storage_path=str(i),
                    sha256_hash=str(i),
                    created_at=start + timedelta(seconds=i),
                )
            )
        counts, recent = ProjectRepository(db=db).document_summary(
            user_id=user_id, project_ids=projects[:3]
        )
        assert counts == {bases[0]: 8, bases[1]: 0}
        assert [doc.filename for doc in recent] == ["7", "6", "5", "4", "3", "2"]


def test_summary_route_requires_one_to_eight_project_ids() -> None:
    from unittest.mock import Mock

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from app.dependencies.auth import get_current_user
    from app.dependencies.controllers import get_project_controller
    from app.modules.projects.routes import router
    from app.modules.projects.schemas import ProjectDocumentSummary

    user_id, kb_id = uuid4(), uuid4()
    projects = [uuid4(), uuid4()]
    app = FastAPI()
    app.include_router(router)
    controller = Mock()
    controller.document_summary.return_value = ProjectDocumentSummary(
        counts={kb_id: 3}, recent=[]
    )
    app.dependency_overrides[get_current_user] = lambda: Mock(id=user_id)
    app.dependency_overrides[get_project_controller] = lambda: controller
    path = "/projects/document-summary"
    with TestClient(app) as client:
        response = client.get(
            path, params={"project_ids": [str(id_) for id_ in projects]}
        )
        assert response.json() == {"counts": {str(kb_id): 3}, "recent": []}
        assert client.get(path).status_code == 422
        assert (
            client.get(
                path, params={"project_ids": [str(uuid4()) for _ in range(9)]}
            ).status_code
            == 422
        )
    controller.document_summary.assert_called_once_with(
        user_id=user_id, project_ids=projects
    )
