from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app.db.models import Document, KnowledgeBase, Project
from app.repositories.base import BaseRepository


class ProjectRepository(BaseRepository[Project]):
    """Repository for project persistence and user-scoped lookups."""

    def __init__(self, *, db: Session) -> None:
        super().__init__(db=db, model=Project)

    def get_by_user_and_id(self, *, user_id: UUID, project_id: UUID) -> Project | None:
        statement = (
            select(Project)
            .options(selectinload(Project.knowledge_base))
            .where(Project.id == project_id, Project.user_id == user_id)
        )
        return self.db.scalar(statement)

    def list_by_user(
        self,
        *,
        user_id: UUID,
        limit: int = 50,
        offset: int = 0,
    ) -> Sequence[Project]:
        statement = (
            select(Project)
            .options(selectinload(Project.knowledge_base))
            .where(Project.user_id == user_id)
            .order_by(Project.created_at.desc(), Project.id.desc())
            .limit(limit)
            .offset(offset)
        )
        return self.db.scalars(statement).all()

    def document_summary(
        self, *, user_id: UUID, project_ids: list[UUID]
    ) -> tuple[dict[UUID, int], Sequence[Document]]:
        owned = (
            KnowledgeBase.user_id == user_id,
            KnowledgeBase.project_id.in_(project_ids),
        )
        counts = (
            select(KnowledgeBase.id, func.count(Document.id))
            .outerjoin(Document, Document.knowledge_base_id == KnowledgeBase.id)
            .where(*owned)
            .group_by(KnowledgeBase.id)
        )
        recent = (
            select(Document)
            .join(KnowledgeBase, Document.knowledge_base_id == KnowledgeBase.id)
            .where(*owned)
            .order_by(Document.created_at.desc(), Document.id.desc())
            .limit(6)
        )
        return dict(self.db.execute(counts).tuples().all()), self.db.scalars(
            recent
        ).all()
