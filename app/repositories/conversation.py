from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from uuid import UUID

from sqlalchemy import ColumnElement, func, select, tuple_, update
from sqlalchemy.orm import Session

from app.core.pagination import CursorPage, CursorPosition
from app.db.models import Conversation
from app.repositories.base import BaseRepository


class ConversationRepository(BaseRepository[Conversation]):
    """Repository for Conversation model operations."""

    def __init__(self, *, db: Session) -> None:
        super().__init__(
            db=db,
            model=Conversation,
        )

    def get_by_user_and_id(
        self,
        *,
        user_id: UUID,
        conversation_id: UUID,
    ) -> Conversation | None:
        """Retrieve a conversation by user and conversation ID."""
        statement = select(Conversation).where(
            Conversation.id == conversation_id,
            Conversation.user_id == user_id,
        )
        return self.db.scalar(statement)

    def list_by_user_and_knowledge_base(
        self,
        *,
        user_id: UUID,
        knowledge_base_id: UUID,
        limit: int = 50,
        offset: int = 0,
    ) -> Sequence[Conversation]:
        """Return conversations for a user's knowledge base ordered newest first."""
        statement = (
            select(Conversation)
            .where(
                Conversation.knowledge_base_id == knowledge_base_id,
                Conversation.user_id == user_id,
            )
            .order_by(
                Conversation.created_at.desc(),
                Conversation.id.desc(),
            )
            .limit(limit)
            .offset(offset)
        )
        return self.db.scalars(statement).all()

    def list_page_by_user_and_knowledge_base(
        self,
        *,
        user_id: UUID,
        knowledge_base_id: UUID,
        page_size: int,
        snapshot_timestamp: datetime,
        after: CursorPosition | None = None,
        before: CursorPosition | None = None,
    ) -> CursorPage[Conversation]:
        """Return a stable keyset page for a user's knowledge base ordered by creation time descending."""

        return self._page(
            filters=[
                Conversation.user_id == user_id,
                Conversation.knowledge_base_id == knowledge_base_id,
            ],
            page_size=page_size,
            snapshot_timestamp=snapshot_timestamp,
            after=after,
            before=before,
        )

    def search_titles(
        self,
        *,
        user_id: UUID,
        query: str,
        page_size: int,
        snapshot_timestamp: datetime,
        after: CursorPosition | None = None,
        before: CursorPosition | None = None,
    ) -> CursorPage[Conversation]:
        title = func.coalesce(
            func.nullif(func.trim(Conversation.title), ""), "New chat"
        )
        return self._page(
            filters=[
                Conversation.user_id == user_id,
                title.icontains(query, autoescape=True),
            ],
            page_size=page_size,
            snapshot_timestamp=snapshot_timestamp,
            after=after,
            before=before,
        )

    def list_by_knowledge_base(
        self,
        *,
        knowledge_base_id: UUID,
        limit: int = 50,
        offset: int = 0,
    ) -> Sequence[Conversation]:
        """Return conversations for a knowledge base ordered newest first."""
        statement = (
            select(Conversation)
            .where(Conversation.knowledge_base_id == knowledge_base_id)
            .order_by(
                Conversation.created_at.desc(),
                Conversation.id.desc(),
            )
            .limit(limit)
            .offset(offset)
        )
        return self.db.scalars(statement).all()

    def list_page_by_knowledge_base(
        self,
        *,
        knowledge_base_id: UUID,
        page_size: int,
        snapshot_timestamp: datetime,
        after: CursorPosition | None = None,
        before: CursorPosition | None = None,
    ) -> CursorPage[Conversation]:
        """Return a stable keyset page ordered by creation time descending."""

        return self._page(
            filters=[Conversation.knowledge_base_id == knowledge_base_id],
            page_size=page_size,
            snapshot_timestamp=snapshot_timestamp,
            after=after,
            before=before,
        )

    def _page(
        self,
        *,
        filters: list[ColumnElement[bool]],
        page_size: int,
        snapshot_timestamp: datetime,
        after: CursorPosition | None,
        before: CursorPosition | None,
    ) -> CursorPage[Conversation]:
        position = tuple_(Conversation.created_at, Conversation.id)
        if after is not None:
            filters.append(position < (after.created_at, after.entity_id))
        if before is not None:
            filters.append(position > (before.created_at, before.entity_id))
        filters.append(Conversation.created_at <= snapshot_timestamp)

        descending = before is None
        ordering = (
            (Conversation.created_at.desc(), Conversation.id.desc())
            if descending
            else (Conversation.created_at.asc(), Conversation.id.asc())
        )
        statement = (
            select(Conversation)
            .where(*filters)
            .order_by(*ordering)
            .limit(page_size + 1)
        )
        items = list(self.db.scalars(statement))
        has_more = len(items) > page_size
        items = items[:page_size]
        if not descending:
            items.reverse()

        return CursorPage(
            items=items,
            has_next_page=has_more if descending else before is not None,
            has_previous_page=after is not None if descending else has_more,
            snapshot_timestamp=snapshot_timestamp,
        )

    def set_title_if_empty(
        self,
        *,
        user_id: UUID,
        conversation_id: UUID,
        title: str,
    ) -> str | None:
        """Atomically persist conversation title only when it is currently NULL."""

        statement = (
            update(Conversation)
            .where(
                Conversation.id == conversation_id,
                Conversation.user_id == user_id,
                Conversation.title.is_(None),
            )
            .values(
                title=title,
                updated_at=func.now(),
            )
            .returning(Conversation.title)
        )

        return self.db.scalar(statement)
