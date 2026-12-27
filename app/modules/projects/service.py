from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from uuid import UUID

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.exceptions import (
    ConflictException,
    ResourceNotFoundException,
    ValidationException,
)
from app.core.logging.context import trace_headers
from app.db.models import Document, KnowledgeBase, OutboxEvent, Project
from app.db.models.enums import OutboxEventType
from app.modules.projects.schemas import (
    PROJECT_DESCRIPTION_MAX_LENGTH,
    PROJECT_NAME_MAX_LENGTH,
)
from app.repositories.knowledge_base import KnowledgeBaseRepository
from app.repositories.project import ProjectRepository

logger = logging.getLogger(__name__)
_WHITESPACE_RE = re.compile(r"\s+")


class ProjectService:
    """Application service for project lifecycle operations."""

    def __init__(
        self,
        *,
        db: Session,
        project_repository: ProjectRepository,
        knowledge_base_repository: KnowledgeBaseRepository,
    ) -> None:
        self._db = db
        self._project_repository = project_repository
        self._knowledge_base_repository = knowledge_base_repository

    @staticmethod
    def _normalize_name(name: str) -> str:
        normalized = _WHITESPACE_RE.sub(" ", name.strip())
        if not normalized:
            raise ValidationException("Project name cannot be blank")
        if len(normalized) > PROJECT_NAME_MAX_LENGTH:
            raise ValidationException(
                f"Project name must be {PROJECT_NAME_MAX_LENGTH} characters or less"
            )
        return normalized

    @staticmethod
    def _normalize_description(description: str | None) -> str | None:
        if description is None:
            return None
        normalized = description.strip()
        if not normalized:
            return None
        if len(normalized) > PROJECT_DESCRIPTION_MAX_LENGTH:
            raise ValidationException(
                f"Project description must be {PROJECT_DESCRIPTION_MAX_LENGTH} characters or less"
            )
        return normalized

    def _get_project(self, *, user_id: UUID, project_id: UUID) -> Project:
        project = self._project_repository.get_by_user_and_id(
            user_id=user_id,
            project_id=project_id,
        )
        if project is None:
            logger.warning(
                "Project not found",
                extra={"project_id": str(project_id), "user_id": str(user_id)},
            )
            raise ResourceNotFoundException("Project not found")
        return project

    def create_project(
        self,
        *,
        user_id: UUID,
        name: str,
        description: str | None,
    ) -> Project:
        normalized_name = self._normalize_name(name)
        normalized_description = self._normalize_description(description)
        try:
            project = self._project_repository.create(
                Project(
                    user_id=user_id,
                    name=normalized_name,
                    description=normalized_description,
                )
            )
            self._project_repository.flush()
            self._knowledge_base_repository.create(
                KnowledgeBase(
                    user_id=user_id,
                    project_id=project.id,
                    name=normalized_name,
                )
            )
            self._db.commit()
        except IntegrityError as exc:
            self._db.rollback()
            logger.warning(
                "Project creation rejected; name already exists",
                extra={"user_id": str(user_id)},
            )
            raise ConflictException("A project with this name already exists") from exc
        except Exception:
            self._db.rollback()
            raise

        self._project_repository.refresh(project)

        logger.info(
            "Project created",
            extra={
                "phase": "success",
                "user_id": str(user_id),
                "project_id": str(project.id),
                "kb_id": str(project.knowledge_base.id),
            },
        )

        return project

    def list_projects(
        self,
        *,
        user_id: UUID,
        limit: int,
        offset: int,
    ) -> Sequence[Project]:
        return self._project_repository.list_by_user(
            user_id=user_id,
            limit=limit,
            offset=offset,
        )

    def get_project(self, *, user_id: UUID, project_id: UUID) -> Project:
        return self._get_project(user_id=user_id, project_id=project_id)

    def update_project(
        self,
        *,
        user_id: UUID,
        project_id: UUID,
        updates: dict[str, object],
    ) -> Project:
        project = self._get_project(user_id=user_id, project_id=project_id)
        if "name" in updates:
            raw_name = updates["name"]
            if not isinstance(raw_name, str):
                raise ValidationException("Project name cannot be blank")
            normalized_name = self._normalize_name(raw_name)
            project.name = normalized_name
            project.knowledge_base.name = normalized_name
        if "description" in updates:
            raw_description = updates["description"]
            if raw_description is not None and not isinstance(raw_description, str):
                raise ValidationException(
                    "Project description must be a string or null"
                )
            project.description = self._normalize_description(raw_description)
        try:
            self._db.commit()
        except IntegrityError as exc:
            self._db.rollback()
            logger.warning(
                "Project update rejected; name already exists",
                extra={"user_id": str(user_id), "project_id": str(project_id)},
            )
            raise ConflictException("A project with this name already exists") from exc
        except Exception:
            self._db.rollback()
            raise

        self._project_repository.refresh(project)

        logger.info(
            "Project updated",
            extra={
                "phase": "success",
                "user_id": str(user_id),
                "project_id": str(project.id),
            },
        )

        return project

    def delete_project(self, *, user_id: UUID, project_id: UUID) -> None:
        project = self._get_project(user_id=user_id, project_id=project_id)
        try:
            self._db.add(
                OutboxEvent(
                    event_type=OutboxEventType.PROJECT_STORAGE_CLEANUP,
                    aggregate_type="project",
                    aggregate_id=project.id,
                    payload={
                        **trace_headers(),
                        "knowledge_base_id": str(project.knowledge_base.id),
                    },
                )
            )
            self._project_repository.delete(project)
            self._db.commit()
        except Exception:
            self._db.rollback()
            raise
        logger.info(
            "Project deleted", extra={"phase": "success", "project_id": str(project_id)}
        )

    def document_summary(
        self, *, user_id: UUID, project_ids: list[UUID]
    ) -> tuple[dict[UUID, int], Sequence[Document]]:
        return self._project_repository.document_summary(
            user_id=user_id, project_ids=project_ids
        )
