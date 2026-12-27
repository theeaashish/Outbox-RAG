from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.modules.document.schemas import DocumentResponse

PROJECT_NAME_MAX_LENGTH = 60
PROJECT_DESCRIPTION_MAX_LENGTH = 280


class ProjectCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=PROJECT_NAME_MAX_LENGTH)
    description: str | None = Field(
        default=None, max_length=PROJECT_DESCRIPTION_MAX_LENGTH
    )


class ProjectUpdateRequest(BaseModel):
    name: str | None = Field(
        default=None, min_length=1, max_length=PROJECT_NAME_MAX_LENGTH
    )
    description: str | None = Field(
        default=None, max_length=PROJECT_DESCRIPTION_MAX_LENGTH
    )


class ProjectResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    description: str | None
    knowledge_base_id: UUID
    created_at: datetime
    updated_at: datetime


class ProjectListResponse(BaseModel):
    results: list[ProjectResponse]


class ProjectDocumentSummary(BaseModel):
    counts: dict[UUID, int]
    recent: list[DocumentResponse]
