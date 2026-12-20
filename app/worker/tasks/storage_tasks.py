from __future__ import annotations

import logging
from uuid import UUID

from app.core.exceptions import TransientStorageException
from app.dependencies.core import get_storage_service
from app.worker.celery_app import celery_app

logger = logging.getLogger(__name__)


@celery_app.task(
    name="storage.cleanup_knowledge_base",
    acks_late=True,
    autoretry_for=(TransientStorageException,),
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    retry_kwargs={"max_retries": 5},
)
def cleanup_knowledge_base_storage(knowledge_base_id: str) -> None:
    """Idempotently remove final and staged objects for a deleted knowledge base."""

    kb_id = UUID(knowledge_base_id)
    storage = get_storage_service()
    prefixes = (
        f"{kb_id}/",
        f"staging/knowledge-bases/{kb_id}/",
    )
    for prefix in prefixes:
        storage.delete_prefix(prefix)

    logger.info(
        "Knowledge base storage cleaned",
        extra={"phase": "success", "knowledge_base_id": str(kb_id)},
    )
