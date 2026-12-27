from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

from celery import Task

from app.core.exceptions import (
    TransientAIServiceException,
    TransientDatabaseException,
    TransientStorageException,
)
from app.db.models.enums import DocumentStatus
from app.db.session import SessionLocal
from app.repositories.document import DocumentRepository
from app.worker.celery_app import celery_app
from app.worker.dependencies import build_document_ingestion_service

logger = logging.getLogger(__name__)


class DocumentProcessTask(Task):
    """Custom Celery task for document ingestion handling final failure transitions."""

    def on_failure(
        self,
        exc: Exception,
        task_id: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        einfo: Any,
    ) -> None:
        """Mark document as FAILED when retry budget is exhausted or on unhandled failure."""
        super().on_failure(exc, task_id, args, kwargs, einfo)

        document_id_str = args[0] if args else kwargs.get("document_id")
        if not document_id_str:
            return

        try:
            document_id = UUID(str(document_id_str))
        except (ValueError, TypeError):
            return

        token = getattr(self.request, "processing_token", None)
        if token is None:
            # If no processing token was claimed, this worker never owned the claim
            return

        db = SessionLocal()
        try:
            document_repo = DocumentRepository(db=db)
            document = document_repo.get_for_update(document_id=document_id)
            if document is None or document.status in (
                DocumentStatus.READY,
                DocumentStatus.FAILED,
            ):
                db.rollback()
                return

            if document.processing_token == token:
                document.status = DocumentStatus.FAILED
                document.last_error = str(exc)[:4000]
                document.processing_started_at = None
                document.processing_token = None
                db.commit()
                logger.warning(
                    "Document marked as failed after task failure",
                    extra={
                        "document_id": str(document_id),
                        "task_id": task_id,
                        "token": str(token),
                    },
                )
            else:
                db.rollback()
                logger.warning(
                    "Celery on_failure skipped: document superseded by newer token",
                    extra={
                        "document_id": str(document_id),
                        "task_id": task_id,
                        "task_token": str(token),
                        "db_token": str(document.processing_token)
                        if document
                        else None,
                    },
                )
        except Exception:
            db.rollback()
            logger.exception(
                "Failed to transition document to FAILED in Celery on_failure",
                extra={"document_id": str(document_id)},
            )
        finally:
            db.close()


@celery_app.task(
    base=DocumentProcessTask,
    bind=True,
    name="document.process",
    acks_late=True,
    reject_on_worker_lost=True,
    autoretry_for=(
        TransientAIServiceException,
        TransientDatabaseException,
        TransientStorageException,
    ),
    retry_backoff=True,
    retry_backoff_max=60,
    retry_jitter=True,
    retry_kwargs={"max_retries": 3},
)
def process_document(self, document_id: str) -> None:
    """Process a document asynchronously."""

    celery_retries = int(getattr(self.request, "retries", 0))

    logger.info(
        "Starting document processing task",
        extra={
            "phase": "start",
            "document_id": document_id,
            "celery_retries": celery_retries,
        },
    )

    db = SessionLocal()

    try:
        ingestion_service = build_document_ingestion_service(db=db)

        def _on_token_claimed(token: UUID) -> None:
            # Lightweight plumbing only: store the token on the task request context
            # for Celery on_failure fencing. No I/O or fallible operations.
            # NOTE ON CRASH WINDOW: The DB claim transaction commits before this callback runs.
            # If the process or container dies in that microscopic window, on_failure will not
            # have the token, and the document remains in PROCESSING with the new token.
            # Stale timeout lease recovery (document_processing_timeout_seconds) is the intentional
            # safety mechanism that reclaims the document.
            self.request.processing_token = token

        token = ingestion_service.process_document(
            document_id=UUID(document_id),
            on_token_claimed=_on_token_claimed,
        )

        logger.info(
            "Document processing task completed",
            extra={
                "phase": "success",
                "document_id": document_id,
                "celery_retries": celery_retries,
                "token": str(token) if token else None,
            },
        )

    finally:
        db.close()


@celery_app.task(name="document.cleanup_stale_uploads", acks_late=True)
def cleanup_stale_uploads() -> None:
    """Periodic maintenance task to clean up abandoned UPLOADING documents."""
    from datetime import timedelta

    from app.dependencies.core import (
        get_file_hasher,
        get_optional_presigned_url_service,
        get_storage_service,
        get_upload_validator,
    )
    from app.modules.document.service import DocumentService
    from app.repositories.knowledge_base import KnowledgeBaseRepository

    db = SessionLocal()
    try:
        service = DocumentService(
            db=db,
            knowledge_base_repository=KnowledgeBaseRepository(db=db),
            document_repository=DocumentRepository(db=db),
            validator=get_upload_validator(),
            hasher=get_file_hasher(),
            storage=get_storage_service(),
            presigned_url_service=get_optional_presigned_url_service(),
        )
        deleted = service.cleanup_stale_uploading_documents(
            older_than=timedelta(hours=24),
            batch_size=100,
        )
        if deleted > 0:
            logger.info("Cleaned up %d stale UPLOADING documents", deleted)
    except Exception:
        logger.exception("Failed to clean up stale UPLOADING documents")
        raise
    finally:
        db.close()
