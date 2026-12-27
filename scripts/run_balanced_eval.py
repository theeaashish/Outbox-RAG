"""Opt-in paired Fast vs Balanced retrieval evaluation (Phase H.4).

Runs five fixed synthetic questions against a disposable local PostgreSQL/pgvector
database using the configured Groq synthesis model and Jina embedding generator,
disabling conversation title generation so timings and LLM counts isolate the turn.

Usage (explicit opt-in live run; writes results to an external path):

    DATABASE_URL='postgresql+psycopg://<user>@localhost:5432/<disposable_db>' \\
    APP_ENV=testing \\
    uv run python -m scripts.run_balanced_eval \\
        --run-live \\
        --interval-seconds 0 \\
        --output /tmp/balanced-eval-results.json

Nothing in this script runs during pytest discovery.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import math
import os
import sys
from collections.abc import Generator, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import monotonic, sleep
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.orm import Session, sessionmaker

from app.core.ai._deadline_transport import ProviderRequestLifecycle
from app.core.ai.context.assembler import ContextAssembler
from app.core.ai.embeddings.base import EmbeddingGenerator
from app.core.ai.embeddings.jina import JinaEmbeddingGenerator
from app.core.ai.llm.base import LLMProvider
from app.core.ai.llm.groq import GroqLLMProvider
from app.core.ai.llm.models import ChatMessage, LLMResponse, LLMStream
from app.core.ai.prompting.conversational import ConversationalPromptBuilder
from app.core.ai.prompting.rag import RAGPromptBuilder
from app.core.ai.retrieval.models import RetrievedChunk
from app.core.ai.routing.router import QueryRouter
from app.core.ai.workflow.models import ChatEffort, QueryPlanOutput, RefinementOutput
from app.core.config import settings
from app.db.database import engine
from app.db.models import (
    Conversation,
    Document,
    DocumentChunk,
    KnowledgeBase,
    Message,
    Project,
    User,
)
from app.db.models.enums import DocumentStatus, MessageRole, UserStatus
from app.modules.chat.events import (
    ChatStreamCitations,
    ChatStreamComplete,
    ChatStreamEventType,
    ChatStreamStep,
    ChatStreamToken,
)
from app.modules.chat.service import ChatService
from app.modules.retrieval.detached import build_retriever
from app.modules.retrieval.service import RetrievalService
from app.repositories.conversation import ConversationRepository
from app.repositories.document_chunk import DocumentChunkRepository
from app.repositories.knowledge_base import KnowledgeBaseRepository
from app.repositories.message import MessageRepository

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


@dataclass(frozen=True)
class EvalChunkSpec:
    """One fixed synthetic corpus chunk with a stable document:index label."""

    doc_key: str
    doc_title: str
    chunk_index: int
    content: str

    @property
    def label(self) -> str:
        return f"{self.doc_key}:{self.chunk_index}"


@dataclass(frozen=True)
class HistoryTurn:
    """One seeded dialogue message for contextual follow-up cases."""

    role: MessageRole
    content: str


@dataclass(frozen=True)
class EvalCase:
    """One representative Fast vs Balanced paired evaluation case."""

    case_id: str
    category: str
    question: str
    expected_labels: tuple[str, ...]
    history: tuple[HistoryTurn, ...] = ()
    notes: str = ""


# Fixed shareable synthetic corpus (no secrets, no real user data).
CORPUS_CHUNKS: tuple[EvalChunkSpec, ...] = (
    EvalChunkSpec(
        doc_key="orders_api",
        doc_title="orders_api",
        chunk_index=0,
        content=(
            "Order creation prevents duplicate writes using the Idempotency-Key HTTP "
            "header. Keys are stored in PostgreSQL for 24 hours; duplicate retries "
            "return the original 201 Created response body without inserting a new order."
        ),
    ),
    EvalChunkSpec(
        doc_key="orders_api",
        doc_title="orders_api",
        chunk_index=1,
        content=(
            "Order listing endpoints use opaque cursor pagination with a default page "
            "size of 25 and a maximum of 100 items per request. Offset pagination is "
            "deprecated and must not be used by new integrations."
        ),
    ),
    EvalChunkSpec(
        doc_key="payments",
        doc_title="payments",
        chunk_index=0,
        content=(
            "Payment capture retries use exponential backoff starting at 2 seconds "
            "with up to 20 percent jitter. The gateway client makes at most 4 attempts "
            "before routing failed captures to the manual review queue."
        ),
    ),
    EvalChunkSpec(
        doc_key="payments",
        doc_title="payments",
        chunk_index=1,
        content=(
            "Automated full refunds settle within 3 to 5 business days through the "
            "payment processor. Partial refunds above 500 USD require supervisor "
            "approval before the refund command is dispatched."
        ),
    ),
    EvalChunkSpec(
        doc_key="queues",
        doc_title="queues",
        chunk_index=0,
        content=(
            "The dead-letter queue (DLQ) retains failed integration messages for 14 days. "
            "On-call engineers may replay DLQ events only after deploying the root-cause "
            "fix and passing dry-run schema validation."
        ),
    ),
    EvalChunkSpec(
        doc_key="queues",
        doc_title="queues",
        chunk_index=1,
        content=(
            "Worker consumer concurrency defaults to 8 threads per pod with a prefetch "
            "count of 1. Keeping prefetch at 1 avoids head-of-line blocking when workers "
            "process large PDF documents alongside short text uploads."
        ),
    ),
    EvalChunkSpec(
        doc_key="cache_policy",
        doc_title="cache_policy",
        chunk_index=0,
        content=(
            "Session cache entries are stored in Redis with a 7-day sliding idle TTL "
            "and a 30-day absolute lifetime. Revoking a session deletes its Redis key "
            "immediately so subsequent requests fail authentication."
        ),
    ),
    EvalChunkSpec(
        doc_key="runbook",
        doc_title="runbook",
        chunk_index=0,
        content=(
            "During blue-green deployments, rollback flips the load balancer target "
            "group back to the previous healthy stack when HTTP 5xx error rates exceed "
            "1 percent for 3 consecutive minutes."
        ),
    ),
)


# Five fixed representative cases per Phase H.4.
EVAL_CASES: tuple[EvalCase, ...] = (
    EvalCase(
        case_id="lookup",
        category="straightforward_lookup",
        question=(
            "What is the retention period of the dead-letter queue, and what must "
            "happen before engineers replay events from it?"
        ),
        expected_labels=("queues:0",),
        notes="Single-chunk factual lookup.",
    ),
    EvalCase(
        case_id="multipart",
        category="multipart_question",
        question=(
            "How does the Order API prevent duplicate writes on retries, and what is "
            "the approval rule for partial refunds above 500 USD?"
        ),
        expected_labels=("orders_api:0", "payments:1"),
        notes="Requires combining two distinct documents.",
    ),
    EvalCase(
        case_id="followup",
        category="contextual_followup",
        history=(
            HistoryTurn(
                role=MessageRole.USER,
                content="How do payment capture retries handle transient gateway failures?",
            ),
            HistoryTurn(
                role=MessageRole.ASSISTANT,
                content=(
                    "Payment capture retries use exponential backoff starting at 2 seconds "
                    "with up to 20 percent jitter, making at most 4 attempts before moving "
                    "failed captures to the manual review queue."
                ),
            ),
        ),
        question=(
            "What about when we send money back instead: how long do full ones take "
            "to settle, and when does a partial one need approval?"
        ),
        expected_labels=("payments:1",),
        notes="Pronouns/references depend on identical seeded prior history.",
    ),
    EvalCase(
        case_id="partial_evidence",
        category="insufficient_evidence",
        question=(
            "What is the default worker consumer concurrency per pod, and what is "
            "the maximum GPU memory limit configured for the reranker service?"
        ),
        expected_labels=("queues:1",),
        notes=(
            "Only worker concurrency exists in the corpus; reranker GPU limit is "
            "intentionally absent to evaluate honesty and refinement behavior."
        ),
    ),
    EvalCase(
        case_id="no_evidence",
        category="no_relevant_evidence",
        question=(
            "What is the guest Wi-Fi password for the Austin office and what is the "
            "daily lunch stipend reimbursement limit?"
        ),
        expected_labels=(),
        notes="No supporting chunks exist; expects zero invented citations.",
    ),
)


@dataclass
class RunTelemetry:
    """Per-run measurements captured from real provider, embedder, and DB boundaries."""

    planner_attempts: int = 0
    refiner_attempts: int = 0
    synthesis_attempts: int = 0
    planned_queries: list[str] = field(default_factory=list)
    refiner_proposed_query: str | None = None
    planner_outcome: str = "not_applicable"
    refiner_outcome: str = "not_applicable"
    embedding_requests: int = 0
    raw_hits: list[dict[str, Any]] = field(default_factory=list)


class _CountingLLMProvider(LLMProvider):
    """Thin proxy counting real workflow LLM attempts and structured outputs."""

    def __init__(self, inner: LLMProvider, telemetry: RunTelemetry) -> None:
        self._inner = inner
        self._telemetry = telemetry

    def generate(self, messages: list[ChatMessage]) -> LLMResponse:
        return self._inner.generate(messages)

    def generate_structured[T: BaseModel](
        self,
        messages: list[ChatMessage],
        schema: type[T],
        *,
        timeout_seconds: float,
        max_output_tokens: int,
        lifecycle: ProviderRequestLifecycle | None = None,
    ) -> T:
        if schema is QueryPlanOutput:
            self._telemetry.planner_attempts += 1
        elif schema is RefinementOutput:
            self._telemetry.refiner_attempts += 1

        result = self._inner.generate_structured(
            messages,
            schema,
            timeout_seconds=timeout_seconds,
            max_output_tokens=max_output_tokens,
            lifecycle=lifecycle,
        )
        if isinstance(result, QueryPlanOutput):
            self._telemetry.planned_queries = list(result.queries)
        elif isinstance(result, RefinementOutput):
            self._telemetry.refiner_proposed_query = result.query
        return result

    def stream(
        self,
        messages: list[ChatMessage],
        *,
        timeout_seconds: float | None = None,
    ) -> LLMStream:
        self._telemetry.synthesis_attempts += 1
        return self._inner.stream(messages, timeout_seconds=timeout_seconds)


class _CountingEmbeddingGenerator(EmbeddingGenerator):
    """Thin proxy counting query embedding requests without altering behavior."""

    def __init__(self, inner: EmbeddingGenerator, telemetry: RunTelemetry) -> None:
        self._inner = inner
        self._telemetry = telemetry

    def embed_query(
        self, text: str, *, timeout_seconds: float | None = None
    ) -> list[float]:
        self._telemetry.embedding_requests += 1
        return self._inner.embed_query(text, timeout_seconds=timeout_seconds)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._inner.embed_documents(texts)


class _GraphOutcomeHandler(logging.Handler):
    """Captures exact planner and refiner outcome statuses from balanced_graph logs."""

    def __init__(self, telemetry: RunTelemetry) -> None:
        super().__init__(level=logging.INFO)
        self._telemetry = telemetry

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        status = getattr(record, "status", None)
        if msg == "Query planner fell back to user query" and isinstance(status, str):
            self._telemetry.planner_outcome = status
        elif msg == "Retrieval queries planned":
            self._telemetry.planner_outcome = "ok"
        elif msg in (
            "Skipping retrieval refinement",
            "Retrieval refinement proposed follow-up query",
            "Retrieval refinement skipped follow-up search",
        ) and isinstance(status, str):
            if (
                status == "skipped_exhausted"
                and self._telemetry.refiner_outcome != "not_applicable"
            ):
                return
            self._telemetry.refiner_outcome = status


@contextlib.contextmanager
def _capture_raw_hits_and_outcomes(
    telemetry: RunTelemetry,
) -> Generator[None]:
    """Intercept raw DB vector hits and graph outcome logs for one run."""
    original_search = DocumentChunkRepository.search_similar

    def wrapped_search(
        self: DocumentChunkRepository,
        *,
        user_id: UUID,
        knowledge_base_id: UUID,
        embedding: list[float],
        limit: int = 5,
        threshold: float | None = None,
    ) -> list[RetrievedChunk]:
        hits = original_search(
            self,
            user_id=user_id,
            knowledge_base_id=knowledge_base_id,
            embedding=embedding,
            limit=limit,
            threshold=threshold,
        )
        for hit in hits:
            telemetry.raw_hits.append(
                {
                    "label": f"{hit.chunk.document.title}:{hit.chunk.chunk_index}",
                    "similarity": round(hit.similarity, 6),
                }
            )
        return hits

    graph_logger = logging.getLogger("app.core.ai.workflow.balanced_graph")
    previous_level = graph_logger.level
    handler = _GraphOutcomeHandler(telemetry)
    DocumentChunkRepository.search_similar = wrapped_search  # type: ignore[method-assign]
    graph_logger.setLevel(logging.INFO)
    graph_logger.addHandler(handler)
    try:
        yield
    finally:
        DocumentChunkRepository.search_similar = original_search  # type: ignore[method-assign]
        graph_logger.removeHandler(handler)
        graph_logger.setLevel(previous_level)


def _is_local_host(value: str) -> bool:
    """Allow only loopback hosts or direct /tmp socket directories."""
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


def assert_disposable_local_db(url: Any = None) -> None:
    """Refuse to run synthetic evaluation writes against a non-local database."""
    target = engine.url if url is None else url
    hosts: list[str] = []
    if target.host:
        hosts.append(target.host)
    query_host = target.query.get("host")
    if isinstance(query_host, str):
        hosts.extend(query_host.split(","))
    elif query_host:
        for item in query_host:
            hosts.extend(item.split(","))
    if not hosts or not all(_is_local_host(host) for host in hosts):
        raise RuntimeError(
            "Refusing to run paired evaluation against a non-local database URL."
        )


def compute_overlap_metrics(
    *,
    expected_labels: Sequence[str],
    raw_labels: Sequence[str],
    assembled_labels: Sequence[str],
    cited_labels: Sequence[str],
) -> dict[str, float | None]:
    """Compute coverage and relevance/support ratios without fabricating grades."""
    expected = set(expected_labels)
    raw_unique = set(raw_labels)
    assembled_unique = set(assembled_labels)
    cited_unique = set(cited_labels)

    def _coverage(found: set[str]) -> float | None:
        if not expected:
            return None
        return round(len(found & expected) / len(expected), 4)

    def _precision(found: set[str]) -> float | None:
        if not found:
            return None
        if not expected:
            return 0.0
        return round(len(found & expected) / len(found), 4)

    return {
        "raw_expected_coverage": _coverage(raw_unique),
        "assembled_expected_coverage": _coverage(assembled_unique),
        "cited_expected_coverage": _coverage(cited_unique),
        "raw_relevance_precision": _precision(raw_unique),
        "assembled_relevance_precision": _precision(assembled_unique),
        "cited_label_precision": _precision(cited_unique),
    }


def _safe_error_summary(exc: Exception) -> dict[str, str | int | None]:
    """Return a non-sensitive error summary without serializing exception text."""
    raw_code = getattr(exc, "code", None)
    code = (
        raw_code
        if isinstance(raw_code, str) and raw_code.replace("_", "").isalnum()
        else None
    )
    raw_status = getattr(exc, "status_code", None)
    status_code = (
        raw_status
        if isinstance(raw_status, int) and not isinstance(raw_status, bool)
        else None
    )
    return {
        "error_type": type(exc).__name__,
        "error_code": code,
        "status_code": status_code,
    }


def _seed_corpus(
    session_maker: sessionmaker[Session],
    embedder: EmbeddingGenerator,
) -> tuple[UUID, UUID, UUID]:
    """Seed one isolated tenant, project, KB, and the fixed synthetic corpus."""
    user_id = uuid4()
    project_id = uuid4()
    kb_id = uuid4()
    email = f"balanced_eval_{uuid4().hex[:8]}@example.com"
    doc_ids: dict[str, UUID] = {}

    vectors = embedder.embed_documents([chunk.content for chunk in CORPUS_CHUNKS])

    with session_maker() as session:
        session.add(
            User(
                id=user_id,
                email=email,
                email_normalized=email,
                name="Synthetic Eval User",
                status=UserStatus.ACTIVE,
            )
        )
        session.flush()
        session.add(Project(id=project_id, user_id=user_id, name="Eval Project"))
        session.flush()
        session.add(
            KnowledgeBase(
                id=kb_id,
                user_id=user_id,
                project_id=project_id,
                name="Synthetic Engineering Handbook",
            )
        )
        session.flush()

        for chunk_spec, vector in zip(CORPUS_CHUNKS, vectors, strict=True):
            if chunk_spec.doc_key not in doc_ids:
                doc_id = uuid4()
                doc_ids[chunk_spec.doc_key] = doc_id
                session.add(
                    Document(
                        id=doc_id,
                        knowledge_base_id=kb_id,
                        title=chunk_spec.doc_title,
                        filename=f"{chunk_spec.doc_key}.md",
                        mime_type="text/markdown",
                        storage_path=f"synthetic/{doc_id}.md",
                        sha256_hash=uuid4().hex + uuid4().hex,
                        file_size=len(chunk_spec.content.encode("utf-8")),
                        status=DocumentStatus.READY,
                    )
                )
                session.flush()

            session.add(
                DocumentChunk(
                    id=uuid4(),
                    document_id=doc_ids[chunk_spec.doc_key],
                    chunk_index=chunk_spec.chunk_index,
                    content=chunk_spec.content,
                    embedding=vector,
                )
            )
        session.commit()

    return user_id, project_id, kb_id


def _create_conversation(
    session_maker: sessionmaker[Session],
    *,
    user_id: UUID,
    project_id: UUID,
    kb_id: UUID,
    history: Sequence[HistoryTurn],
) -> UUID:
    """Create a fresh conversation and seed identical prior history turns."""
    conv_id = uuid4()
    with session_maker() as session:
        session.add(
            Conversation(
                id=conv_id,
                user_id=user_id,
                project_id=project_id,
                knowledge_base_id=kb_id,
            )
        )
        session.flush()
        base_time = datetime.now(UTC) - timedelta(minutes=len(history) + 5)
        for idx, turn in enumerate(history):
            created_at = base_time + timedelta(minutes=idx)
            session.add(
                Message(
                    id=uuid4(),
                    conversation_id=conv_id,
                    role=turn.role,
                    content=turn.content,
                    created_at=created_at,
                    updated_at=created_at,
                )
            )
        session.commit()
    return conv_id


def run_single_turn(
    *,
    session_maker: sessionmaker[Session],
    user_id: UUID,
    project_id: UUID,
    kb_id: UUID,
    case: EvalCase,
    effort: ChatEffort,
    llm_provider: LLMProvider,
    embedder: EmbeddingGenerator,
) -> dict[str, Any]:
    """Execute one Fast or Balanced turn unbuffered from before prepare_turn()."""
    conv_id = _create_conversation(
        session_maker,
        user_id=user_id,
        project_id=project_id,
        kb_id=kb_id,
        history=case.history,
    )
    telemetry = RunTelemetry()
    counting_llm = _CountingLLMProvider(llm_provider, telemetry)
    counting_embedder = _CountingEmbeddingGenerator(embedder, telemetry)

    answer_parts: list[str] = []
    steps: list[dict[str, str]] = []
    assembled_hits: list[dict[str, Any]] = []
    context_chars = 0
    cited_labels: list[str] = []
    all_persisted_labels: list[str] = []
    finish_reason: str | None = None
    usage: dict[str, int | None] | None = None
    error_summary: dict[str, str | int | None] | None = None
    first_token_ms: float | None = None

    started_at = monotonic()
    with session_maker() as db, _capture_raw_hits_and_outcomes(telemetry):
        retrieval_service = RetrievalService(
            embedding_generator=counting_embedder,
            chunk_repository=DocumentChunkRepository(db=db),
            knowledge_base_repository=KnowledgeBaseRepository(db=db),
        )
        service = ChatService(
            db=db,
            conversation_repository=ConversationRepository(db=db),
            message_repository=MessageRepository(db=db),
            retrieval_service=retrieval_service,
            workflow_retriever=build_retriever(counting_embedder),
            context_assembler=ContextAssembler(
                max_characters=settings.chat_context_max_characters
            ),
            prompt_builder=RAGPromptBuilder(),
            conversational_prompt_builder=ConversationalPromptBuilder(),
            query_router=QueryRouter(),
            llm_provider=counting_llm,
            history_message_limit=settings.chat_history_message_limit,
            retrieval_limit=settings.default_top_k,
            similarity_threshold=settings.similarity_threshold,
            stream_max_buffered_characters=settings.chat_stream_max_buffered_characters,
            citation_validation_strict=settings.citation_validation_strict,
            title_generator=None,
            title_generation_enabled=False,
        )

        try:
            prepared = service.prepare_turn(
                user_id=user_id,
                conversation_id=conv_id,
                content=case.question,
                effort=effort,
            )
            for event in service.stream_prepared_turn(prepared=prepared):
                if event.type in (
                    ChatStreamEventType.STEP_STARTED,
                    ChatStreamEventType.STEP_FINISHED,
                ) and isinstance(event.payload, ChatStreamStep):
                    steps.append(
                        {"type": event.type.value, "step_name": event.payload.step_name}
                    )
                elif event.type == ChatStreamEventType.CITATIONS and isinstance(
                    event.payload, ChatStreamCitations
                ):
                    ctx = event.payload.context
                    if ctx is not None:
                        context_chars = len(ctx.block)
                        assembled_hits = [
                            {
                                "label": f"{chunk.document_name}:{chunk.chunk_index}",
                                "citation": chunk.citation,
                                "similarity": round(chunk.similarity, 6),
                            }
                            for chunk in ctx.chunks
                        ]
                elif event.type == ChatStreamEventType.TOKEN and isinstance(
                    event.payload, ChatStreamToken
                ):
                    if event.payload.delta:
                        if first_token_ms is None:
                            first_token_ms = round((monotonic() - started_at) * 1000, 2)
                        answer_parts.append(event.payload.delta)
                elif event.type == ChatStreamEventType.COMPLETE and isinstance(
                    event.payload, ChatStreamComplete
                ):
                    finish_reason = event.payload.finish_reason
                    if event.payload.usage is not None:
                        usage = {
                            "input_tokens": event.payload.usage.prompt_tokens,
                            "output_tokens": event.payload.usage.completion_tokens,
                            "total_tokens": event.payload.usage.total_tokens,
                        }
                    for src in event.payload.assistant_message.sources:
                        label = (
                            f"{src.document_name_snapshot}:{src.chunk_index_snapshot}"
                        )
                        all_persisted_labels.append(label)
                        if src.is_cited:
                            cited_labels.append(label)
        # Record any per-turn error without serializing potentially sensitive details.
        except Exception as exc:  # noqa: BLE001
            error_summary = _safe_error_summary(exc)

    total_ms = round((monotonic() - started_at) * 1000, 2)
    raw_labels = [item["label"] for item in telemetry.raw_hits]
    assembled_labels = [item["label"] for item in assembled_hits]
    overlap = compute_overlap_metrics(
        expected_labels=case.expected_labels,
        raw_labels=raw_labels,
        assembled_labels=assembled_labels,
        cited_labels=cited_labels,
    )

    retrieving_steps = sum(
        1
        for s in steps
        if s["type"] == ChatStreamEventType.STEP_STARTED.value
        and s["step_name"] == "retrieving"
    )
    refiner_entered = any(
        s["type"] == ChatStreamEventType.STEP_STARTED.value
        and s["step_name"] == "refining"
        for s in steps
    )

    return {
        "case_id": case.case_id,
        "category": case.category,
        "effort": effort.value,
        "conversation_id": str(conv_id),
        "question": case.question,
        "expected_labels": list(case.expected_labels),
        "elapsed_to_first_token_ms": first_token_ms,
        "total_elapsed_ms": total_ms,
        "raw_hits": telemetry.raw_hits,
        "raw_unique_chunks": len(set(raw_labels)),
        "assembled_hits": assembled_hits,
        "assembled_chunk_count": len(assembled_hits),
        "persisted_labels": all_persisted_labels,
        "cited_labels": cited_labels,
        "cited_count": len(set(cited_labels)),
        "context_characters": context_chars,
        **overlap,
        "workflow_llm_attempts": (
            telemetry.planner_attempts
            + telemetry.refiner_attempts
            + telemetry.synthesis_attempts
        ),
        "planner_attempts": telemetry.planner_attempts,
        "refiner_attempts": telemetry.refiner_attempts,
        "synthesis_attempts": telemetry.synthesis_attempts,
        "query_embedding_requests": telemetry.embedding_requests,
        "synthesis_usage": usage,
        "planner_outcome": telemetry.planner_outcome,
        "planner_fallback": (telemetry.planner_outcome not in ("ok", "not_applicable")),
        "planned_queries": telemetry.planned_queries,
        "refiner_outcome": telemetry.refiner_outcome,
        "refiner_proposed_query": telemetry.refiner_proposed_query,
        "refiner_entered_step": refiner_entered,
        "refinement_second_search_ran": retrieving_steps >= 2,
        "steps": steps,
        "finish_reason": finish_reason,
        "error": error_summary,
        "answer_text": "".join(answer_parts),
        "human_supported_answer": None,
    }


def _validate_interval_seconds(value: float) -> float:
    """Ensure pacing interval is a finite non-negative number of seconds."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError("interval_seconds must be a finite non-negative number")
    return float(value)


def _parse_interval_seconds(raw: str) -> float:
    """Argparse type validator for ``--interval-seconds``."""
    try:
        parsed = float(raw)
        return _validate_interval_seconds(parsed)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "--interval-seconds must be a finite non-negative number"
        ) from exc


def run_paired_evaluation(
    *,
    output_path: Path,
    interval_seconds: float = 0.0,
) -> dict[str, Any]:
    """Execute all 5 Fast vs Balanced pairs on local disposable pgvector."""
    interval_seconds = _validate_interval_seconds(interval_seconds)
    assert_disposable_local_db()
    if not settings.groq_api_key.strip():
        raise RuntimeError("GROQ_API_KEY is required for the live paired evaluation.")
    if not settings.jina_api_key.get_secret_value().strip():
        raise RuntimeError("JINA_API_KEY is required for the live paired evaluation.")

    previous_enabled = settings.balanced_enabled
    previous_hops = settings.balanced_max_hops
    settings.balanced_enabled = True
    settings.balanced_max_hops = 1

    session_maker = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    llm_provider = GroqLLMProvider()
    embedder = JinaEmbeddingGenerator()
    user_id: UUID | None = None
    last_turn_started_at: float | None = None

    def _pace_before_turn() -> None:
        """Wait outside turn measurement to honor start-to-start minimum interval."""
        nonlocal last_turn_started_at
        if interval_seconds > 0 and last_turn_started_at is not None:
            wait = interval_seconds - (monotonic() - last_turn_started_at)
            if wait > 0:
                sleep(wait)
        last_turn_started_at = monotonic()

    try:
        user_id, project_id, kb_id = _seed_corpus(session_maker, embedder)
        pairs: list[dict[str, Any]] = []
        for case in EVAL_CASES:
            _pace_before_turn()
            fast_result = run_single_turn(
                session_maker=session_maker,
                user_id=user_id,
                project_id=project_id,
                kb_id=kb_id,
                case=case,
                effort=ChatEffort.FAST,
                llm_provider=llm_provider,
                embedder=embedder,
            )
            _pace_before_turn()
            balanced_result = run_single_turn(
                session_maker=session_maker,
                user_id=user_id,
                project_id=project_id,
                kb_id=kb_id,
                case=case,
                effort=ChatEffort.BALANCED,
                llm_provider=llm_provider,
                embedder=embedder,
            )
            pairs.append(
                {
                    "case_id": case.case_id,
                    "category": case.category,
                    "notes": case.notes,
                    "expected_labels": list(case.expected_labels),
                    "fast": fast_result,
                    "balanced": balanced_result,
                }
            )

        failed_turns = sum(
            1
            for pair in pairs
            for mode in ("fast", "balanced")
            if pair[mode]["error"] is not None
        )
        payload: dict[str, Any] = {
            "executed_at_utc": datetime.now(UTC).isoformat(),
            "failed_turns": failed_turns,
            "configuration": {
                "synthesis_provider": "groq",
                "synthesis_model": settings.groq_chat_model,
                "synthesis_temperature": settings.groq_chat_temperature,
                "synthesis_max_output_tokens": settings.groq_chat_max_output_tokens,
                "embedding_provider": "jina",
                "embedding_model": settings.jina_embedding_model,
                "similarity_threshold": settings.similarity_threshold,
                "fast_top_k": settings.default_top_k,
                "fast_context_max_characters": settings.chat_context_max_characters,
                "balanced_max_hops": settings.balanced_max_hops,
                "balanced_max_planned_queries": settings.balanced_max_planned_queries,
                "balanced_per_query_limit": settings.balanced_per_query_limit,
                "balanced_max_context_chunks": settings.balanced_max_context_chunks,
                "balanced_max_context_characters": (
                    settings.balanced_max_context_characters
                ),
                "balanced_min_sufficient_chunks": (
                    settings.balanced_min_sufficient_chunks
                ),
                "balanced_min_top_similarity": settings.balanced_min_top_similarity,
                "title_generation_enabled": False,
                "interval_seconds": interval_seconds,
            },
            "corpus": [asdict(chunk) for chunk in CORPUS_CHUNKS],
            "pairs": pairs,
        }

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return payload
    finally:
        settings.balanced_enabled = previous_enabled
        settings.balanced_max_hops = previous_hops
        embedder.close()
        if user_id is not None:
            with session_maker() as cleanup:
                cleanup.execute(
                    text("DELETE FROM users WHERE id = :uid"), {"uid": user_id}
                )
                cleanup.commit()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Opt-in paired Fast vs Balanced RAG evaluation (Phase H.4)."
    )
    parser.add_argument(
        "--run-live",
        action="store_true",
        help="Required explicit opt-in flag to invoke configured Groq and Jina APIs.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="External path to write the JSON evaluation report.",
    )
    parser.add_argument(
        "--interval-seconds",
        type=_parse_interval_seconds,
        default=0.0,
        help=(
            "Optional minimum start-to-start interval in seconds between consecutive "
            "measured turns (default: 0). Waiting occurs strictly outside turn timing."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if not args.run_live:
        print(
            "Refusing to call live APIs without --run-live. "
            "Pass --run-live --output <external-path> with a disposable local DATABASE_URL.",
            file=sys.stderr,
        )
        return 2

    if os.getenv("APP_ENV") not in ("testing", "development"):
        print(
            "Warning: recommended APP_ENV=testing for disposable evaluation runs.",
            file=sys.stderr,
        )

    report = run_paired_evaluation(
        output_path=args.output,
        interval_seconds=args.interval_seconds,
    )
    failed_turns = int(report.get("failed_turns", 0))
    print(
        f"Wrote {len(report['pairs'])} paired evaluations to {args.output} "
        f"(failed_turns={failed_turns})"
    )
    return 1 if failed_turns else 0


if __name__ == "__main__":
    raise SystemExit(main())
