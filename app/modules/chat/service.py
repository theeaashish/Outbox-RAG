from __future__ import annotations

import logging
from asyncio import CancelledError
from collections.abc import Callable, Generator, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from contextvars import copy_context
from dataclasses import dataclass, field, replace
from threading import Lock
from time import monotonic
from uuid import UUID, uuid4

from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.ai.context.assembler import ContextAssembler
from app.core.ai.context.citations import CitationValidator
from app.core.ai.context.models import AssembledContext
from app.core.ai.llm.base import LLMProvider
from app.core.ai.llm.message_adapter import to_chat_message
from app.core.ai.llm.models import (
    ChatMessage,
    LLMStreamCompletion,
    LLMStreamDelta,
)
from app.core.ai.llm.validation import AnswerStreamValidator
from app.core.ai.prompting.base import PromptBuilder
from app.core.ai.prompting.conversational import ConversationalPromptBuilder
from app.core.ai.routing.models import ConversationMode, QueryRoutingDecision
from app.core.ai.routing.router import QueryRouter
from app.core.ai.title_generator import ConversationTitleGenerator, fallback_title
from app.core.ai.workflow.models import (
    BalancedWorkflowConfig,
    BalancedWorkflowDependencies,
    ChatEffort,
    WorkflowRetriever,
)
from app.core.ai.workflow.state import BalancedRagInput
from app.core.config import settings
from app.core.exceptions import (
    AIServiceException,
    CitationValidationException,
    DatabaseException,
    FinalizationTimeout,
    ResourceNotFoundException,
    ValidationException,
)
from app.db.bounded_finalization import FinalizationBudget, run_finalization
from app.db.classification import is_unique_constraint_violation
from app.db.models import Conversation, Message, MessageSource
from app.db.models.enums import MessageRole
from app.db.session import managed_session
from app.modules.chat.balanced import balanced_events
from app.modules.chat.events import (
    ChatStreamCitations,
    ChatStreamComplete,
    ChatStreamConversationTitle,
    ChatStreamEvent,
    ChatStreamEventType,
    ChatStreamMetadata,
    ChatStreamToken,
)
from app.modules.chat.streaming import (
    ChatStreamCancelReason,
    ChatStreamLifecycle,
    ChatStreamSnapshot,
    ChatStreamState,
)
from app.modules.retrieval.service import RetrievalService
from app.repositories.conversation import ConversationRepository
from app.repositories.message import MessageRepository
from app.repositories.message_source import MessageSourceRepository

logger = logging.getLogger(__name__)

_TITLE_EXECUTOR = ThreadPoolExecutor(
    max_workers=4,
    thread_name_prefix="chat-title",
)


@dataclass(frozen=True, slots=True)
class ChatTurnResult:
    """Application result for a completed, persisted chat turn."""

    assistant_message: Message
    context: AssembledContext | None
    routing: QueryRoutingDecision


@dataclass(frozen=True, slots=True)
class PreparedChatTurn:
    """Validated chat input. Balanced knowledge turns build their prompt later."""

    conversation_id: UUID
    knowledge_base_id: UUID
    user_id: UUID
    user_message_id: UUID
    user_content: str
    context: AssembledContext | None
    routing: QueryRoutingDecision
    assistant_message_id: UUID
    llm_provider: LLMProvider | None = None
    should_generate_title: bool = False
    prompt: list[ChatMessage] = field(default_factory=list)
    effort: ChatEffort = ChatEffort.FAST
    history: list[ChatMessage] = field(default_factory=list)
    model_id: str | None = None

    @property
    def uses_graph(self) -> bool:
        """Return True when this turn executes through the Balanced LangGraph."""

        return (
            self.effort == ChatEffort.BALANCED
            and self.routing.mode == ConversationMode.KNOWLEDGE
        )


@dataclass(slots=True)
class _StreamAnswer:
    """Only answer text and evidence from this turn can reach persistence."""

    context: AssembledContext | None
    validator: AnswerStreamValidator
    started_at: float
    parts: list[str] = field(default_factory=list)
    first_token_ms: int | None = None

    @property
    def content(self) -> str:
        """Return the trimmed accumulated answer text."""

        return "".join(self.parts).strip()


class ChatEventStream:
    """Closable iterator over domain chat stream events."""

    def __init__(
        self,
        *,
        events: Iterator[ChatStreamEvent],
        lifecycle: ChatStreamLifecycle,
    ) -> None:
        self._events = events
        self._lifecycle = lifecycle
        self._lock = Lock()
        self._closed = False

    def __iter__(self) -> Iterator[ChatStreamEvent]:
        return self

    def __next__(self) -> ChatStreamEvent:
        with self._lock:
            if self._closed:
                raise StopIteration
            try:
                event = next(self._events)
                if self._lifecycle.balanced and event.is_progress:
                    self._lifecycle.record_progress()
                return event
            except StopIteration:
                self._closed = True
                raise

    @property
    def lifecycle(self) -> ChatStreamLifecycle:
        return self._lifecycle

    @property
    def snapshot(self) -> ChatStreamSnapshot:
        return self._lifecycle.snapshot

    def request_cancel(self, reason: ChatStreamCancelReason) -> bool:
        """Attempt to cooperatively cancel an active stream."""
        return self._lifecycle.request_cancel(reason)

    def close(self) -> None:
        """Signal cooperative cancellation and serialize generator closure."""
        self._lifecycle.request_cancel(ChatStreamCancelReason.CLIENT_DISCONNECT)
        self._lifecycle.close_provider_stream()
        with self._lock:
            if self._closed:
                return
            self._closed = True
            close = getattr(self._events, "close", None)
            if callable(close):
                close()


class ChatService:
    """Application service responsible for synchronous and streaming RAG turns."""

    def __init__(
        self,
        *,
        db: Session,
        conversation_repository: ConversationRepository,
        message_repository: MessageRepository,
        retrieval_service: RetrievalService,
        context_assembler: ContextAssembler,
        prompt_builder: PromptBuilder,
        conversational_prompt_builder: ConversationalPromptBuilder,
        query_router: QueryRouter,
        llm_provider: LLMProvider,
        history_message_limit: int,
        retrieval_limit: int,
        similarity_threshold: float | None,
        stream_max_buffered_characters: int,
        workflow_retriever: WorkflowRetriever | None = None,
        citation_validator: CitationValidator | None = None,
        citation_validation_strict: bool | None = None,
        llm_provider_factory: Callable[[str | None], LLMProvider] | None = None,
        title_generator: ConversationTitleGenerator | None = None,
        title_generation_enabled: bool | None = None,
        title_generation_timeout_seconds: float | None = None,
    ) -> None:
        self._db = db
        self._workflow_retriever = workflow_retriever
        self._conversation_repository = conversation_repository
        self._message_repository = message_repository
        self._retrieval_service = retrieval_service
        self._context_assembler = context_assembler
        self._prompt_builder = prompt_builder
        self._conversational_prompt_builder = conversational_prompt_builder
        self._query_router = query_router
        self._llm_provider = llm_provider
        self._llm_provider_factory = llm_provider_factory
        self._history_message_limit = history_message_limit
        self._retrieval_limit = retrieval_limit
        self._similarity_threshold = similarity_threshold
        self._stream_max_buffered_characters = stream_max_buffered_characters
        self._citation_validator = citation_validator or CitationValidator()
        self._citation_validation_strict = (
            citation_validation_strict
            if citation_validation_strict is not None
            else settings.citation_validation_strict
        )
        self._title_generator = title_generator
        self._title_generation_enabled = (
            settings.conversation_title_enabled
            if title_generation_enabled is None
            else title_generation_enabled
        )
        self._title_generation_timeout_seconds = (
            settings.conversation_title_timeout_seconds
            if title_generation_timeout_seconds is None
            else title_generation_timeout_seconds
        )

    def _start_title_generation(
        self,
        *,
        prepared: PreparedChatTurn,
    ) -> tuple[Future[str], float] | None:
        """Launch non-blocking background title generation for untitled turns."""

        if not prepared.should_generate_title or self._title_generator is None:
            return None

        deadline = monotonic() + self._title_generation_timeout_seconds
        try:
            future = _TITLE_EXECUTOR.submit(
                copy_context().run,
                self._title_generator.generate,
                user_content=prepared.user_content,
            )
        except Exception:
            logger.warning(
                "Failed to schedule conversation title generation",
                extra={"conversation_id": str(prepared.conversation_id)},
                exc_info=True,
            )
            return None
        return future, deadline

    def _persist_conversation_title(
        self,
        *,
        user_id: UUID,
        conversation_id: UUID,
        title: str,
        budget: FinalizationBudget | None = None,
    ) -> str | None:
        """Persist generated title in an isolated transaction when still empty."""

        def save(db: Session) -> str | None:
            return ConversationRepository(db=db).set_title_if_empty(
                user_id=user_id,
                conversation_id=conversation_id,
                title=title,
            )

        try:
            if budget is not None:
                return run_finalization(save, budget, write=True)
            with managed_session() as db:
                persisted = save(db)
                if persisted is not None:
                    db.commit()
                else:
                    db.rollback()
                return persisted
        except FinalizationTimeout:
            raise
        except Exception:
            logger.warning(
                "Failed to persist generated conversation title",
                extra={"conversation_id": str(conversation_id)},
                exc_info=True,
            )
            return None

    def _try_collect_and_persist_title(
        self,
        *,
        future: Future[str],
        user_id: UUID,
        conversation_id: UUID,
        user_content: str,
        timeout_seconds: float,
        use_fallback: bool,
        budget: FinalizationBudget | None = None,
    ) -> str | None:
        """Collect a finished or bounded title future and persist it atomically."""

        generated: str | None = None
        if timeout_seconds > 0.0 or future.done():
            try:
                generated = future.result(timeout=max(0.0, timeout_seconds))
            except TimeoutError:
                logger.warning(
                    "Conversation title generation timed out",
                    extra={"conversation_id": str(conversation_id)},
                )
            except Exception:
                logger.warning(
                    "Conversation title generation worker failed",
                    extra={"conversation_id": str(conversation_id)},
                    exc_info=True,
                )

        if budget:
            budget.remaining()
        normalized = generated.strip() if generated else ""
        if not normalized:
            if not use_fallback:
                return None
            max_length = (
                self._title_generator.max_length
                if self._title_generator is not None
                else settings.conversation_title_max_length
            )
            normalized = fallback_title(user_content, max_length=max_length)

        return self._persist_conversation_title(
            user_id=user_id,
            conversation_id=conversation_id,
            title=normalized,
            budget=budget,
        )

    def _get_provider(self, model: str | None = None) -> LLMProvider:
        """Resolve LLM provider for the requested model or fallback to default."""
        if self._llm_provider_factory is not None and model is not None:
            return self._llm_provider_factory(model)
        return self._llm_provider

    def _get_conversation(
        self,
        *,
        user_id: UUID,
        conversation_id: UUID,
    ) -> Conversation:
        conversation = self._conversation_repository.get_by_user_and_id(
            user_id=user_id,
            conversation_id=conversation_id,
        )

        if conversation is None:
            raise ResourceNotFoundException("Conversation not found")
        return conversation

    def _load_history(
        self,
        *,
        conversation_id: UUID,
        exclude_message_id: UUID | None = None,
    ) -> list[ChatMessage]:
        messages = self._message_repository.list_recent_by_conversation(
            conversation_id=conversation_id,
            limit=self._history_message_limit,
            exclude_message_id=exclude_message_id,
        )
        return [
            to_chat_message(message)
            for message in messages
            if message.role in (MessageRole.USER, MessageRole.ASSISTANT)
        ]

    @staticmethod
    def _normalize_assistant_content(*, content: str) -> str:
        normalized_content = content.strip()
        if not normalized_content:
            raise AIServiceException("LLM returned an empty response")
        return normalized_content

    def prepare_turn(
        self,
        *,
        user_id: UUID,
        conversation_id: UUID,
        content: str,
        model: str | None = None,
        effort: ChatEffort = ChatEffort.FAST,
    ) -> PreparedChatTurn:
        """Build a prompt and release read resources before provider work begins."""

        if effort == ChatEffort.BALANCED and not settings.balanced_enabled:
            raise ValidationException("Balanced mode is not enabled yet")

        if effort == ChatEffort.DEEP:
            raise ValidationException("Deep research mode is not enabled yet")

        preparation_started_at = monotonic()
        provider = self._get_provider(model)

        try:
            user_message_id = self._persist_user_message(
                user_id=user_id,
                conversation_id=conversation_id,
                user_content=content,
            )
            conversation = self._get_conversation(
                user_id=user_id,
                conversation_id=conversation_id,
            )
            knowledge_base_id = conversation.knowledge_base_id
            history = self._load_history(
                conversation_id=conversation_id,
                exclude_message_id=user_message_id,
            )

            routing = self._query_router.route(
                query=content,
                conversation=history,
            )

            if routing.mode == ConversationMode.CASUAL:
                context = None
                prompt = self._conversational_prompt_builder.build(
                    conversation=history,
                    user_query=content,
                )
            elif effort == ChatEffort.BALANCED:
                # The graph retrieves evidence and builds the prompt after preparation.
                context = None
                prompt = []
            else:
                retrieved_chunks = self._retrieval_service.retrieve(
                    user_id=user_id,
                    knowledge_base_id=knowledge_base_id,
                    query=content,
                    limit=self._retrieval_limit,
                    threshold=self._similarity_threshold,
                )
                context = self._context_assembler.assemble(
                    query=content,
                    retrieved_chunks=retrieved_chunks,
                )
                prompt = self._prompt_builder.build(
                    context=context,
                    conversation=history,
                    user_query=content,
                )
        except Exception:
            self._db.rollback()
            raise

        should_generate_title = (
            self._title_generation_enabled
            and self._title_generator is not None
            and conversation.title is None
        )

        self._db.rollback()
        logger.info(
            "Chat turn prepared",
            extra={
                "phase": "success",
                "conversation_id": str(conversation_id),
                "knowledge_base_id": str(knowledge_base_id),
                "routing_mode": routing.mode.value,
                "routing_reason": routing.reason.value,
                "routing_rule": routing.rule,
                "history_count": len(history),
                "context_count": 0 if context is None else len(context.chunks),
                "retrieved_count": 0 if context is None else len(context.chunks),
                "prompt_message_count": len(prompt),
                "latency_ms": round((monotonic() - preparation_started_at) * 1000),
            },
        )
        return PreparedChatTurn(
            conversation_id=conversation_id,
            knowledge_base_id=knowledge_base_id,
            user_id=user_id,
            user_message_id=user_message_id,
            user_content=content,
            context=context,
            prompt=prompt,
            routing=routing,
            assistant_message_id=uuid4(),
            llm_provider=provider,
            should_generate_title=should_generate_title,
            effort=effort,
            history=history,
            model_id=model,
        )

    def _persist_user_message(
        self,
        *,
        user_id: UUID,
        conversation_id: UUID,
        user_content: str,
    ) -> UUID:
        try:
            with managed_session() as db:
                conversation_repository = ConversationRepository(db=db)
                message_repository = MessageRepository(db=db)

                if (
                    conversation_repository.get_by_user_and_id(
                        user_id=user_id,
                        conversation_id=conversation_id,
                    )
                    is None
                ):
                    raise ResourceNotFoundException("Conversation not found")

                user_message = Message(
                    role=MessageRole.USER,
                    content=user_content,
                    conversation_id=conversation_id,
                )
                message_repository.create(user_message)
                message_repository.flush()
                user_message_id = user_message.id
                db.commit()
                return user_message_id
        except ResourceNotFoundException:
            raise
        except SQLAlchemyError as exc:
            logger.exception(
                "User message persistence failed",
                extra={"conversation_id": str(conversation_id)},
            )
            raise DatabaseException("Failed to persist user message") from exc

    @staticmethod
    def _source_rows(
        message_id: UUID, context: AssembledContext | None, cited_citations: set[int]
    ) -> list[MessageSource]:
        if context is None:
            return []

        seen: set[int] = set()
        rows: list[MessageSource] = []
        for chunk in context.chunks:
            if chunk.citation in seen:
                continue
            seen.add(chunk.citation)
            rows.append(
                MessageSource(
                    id=uuid4(),
                    message_id=message_id,
                    citation_number=chunk.citation,
                    is_cited=chunk.citation in cited_citations,
                    source_order=len(rows),
                    document_id=chunk.document_id,
                    document_chunk_id=chunk.chunk_id,
                    document_name_snapshot=chunk.document_name,
                    chunk_index_snapshot=chunk.chunk_index,
                    retrieval_score=chunk.similarity,
                    page_start_snapshot=chunk.page_start,
                    page_end_snapshot=chunk.page_end,
                )
            )
        return rows

    def _finalize_assistant_turn(
        self,
        *,
        user_id: UUID,
        conversation_id: UUID,
        assistant_content: str,
        message_id: UUID,
        context: AssembledContext | None,
        cited_citations: set[int],
        budget: FinalizationBudget | None = None,
    ) -> Message:
        """Write once, then load the canonical answer and its ordered sources."""

        def save(db: Session) -> None:
            """Insert the assistant message and its source snapshot rows atomically."""

            conversation = ConversationRepository(db=db).get_by_user_and_id(
                user_id=user_id,
                conversation_id=conversation_id,
            )

            if conversation is None:
                raise ResourceNotFoundException("Conversation not found")

            assistant_message = Message(
                id=message_id,
                role=MessageRole.ASSISTANT,
                content=assistant_content,
                conversation_id=conversation_id,
            )
            messages = MessageRepository(db=db)
            messages.create(assistant_message)
            messages.flush()

            sources = self._source_rows(message_id, context, cited_citations)

            if sources:
                MessageSourceRepository(db=db).bulk_create(sources)

        def reload(db: Session) -> Message:
            """Reload and verify the persisted canonical assistant message and sources."""

            message = MessageRepository(db=db).get_by_id_with_sources(message_id)

            if message is None:
                raise DatabaseException(
                    "Failed to reload canonical assistant message after commit"
                )

            if (
                message.conversation_id != conversation_id
                or message.role != MessageRole.ASSISTANT
                or message.content != assistant_content
            ):
                raise DatabaseException(
                    "Duplicate message ID conflict with invalid state or different conversation"
                )

            return message

        try:
            try:
                if budget is not None:
                    run_finalization(save, budget, write=True)
                else:
                    with managed_session() as db:
                        save(db)
                        db.commit()
            except IntegrityError as exc:
                if not is_unique_constraint_violation(exc, "pk_messages"):
                    raise

                # A concurrent writer used this ID. Only accept an exact match.

            if budget is not None:
                return run_finalization(reload, budget, write=False)

            with managed_session() as db:
                return reload(db)
        except (ResourceNotFoundException, DatabaseException):
            raise
        except SQLAlchemyError as exc:
            logger.exception(
                "Assistant turn finalization failed",
                extra={"conversation_id": str(conversation_id)},
            )
            raise DatabaseException("Failed to finalize assistant turn") from exc

    def send_message(
        self,
        *,
        user_id: UUID,
        conversation_id: UUID,
        content: str,
        model: str | None = None,
    ) -> ChatTurnResult:
        """Generate and atomically persist a non-streaming chat turn."""

        prepared = self.prepare_turn(
            user_id=user_id,
            conversation_id=conversation_id,
            content=content,
            model=model,
        )
        title_task = self._start_title_generation(prepared=prepared)
        try:
            provider = prepared.llm_provider or self._llm_provider
            llm_response = provider.generate(prepared.prompt)
            assistant_content = self._normalize_assistant_content(
                content=llm_response.content
            )

            cited_citations, _ = self._validate_citations(
                prepared, assistant_content, prepared.context
            )

            assistant_message = self._finalize_assistant_turn(
                user_id=prepared.user_id,
                conversation_id=prepared.conversation_id,
                assistant_content=assistant_content,
                message_id=prepared.assistant_message_id,
                context=prepared.context,
                cited_citations=cited_citations,
            )
            if title_task is not None:
                remaining = max(0.0, title_task[1] - monotonic())
                self._try_collect_and_persist_title(
                    future=title_task[0],
                    user_id=prepared.user_id,
                    conversation_id=prepared.conversation_id,
                    user_content=prepared.user_content,
                    timeout_seconds=remaining,
                    use_fallback=True,
                )
            logger.info(
                "Chat response saved",
                extra={"phase": "success", "cited_count": len(cited_citations)},
            )
            return ChatTurnResult(
                assistant_message=assistant_message,
                context=prepared.context,
                routing=prepared.routing,
            )
        finally:
            if title_task is not None:
                title_task[0].cancel()

    def _validate_citations(
        self, prepared: PreparedChatTurn, content: str, context: AssembledContext | None
    ) -> tuple[set[int], int]:
        """Validate inline citations against the assembled context chunks."""

        if context is None:
            return set(), 0

        valid = {chunk.citation for chunk in context.chunks}
        result = self._citation_validator.validate(
            content=content, valid_citations=valid
        )

        if not result.is_valid:
            logger.warning(
                "Citation validation failed: LLM generated invalid citation IDs or malformed markers",
                extra={
                    "conversation_id": str(prepared.conversation_id),
                    "invalid_citations": result.invalid_citations,
                    "valid_citations": list(valid),
                    "citation_format_deviations": result.format_deviations,
                },
            )

            if self._citation_validation_strict:
                raise CitationValidationException(
                    "Assistant response failed citation validation",
                    invalid_citations=result.invalid_citations,
                )

        return set(result.cited_citations), result.format_deviations

    def _generate(
        self, prepared: PreparedChatTurn, lifecycle: ChatStreamLifecycle
    ) -> Generator[ChatStreamEvent | LLMStreamDelta | LLMStreamCompletion]:
        """Yield generation events from either the direct provider or Balanced graph."""

        provider = prepared.llm_provider or self._llm_provider

        if not prepared.uses_graph:
            stream = provider.stream(prepared.prompt)
            lifecycle.register_provider_stream(stream)

            try:
                yield from stream
            finally:
                lifecycle.close_provider_stream()

            return

        if self._workflow_retriever is None:
            raise RuntimeError("Balanced retrieval is not configured")

        inputs = BalancedRagInput(
            user_id=prepared.user_id,
            knowledge_base_id=prepared.knowledge_base_id,
            conversation_id=prepared.conversation_id,
            model_id=prepared.model_id,
            user_query=prepared.user_content,
            history=prepared.history,
        )
        dependencies = BalancedWorkflowDependencies(
            llm_provider=provider,
            lifecycle=lifecycle,
            deadline=lifecycle.start_generation().generation,
            assistant_message_id=prepared.assistant_message_id,
            retrieve=self._workflow_retriever,
            config=replace(
                BalancedWorkflowConfig.from_settings(settings),
                stream_max_buffered_characters=self._stream_max_buffered_characters,
            ),
        )

        yield from balanced_events(inputs, dependencies)

    def _title_events(
        self,
        prepared: PreparedChatTurn,
        task: tuple[Future[str], float],
        budget: FinalizationBudget | None = None,
    ) -> Iterator[ChatStreamEvent]:
        """Collect and persist the conversation title within remaining bounds."""

        future, deadline = task
        remaining = min(1.5, max(0.0, deadline - monotonic()))

        if budget is not None:
            remaining = min(remaining, budget.remaining())

        title = self._try_collect_and_persist_title(
            future=future,
            user_id=prepared.user_id,
            conversation_id=prepared.conversation_id,
            user_content=prepared.user_content,
            timeout_seconds=remaining,
            budget=budget,
            use_fallback=True,
        )

        if title is not None:
            yield ChatStreamEvent(
                ChatStreamEventType.CONVERSATION_TITLE,
                ChatStreamConversationTitle(prepared.conversation_id, title),
            )

    @staticmethod
    def _log_first_token(prepared: PreparedChatTurn, ttft_ms: int) -> None:
        """Log time to first answer token, warning when it exceeds the threshold."""

        slow = ttft_ms >= settings.log_slow_first_token_ms

        logger.log(
            logging.WARNING if slow else logging.INFO,
            "First chat token delayed" if slow else "First chat token received",
            extra={
                "conversation_id": str(prepared.conversation_id),
                "knowledge_base_id": str(prepared.knowledge_base_id),
                "phase": "success",
                "time_to_first_token_ms": ttft_ms,
            },
        )

    def stream_prepared_turn(self, *, prepared: PreparedChatTurn) -> ChatEventStream:
        """Stream one prepared turn and persist it only after valid completion."""

        lifecycle = ChatStreamLifecycle(balanced=prepared.uses_graph)

        return ChatEventStream(
            events=self._stream_events(prepared, lifecycle), lifecycle=lifecycle
        )

    def _stream_events(
        self, prepared: PreparedChatTurn, lifecycle: ChatStreamLifecycle
    ) -> Iterator[ChatStreamEvent]:
        """Coordinate metadata, generation, cancellation, and shared finalization."""

        started_at = (
            lifecycle.start_generation().started_at
            if prepared.uses_graph
            else monotonic()
        )
        answer = _StreamAnswer(
            prepared.context,
            AnswerStreamValidator(self._stream_max_buffered_characters),
            started_at,
        )
        title_task = None

        try:
            if not lifecycle.accepts_provider_output():
                return

            count = len(answer.context.chunks) if answer.context else 0

            yield ChatStreamEvent(
                ChatStreamEventType.METADATA,
                ChatStreamMetadata(
                    prepared.conversation_id, None if prepared.uses_graph else count
                ),
            )

            if not lifecycle.accepts_provider_output():
                return

            if not prepared.uses_graph:
                yield ChatStreamEvent(
                    ChatStreamEventType.CITATIONS, ChatStreamCitations(answer.context)
                )

            if not lifecycle.accepts_provider_output():
                return

            title_task = self._start_title_generation(prepared=prepared)

            with closing(self._generate(prepared, lifecycle)) as generation:
                for event in generation:
                    # Direct streams still validate extra provider events after completion.
                    if (
                        answer.validator.completion is None
                        and not lifecycle.accepts_provider_output()
                    ):
                        return

                    if isinstance(event, ChatStreamEvent):
                        if isinstance(event.payload, ChatStreamCitations):
                            answer.context = event.payload.context

                        yield event

                    elif isinstance(event, LLMStreamCompletion):
                        answer.validator.add_completion(event)

                        if (
                            not prepared.uses_graph
                            and not lifecycle.accept_provider_completion()
                        ):
                            return

                    elif event.content:
                        answer.validator.add_delta(event.content)
                        answer.parts.append(event.content)

                        if answer.first_token_ms is None:
                            answer.first_token_ms = round(
                                (monotonic() - answer.started_at) * 1000
                            )
                            self._log_first_token(prepared, answer.first_token_ms)

                        yield ChatStreamEvent(
                            ChatStreamEventType.TOKEN, ChatStreamToken(event.content)
                        )

                        if (
                            not prepared.uses_graph
                            and title_task
                            and title_task[0].done()
                        ):
                            yield from self._title_events(prepared, title_task)
                            title_task = None

            if lifecycle.snapshot.state == ChatStreamState.CANCELLED:
                return

            yield from self._finish_stream(prepared, lifecycle, answer, title_task)

        except CancelledError:
            if lifecycle.snapshot.state != ChatStreamState.CANCELLED:
                raise

            return

        except Exception as exc:
            if isinstance(exc, AIServiceException) and exc.code == "OUTPUT_LIMIT":
                lifecycle.request_cancel(ChatStreamCancelReason.OUTPUT_LIMIT)

            snapshot = lifecycle.snapshot

            if (
                snapshot.state == ChatStreamState.CANCELLED
                and snapshot.cancel_reason != ChatStreamCancelReason.OUTPUT_LIMIT
            ):
                logger.info(
                    "Chat stream cancelled",
                    extra={
                        "conversation_id": str(prepared.conversation_id),
                        "knowledge_base_id": str(prepared.knowledge_base_id),
                        "cancel_reason": snapshot.cancel_reason.value
                        if snapshot.cancel_reason
                        else None,
                        "delta_count": len(answer.parts),
                        "streamed_characters": answer.validator.characters,
                    },
                )
                return

            lifecycle.mark_failed()
            logger.warning(
                "Chat stream abandoned",
                extra={
                    "conversation_id": str(prepared.conversation_id),
                    "knowledge_base_id": str(prepared.knowledge_base_id),
                    "delta_count": len(answer.parts),
                    "streamed_characters": answer.validator.characters,
                },
            )
            raise

        finally:
            if title_task is not None:
                title_task[0].cancel()

    def _finish_stream(
        self,
        prepared: PreparedChatTurn,
        lifecycle: ChatStreamLifecycle,
        answer: _StreamAnswer,
        title_task: tuple[Future[str], float] | None,
    ) -> Iterator[ChatStreamEvent]:
        """Both generation paths validate and save the answer here."""

        completion = answer.validator.finish()
        context = answer.context

        # A graph may still fail after emitting its completion marker.
        if prepared.uses_graph:
            if context is None:
                raise AIServiceException("Missing synthesis context")

            if not lifecycle.accept_provider_completion():
                return

        budget = lifecycle.snapshot.budget

        if budget:
            budget.remaining()

        lifecycle.begin_validation()
        assistant_content = answer.content
        cited_citations, format_deviations = self._validate_citations(
            prepared, assistant_content, context
        )

        if budget:
            budget.remaining()

        lifecycle.begin_finalization()
        persistence_started_at = monotonic()
        assistant_message = self._finalize_assistant_turn(
            user_id=prepared.user_id,
            conversation_id=prepared.conversation_id,
            assistant_content=assistant_content,
            message_id=prepared.assistant_message_id,
            context=context,
            cited_citations=cited_citations,
            budget=budget,
        )
        lifecycle.mark_assistant_durable()

        if title_task:
            try:
                yield from self._title_events(prepared, title_task, budget)
            except FinalizationTimeout:
                logger.warning(
                    "Skipping conversation title after finalization budget expired",
                    extra={"conversation_id": str(prepared.conversation_id)},
                )

        self._log_completion(
            prepared,
            answer,
            completion,
            assistant_message,
            persistence_started_at,
            format_deviations,
        )

        lifecycle.mark_done()

        yield ChatStreamEvent(
            type=ChatStreamEventType.COMPLETE,
            payload=ChatStreamComplete(
                assistant_message=assistant_message,
                context=context,
                model=completion.model,
                finish_reason=completion.finish_reason,
                usage=completion.usage,
            ),
        )

    @staticmethod
    def _log_completion(
        prepared: PreparedChatTurn,
        answer: _StreamAnswer,
        completion: LLMStreamCompletion,
        assistant_message: Message,
        persistence_started_at: float,
        format_deviations: int,
    ) -> None:
        """Log final timing, retrieval, citation, and usage metrics for a stream."""

        context = answer.context
        retrieved_count = 0 if context is None else len(context.chunks)
        cited_count = sum(1 for s in assistant_message.sources if s.is_cited)

        logger.info(
            "Chat stream completed",
            extra={
                "phase": "success",
                "conversation_id": str(prepared.conversation_id),
                "knowledge_base_id": str(prepared.knowledge_base_id),
                "routing_mode": prepared.routing.mode.value,
                "routing_reason": prepared.routing.reason.value,
                "routing_rule": prepared.routing.rule,
                "model": completion.model,
                "finish_reason": completion.finish_reason,
                "delta_count": len(answer.parts),
                "streamed_characters": answer.validator.characters,
                "retrieved_count": retrieved_count,
                "cited_count": cited_count,
                "citation_format_deviations": format_deviations,
                "time_to_first_token_ms": answer.first_token_ms,
                "generation_latency_ms": round(
                    (persistence_started_at - answer.started_at) * 1000
                ),
                "persistence_latency_ms": round(
                    (monotonic() - persistence_started_at) * 1000
                ),
                "prompt_tokens": completion.usage.prompt_tokens
                if completion.usage
                else None,
                "completion_tokens": completion.usage.completion_tokens
                if completion.usage
                else None,
                "total_tokens": completion.usage.total_tokens
                if completion.usage
                else None,
            },
        )
