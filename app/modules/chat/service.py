from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from threading import Lock
from time import perf_counter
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
    LLMStream,
    LLMStreamCompletion,
    LLMStreamDelta,
    LLMUsage,
)
from app.core.ai.prompting.base import PromptBuilder
from app.core.ai.prompting.conversational import ConversationalPromptBuilder
from app.core.ai.routing.models import ConversationMode, QueryRoutingDecision
from app.core.ai.routing.router import QueryRouter
from app.core.ai.title_generator import ConversationTitleGenerator, fallback_title
from app.core.config import settings
from app.core.exceptions import (
    AIServiceException,
    CitationValidationException,
    DatabaseException,
    ResourceNotFoundException,
)
from app.db.classification import is_unique_constraint_violation
from app.db.models import Conversation, Message, MessageSource
from app.db.models.enums import MessageRole
from app.db.session import managed_session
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
    """Validated, prompt-ready chat work with no active DB transaction."""

    conversation_id: UUID
    knowledge_base_id: UUID
    user_id: UUID
    user_message_id: UUID
    user_content: str
    context: AssembledContext | None
    prompt: list[ChatMessage]
    routing: QueryRoutingDecision
    assistant_message_id: UUID
    llm_provider: LLMProvider | None = None
    should_generate_title: bool = False


from enum import StrEnum


@dataclass(frozen=True, slots=True)
class ChatStreamMetadata:
    conversation_id: UUID
    source_count: int


@dataclass(frozen=True, slots=True)
class ChatStreamCitations:
    context: AssembledContext | None


@dataclass(frozen=True, slots=True)
class ChatStreamToken:
    delta: str


@dataclass(frozen=True, slots=True)
class ChatStreamComplete:
    assistant_message: Message
    context: AssembledContext | None
    model: str
    finish_reason: str
    usage: LLMUsage | None


@dataclass(frozen=True, slots=True)
class ChatStreamConversationTitle:
    conversation_id: UUID
    title: str


class ChatStreamEventType(StrEnum):
    METADATA = "metadata"
    CITATIONS = "citations"
    TOKEN = "token"
    CONVERSATION_TITLE = "conversation.title"
    COMPLETE = "complete"


type ChatStreamPayload = (
    ChatStreamMetadata
    | ChatStreamCitations
    | ChatStreamToken
    | ChatStreamConversationTitle
    | ChatStreamComplete
)


@dataclass(frozen=True, slots=True)
class ChatStreamEvent:
    type: ChatStreamEventType
    payload: ChatStreamPayload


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
                return next(self._events)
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

    _SUCCESSFUL_STREAM_FINISH_REASONS = frozenset({"stop", "length"})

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
        citation_validator: CitationValidator | None = None,
        citation_validation_strict: bool | None = None,
        llm_provider_factory: Callable[[str | None], LLMProvider] | None = None,
        title_generator: ConversationTitleGenerator | None = None,
        title_generation_enabled: bool | None = None,
        title_generation_timeout_seconds: float | None = None,
    ) -> None:
        self._db = db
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

        deadline = perf_counter() + self._title_generation_timeout_seconds
        try:
            future = _TITLE_EXECUTOR.submit(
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
    ) -> str | None:
        """Persist generated title in an isolated transaction when still empty."""

        try:
            with managed_session() as db:
                repo = ConversationRepository(db=db)
                persisted = repo.set_title_if_empty(
                    user_id=user_id,
                    conversation_id=conversation_id,
                    title=title,
                )
                if persisted is not None:
                    db.commit()
                else:
                    db.rollback()
                return persisted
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
    ) -> PreparedChatTurn:
        """Build a prompt and release read resources before provider work begins."""

        preparation_started_at = perf_counter()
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
                "conversation_id": str(conversation_id),
                "knowledge_base_id": str(knowledge_base_id),
                "routing_mode": routing.mode.value,
                "routing_reason": routing.reason.value,
                "routing_rule": routing.rule,
                "history_count": len(history),
                "context_count": 0 if context is None else len(context.chunks),
                "retrieved_count": 0 if context is None else len(context.chunks),
                "prompt_message_count": len(prompt),
                "latency_ms": round((perf_counter() - preparation_started_at) * 1000),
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

    def _finalize_assistant_turn(
        self,
        *,
        user_id: UUID,
        conversation_id: UUID,
        assistant_content: str,
        message_id: UUID,
        context: AssembledContext | None,
        cited_citations: set[int],
    ) -> Message:
        try:
            with managed_session() as db:
                conversation_repository = ConversationRepository(db=db)
                message_repository = MessageRepository(db=db)
                message_source_repository = MessageSourceRepository(db=db)

                if (
                    conversation_repository.get_by_user_and_id(
                        user_id=user_id,
                        conversation_id=conversation_id,
                    )
                    is None
                ):
                    raise ResourceNotFoundException("Conversation not found")

                assistant_message = Message(
                    id=message_id,
                    role=MessageRole.ASSISTANT,
                    content=assistant_content,
                    conversation_id=conversation_id,
                )
                try:
                    message_repository.create(assistant_message)
                    message_repository.flush()
                except IntegrityError as exc:
                    db.rollback()
                    if is_unique_constraint_violation(exc, "pk_messages"):
                        existing = message_repository.get_by_id_with_sources(message_id)
                        if (
                            existing is not None
                            and existing.conversation_id == conversation_id
                            and existing.role == MessageRole.ASSISTANT
                            and existing.content == assistant_content
                        ):
                            logger.info(
                                "Assistant message finalization already completed by concurrent execution",
                                extra={
                                    "message_id": str(message_id),
                                    "source_count": len(existing.sources),
                                },
                            )
                            return existing
                        raise DatabaseException(
                            "Duplicate message ID conflict with invalid state or different conversation"
                        )
                    raise

                if context is not None and context.chunks:
                    seen_citations: set[int] = set()
                    sources_to_create: list[MessageSource] = []
                    next_source_order = 0
                    for chunk in context.chunks:
                        if chunk.citation in seen_citations:
                            continue
                        seen_citations.add(chunk.citation)

                        sources_to_create.append(
                            MessageSource(
                                id=uuid4(),
                                message_id=assistant_message.id,
                                citation_number=chunk.citation,
                                is_cited=chunk.citation in cited_citations,
                                source_order=next_source_order,
                                document_id=chunk.document_id,
                                document_chunk_id=chunk.chunk_id,
                                document_name_snapshot=chunk.document_name,
                                chunk_index_snapshot=chunk.chunk_index,
                                retrieval_score=chunk.similarity,
                                page_start_snapshot=chunk.page_start,
                                page_end_snapshot=chunk.page_end,
                            )
                        )
                        next_source_order += 1

                    if sources_to_create:
                        message_source_repository.bulk_create(sources_to_create)

                db.commit()
                reloaded = message_repository.get_by_id_with_sources(message_id)
                if reloaded is None:
                    raise DatabaseException(
                        "Failed to reload canonical assistant message after commit"
                    )
                return reloaded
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

            if prepared.context is not None:
                valid_citations = {chunk.citation for chunk in prepared.context.chunks}
                validation = self._citation_validator.validate(
                    content=assistant_content,
                    valid_citations=valid_citations,
                )
                if not validation.is_valid:
                    logger.warning(
                        "Citation validation failed: LLM generated invalid citation IDs or malformed markers",
                        extra={
                            "conversation_id": str(prepared.conversation_id),
                            "invalid_citations": validation.invalid_citations,
                            "valid_citations": list(valid_citations),
                        },
                    )
                    if self._citation_validation_strict:
                        raise CitationValidationException(
                            "Assistant response failed citation validation",
                            invalid_citations=validation.invalid_citations,
                        )
                cited_citations = set(validation.cited_citations)
            else:
                cited_citations = set()

            assistant_message = self._finalize_assistant_turn(
                user_id=prepared.user_id,
                conversation_id=prepared.conversation_id,
                assistant_content=assistant_content,
                message_id=prepared.assistant_message_id,
                context=prepared.context,
                cited_citations=cited_citations,
            )
            if title_task is not None:
                remaining = max(0.0, title_task[1] - perf_counter())
                self._try_collect_and_persist_title(
                    future=title_task[0],
                    user_id=prepared.user_id,
                    conversation_id=prepared.conversation_id,
                    user_content=prepared.user_content,
                    timeout_seconds=remaining,
                    use_fallback=True,
                )
            return ChatTurnResult(
                assistant_message=assistant_message,
                context=prepared.context,
                routing=prepared.routing,
            )
        finally:
            if title_task is not None:
                title_task[0].cancel()

    def stream_prepared_turn(
        self,
        *,
        prepared: PreparedChatTurn,
    ) -> ChatEventStream:
        """Stream one prepared turn and persist it only after valid completion."""

        lifecycle = ChatStreamLifecycle()

        def events() -> Iterator[ChatStreamEvent]:
            content_parts: list[str] = []
            buffered_characters = 0
            completion: LLMStreamCompletion | None = None
            delta_count = 0
            generation_started_at = perf_counter()
            first_token_at: float | None = None
            provider_stream: LLMStream | None = None
            title_task: tuple[Future[str], float] | None = None
            title_resolved = False
            try:
                if not lifecycle.accepts_provider_output():
                    return

                yield ChatStreamEvent(
                    type=ChatStreamEventType.METADATA,
                    payload=ChatStreamMetadata(
                        conversation_id=prepared.conversation_id,
                        source_count=0
                        if prepared.context is None
                        else len(prepared.context.chunks),
                    ),
                )

                if not lifecycle.accepts_provider_output():
                    return

                yield ChatStreamEvent(
                    type=ChatStreamEventType.CITATIONS,
                    payload=ChatStreamCitations(context=prepared.context),
                )

                if not lifecycle.accepts_provider_output():
                    return

                title_task = self._start_title_generation(prepared=prepared)
                provider = prepared.llm_provider or self._llm_provider
                provider_stream = provider.stream(prepared.prompt)
                lifecycle.register_provider_stream(provider_stream)

                for event in provider_stream:
                    if isinstance(event, LLMStreamDelta):
                        if not event.content:
                            continue

                        if not lifecycle.accepts_provider_output():
                            return

                        if completion is not None:
                            raise AIServiceException(
                                "LLM emitted content after completion"
                            )

                        new_size = buffered_characters + len(event.content)
                        if new_size > self._stream_max_buffered_characters:
                            lifecycle.request_cancel(
                                ChatStreamCancelReason.OUTPUT_LIMIT
                            )
                            raise AIServiceException(
                                "LLM response exceeded output limit"
                            )

                        content_parts.append(event.content)
                        buffered_characters = new_size
                        delta_count += 1

                        if first_token_at is None:
                            first_token_at = perf_counter()
                            ttft_ms = round(
                                (first_token_at - generation_started_at) * 1000
                            )
                            logger.info(
                                "First chat token received",
                                extra={
                                    "conversation_id": str(prepared.conversation_id),
                                    "knowledge_base_id": str(
                                        prepared.knowledge_base_id
                                    ),
                                    "time_to_first_token_ms": ttft_ms,
                                },
                            )

                        yield ChatStreamEvent(
                            type=ChatStreamEventType.TOKEN,
                            payload=ChatStreamToken(delta=event.content),
                        )
                        if (
                            title_task is not None
                            and not title_resolved
                            and title_task[0].done()
                        ):
                            title_resolved = True
                            persisted_title = self._try_collect_and_persist_title(
                                future=title_task[0],
                                user_id=prepared.user_id,
                                conversation_id=prepared.conversation_id,
                                user_content=prepared.user_content,
                                timeout_seconds=0.0,
                                use_fallback=True,
                            )
                            if persisted_title is not None:
                                yield ChatStreamEvent(
                                    type=ChatStreamEventType.CONVERSATION_TITLE,
                                    payload=ChatStreamConversationTitle(
                                        conversation_id=prepared.conversation_id,
                                        title=persisted_title,
                                    ),
                                )
                        continue

                    if isinstance(event, LLMStreamCompletion):
                        if completion is not None:
                            raise AIServiceException(
                                "LLM emitted multiple completion events"
                            )
                        if not lifecycle.accept_provider_completion():
                            return
                        completion = event
                        continue

                if completion is None:
                    if not lifecycle.accepts_provider_output():
                        return
                    raise AIServiceException("LLM stream ended without completion")

                if (
                    completion.finish_reason
                    not in self._SUCCESSFUL_STREAM_FINISH_REASONS
                ):
                    raise AIServiceException("LLM stream ended unsuccessfully")

                assistant_content = self._normalize_assistant_content(
                    content="".join(content_parts),
                )

                lifecycle.begin_validation()
                format_deviations = 0
                if prepared.context is not None:
                    valid_citations = {
                        chunk.citation for chunk in prepared.context.chunks
                    }
                    validation = self._citation_validator.validate(
                        content=assistant_content,
                        valid_citations=valid_citations,
                    )
                    format_deviations = validation.format_deviations
                    if not validation.is_valid:
                        logger.warning(
                            "Citation validation failed: LLM generated invalid citation IDs or malformed markers",
                            extra={
                                "conversation_id": str(prepared.conversation_id),
                                "invalid_citations": validation.invalid_citations,
                                "valid_citations": list(valid_citations),
                                "citation_format_deviations": format_deviations,
                            },
                        )
                        if self._citation_validation_strict:
                            lifecycle.mark_failed()
                            raise CitationValidationException(
                                "Assistant response failed citation validation",
                                invalid_citations=validation.invalid_citations,
                            )
                    cited_citations = set(validation.cited_citations)
                else:
                    cited_citations = set()

                lifecycle.begin_finalization()
                persistence_started_at = perf_counter()
                try:
                    assistant_message = self._finalize_assistant_turn(
                        user_id=prepared.user_id,
                        conversation_id=prepared.conversation_id,
                        assistant_content=assistant_content,
                        message_id=prepared.assistant_message_id,
                        context=prepared.context,
                        cited_citations=cited_citations,
                    )
                except Exception:
                    lifecycle.mark_failed()
                    raise

                lifecycle.mark_assistant_durable()

                if title_task is not None and not title_resolved:
                    title_resolved = True
                    remaining = min(1.5, max(0.0, title_task[1] - perf_counter()))
                    persisted_title = self._try_collect_and_persist_title(
                        future=title_task[0],
                        user_id=prepared.user_id,
                        conversation_id=prepared.conversation_id,
                        user_content=prepared.user_content,
                        timeout_seconds=remaining,
                        use_fallback=True,
                    )
                    if persisted_title is not None:
                        yield ChatStreamEvent(
                            type=ChatStreamEventType.CONVERSATION_TITLE,
                            payload=ChatStreamConversationTitle(
                                conversation_id=prepared.conversation_id,
                                title=persisted_title,
                            ),
                        )

                lifecycle.mark_done()

                retrieved_count = (
                    0 if prepared.context is None else len(prepared.context.chunks)
                )
                cited_count = sum(1 for s in assistant_message.sources if s.is_cited)

                logger.info(
                    "Chat stream completed",
                    extra={
                        "conversation_id": str(prepared.conversation_id),
                        "knowledge_base_id": str(prepared.knowledge_base_id),
                        "routing_mode": prepared.routing.mode.value,
                        "routing_reason": prepared.routing.reason.value,
                        "routing_rule": prepared.routing.rule,
                        "model": completion.model,
                        "finish_reason": completion.finish_reason,
                        "delta_count": delta_count,
                        "streamed_characters": buffered_characters,
                        "retrieved_count": retrieved_count,
                        "cited_count": cited_count,
                        "citation_format_deviations": format_deviations,
                        "time_to_first_token_ms": (
                            None
                            if first_token_at is None
                            else round((first_token_at - generation_started_at) * 1000)
                        ),
                        "generation_latency_ms": round(
                            (persistence_started_at - generation_started_at) * 1000
                        ),
                        "persistence_latency_ms": round(
                            (perf_counter() - persistence_started_at) * 1000
                        ),
                        "prompt_tokens": (
                            None
                            if completion.usage is None
                            else completion.usage.prompt_tokens
                        ),
                        "completion_tokens": (
                            None
                            if completion.usage is None
                            else completion.usage.completion_tokens
                        ),
                        "total_tokens": (
                            None
                            if completion.usage is None
                            else completion.usage.total_tokens
                        ),
                    },
                )

                yield ChatStreamEvent(
                    type=ChatStreamEventType.COMPLETE,
                    payload=ChatStreamComplete(
                        assistant_message=assistant_message,
                        context=prepared.context,
                        model=completion.model,
                        finish_reason=completion.finish_reason,
                        usage=completion.usage,
                    ),
                )
            except Exception:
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
                            "delta_count": delta_count,
                            "streamed_characters": buffered_characters,
                        },
                    )
                    return

                lifecycle.mark_failed()
                logger.warning(
                    "Chat stream abandoned",
                    extra={
                        "conversation_id": str(prepared.conversation_id),
                        "knowledge_base_id": str(prepared.knowledge_base_id),
                        "delta_count": delta_count,
                        "streamed_characters": buffered_characters,
                    },
                )
                raise
            finally:
                if title_task is not None:
                    title_task[0].cancel()
                if provider_stream is not None:
                    provider_stream.close()

        return ChatEventStream(
            events=events(),
            lifecycle=lifecycle,
        )
