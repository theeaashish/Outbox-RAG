from __future__ import annotations

from typing import Annotated

from fastapi import Depends

from app.core.ai.context.assembler import ContextAssembler
from app.core.ai.llm.base import LLMProvider
from app.core.ai.llm.registry import LLMProviderRegistry
from app.core.ai.prompting.base import PromptBuilder
from app.core.ai.prompting.conversational import ConversationalPromptBuilder
from app.core.ai.routing.router import QueryRouter
from app.core.ai.title_generator import ConversationTitleGenerator
from app.core.config import settings
from app.dependencies.core import (
    get_context_assembler,
    get_conversation_title_generator,
    get_conversational_prompt_builder,
    get_llm_provider,
    get_llm_provider_registry,
    get_prompt_builder,
    get_query_router,
)
from app.dependencies.repositories import (
    DBSession,
    get_conversation_repository,
    get_message_repository,
)
from app.dependencies.retrieval import RetrievalServiceDep
from app.dependencies.services import EmbeddingGeneratorDep
from app.modules.chat.controller import ChatController
from app.modules.chat.service import ChatService
from app.modules.retrieval.detached import build_retriever
from app.repositories.conversation import ConversationRepository
from app.repositories.message import MessageRepository

ConversationRepositoryDep = Annotated[
    ConversationRepository,
    Depends(get_conversation_repository),
]

MessageRepositoryDep = Annotated[
    MessageRepository,
    Depends(get_message_repository),
]

ContextAssemblerDep = Annotated[
    ContextAssembler,
    Depends(get_context_assembler),
]

PromptBuilderDep = Annotated[
    PromptBuilder,
    Depends(get_prompt_builder),
]

ConversationalPromptBuilderDep = Annotated[
    ConversationalPromptBuilder,
    Depends(get_conversational_prompt_builder),
]

QueryRouterDep = Annotated[
    QueryRouter,
    Depends(get_query_router),
]

LLMProviderDep = Annotated[
    LLMProvider,
    Depends(get_llm_provider),
]

LLMProviderRegistryDep = Annotated[
    LLMProviderRegistry,
    Depends(get_llm_provider_registry),
]

ConversationTitleGeneratorDep = Annotated[
    ConversationTitleGenerator,
    Depends(get_conversation_title_generator),
]


def get_chat_service(
    db: DBSession,
    conversation_repository: ConversationRepositoryDep,
    message_repository: MessageRepositoryDep,
    retrieval_service: RetrievalServiceDep,
    embedding_generator: EmbeddingGeneratorDep,
    context_assembler: ContextAssemblerDep,
    prompt_builder: PromptBuilderDep,
    conversational_prompt_builder: ConversationalPromptBuilderDep,
    query_router: QueryRouterDep,
    llm_provider: LLMProviderDep,
    llm_registry: LLMProviderRegistryDep,
    title_generator: ConversationTitleGeneratorDep,
) -> ChatService:
    """Return a configured ChatService."""

    return ChatService(
        db=db,
        conversation_repository=conversation_repository,
        message_repository=message_repository,
        retrieval_service=retrieval_service,
        workflow_retriever=build_retriever(embedding_generator),
        context_assembler=context_assembler,
        prompt_builder=prompt_builder,
        conversational_prompt_builder=conversational_prompt_builder,
        query_router=query_router,
        llm_provider=llm_provider,
        llm_provider_factory=llm_registry.resolve,
        history_message_limit=settings.chat_history_message_limit,
        retrieval_limit=settings.default_top_k,
        similarity_threshold=settings.similarity_threshold,
        stream_max_buffered_characters=settings.chat_stream_max_buffered_characters,
        citation_validation_strict=settings.citation_validation_strict,
        title_generator=title_generator,
    )


ChatServiceDep = Annotated[
    ChatService,
    Depends(get_chat_service),
]


def get_chat_controller(
    chat_service: ChatServiceDep,
    llm_registry: LLMProviderRegistryDep,
) -> ChatController:
    """Return a configured ChatController."""

    return ChatController(
        chat_service=chat_service,
        llm_registry=llm_registry,
    )


ChatControllerDep = Annotated[
    ChatController,
    Depends(get_chat_controller),
]
