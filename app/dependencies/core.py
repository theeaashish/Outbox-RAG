from __future__ import annotations

from functools import lru_cache

from app.core.ai.chunking.base import DocumentChunker
from app.core.ai.chunking.recursive import DocumentAwareChunker
from app.core.ai.context.assembler import ContextAssembler
from app.core.ai.embeddings.base import EmbeddingGenerator
from app.core.ai.embeddings.gemini import GeminiEmbeddingGenerator
from app.core.ai.embeddings.jina import JinaEmbeddingGenerator
from app.core.ai.llm.base import LLMProvider
from app.core.ai.llm.gemini import GeminiLLMProvider
from app.core.ai.llm.groq import GroqLLMProvider
from app.core.ai.llm.registry import LLMProviderRegistry, is_gemini_default_model
from app.core.ai.prompting.base import PromptBuilder
from app.core.ai.prompting.conversational import ConversationalPromptBuilder
from app.core.ai.prompting.rag import RAGPromptBuilder
from app.core.ai.routing.router import QueryRouter
from app.core.ai.title_generator import ConversationTitleGenerator
from app.core.auth.passwords import PasswordHasherService
from app.core.auth.session import SessionTokenService
from app.core.config import EmbeddingProvider, StorageBackend, settings
from app.core.document.hasher import FileHasher
from app.core.document.normalizer import DocumentNormalizer
from app.core.document.parsers.registry import DocumentParserRegistry
from app.core.document.validator import UploadValidator
from app.core.exceptions import StorageException
from app.core.pagination import CursorCodec
from app.core.storage import LocalFilesystemStorage, StorageService
from app.core.storage.presigned import PresignedUrlService
from app.core.storage.s3 import S3ObjectStorage


@lru_cache
def get_document_chunker() -> DocumentChunker:
    """Return the application's document-aware chunker."""
    return DocumentAwareChunker()


# Compatibility-only alias
get_text_chunker = get_document_chunker


@lru_cache
def get_embedding_generator() -> EmbeddingGenerator:
    """Return the application's embedding generator"""
    if settings.embedding_provider == EmbeddingProvider.JINA:
        return JinaEmbeddingGenerator()
    if settings.embedding_provider == EmbeddingProvider.GEMINI:
        return GeminiEmbeddingGenerator()
    raise RuntimeError(f"Unsupported embedding provider: {settings.embedding_provider}")


@lru_cache
def get_document_parser_registry() -> DocumentParserRegistry:
    """Return the application's document parser registry"""
    return DocumentParserRegistry()


@lru_cache
def get_document_normalizer() -> DocumentNormalizer:
    """Return the application's canonical document normalizer."""

    return DocumentNormalizer()


@lru_cache
def get_file_hasher() -> FileHasher:
    """Return the application's file hasher"""
    return FileHasher()


@lru_cache
def get_upload_validator() -> UploadValidator:
    """Return the application's upload validator"""
    return UploadValidator(parser_registry=get_document_parser_registry())


@lru_cache
def get_storage_service() -> StorageService:
    """Return the configured application storage service."""

    if settings.storage_backend == StorageBackend.LOCAL:
        return LocalFilesystemStorage(root_directory=settings.upload_directory)

    if settings.storage_backend == StorageBackend.S3:
        return get_s3_object_storage()

    raise RuntimeError(f"Unsupported storage backend: {settings.storage_backend}")


@lru_cache
def get_context_assembler() -> ContextAssembler:
    """Return the application's context assembler."""

    return ContextAssembler(max_characters=settings.chat_context_max_characters)


@lru_cache
def get_prompt_builder() -> PromptBuilder:
    """Return the application's RAG prompt builder."""

    return RAGPromptBuilder()


@lru_cache
def get_conversational_prompt_builder() -> ConversationalPromptBuilder:
    """Return the application's conversational prompt builder."""

    return ConversationalPromptBuilder()


@lru_cache
def get_query_router() -> QueryRouter:
    """Return the application's deterministic query router."""

    return QueryRouter()


@lru_cache
def get_groq_llm_provider() -> GroqLLMProvider:
    """Return the application's Groq LLM provider."""
    return GroqLLMProvider()


@lru_cache
def get_gemini_llm_provider() -> GeminiLLMProvider:
    """Return the application's Gemini LLM provider."""
    return GeminiLLMProvider()


@lru_cache
def get_llm_provider_registry() -> LLMProviderRegistry:
    """Return the application's LLM provider registry."""
    return LLMProviderRegistry(
        groq_provider=get_groq_llm_provider(),
        gemini_provider=get_gemini_llm_provider(),
    )


@lru_cache
def get_llm_provider() -> LLMProvider:
    """Return the application's default chat language model provider."""
    return get_llm_provider_registry().default_provider


@lru_cache
def get_conversation_title_generator() -> ConversationTitleGenerator:
    """Return the application's dedicated conversation title generator."""
    provider: LLMProvider = (
        GeminiLLMProvider(
            temperature=0.2,
            max_output_tokens=settings.conversation_title_max_output_tokens,
            timeout=settings.conversation_title_timeout_seconds,
        )
        if is_gemini_default_model()
        else GroqLLMProvider(
            temperature=0.2,
            max_output_tokens=settings.conversation_title_max_output_tokens,
            timeout=settings.conversation_title_timeout_seconds,
        )
    )
    return ConversationTitleGenerator(
        llm_provider=provider,
        max_length=settings.conversation_title_max_length,
    )


@lru_cache
def get_cursor_codec() -> CursorCodec:
    """Return the application's signed cursor codec."""

    return CursorCodec(
        signing_key=settings.cursor_signing_key,
        previous_signing_key=settings.cursor_previous_signing_key,
    )


@lru_cache
def get_password_hasher() -> PasswordHasherService:
    return PasswordHasherService()


@lru_cache
def get_session_token_service() -> SessionTokenService:
    """Return the application's session token service."""
    return SessionTokenService()


@lru_cache
def get_s3_object_storage() -> S3ObjectStorage:
    """Return the configured S3-compatible storage adapter."""

    secret_access_key = settings.s3_secret_access_key.get_secret_value()

    required_settings = {
        "S3_BUCKET_NAME": settings.s3_bucket_name,
        "S3_ENDPOINT_URL": settings.s3_endpoint_url,
        "S3_REGION_NAME": settings.s3_region_name,
        "S3_ACCESS_KEY_ID": settings.s3_access_key_id,
        "S3_SECRET_ACCESS_KEY": secret_access_key,
    }

    missing_settings = [
        name for name, value in required_settings.items() if not value.strip()
    ]

    if missing_settings:
        raise RuntimeError(
            "Missing required S3 configuration: " + ", ".join(missing_settings)
        )

    return S3ObjectStorage(
        bucket_name=settings.s3_bucket_name,
        endpoint_url=settings.s3_endpoint_url,
        region_name=settings.s3_region_name,
        access_key_id=settings.s3_access_key_id,
        secret_access_key=secret_access_key,
    )


@lru_cache
def get_presigned_url_service() -> PresignedUrlService:
    """Return the presigned URL capability of the configured backend."""

    if settings.storage_backend != StorageBackend.S3:
        raise StorageException("Presigned URLs require the S3 storage backend")

    return get_s3_object_storage()


@lru_cache
def get_optional_presigned_url_service() -> PresignedUrlService | None:
    """Return upload-authorization support when the backend provides it.

    Legacy document routes must keep working on the local backend, so this is
    resolved lazily and only direct uploads require the capability.
    """

    if settings.storage_backend != StorageBackend.S3:
        return None

    return get_s3_object_storage()
