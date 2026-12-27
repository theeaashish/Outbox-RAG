import json
from enum import StrEnum
from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class StorageBackend(StrEnum):
    LOCAL = "local"
    S3 = "s3"


class EmbeddingProvider(StrEnum):
    GEMINI = "gemini"
    JINA = "jina"


class Environment(StrEnum):
    DEVELOPMENT = "development"
    TESTING = "testing"
    STAGING = "staging"
    PRODUCTION = "production"


class Settings(BaseSettings):
    """Applications configuration loaded from environment variables"""

    # application

    app_name: str = Field(default="Basic RAG")
    app_env: Environment = Environment.DEVELOPMENT
    app_debug: bool = Field(default=True)

    app_host: str = Field(default="127.0.0.1")
    app_port: int = Field(default=8000)

    # cors

    cors_origins: list[str] = Field(
        default=["http://localhost:3000", "http://127.0.0.1:3000"]
    )

    @field_validator("cors_origins", mode="before")
    @classmethod
    def assemble_cors_origins(cls, v: object) -> list[str] | object:
        if isinstance(v, str):
            v_stripped = v.strip()
            if v_stripped.startswith("[") and v_stripped.endswith("]"):
                return json.loads(v_stripped)
            return [i.strip() for i in v_stripped.split(",") if i.strip()]
        return v

    api_v1_prefix: str = Field(default="/api/v1")

    # database

    database_url: str = Field(
        default="postgresql+psycopg://postgres:postgres@localhost:5432/basic_rag"
    )
    database_pool_size: int = Field(default=5, ge=1)
    database_max_overflow: int = Field(default=5, ge=0)

    # gemini

    google_api_key: str = Field(default="")

    gemini_chat_model: str = Field(default="gemini-3.5-flash-lite")

    gemini_embedding_model: str = Field(default="gemini-embedding-001")

    # embeddings provider

    embedding_provider: EmbeddingProvider = Field(default=EmbeddingProvider.GEMINI)

    # jina embeddings

    jina_api_key: SecretStr = Field(default=SecretStr(""))

    jina_embedding_model: str = Field(default="jina-embeddings-v5-text-small")

    gemini_chat_temperature: float = Field(default=0.2, ge=0.0, le=1.0)

    gemini_chat_max_output_tokens: int = Field(default=4_096, ge=1)

    # groq

    groq_api_key: str = Field(default="")

    groq_chat_model: str = Field(default="openai/gpt-oss-120b")

    groq_chat_temperature: float = Field(default=0.2, ge=0.0, le=2.0)

    groq_chat_max_output_tokens: int = Field(default=4_096, ge=1)

    # default chat provider
    default_chat_model: str = Field(default="groq")

    # storage and upload

    storage_backend: StorageBackend = Field(default=StorageBackend.S3)

    upload_directory: str = Field(default="uploads")

    max_upload_size_mb: int = Field(default=10, ge=1)

    # S3-compatible storage (Tigris)

    s3_bucket_name: str = Field(default="")

    s3_endpoint_url: str = Field(
        default="https://t3.storage.dev",
    )

    s3_region_name: str = Field(default="auto")

    s3_access_key_id: str = Field(default="")

    s3_secret_access_key: SecretStr = Field(
        default=SecretStr(""),
    )

    presigned_url_expiry_seconds: int = Field(
        default=600,
        ge=1,
        le=3600,
    )

    # retrieval

    default_top_k: int = Field(default=5)

    similarity_threshold: float = Field(default=0.5)

    # logging

    log_level: str = "INFO"
    log_timezone: str = "Asia/Kolkata"
    log_format: Literal["pretty", "plain", "json"] = "pretty"
    log_color_enabled: bool = True
    log_file_enabled: bool = True
    log_directory: str = "logs"
    log_max_file_size_mb: int = Field(default=50, ge=1)
    log_retention_days: int = Field(default=14, ge=1)
    log_error_retention_days: int = Field(default=30, ge=1)
    log_compression_enabled: bool = True
    log_show_traceback: bool = True
    log_show_source: bool = False
    log_requests_enabled: bool = True
    log_slow_query_ms: int = Field(default=500, ge=1)
    log_slow_request_ms: int = Field(default=2000, ge=1)
    log_slow_retrieval_ms: int = Field(default=1000, ge=1)
    log_slow_embedding_ms: int = Field(default=5000, ge=1)
    log_slow_first_token_ms: int = Field(default=3000, ge=1)

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # Rag settings
    chunk_size: int = 1000
    chunk_overlap: int = 200

    top_k_chunks: int = 5

    # chat

    chat_history_message_limit: int = Field(default=20, ge=1)

    chat_max_message_characters: int = Field(default=10_000, ge=1)
    chat_context_max_characters: int = Field(default=16_000, ge=500)
    citation_validation_strict: bool = Field(default=False)

    conversation_title_enabled: bool = Field(default=True)
    conversation_title_max_length: int = Field(default=50, ge=20, le=120)
    conversation_title_timeout_seconds: float = Field(default=5.0, ge=0.5, le=15.0)
    conversation_title_max_output_tokens: int = Field(default=256, ge=16, le=512)

    chat_stream_first_token_timeout_seconds: int = Field(default=20, ge=1)

    chat_stream_idle_timeout_seconds: int = Field(default=30, ge=1)

    chat_stream_total_timeout_seconds: int = Field(default=120, ge=1)

    chat_stream_max_buffered_characters: int = Field(default=65_536, ge=1)

    chat_stream_ping_interval_seconds: int = Field(default=15, ge=1)

    api_v2_prefix: str = Field(default="/api/v2")

    cursor_signing_key: str = Field(default="development-only-change-me")

    cursor_previous_signing_key: str | None = Field(default=None)

    # auth

    session_lifetime_days: int = Field(default=30, ge=1)

    session_idle_timeout_days: int = Field(default=7, ge=1)

    session_activity_update_minutes: int = Field(default=5, ge=1)

    session_cleanup_retention_days: int = Field(default=30, ge=1)

    session_cookie_name: str = "session"

    session_cookie_secure: bool = False

    session_cookie_httponly: bool = True

    session_cookie_samesite: str = "lax"

    session_cookie_path: str = "/"

    # redis
    redis_url: str = Field(default="redis://localhost:6379/0")

    # background tasks & outbox
    document_processing_timeout_seconds: int = Field(default=900, ge=60)
    outbox_claim_lease_seconds: int = Field(default=300, ge=30)
    max_outbox_attempts: int = Field(default=5, ge=1)

    # balanced rag workflow
    balanced_enabled: bool = Field(default=False)
    # Hop semantics: 0 = initial retrieval, 1 = one optional refinement retry
    balanced_max_hops: int = Field(default=1, ge=0, le=1)
    balanced_max_planned_queries: int = Field(default=2, ge=1, le=2)
    balanced_per_query_limit: int = Field(default=4, ge=1, le=10)
    balanced_max_context_chunks: int = Field(default=8, ge=1, le=20)
    balanced_max_context_characters: int = Field(default=16_000, ge=500, le=64_000)
    balanced_min_sufficient_chunks: int = Field(default=3, ge=1, le=10)
    # Initial heuristic for cosine similarity; calibrate using retrieval evals per embedding model.
    balanced_min_top_similarity: float = Field(default=0.62, ge=0.0, le=1.0)
    balanced_planner_timeout_seconds: float = Field(default=6.0, ge=1.0, le=20.0)
    balanced_refiner_timeout_seconds: float = Field(default=6.0, ge=1.0, le=20.0)
    balanced_embedding_timeout_seconds: float = Field(default=8.0, ge=1.0, le=20.0)
    balanced_search_timeout_seconds: float = Field(default=5.0, ge=1.0, le=20.0)
    balanced_finalization_timeout_seconds: float = Field(default=10.0, ge=1.0, le=30.0)
    balanced_planner_max_output_tokens: int = Field(default=256, ge=64, le=1024)
    balanced_refiner_max_output_tokens: int = Field(default=200, ge=64, le=1024)


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance"""
    return Settings()


settings = get_settings()
