from __future__ import annotations

from typing import cast
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.core.ai.embeddings.base import EmbeddingGenerator
from app.core.ai.llm.base import LLMProvider
from app.core.ai.workflow import (
    BalancedWorkflowConfig,
    BalancedWorkflowDependencies,
    ChatEffort,
    WorkflowDeadline,
    WorkflowLifecycle,
)
from app.core.config import Settings
from app.modules.chat.streaming import ChatStreamLifecycle


def test_balanced_settings_defaults() -> None:
    app_settings = Settings(_env_file=None)  # type: ignore[call-arg]

    assert app_settings.balanced_enabled is False
    assert app_settings.balanced_max_hops == 0
    assert app_settings.balanced_max_planned_queries == 2
    assert app_settings.balanced_per_query_limit == 4
    assert app_settings.balanced_max_context_chunks == 8
    assert app_settings.balanced_max_context_characters == 16_000
    assert app_settings.balanced_min_sufficient_chunks == 3
    assert app_settings.balanced_min_top_similarity == 0.62
    assert app_settings.balanced_planner_timeout_seconds == 6.0
    assert app_settings.balanced_refiner_timeout_seconds == 6.0
    assert app_settings.balanced_embedding_timeout_seconds == 8.0
    assert app_settings.balanced_search_timeout_seconds == 5.0
    assert app_settings.balanced_finalization_timeout_seconds == 10.0
    assert app_settings.balanced_planner_max_output_tokens == 256
    assert app_settings.balanced_refiner_max_output_tokens == 200


@pytest.mark.parametrize(
    ("field_name", "valid_low", "valid_high", "invalid_low", "invalid_high"),
    [
        ("balanced_max_hops", 0, 1, -1, 2),
        ("balanced_max_planned_queries", 1, 2, 0, 3),
        ("balanced_per_query_limit", 1, 10, 0, 11),
        ("balanced_max_context_chunks", 1, 20, 0, 21),
        ("balanced_max_context_characters", 500, 64_000, 499, 64_001),
        ("balanced_min_sufficient_chunks", 1, 10, 0, 11),
        ("balanced_min_top_similarity", 0.0, 1.0, -0.01, 1.01),
        ("balanced_planner_timeout_seconds", 1.0, 20.0, 0.9, 20.1),
        ("balanced_refiner_timeout_seconds", 1.0, 20.0, 0.9, 20.1),
        ("balanced_embedding_timeout_seconds", 1.0, 20.0, 0.9, 20.1),
        ("balanced_search_timeout_seconds", 1.0, 20.0, 0.9, 20.1),
        ("balanced_finalization_timeout_seconds", 1.0, 30.0, 0.9, 30.1),
        ("balanced_planner_max_output_tokens", 64, 1024, 63, 1025),
        ("balanced_refiner_max_output_tokens", 64, 1024, 63, 1025),
    ],
)
def test_balanced_settings_validation_bounds(
    field_name: str,
    valid_low: float,
    valid_high: float,
    invalid_low: float,
    invalid_high: float,
) -> None:
    low_settings = Settings(_env_file=None, **{field_name: valid_low})  # type: ignore[call-arg]
    high_settings = Settings(_env_file=None, **{field_name: valid_high})  # type: ignore[call-arg]
    assert getattr(low_settings, field_name) == valid_low
    assert getattr(high_settings, field_name) == valid_high

    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{field_name: invalid_low})  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{field_name: invalid_high})  # type: ignore[call-arg]


def test_balanced_feature_flag_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BALANCED_ENABLED", "true")
    monkeypatch.setenv("BALANCED_MAX_HOPS", "1")
    app_settings = Settings(_env_file=None)  # type: ignore[call-arg]

    assert app_settings.balanced_enabled is True
    assert app_settings.balanced_max_hops == 1


def test_chat_effort_enum_values() -> None:
    assert ChatEffort.FAST == "fast"
    assert ChatEffort.BALANCED == "balanced"
    assert ChatEffort.DEEP == "deep"
    assert [e.value for e in ChatEffort] == ["fast", "balanced", "deep"]


def test_workflow_deadline_budget_and_capping() -> None:
    deadline = WorkflowDeadline.from_timeout(120.0, now=1000.0)
    assert deadline.generation_deadline == 1120.0
    assert deadline.remaining_seconds(now=1050.0) == 70.0
    assert deadline.is_expired(now=1050.0) is False

    # Caps stage-local timeout to remaining generation budget
    assert deadline.cap_timeout(6.0, now=1050.0) == 6.0
    assert deadline.cap_timeout(6.0, now=1117.5) == 2.5
    assert deadline.cap_timeout(0.0, now=1050.0) == 0.0

    # Expired deadline clamps remaining time and stage timeout to 0.0
    assert deadline.is_expired(now=1120.0) is True
    assert deadline.is_expired(now=1125.0) is True
    assert deadline.remaining_seconds(now=1125.0) == 0.0
    assert deadline.cap_timeout(6.0, now=1125.0) == 0.0


def test_workflow_dependencies_and_lifecycle_contract() -> None:
    app_settings = Settings(_env_file=None)  # type: ignore[call-arg]
    config = BalancedWorkflowConfig.from_settings(app_settings)
    lifecycle = ChatStreamLifecycle()
    provider = MagicMock(spec=LLMProvider)
    embedder = MagicMock(spec=EmbeddingGenerator)
    deadline = WorkflowDeadline.from_timeout(120.0, now=500.0)
    asst_id = uuid4()

    deps = BalancedWorkflowDependencies(
        llm_provider=provider,
        lifecycle=cast(WorkflowLifecycle, lifecycle),
        deadline=deadline,
        assistant_message_id=asst_id,
        embedding_generator=embedder,
        config=config,
    )

    assert deps.config.max_hops == 0
    assert deps.assistant_message_id == asst_id
    assert deps.lifecycle.accepts_provider_output() is True
    stream = MagicMock()
    deps.lifecycle.register_provider_stream(stream)
    deps.lifecycle.close_provider_stream()
    stream.close.assert_called_once()
