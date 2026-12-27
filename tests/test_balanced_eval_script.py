"""Offline tests for the opt-in paired evaluation script (no live APIs)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock
from uuid import UUID

import pytest
from pydantic import BaseModel, SecretStr
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker

from app.core.ai._deadline_transport import ProviderRequestLifecycle
from app.core.ai.embeddings.base import EmbeddingGenerator
from app.core.ai.llm.base import LLMProvider
from app.core.ai.llm.models import (
    ChatMessage,
    LLMResponse,
    LLMStream,
    LLMStreamCompletion,
    LLMStreamDelta,
    LLMUsage,
)
from app.core.ai.workflow.models import QueryPlanOutput, RefinementOutput
from app.core.config import settings
from app.core.constants import EMBEDDING_DIMENSION
from app.core.exceptions import AIServiceException
from app.db.database import engine
from app.db.models.enums import MessageRole
from scripts import run_balanced_eval as eval_script


def _basis_vector(index: int) -> list[float]:
    vec = [0.0] * EMBEDDING_DIMENSION
    vec[index % EMBEDDING_DIMENSION] = 1.0
    return vec


class _DeterministicEvalEmbedder(EmbeddingGenerator):
    """Deterministic unit-vector embedder matching the synthetic corpus."""

    def embed_documents(self, texts: Any) -> list[list[float]]:
        return [_basis_vector(i) for i in range(len(texts))]

    def embed_query(
        self, text: str, *, timeout_seconds: float | None = None
    ) -> list[float]:
        lowered = text.casefold()
        if "dead-letter" in lowered or "dlq" in lowered:
            return _basis_vector(4)
        if "idempotency" in lowered or "duplicate writes" in lowered:
            return _basis_vector(0)
        if "refund" in lowered or "send money back" in lowered:
            return _basis_vector(3)
        if "worker" in lowered or "concurrency" in lowered:
            return _basis_vector(5)
        if "wi-fi" in lowered or "lunch stipend" in lowered:
            return _basis_vector(100)
        return _basis_vector(0)

    def close(self) -> None:
        return None


class _DeterministicEvalStream(LLMStream):
    def __init__(self, items: list[LLMStreamDelta | LLMStreamCompletion]) -> None:
        self._iter = iter(items)
        self.closed = False

    def __iter__(self):
        return self

    def __next__(self):
        if self.closed:
            raise StopIteration
        return next(self._iter)

    def close(self) -> None:
        self.closed = True


class _DeterministicEvalLLM(LLMProvider):
    """Captures received message order and produces deterministic plans/answers."""

    def __init__(self, *, fail_case_substring: str | None = None) -> None:
        self.stream_prompts: list[list[tuple[MessageRole, str]]] = []
        self._fail_case_substring = fail_case_substring

    def generate(self, messages: list[ChatMessage]) -> LLMResponse:
        raise AssertionError("Title/sync generate must not run in paired eval")

    def generate_structured[T: BaseModel](
        self,
        messages: list[ChatMessage],
        schema: type[T],
        *,
        timeout_seconds: float,
        max_output_tokens: int,
        lifecycle: ProviderRequestLifecycle | None = None,
    ) -> T:
        prompt_text = messages[-1].content.casefold()
        if schema is QueryPlanOutput:
            if "duplicate writes" in prompt_text:
                return QueryPlanOutput(queries=["idempotency key"])  # type: ignore[return-value]
            if "send money back" in prompt_text:
                return QueryPlanOutput(queries=["partial refund approval"])  # type: ignore[return-value]
            return QueryPlanOutput(queries=[messages[-1].content[:120]])  # type: ignore[return-value]
        if schema is RefinementOutput:
            if "duplicate writes" in prompt_text:
                return RefinementOutput(query="refund approval rule")  # type: ignore[return-value]
            return RefinementOutput(query=None)  # type: ignore[return-value]
        raise AssertionError(f"Unexpected schema: {schema}")

    def stream(
        self,
        messages: list[ChatMessage],
        *,
        timeout_seconds: float | None = None,
    ) -> LLMStream:
        self.stream_prompts.append([(m.role, m.content) for m in messages])
        user_text = messages[-1].content.casefold()
        if self._fail_case_substring and self._fail_case_substring in user_text:
            raise AIServiceException("SECRET_PROVIDER_TOKEN_MUST_NOT_LEAK")
        answer = (
            "Supported answer [1]."
            if "wi-fi" not in user_text
            else "No supporting documents were found."
        )
        return _DeterministicEvalStream(
            [
                LLMStreamDelta(answer),
                LLMStreamCompletion(
                    model="deterministic-eval",
                    finish_reason="stop",
                    usage=LLMUsage(
                        prompt_tokens=30, completion_tokens=6, total_tokens=36
                    ),
                ),
            ]
        )


def test_eval_corpus_and_cases_are_fixed_and_consistent() -> None:
    """Every expected chunk label references an existing synthetic corpus chunk."""
    labels = {chunk.label for chunk in eval_script.CORPUS_CHUNKS}
    docs = {chunk.doc_key for chunk in eval_script.CORPUS_CHUNKS}
    assert len(labels) == len(eval_script.CORPUS_CHUNKS) == 8
    assert len(docs) == 5
    assert len(eval_script.EVAL_CASES) == 5
    categories = {case.category for case in eval_script.EVAL_CASES}
    assert categories == {
        "straightforward_lookup",
        "multipart_question",
        "contextual_followup",
        "insufficient_evidence",
        "no_relevant_evidence",
    }
    for case in eval_script.EVAL_CASES:
        for expected in case.expected_labels:
            assert expected in labels
    followup = next(c for c in eval_script.EVAL_CASES if c.case_id == "followup")
    assert len(followup.history) == 2


@pytest.mark.parametrize(
    ("url_str", "allowed"),
    [
        ("postgresql+psycopg://user@localhost:5432/effort_test", True),
        ("postgresql+psycopg://user@127.0.0.1:5432/effort_test", True),
        ("postgresql+psycopg://user@/effort_test?host=/tmp/pg-dir&port=55481", True),
        ("postgresql+psycopg://user@db.example.com:5432/prod", False),
        ("postgresql+psycopg://user@/db?host=/tmp/../etc", False),
    ],
)
def test_eval_local_db_guard(url_str: str, allowed: bool) -> None:
    """Evaluation refuses non-local or traversal socket database URLs."""
    url = make_url(url_str)
    if allowed:
        eval_script.assert_disposable_local_db(url)
    else:
        with pytest.raises(RuntimeError, match="non-local"):
            eval_script.assert_disposable_local_db(url)


def test_eval_overlap_metrics_distinguish_undefined_precision() -> None:
    """Empty sets yield undefined precision (None), never 1.0."""
    populated = eval_script.compute_overlap_metrics(
        expected_labels=("orders_api:0", "payments:1"),
        raw_labels=("orders_api:0", "payments:1", "queues:0"),
        assembled_labels=("orders_api:0", "queues:0"),
        cited_labels=("orders_api:0",),
    )
    assert populated == {
        "raw_expected_coverage": 1.0,
        "assembled_expected_coverage": 0.5,
        "cited_expected_coverage": 0.5,
        "raw_relevance_precision": 0.6667,
        "assembled_relevance_precision": 0.5,
        "cited_label_precision": 1.0,
    }

    empty_clean = eval_script.compute_overlap_metrics(
        expected_labels=(),
        raw_labels=(),
        assembled_labels=(),
        cited_labels=(),
    )
    assert empty_clean == {
        "raw_expected_coverage": None,
        "assembled_expected_coverage": None,
        "cited_expected_coverage": None,
        "raw_relevance_precision": None,
        "assembled_relevance_precision": None,
        "cited_label_precision": None,
    }

    empty_hallucinated = eval_script.compute_overlap_metrics(
        expected_labels=(),
        raw_labels=("runbook:0",),
        assembled_labels=("runbook:0",),
        cited_labels=("runbook:0",),
    )
    assert empty_hallucinated["cited_label_precision"] == 0.0

    missing_citation = eval_script.compute_overlap_metrics(
        expected_labels=("orders_api:0",),
        raw_labels=("orders_api:0",),
        assembled_labels=("orders_api:0",),
        cited_labels=(),
    )
    assert missing_citation["cited_expected_coverage"] == 0.0
    assert missing_citation["cited_label_precision"] is None


def test_eval_cli_refuses_without_run_live_flag(tmp_path: Path) -> None:
    """CLI exits non-zero and writes nothing when --run-live is omitted."""
    out = tmp_path / "should_not_exist.json"
    code = eval_script.main(["--output", str(out)])
    assert code == 2
    assert not out.exists()


def test_eval_counting_wrappers_track_attempts_and_outcomes() -> None:
    """Counting proxies tally structured calls, synthesis streams, and embeddings."""
    inner_llm = MagicMock()
    inner_llm.generate_structured.side_effect = [
        QueryPlanOutput(queries=["q1", "q2"]),
        RefinementOutput(query="q3"),
    ]
    inner_llm.stream.return_value = iter([])

    inner_emb = MagicMock()
    inner_emb.embed_query.return_value = [0.0]

    telemetry = eval_script.RunTelemetry()
    llm = eval_script._CountingLLMProvider(inner_llm, telemetry)
    emb = eval_script._CountingEmbeddingGenerator(inner_emb, telemetry)

    msg = [ChatMessage(MessageRole.USER, "q")]
    llm.generate_structured(
        msg, QueryPlanOutput, timeout_seconds=5, max_output_tokens=100
    )
    llm.generate_structured(
        msg, RefinementOutput, timeout_seconds=5, max_output_tokens=100
    )
    llm.stream(msg, timeout_seconds=5)
    emb.embed_query("q1", timeout_seconds=5)

    assert telemetry.planner_attempts == 1
    assert telemetry.refiner_attempts == 1
    assert telemetry.synthesis_attempts == 1
    assert telemetry.planned_queries == ["q1", "q2"]
    assert telemetry.refiner_proposed_query == "q3"
    assert telemetry.embedding_requests == 1


def test_eval_capture_context_lowers_logger_level_and_preserves_refined() -> None:
    """Real graph logger captures INFO outcomes, restores level, and keeps refined."""
    graph_logger = logging.getLogger("app.core.ai.workflow.balanced_graph")
    original_level = graph_logger.level
    graph_logger.setLevel(logging.WARNING)
    telemetry = eval_script.RunTelemetry()
    try:
        with eval_script._capture_raw_hits_and_outcomes(telemetry):
            graph_logger.info("Retrieval queries planned", extra={"status": "ok"})
            graph_logger.info(
                "Retrieval refinement proposed follow-up query",
                extra={"status": "refined"},
            )
            graph_logger.info(
                "Skipping retrieval refinement",
                extra={"status": "skipped_exhausted"},
            )
        assert graph_logger.level == logging.WARNING
        assert telemetry.planner_outcome == "ok"
        assert telemetry.refiner_outcome == "refined"
    finally:
        graph_logger.setLevel(original_level)


def _require_disposable_local_db() -> None:
    """Skip only local-DB end-to-end tests when pointed at a non-local database."""
    try:
        eval_script.assert_disposable_local_db()
    except RuntimeError:
        pytest.skip(
            "Skipping local-DB paired eval test against a non-local DATABASE_URL."
        )


@pytest.mark.parametrize("bad_interval", ["-1", "nan", "inf", "-inf", "abc"])
def test_eval_cli_rejects_invalid_interval_seconds(
    tmp_path: Path,
    bad_interval: str,
) -> None:
    """--interval-seconds accepts only finite non-negative numbers."""
    out = tmp_path / "invalid.json"
    with pytest.raises(SystemExit) as exc_info:
        eval_script.main(
            ["--run-live", "--interval-seconds", bad_interval, "--output", str(out)]
        )
    assert exc_info.value.code == 2
    assert not out.exists()


def test_eval_pacing_enforces_start_to_start_interval_outside_turns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pacing enforces start-to-start spacing across Fast->Balanced and Balanced->Fast."""
    fake_now = 100.0
    events: list[tuple[str, float, str | None]] = []
    sleeps: list[float] = []
    durations = iter([2.0, 12.0, 3.0, 4.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.5])

    def _fake_monotonic() -> float:
        return fake_now

    def _fake_sleep(seconds: float) -> None:
        nonlocal fake_now
        sleeps.append(round(seconds, 4))
        events.append(("sleep", round(seconds, 4), None))
        fake_now += seconds

    def _fake_turn(**kwargs: Any) -> dict[str, Any]:
        nonlocal fake_now
        label = f"{kwargs['case'].case_id}:{kwargs['effort'].value}"
        events.append(("turn", round(fake_now, 4), label))
        elapsed = next(durations)
        fake_now += elapsed
        return {"error": None, "total_elapsed_ms": elapsed * 1000.0}

    monkeypatch.setattr(eval_script, "assert_disposable_local_db", lambda: None)
    monkeypatch.setattr(eval_script, "GroqLLMProvider", lambda: MagicMock())
    monkeypatch.setattr(eval_script, "JinaEmbeddingGenerator", lambda: MagicMock())
    monkeypatch.setattr(
        eval_script,
        "_seed_corpus",
        lambda *_args: (UUID(int=1), UUID(int=2), UUID(int=3)),
    )
    monkeypatch.setattr(eval_script, "sessionmaker", lambda **_: MagicMock())
    monkeypatch.setattr(eval_script, "run_single_turn", _fake_turn)
    monkeypatch.setattr(eval_script, "monotonic", _fake_monotonic)
    monkeypatch.setattr(eval_script, "sleep", _fake_sleep)
    monkeypatch.setattr(settings, "groq_api_key", "synthetic-test-key")
    monkeypatch.setattr(settings, "jina_api_key", SecretStr("synthetic-test-key"))

    out_path = tmp_path / "paced.json"
    code = eval_script.main(
        ["--run-live", "--interval-seconds", "10", "--output", str(out_path)]
    )
    assert code == 0
    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert report["configuration"]["interval_seconds"] == 10.0

    # Turn 0 starts immediately (no leading sleep).
    assert events[0] == ("turn", 100.0, "lookup:fast")
    # Turn 0 took 2s -> wait 8s before turn 1 (Fast -> Balanced).
    assert sleeps[0] == 8.0
    assert events[2] == ("turn", 110.0, "lookup:balanced")
    # Turn 1 took 12s (>= 10s) -> no wait before turn 2 (Balanced -> Fast).
    assert events[3] == ("turn", 122.0, "multipart:fast")
    # Turn 2 took 3s -> wait 7s before turn 3.
    assert sleeps[1] == 7.0
    assert events[5] == ("turn", 132.0, "multipart:balanced")
    # 10 turns total; 8 required sleeps (turn 1 already exceeded 10s).
    assert len(sleeps) == 8
    assert sleeps == [8.0, 7.0, 6.0, 9.0, 9.5, 9.5, 9.5, 9.5]

    # Default interval (0) performs zero sleeps and records 0.0.
    sleeps.clear()
    durations = iter([0.1] * 10)
    out_zero = tmp_path / "unpaced.json"
    assert eval_script.main(["--run-live", "--output", str(out_zero)]) == 0
    assert sleeps == []
    assert (
        json.loads(out_zero.read_text(encoding="utf-8"))["configuration"][
            "interval_seconds"
        ]
        == 0.0
    )


def test_eval_harness_end_to_end_offline_on_disposable_postgres(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run the real paired harness on PostgreSQL with deterministic doubles."""
    _require_disposable_local_db()
    fake_llm = _DeterministicEvalLLM()
    fake_embedder = _DeterministicEvalEmbedder()
    created_user_ids: list[UUID] = []
    original_seed = eval_script._seed_corpus

    def _capture_seed(*args: Any, **kwargs: Any):
        result = original_seed(*args, **kwargs)
        created_user_ids.append(result[0])
        return result

    monkeypatch.setattr(eval_script, "_seed_corpus", _capture_seed)
    monkeypatch.setattr(eval_script, "GroqLLMProvider", lambda: fake_llm)
    monkeypatch.setattr(eval_script, "JinaEmbeddingGenerator", lambda: fake_embedder)
    monkeypatch.setattr(settings, "groq_api_key", "synthetic-test-key")
    monkeypatch.setattr(settings, "jina_api_key", SecretStr("synthetic-test-key"))

    out_path = tmp_path / "offline-eval.json"
    code = eval_script.main(["--run-live", "--output", str(out_path)])
    assert code == 0
    assert out_path.exists()

    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert report["failed_turns"] == 0
    assert report["configuration"]["interval_seconds"] == 0.0
    assert len(report["pairs"]) == 5

    # Verify multipart pair captured real INFO logger outcomes and kept "refined".
    multipart = next(p for p in report["pairs"] if p["case_id"] == "multipart")
    assert multipart["balanced"]["planner_outcome"] == "ok"
    assert multipart["balanced"]["refiner_outcome"] == "refined"
    assert multipart["balanced"]["refiner_entered_step"] is True
    assert multipart["balanced"]["refinement_second_search_ran"] is True
    assert multipart["balanced"]["cited_label_precision"] == 1.0

    # Verify no_evidence yields undefined cited_label_precision (None), not 1.0.
    no_ev = next(p for p in report["pairs"] if p["case_id"] == "no_evidence")
    assert no_ev["fast"]["cited_count"] == 0
    assert no_ev["fast"]["cited_label_precision"] is None
    assert no_ev["balanced"]["cited_count"] == 0
    assert no_ev["balanced"]["cited_label_precision"] is None

    # Verify follow-up history arrived strictly ordered [USER, ASSISTANT] in both modes.
    followup_prompts = [
        p for p in fake_llm.stream_prompts if "send money back" in p[-1][1].casefold()
    ]
    assert len(followup_prompts) == 2
    for prompt in followup_prompts:
        history_slice = [
            (role, txt) for role, txt in prompt if role != MessageRole.SYSTEM
        ]
        assert [role for role, _ in history_slice] == [
            MessageRole.USER,
            MessageRole.ASSISTANT,
            MessageRole.USER,
        ]
        assert "exponential backoff" in history_slice[1][1].casefold()

    # Verify teardown deleted the synthetic eval user created for this run only.
    assert len(created_user_ids) == 1
    session_maker = sessionmaker(bind=engine)
    with session_maker() as db:
        leftover = db.scalar(
            text("SELECT count(*) FROM users WHERE id = :uid"),
            {"uid": created_user_ids[0]},
        )
        assert leftover == 0


def test_eval_safe_error_summary_and_nonzero_exit_code(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Turn failures omit exception text and return non-zero after writing output."""
    _require_disposable_local_db()
    fake_llm = _DeterministicEvalLLM(fail_case_substring="wi-fi")
    fake_embedder = _DeterministicEvalEmbedder()
    monkeypatch.setattr(eval_script, "GroqLLMProvider", lambda: fake_llm)
    monkeypatch.setattr(eval_script, "JinaEmbeddingGenerator", lambda: fake_embedder)
    monkeypatch.setattr(settings, "groq_api_key", "synthetic-test-key")
    monkeypatch.setattr(settings, "jina_api_key", SecretStr("synthetic-test-key"))

    out_path = tmp_path / "offline-eval-error.json"
    code = eval_script.main(["--run-live", "--output", str(out_path)])
    assert code == 1
    raw = out_path.read_text(encoding="utf-8")
    assert "SECRET_PROVIDER_TOKEN_MUST_NOT_LEAK" not in raw

    report = json.loads(raw)
    assert report["failed_turns"] == 2
    no_ev = next(p for p in report["pairs"] if p["case_id"] == "no_evidence")
    assert no_ev["fast"]["error"] == {
        "error_type": "AIServiceException",
        "error_code": "AI_SERVICE_ERROR",
        "status_code": 500,
    }
