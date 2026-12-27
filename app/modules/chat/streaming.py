from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from threading import Lock
from time import monotonic

from app.core.ai.workflow.models import WorkflowDeadline
from app.core.config import settings
from app.db.bounded_finalization import FinalizationBudget

logger = logging.getLogger(__name__)


def _safe_close_provider_stream(provider_stream: object | None) -> None:
    """Close a provider stream without letting socket errors escape the lifecycle."""

    if provider_stream is None:
        return
    close = getattr(provider_stream, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            logger.debug("Failed to close provider stream", exc_info=True)


class ChatStreamState(StrEnum):
    """Logical lifecycle states owned by the streaming runtime."""

    STREAMING = "streaming"
    CANCELLED = "cancelled"
    PROVIDER_COMPLETE = "provider_complete"
    VALIDATING = "validating"
    FINALIZING = "finalizing"
    ASSISTANT_DURABLE = "assistant_durable"
    DONE = "done"
    FAILED = "failed"


class ChatStreamCancelReason(StrEnum):
    """Reasons that can cancel an active streaming generation."""

    CLIENT_DISCONNECT = "client_disconnect"
    TTFT_TIMEOUT = "ttft_timeout"
    IDLE_TIMEOUT = "idle_timeout"
    TOTAL_TIMEOUT = "total_timeout"
    OUTPUT_LIMIT = "output_limit"


@dataclass(frozen=True, slots=True)
class GenerationWatchdog:
    """Progress can move the idle deadline, never the generation deadline."""

    started_at: float
    generation: WorkflowDeadline
    progress_deadline: float
    waiting_for_first: bool

    @classmethod
    def start(cls) -> GenerationWatchdog:
        """Start generation and first-progress watchdogs from the current clock."""

        now = monotonic()

        return cls(
            now,
            WorkflowDeadline.from_timeout(
                settings.chat_stream_total_timeout_seconds, now=now
            ),
            now + settings.chat_stream_first_token_timeout_seconds,
            True,
        )

    def after_progress(self, now: float) -> GenerationWatchdog:
        """Advance the idle progress deadline while keeping the total deadline fixed."""

        return GenerationWatchdog(
            self.started_at,
            self.generation,
            now + settings.chat_stream_idle_timeout_seconds,
            False,
        )

    @property
    def deadline(self) -> float:
        """Return whichever expires first: total generation or active progress."""

        return min(self.generation.generation_deadline, self.progress_deadline)

    @property
    def reason(self) -> ChatStreamCancelReason:
        """Return the cancel reason corresponding to the earliest active deadline."""

        if self.generation.generation_deadline <= self.progress_deadline:
            return ChatStreamCancelReason.TOTAL_TIMEOUT

        if self.waiting_for_first:
            return ChatStreamCancelReason.TTFT_TIMEOUT

        return ChatStreamCancelReason.IDLE_TIMEOUT


@dataclass(frozen=True, slots=True)
class ChatStreamSnapshot:
    """Immutable view of the current streaming lifecycle."""

    state: ChatStreamState
    cancel_reason: ChatStreamCancelReason | None
    watchdog: GenerationWatchdog | None = None
    budget: FinalizationBudget | None = None

    @property
    def finalization_deadline(self) -> float | None:
        """Return the recorded finalization deadline once completion has won."""

        return self.budget.deadline if self.budget else None


class ChatStreamLifecycle:
    """
    Thread-safe lifecycle coordinator for one streaming chat turn.

    The controller and the synchronous provider worker may access this object
    concurrently. The lock establishes the linearization point between
    cancellation and provider completion.
    """

    def __init__(self, *, balanced: bool = False) -> None:
        """Initialize lifecycle state for either a direct or Balanced chat stream."""

        self.balanced = balanced
        self._watchdog: GenerationWatchdog | None = None
        self._budget: FinalizationBudget | None = None
        self._notify_completion: Callable[[], None] | None = None
        self._lock = Lock()
        self._state = ChatStreamState.STREAMING
        self._cancel_reason: ChatStreamCancelReason | None = None
        self._provider_stream: object | None = None

    def start_generation(
        self, notify_completion: Callable[[], None] | None = None
    ) -> GenerationWatchdog:
        """Start once at SSE entry, or on first iteration for internal callers."""

        with self._lock:
            if self._watchdog is None:
                self._watchdog = GenerationWatchdog.start()

            if notify_completion is not None:
                self._notify_completion = notify_completion

            return self._watchdog

    def record_progress(self) -> None:
        """Extend the idle watchdog when meaningful progress arrives before expiry."""

        with self._lock:
            now = monotonic()

            if (
                self._state is ChatStreamState.STREAMING
                and self._watchdog
                and now < self._watchdog.deadline
            ):
                self._watchdog = self._watchdog.after_progress(now)

    def register_provider_stream(self, provider_stream: object) -> None:
        """Register the underlying LLM provider stream to enable early socket closure."""

        with self._lock:
            if self._state is ChatStreamState.STREAMING:
                self._provider_stream = provider_stream
                return

        # Cancellation (or another terminal transition) won the race while the
        # provider stream was still initializing; close it instead of storing
        # a stream nobody will ever consume or close.
        _safe_close_provider_stream(provider_stream)

    def close_provider_stream(self) -> None:
        """Close the registered provider stream to unblock any pending socket reads."""

        with self._lock:
            provider_stream = self._provider_stream
            self._provider_stream = None

        _safe_close_provider_stream(provider_stream)

    @property
    def snapshot(self) -> ChatStreamSnapshot:
        """Return an immutable snapshot of the current lifecycle state."""

        with self._lock:
            return ChatStreamSnapshot(
                state=self._state,
                cancel_reason=self._cancel_reason,
                watchdog=self._watchdog,
                budget=self._budget,
            )

    def accepts_provider_output(self) -> bool:
        """
        Return whether provider deltas may still be accepted.

        This is intentionally a read of the protected lifecycle state rather
        than a promise that the subsequent network write will succeed.
        """

        with self._lock:
            if self._state is not ChatStreamState.STREAMING:
                return False

            watchdog = self._watchdog

            if watchdog is None or monotonic() < watchdog.deadline:
                return True

        self.request_cancel(watchdog.reason)

        return False

    def request_cancel(
        self, reason: ChatStreamCancelReason = ChatStreamCancelReason.CLIENT_DISCONNECT
    ) -> bool:
        """
        Attempt to cancel an active stream.

        Returns True only when this call wins the cancellation race while the
        lifecycle is still STREAMING.
        """

        with self._lock:
            if self._state is not ChatStreamState.STREAMING:
                return False

            self._state = ChatStreamState.CANCELLED
            self._cancel_reason = reason
            provider_stream = self._provider_stream
            self._provider_stream = None

        _safe_close_provider_stream(provider_stream)

        return True

    def accept_provider_completion(self) -> bool:
        """
        Atomically claim provider completion.

        Returns True only if the provider completion wins the race against
        cancellation.
        """

        with self._lock:
            if self._state is not ChatStreamState.STREAMING:
                return False

            if self.balanced:
                if self._watchdog is None:
                    raise RuntimeError("Balanced generation has not started")

                now = monotonic()

                if now >= self._watchdog.deadline:
                    self._state = ChatStreamState.CANCELLED
                    self._cancel_reason = self._watchdog.reason
                    return False

                self._budget = FinalizationBudget(
                    now + settings.balanced_finalization_timeout_seconds
                )

            self._state = ChatStreamState.PROVIDER_COMPLETE
            notify = self._notify_completion

        # Wake the controller even if the current read is still persisting the answer.
        if notify is not None:
            notify()

        return True

    def begin_validation(self) -> None:
        """Transition from accepted provider completion into validation."""

        self._transition(
            expected=ChatStreamState.PROVIDER_COMPLETE,
            target=ChatStreamState.VALIDATING,
        )

    def begin_finalization(self) -> None:
        """Transition from successful validation into persistence."""

        self._transition(
            expected=ChatStreamState.VALIDATING,
            target=ChatStreamState.FINALIZING,
        )

    def mark_assistant_durable(self) -> None:
        """Record that the assistant message has been committed."""

        self._transition(
            expected=ChatStreamState.FINALIZING,
            target=ChatStreamState.ASSISTANT_DURABLE,
        )

    def mark_done(self) -> None:
        """Record that the complete application lifecycle has settled."""

        self._transition(
            expected=ChatStreamState.ASSISTANT_DURABLE,
            target=ChatStreamState.DONE,
        )

    def mark_failed(self) -> bool:
        """
        Transition the lifecycle to FAILED unless it is already terminal.

        Returns False when cancellation or another terminal state already won.
        """

        with self._lock:
            if self._state in {
                ChatStreamState.CANCELLED,
                ChatStreamState.FAILED,
                ChatStreamState.ASSISTANT_DURABLE,
                ChatStreamState.DONE,
            }:
                return False

            self._state = ChatStreamState.FAILED
            return True

    def _transition(
        self,
        *,
        expected: ChatStreamState,
        target: ChatStreamState,
    ) -> None:
        with self._lock:
            if self._state is not expected:
                raise RuntimeError(
                    f"Invalid chat stream transition: "
                    f"{self._state.value} -> {target.value}; "
                    f"expected current state {expected.value}"
                )

            self._state = target
