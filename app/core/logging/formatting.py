"""Human and JSON views of the same allowlisted log event."""

import json
import logging
import re
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from app.core.config import settings
from app.core.logging.context import current_trace

# Keep new fields private until reviewed, even at DEBUG.
_FIELDS = frozenset(
    [
        "status",
        "status_code",
        "duration_ms",
        "model",
        "operation",
        "result_count",
        "top_score",
        "threshold",
        "limit",
        "chunk_count",
        "page_count",
        "count",
        "size",
        "content_size",
        "parser",
        "context_count",
        "cited_count",
        "retrieved_count",
        "routing_mode",
        "finish_reason",
        "total_tokens",
        "time_to_first_token_ms",
        "generation_latency_ms",
        "latency_ms",
        "embedding_time_ms",
        "event_type",
        "published_count",
        "batch_size",
        "task_name",
        "retry_count",
        "celery_retries",
        "attempt_count",
        "max_attempts",
        "error_type",
        "error_code",
        "error_count",
        "is_transient",
        "cancel_reason",
        "total_deleted",
        "revoked_count",
        "revoked",
        "document_id",
        "conversation_id",
        "project_id",
        "event_id",
        "user_id",
        "knowledge_base_id",
        "kb_id",
        "timeout_seconds",
        "elapsed_seconds",
    ]
)

_INTERNAL = frozenset(
    [
        "aggregate_id",
        "message_id",
        "s3_request_id",
        "batches_executed",
        "total_deleted_so_far",
        "query_length",
        "lease_seconds",
        "message_count",
        "prompt_message_count",
        "history_count",
        "prompt_tokens",
        "completion_tokens",
        "delta_count",
        "streamed_characters",
        "routing_reason",
        "routing_rule",
        "persistence_latency_ms",
        "citation_format_deviations",
    ]
)

_COMPONENTS = {
    "embeddings": "EMBEDDING",
    "llm": "LLM",
    "title_generator": "TITLE",
    "chunker": "CHUNKER",
    "parsers": "PARSER",
    "storage": "STORAGE",
    "workflow": "WORKFLOW",
    "outbox_tasks": "OUTBOX",
    "worker": "WORKER",
    "db": "DATABASE",
    "auth": "AUTH",
    "chat": "CHAT",
    "retrieval": "RETRIEVAL",
    "projects": "PROJECT",
    "conversations": "CHAT",
    "document": "DOCUMENT",
    "exceptions": "API",
    "middleware": "API",
}

_COLORS = {
    "DEBUG": "34",
    "INFO": "32",
    "WARNING": "33",
    "ERROR": "31",
    "CRITICAL": "1;35",
}

_SECRETS = re.compile(
    r"(?i)\b(?:[a-z][a-z0-9+.-]*://\S+|bearer\s+\S+|eyJ[\w-]+\.[\w-]+\.[\w-]+|"
    r"(?:password|authorization|cookie|[\w-]*token|api[_-]?key|secret|prompt|content|session_id)"
    r"['\"]?\s*[:=]\s*.+)"
)


def clean(value: object) -> str:
    """Strip non-printable characters, redact secrets, and cap output length."""

    text = "".join(c if c.isprintable() else " " for c in str(value))

    return _SECRETS.sub("[redacted]", text)[:512]


def _stack(error: BaseException | None) -> list[str]:
    """Extract safe exception class names and frame locations without messages."""

    # No source lines, locals or exception messages. Those can carry document text,
    # credentials, SQL parameters and entire provider responses.
    frames = []
    seen: set[int] = set()

    while error is not None and id(error) not in seen:
        seen.add(id(error))
        frames.append(type(error).__name__)

        for frame, line in traceback.walk_tb(error.__traceback__):
            filename = frame.f_code.co_filename
            location = (
                "app/" + filename.split("/app/")[-1]
                if "/app/" in filename
                else Path(filename).name
            )
            frames.append(f"{location}:{line} in {frame.f_code.co_name}")

        error = error.__cause__ or (
            None if error.__suppress_context__ else error.__context__
        )

    return frames


def _value(key: str, value: object) -> tuple[str, str]:
    """Format a structured field name and value for human-readable pretty output."""

    if key in {"size", "content_size"} and isinstance(value, int):
        return (
            "size",
            f"{value / 1024**2:.2f} MB" if value >= 1024**2 else f"{value:,} bytes",
        )

    if key.endswith("_ms") and isinstance(value, (int, float)):
        label = {
            "time_to_first_token_ms": "first_token",
            "generation_latency_ms": "generation",
        }.get(key, key[:-3])

        return label, f"{value / 1000:.2f}s" if value >= 1000 else f"{value:g}ms"

    if key.endswith("_id"):
        return key, str(value)[:8]

    label = {
        "status_code": "status",
        "retrieved_count": "retrieved",
        "cited_count": "cited",
        "context_count": "context",
        "routing_mode": "mode",
        "finish_reason": "finish",
        "total_tokens": "tokens",
    }.get(key, key)

    return label, str(value)


class EventFormatter(logging.Formatter):
    """Format log records as pretty console lines, plain text, or structured JSON."""

    def __init__(
        self,
        zone: ZoneInfo,
        *,
        style_name: str = "plain",
        color: bool = False,
        file: bool = False,
    ):
        """Configure timezone, output style, ANSI color usage, and file mode."""

        super().__init__()
        self.zone = zone
        self.style_name = style_name
        self.color = color and style_name == "pretty"
        self.file = file

    def paint(self, text: str, color: str) -> str:
        """Wrap text in an ANSI color sequence when color output is enabled."""

        return f"\033[{color}m{text}\033[0m" if self.color else text

    def format(self, record: logging.LogRecord) -> str:
        """Render a single log record according to the configured style."""

        when = datetime.fromtimestamp(record.created, self.zone)
        parts = record.name.split(".")
        component = next(
            (_COMPONENTS[p] for p in reversed(parts) if p in _COMPONENTS), "SYSTEM"
        )

        trace = current_trace.get()
        ids = trace.headers() if trace else {}

        if trace and trace.task_id:
            ids["task_id"] = trace.task_id

        debug = (
            logging.getLogger("app").isEnabledFor(logging.DEBUG)
            or record.levelno == logging.DEBUG
        )
        allowed = _FIELDS | _INTERNAL if debug else _FIELDS

        fields = {
            k: clean(v) if isinstance(v, str) else v
            for k, v in vars(record).items()
            if k in allowed and isinstance(v, (str, float, int, bool))
        }

        if parts[-1] in ("groq", "gemini"):
            fields["provider"] = parts[-1]

        level = record.levelname
        message = (
            clean(record.getMessage())
            if record.name == "app" or record.name.startswith("app.")
            else f"{clean(record.name)} reported {level.lower()}"
        )

        error = record.exc_info[1] if record.exc_info else None
        frames: list[str] = []

        if error is not None:
            fields["error_type"] = type(error).__name__

            if self.file or (
                settings.log_show_traceback
                and (debug or record.levelno >= logging.ERROR)
            ):
                frames = _stack(error)

        if (
            settings.log_show_source
            or record.levelno >= logging.ERROR
            or debug
            or not record.name.startswith("app.")
        ):
            source = f"{record.filename}:{record.lineno}"

            if frames:
                source = next(
                    (
                        f.split(" in ")[0]
                        for f in reversed(frames)
                        if f.startswith("app/")
                    ),
                    source,
                )

            fields["source"] = source

        if not self.file and not debug and len(frames) > 4:
            frames = frames[-4:]

        if self.style_name == "json":
            return json.dumps(
                dict(
                    request_id=ids.pop("request_id", None),
                    timestamp=when.isoformat(timespec="milliseconds"),
                    level=level,
                    component=component,
                    message=message,
                    **ids,
                    **fields,
                    traceback=frames,
                ),
                ensure_ascii=False,
            )

        pretty = self.style_name == "pretty"
        stamp = (
            when.strftime("%d %b %Y %I:%M:%S.")
            + f"{when.microsecond // 1000:03} "
            + when.strftime("%p %Z")
        )
        phase = getattr(record, "phase", "")
        color = _COLORS.get(level, "37")

        if record.levelno >= logging.ERROR:
            symbol = "✗"
        elif record.levelno >= logging.WARNING:
            symbol = "⚠"
        elif phase == "success":
            symbol, color = "✓", "92"
        elif phase == "start":
            symbol = "→"
        else:
            symbol = "·"

        primary = ids.get("request_id") or ids.get("flow_id")

        if not pretty:
            key = "request_id" if "request_id" in ids else "flow_id"
            prefix = f"{key}={ids.pop(key)}" if primary else "--------"
            suffix = "  ".join(f"{k}={v}" for k, v in {**ids, **fields}.items())
            line = (
                f"{prefix} | {stamp} | {level:<8} | {component:<9} | {symbol} {message}"
            )

            if suffix:
                line += f" | {suffix}"

        else:
            short = primary[:8] if primary else "--------"
            label = "WARN" if level == "WARNING" else level
            line = " │ ".join(
                [
                    self.paint(short, "36"),
                    self.paint(stamp, "90"),
                    self.paint(f"{label:<5}", color),
                    self.paint(f"{component:<9}", "1"),
                    self.paint(symbol, color) + " " + message,
                ]
            )

            details: dict[str, object] = {k: v for k, v in ids.items() if v != primary}
            details.update(
                {
                    k: v
                    for k, v in fields.items()
                    if debug
                    or not k.endswith("_id")
                    or k in {"document_id", "user_id", "conversation_id", "project_id"}
                }
            )

            if details.get("document_id") == ids.get("flow_id"):
                details.pop("document_id", None)

            if details:
                line += " │"

            for name, value in details.items():
                key, display = _value(name, value)
                line += " "
                tone = (
                    color
                    if name.endswith("_ms") and record.levelno >= logging.WARNING
                    else "96"
                )
                line += self.paint(key + "=", "90") + self.paint(display, tone)

        if frames:
            stack = " → ".join(clean(frame) for frame in frames)
            line += self.paint(f" | traceback={stack}", "90")

        return line
