"""One context per request or task, also visible to FastAPI's worker threads."""

from contextvars import ContextVar
from dataclasses import dataclass
from uuid import UUID, uuid4


@dataclass(slots=True)
class Trace:
    """Correlation identifiers and outcome state for one request or task."""

    flow_id: str
    request_id: str | None = None
    task_id: str | None = None
    stream_error: str | None = None
    failure: Exception | None = None

    def headers(self) -> dict[str, str]:
        """Return trace identifiers suitable for propagating to background tasks."""

        headers = {"flow_id": self.flow_id}

        if self.request_id:
            headers["request_id"] = self.request_id

        return headers


current_trace: ContextVar[Trace | None] = ContextVar("current_trace", default=None)


def upload_flow(document_id: UUID) -> None:
    """The server-assigned document UUID spans initiation, refresh and completion."""

    trace = current_trace.get()

    if trace is not None:
        trace.flow_id = str(document_id)


def trace_headers() -> dict[str, str]:
    """Return propagation headers from the active trace, or an empty dict."""

    trace = current_trace.get()

    return trace.headers() if trace else {}


def _uuid(value: object) -> str | None:
    """Normalize a value to a canonical UUID string, or return None if invalid."""

    try:
        return str(UUID(str(value)))
    except ValueError:
        return None


def task_trace(headers: object, task_id: str | None, fallback: object = None) -> Trace:
    """Build a task Trace from headers, falling back to a given ID, task ID, or UUID."""

    values = headers if isinstance(headers, dict) else {}

    return Trace(
        flow_id=_uuid(values.get("flow_id"))
        or _uuid(fallback)
        or _uuid(task_id)
        or str(uuid4()),
        request_id=_uuid(values.get("request_id")),
        task_id=_uuid(task_id),
    )
