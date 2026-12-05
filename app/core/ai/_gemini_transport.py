from __future__ import annotations

import math
from collections.abc import Callable
from weakref import finalize

import httpx
from google import genai
from google.genai import types

from app.core.ai._deadline_transport import DeadlineHTTPTransport
from app.core.exceptions import AIProviderTimeoutException


def create_bounded_gemini_client(
    api_key: str, *, response_hook: Callable[[httpx.Response], None] | None = None
) -> genai.Client:
    """Create an SDK client with one attempt and absolute HTTP I/O deadlines."""
    http_client = httpx.Client(
        transport=DeadlineHTTPTransport(),
        event_hooks={"response": [response_hook]} if response_hook else None,
    )
    try:
        client = genai.Client(
            api_key=api_key,
            vertexai=False,
            http_options=types.HttpOptions(
                retry_options=types.HttpRetryOptions(attempts=1),
                httpx_client=http_client,
            ),
        )
    except BaseException:
        http_client.close()
        raise
    finalize(client, http_client.close)
    return client


def gemini_request_http_options(timeout_seconds: float) -> types.HttpOptions:
    if not math.isfinite(timeout_seconds):
        raise ValueError("Provider timeout must be finite")
    timeout_ms = int(timeout_seconds * 1000)
    if timeout_ms < 1:
        raise AIProviderTimeoutException("Gemini time budget is below one millisecond")

    return types.HttpOptions(
        timeout=timeout_ms,
        # The SDK derives this header from the HTTPX timeout by default.
        # Gemini rejects server deadlines below 10 seconds.
        headers={"X-Server-Timeout": "10"} if timeout_ms < 10_000 else None,
    )
