from __future__ import annotations

from asyncio import CancelledError
from collections.abc import Awaitable, Callable, Generator, Iterator
from concurrent.futures import CancelledError as FutureCancelledError
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import partial
from threading import Lock
from time import monotonic
from typing import Protocol

import httpx
from anyio import CancelScope, fail_after
from anyio.from_thread import BlockingPortal, start_blocking_portal


class ProviderRequestCancelled(Exception):
    """An in-flight provider request was closed by its consumer."""


class ProviderRequestLifecycle(Protocol):
    """Own the active closeable provider operation for one turn."""

    def register_provider_stream(self, provider_stream: object) -> None:
        """Register the active closeable provider operation for cancellation."""
        ...

    def close_provider_stream(self) -> None:
        """Close and clear the registered provider operation, if any."""
        ...


class ProviderRequestDeadline:
    """One absolute budget shared by the request and all of its response reads."""

    def __init__(self, seconds: float) -> None:
        self._expires_at = monotonic() + seconds
        self._lock = Lock()
        self._cancelled = False
        self._active: tuple[BlockingPortal, CancelScope] | None = None

    @contextmanager
    def activate(
        self, lifecycle: ProviderRequestLifecycle | None = None
    ) -> Generator[None]:
        """Bind this deadline to the current context and optional turn lifecycle."""
        token = _request_deadline.set(self)

        try:
            if lifecycle is not None:
                lifecycle.register_provider_stream(self)
            yield

        finally:
            _request_deadline.reset(token)

            if lifecycle is not None:
                lifecycle.close_provider_stream()

    def close(self) -> None:
        """Allow the turn lifecycle to interrupt a structured request."""
        self.cancel()

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            active = self._active
        if active is not None:
            portal, scope = active
            portal.call(scope.cancel)

    def call[T](self, portal: BlockingPortal, action: Callable[[], Awaitable[T]]) -> T:
        try:
            return portal.call(self._call, portal, action)
        except FutureCancelledError as exc:
            raise CancelledError from exc
        except TimeoutError as exc:
            raise httpx.ReadTimeout("Provider request deadline expired") from exc

    async def _call[T](
        self, portal: BlockingPortal, action: Callable[[], Awaitable[T]]
    ) -> T:
        with CancelScope() as scope:
            with self._lock:
                if self._cancelled:
                    raise ProviderRequestCancelled()
                self._active = portal, scope
            try:
                remaining = self._expires_at - monotonic()
                if remaining <= 0:
                    raise TimeoutError
                with fail_after(remaining):
                    return await action()
            finally:
                with self._lock:
                    self._active = None
        raise ProviderRequestCancelled()


_request_deadline: ContextVar[ProviderRequestDeadline] = ContextVar(
    "provider_request_deadline"
)


class _ResponseBody(httpx.SyncByteStream):
    def __init__(
        self,
        response: httpx.Response,
        portal: BlockingPortal,
        deadline: ProviderRequestDeadline,
    ) -> None:
        self._response = response
        self._portal = portal
        self._deadline = deadline

    def __iter__(self) -> Iterator[bytes]:
        chunks = self._response.aiter_raw()
        while True:
            try:
                chunk = self._deadline.call(self._portal, partial(anext, chunks))
            except StopAsyncIteration:
                return
            yield chunk

    def close(self) -> None:
        self._portal.call(self._response.aclose)


class DeadlineHTTPTransport(httpx.BaseTransport):
    """Keep the sync SDK interface while allowing cancellation during network I/O."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._resources = ExitStack()
        self._portal: BlockingPortal | None = None
        self._client: httpx.AsyncClient | None = None

    def _connection(self) -> tuple[BlockingPortal, httpx.AsyncClient]:
        with self._lock:
            if self._portal is None or self._client is None:
                portal = self._resources.enter_context(start_blocking_portal())
                client = httpx.AsyncClient()
                self._resources.callback(portal.call, client.aclose)
                self._portal, self._client = portal, client
            return self._portal, self._client

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        deadline = _request_deadline.get()
        portal, client = self._connection()
        # Model requests have a buffered JSON body. Copy the SDK's phase
        # timeouts alongside the absolute deadline enforced on the async I/O.
        async_request = httpx.Request(
            request.method,
            request.url,
            headers=request.headers,
            content=request.read(),
            extensions=request.extensions,
        )
        response = deadline.call(
            portal, partial(client.send, async_request, stream=True)
        )
        return httpx.Response(
            response.status_code,
            headers=response.headers,
            extensions=response.extensions,
            stream=_ResponseBody(response, portal, deadline),
        )

    def close(self) -> None:
        with self._lock:
            try:
                self._resources.close()
            finally:
                self._portal = None
                self._client = None
