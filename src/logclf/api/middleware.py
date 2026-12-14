"""Request context middleware (pure ASGI, so it adds no buffering or task hops).

For every HTTP request:

* takes ``X-Request-ID`` from the caller when it is well-formed, else generates one;
  binds it to the structlog context, so every log line of the request carries it,
  and echoes it in the response header;
* rejects bodies whose ``Content-Length`` exceeds the configured limit with 413
  before any of the body is read;
* writes one access-log line (method, path, status, duration); health probes are
  logged at DEBUG so they do not flood the logs.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from typing import Any

import structlog
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from logclf.core.logging import get_logger

logger = get_logger("logclf.api.access")

_REQUEST_ID = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")
_QUIET_PATHS = ("/health",)


class RequestContextMiddleware:
    def __init__(self, app: ASGIApp, *, max_body_bytes: int) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = _headers(scope)
        supplied = headers.get("x-request-id", "")
        request_id = supplied if _REQUEST_ID.match(supplied) else uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        structlog.contextvars.bind_contextvars(request_id=request_id)

        started = time.perf_counter()
        status = 500
        response_started = False

        async def send_with_id(message: Message) -> None:
            nonlocal status, response_started
            if message["type"] == "http.response.start":
                response_started = True
                status = message["status"]
                elapsed_ms = (time.perf_counter() - started) * 1000
                extra = [
                    (b"x-request-id", request_id.encode()),
                    (b"x-process-time-ms", f"{elapsed_ms:.1f}".encode()),
                ]
                message["headers"] = [*message.get("headers", []), *extra]
            await send(message)

        try:
            length = headers.get("content-length")
            if length and length.isdigit() and int(length) > self.max_body_bytes:
                await self._too_large(send_with_id, request_id, int(length))
            else:
                await self.app(scope, receive, send_with_id)
        finally:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            path = scope.get("path", "")
            log = logger.debug if path.startswith(_QUIET_PATHS) and status < 400 else logger.info
            log(
                "http.request",
                method=scope.get("method"),
                path=path,
                status=status if response_started else 500,
                duration_ms=duration_ms,
                client=_client(scope),
            )
            structlog.contextvars.unbind_contextvars("request_id")

    async def _too_large(self, send: Send, request_id: str, length: int) -> None:
        body = json.dumps(
            {
                "error": {
                    "code": "payload_too_large",
                    "message": f"Request body of {length} bytes exceeds the limit of "
                    f"{self.max_body_bytes} bytes",
                    "request_id": request_id,
                    "details": None,
                }
            }
        ).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


def _headers(scope: Scope) -> dict[str, str]:
    return {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}


def _client(scope: Scope) -> str | None:
    client: Any = scope.get("client")
    return f"{client[0]}:{client[1]}" if client else None
