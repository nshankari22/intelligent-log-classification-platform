"""Consistent JSON errors: ``{"error": {"code", "message", "request_id", "details"}}``.

Status mapping:

====================================  ====  ==========================================
Condition                             HTTP  code
====================================  ====  ==========================================
request body fails the schema          422  validation_error
configured size limits                 413  batch_too_large / upload_too_large / ...
                                       422  message_too_long / source_too_long
bad CSV (encoding, columns, empty)     400  invalid_csv / missing_column / ...
not a CSV file                         415  unsupported_media_type
model not loaded                       503  model_not_ready
predicted queue wait too long          503  overloaded (+Retry-After, details)
executor shutting down                 503  shutting_down (+Retry-After)
anything unexpected                    500  internal_error (details are only logged)
====================================  ====  ==========================================

LLM failures never surface here: the pipeline turns them into fallback results.
"""

from __future__ import annotations

import math
from typing import Any

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from logclf.core.exceptions import (
    ExecutorClosedError,
    ExecutorOverloadedError,
    ModelNotReadyError,
    ServiceUnavailableError,
)
from logclf.core.logging import get_logger

logger = get_logger(__name__)


class ApiError(Exception):
    """An error with a stable machine-readable ``code`` and HTTP status."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        *,
        details: Any = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details
        self.headers = headers


def request_id_of(request: Request) -> str | None:
    value = getattr(request.state, "request_id", None)
    return value if isinstance(value, str) else None


def error_response(
    request: Request,
    status_code: int,
    code: str,
    message: str,
    *,
    details: Any = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    body = {
        "error": {
            "code": code,
            "message": message,
            "request_id": request_id_of(request),
            "details": jsonable_encoder(details) if details is not None else None,
        }
    }
    return JSONResponse(body, status_code=status_code, headers=headers)


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def _api_error(request: Request, exc: ApiError) -> JSONResponse:
        return error_response(
            request,
            exc.status_code,
            exc.code,
            exc.message,
            details=exc.details,
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        details = [
            {"loc": list(e.get("loc", ())), "msg": e.get("msg"), "type": e.get("type")}
            for e in exc.errors()
        ]
        return error_response(
            request, 422, "validation_error", "Request validation failed", details=details
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
        return error_response(
            request,
            exc.status_code,
            code,
            str(exc.detail),
            headers=dict(exc.headers) if exc.headers else None,
        )

    @app.exception_handler(ModelNotReadyError)
    async def _not_ready(request: Request, exc: ModelNotReadyError) -> JSONResponse:
        return error_response(
            request, 503, "model_not_ready", str(exc), headers={"Retry-After": "10"}
        )

    @app.exception_handler(ServiceUnavailableError)
    async def _unavailable(request: Request, exc: ServiceUnavailableError) -> JSONResponse:
        code = (
            "overloaded"
            if isinstance(exc, ExecutorOverloadedError)
            else "shutting_down"
            if isinstance(exc, ExecutorClosedError)
            else "unavailable"
        )
        retry_after = exc.retry_after_seconds or 1.0
        logger.warning("api.unavailable", code=code, detail=str(exc))
        return error_response(
            request,
            503,
            code,
            str(exc),
            details=exc.details,
            headers={"Retry-After": str(max(1, math.ceil(retry_after)))},
        )

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("api.unhandled_error", error=type(exc).__name__)
        return error_response(request, 500, "internal_error", "Internal server error")
