"""Exception hierarchy.

Every error raised deliberately by the platform derives from ``LogClfError`` so the
API layer can map it to a consistent HTTP response without catching unrelated bugs.
"""

from __future__ import annotations


class LogClfError(Exception):
    """Base class for all platform errors."""


# --- Configuration -----------------------------------------------------------
class ConfigError(LogClfError):
    """A configuration file is missing, malformed or fails validation."""


# --- Models ------------------------------------------------------------------
class ModelError(LogClfError):
    """Base class for model-loading problems."""


class ModelNotFoundError(ModelError):
    """The configured model version does not exist on disk."""


class ModelCompatibilityError(ModelError):
    """A model artifact does not match the running code (labels, embedder, ...)."""


class ModelNotReadyError(ModelError):
    """Inference was requested before the models finished loading."""


# --- Serving capacity ---------------------------------------------------------
class ServiceUnavailableError(LogClfError):
    """The service cannot take this request right now (maps to HTTP 503)."""

    def __init__(
        self,
        message: str,
        *,
        retry_after_seconds: float | None = None,
        details: dict[str, object] | None = None,
    ) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds
        self.details = details


class ExecutorOverloadedError(ServiceUnavailableError):
    """The predicted queue wait exceeds the latency budget; retry later."""


class ExecutorClosedError(ServiceUnavailableError):
    """The inference executor is shutting down or was never started."""


# --- LLM -------------------------------------------------------------------------
class LLMError(LogClfError):
    """Base class for LLM-stage failures. Never fatal: the pipeline falls back.

    ``kind`` is a short, stable machine-readable category used in logs and metrics
    (e.g. ``timeout``, ``rate_limit``, ``auth``, ``invalid_json``, ``invalid_label``).
    """

    default_kind = "error"

    def __init__(self, message: str, *, kind: str | None = None) -> None:
        super().__init__(message)
        self.kind = kind or self.default_kind


class LLMUnavailableError(LLMError):
    """No usable provider (disabled, or missing credentials)."""

    default_kind = "unavailable"


class LLMTransientError(LLMError):
    """A failure worth retrying: timeout, connection error, 429 or 5xx."""

    default_kind = "transient"

    def __init__(
        self, message: str, *, kind: str | None = None, retry_after: float | None = None
    ) -> None:
        super().__init__(message, kind=kind)
        self.retry_after = retry_after


class LLMRequestError(LLMError):
    """A permanent failure: authentication, bad request, unknown model."""

    default_kind = "request"


class LLMResponseError(LLMError):
    """The model answered, but not with a valid JSON object and allowed label."""

    default_kind = "invalid_response"


# --- Input -------------------------------------------------------------------
class InputValidationError(LogClfError):
    """User input is invalid in a way Pydantic schemas cannot express (e.g. CSV content)."""
