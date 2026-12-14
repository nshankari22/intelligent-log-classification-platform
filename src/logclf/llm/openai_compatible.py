"""Provider for any OpenAI chat-completions compatible endpoint.

Covers Groq, OpenAI, Ollama (``/v1``), vLLM, LM Studio, LiteLLM and similar servers:
they differ only in base URL, model name and whether an API key is needed.

Responsibilities:

* **Timeouts** - per-request timeout in the SDK plus a hard ``asyncio`` deadline.
* **Retries** - only transient failures (timeouts, connection errors, 429, 5xx) are
  retried, with exponential backoff + jitter, honouring ``Retry-After`` (capped).
  SDK-internal retries are disabled so there is exactly one retry policy.
* **Error mapping** - every SDK/HTTP failure becomes an ``LLMError`` subclass with a
  stable ``kind``; API keys never appear in messages or logs.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

import openai
from tenacity import AsyncRetrying, RetryCallState, retry_if_exception_type, stop_after_attempt

from logclf.config.schemas import LLMRequestConfig, RetryConfig
from logclf.core.exceptions import (
    LLMError,
    LLMRequestError,
    LLMResponseError,
    LLMTransientError,
)
from logclf.core.logging import get_logger
from logclf.llm.base import ChatCompletion, ChatMessage

if TYPE_CHECKING:
    import httpx2

logger = get_logger(__name__)

#: Placeholder for servers that need no key (the SDK requires a non-empty value).
NO_API_KEY = "not-needed"
_HARD_DEADLINE_MARGIN_SECONDS = 5.0
_MAX_ERROR_DETAIL = 300

Sleep = Callable[[float], Awaitable[None]]


class OpenAICompatibleProvider:
    """An :class:`~logclf.llm.base.LLMProvider` over the OpenAI-compatible HTTP API."""

    def __init__(
        self,
        *,
        name: str,
        base_url: str,
        model: str,
        api_key: str | None,
        request: LLMRequestConfig,
        retry: RetryConfig,
        http_client: httpx2.AsyncClient | None = None,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        self._name = name
        self._model = model
        self._base_url = base_url
        self._request = request
        self._retry = retry
        self._sleep = sleep
        self._client = openai.AsyncOpenAI(
            api_key=api_key or NO_API_KEY,
            base_url=base_url,
            timeout=request.timeout_seconds,
            max_retries=0,
            http_client=http_client,
        )

    # ------------------------------------------------------------------ props --
    @property
    def name(self) -> str:
        return self._name

    @property
    def model(self) -> str:
        return self._model

    @property
    def base_url(self) -> str:
        return self._base_url

    # --------------------------------------------------------------- calling --
    async def complete(self, messages: list[ChatMessage]) -> ChatCompletion:
        started = time.perf_counter()
        attempts = 0
        retrying = AsyncRetrying(
            stop=stop_after_attempt(self._retry.max_attempts),
            wait=self._wait_seconds,
            retry=retry_if_exception_type(LLMTransientError),
            sleep=self._sleep,
            before_sleep=self._log_retry,
            reraise=True,
        )
        async for attempt in retrying:
            with attempt:
                attempts += 1
                response = await self._send(messages)

        return _to_completion(
            response,
            fallback_model=self._model,
            latency_ms=(time.perf_counter() - started) * 1000,
            attempts=attempts,
        )

    async def _send(self, messages: list[ChatMessage]) -> Any:
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": self._request.temperature,
            "max_tokens": self._request.max_tokens,
        }
        if self._request.json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        deadline = self._request.timeout_seconds + _HARD_DEADLINE_MARGIN_SECONDS
        try:
            return await asyncio.wait_for(
                self._client.chat.completions.create(**kwargs), timeout=deadline
            )
        except asyncio.TimeoutError as exc:
            raise LLMTransientError(
                f"{self._name}: no response within {deadline:.0f}s", kind="timeout"
            ) from exc
        except openai.OpenAIError as exc:
            raise map_openai_error(exc, provider=self._name, base_url=self._base_url) from exc

    # ---------------------------------------------------------------- retries --
    def _wait_seconds(self, state: RetryCallState) -> float:
        cfg = self._retry
        exponential = cfg.initial_backoff_seconds * (2 ** (state.attempt_number - 1))
        wait = min(cfg.max_backoff_seconds, exponential)
        wait += random.uniform(0, cfg.jitter_seconds)  # noqa: S311 - jitter, not crypto
        error = state.outcome.exception() if state.outcome else None
        if isinstance(error, LLMTransientError) and error.retry_after is not None:
            wait = max(wait, min(float(error.retry_after), cfg.max_backoff_seconds))
        return float(wait)

    def _log_retry(self, state: RetryCallState) -> None:
        error = state.outcome.exception() if state.outcome else None
        logger.warning(
            "llm.retry",
            provider=self._name,
            attempt=state.attempt_number,
            max_attempts=self._retry.max_attempts,
            kind=getattr(error, "kind", None),
            wait_seconds=round(state.upcoming_sleep, 2),
        )

    async def aclose(self) -> None:
        await self._client.close()


# -----------------------------------------------------------------------------
# Response normalisation
# -----------------------------------------------------------------------------
def _to_completion(
    response: Any, *, fallback_model: str, latency_ms: float, attempts: int
) -> ChatCompletion:
    choices = getattr(response, "choices", None) or []
    if not choices:
        raise LLMResponseError("provider returned no choices", kind="empty_response")
    choice = choices[0]
    message = getattr(choice, "message", None)
    content = getattr(message, "content", None)
    if not isinstance(content, str) or not content.strip():
        refusal = getattr(message, "refusal", None)
        detail = f" (refusal: {str(refusal)[:100]})" if refusal else ""
        raise LLMResponseError(f"provider returned empty content{detail}", kind="empty_response")

    usage: dict[str, int] = {}
    raw_usage = getattr(response, "usage", None)
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = getattr(raw_usage, key, None)
        if isinstance(value, int):
            usage[key] = value

    return ChatCompletion(
        content=content,
        model=getattr(response, "model", None) or fallback_model,
        finish_reason=getattr(choice, "finish_reason", None),
        latency_ms=round(latency_ms, 2),
        attempts=attempts,
        usage=usage,
    )


# -----------------------------------------------------------------------------
# Error mapping
# -----------------------------------------------------------------------------
def map_openai_error(exc: openai.OpenAIError, *, provider: str, base_url: str) -> LLMError:
    """Translate an SDK exception into the platform's LLM error hierarchy."""
    detail = _error_detail(exc)
    if isinstance(exc, openai.APITimeoutError):
        return LLMTransientError(f"{provider}: request timed out", kind="timeout")
    if isinstance(exc, openai.APIConnectionError):
        return LLMTransientError(
            f"{provider}: cannot reach {base_url} ({type(exc.__cause__ or exc).__name__})",
            kind="connection",
        )
    if isinstance(exc, openai.RateLimitError):
        return LLMTransientError(
            f"{provider}: rate limited: {detail}",
            kind="rate_limit",
            retry_after=_retry_after(exc),
        )
    if isinstance(exc, openai.AuthenticationError):
        return LLMRequestError(
            f"{provider}: authentication failed (check the API key)", kind="auth"
        )
    if isinstance(exc, openai.PermissionDeniedError):
        return LLMRequestError(f"{provider}: permission denied: {detail}", kind="permission")
    if isinstance(exc, openai.NotFoundError):
        return LLMRequestError(
            f"{provider}: not found - unknown model or wrong base URL: {detail}",
            kind="not_found",
        )
    if isinstance(exc, (openai.BadRequestError, openai.UnprocessableEntityError)):
        return LLMRequestError(f"{provider}: request rejected: {detail}", kind="bad_request")
    if isinstance(exc, openai.APIStatusError):
        if exc.status_code >= 500 or exc.status_code in (408, 409):
            return LLMTransientError(
                f"{provider}: server error {exc.status_code}: {detail}",
                kind="server_error",
                retry_after=_retry_after(exc),
            )
        return LLMRequestError(
            f"{provider}: HTTP {exc.status_code}: {detail}", kind=f"http_{exc.status_code}"
        )
    if isinstance(exc, openai.APIResponseValidationError):
        return LLMResponseError(f"{provider}: malformed response: {detail}", kind="malformed")
    return LLMRequestError(f"{provider}: {type(exc).__name__}: {detail}", kind="error")


def _error_detail(exc: Exception) -> str:
    message = getattr(exc, "message", None) or str(exc)
    return str(message)[:_MAX_ERROR_DETAIL]


def _retry_after(exc: openai.APIStatusError) -> float | None:
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if not headers:
        return None
    for header, scale in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
        value = headers.get(header)
        if value is None:
            continue
        try:
            seconds = float(value) * scale
        except ValueError:
            continue  # HTTP-date form: fall back to exponential backoff
        return max(0.0, seconds)
    return None
