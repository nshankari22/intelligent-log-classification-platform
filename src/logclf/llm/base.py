"""Interfaces of the LLM layer.

Two levels, so each can change independently::

    pipeline ──► LLMClassifier            "log in, validated label out"
                   │  prompt.py   builds the messages
                   │  cache.py    cross-request de-duplication
                   │  parser.py   strict JSON + allowed-label validation
                   ▼
                 LLMProvider              "messages in, text out" (+ retries, timeouts,
                                           error mapping) - one class per wire protocol

Every supported backend (Groq, OpenAI, Ollama, vLLM, ...) speaks the OpenAI
chat-completions protocol, so a single provider implementation covers them all;
a backend with a different protocol would only need a new ``LLMProvider``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

from logclf.core.models import LLMDecision, LogRecord

if TYPE_CHECKING:
    from logclf.llm.cache import CacheStats
    from logclf.llm.circuit_breaker import CircuitSnapshot

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Role
    content: str


@dataclass(frozen=True, slots=True)
class ChatCompletion:
    """Normalised provider answer."""

    content: str
    model: str
    finish_reason: str | None = None
    latency_ms: float = 0.0
    attempts: int = 1
    usage: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class LLMStatus:
    """Operational view of the LLM stage, reported by ``/health``."""

    enabled: bool
    provider: str
    model: str | None = None
    endpoint: str | None = None  # host[:port] only, never a full URL with credentials
    prompt_version: str | None = None
    reason: str | None = None  # why the stage is disabled
    circuit: CircuitSnapshot | None = None
    cache: CacheStats | None = None


@runtime_checkable
class LLMProvider(Protocol):
    """Sends chat messages to one model endpoint."""

    @property
    def name(self) -> str:
        """Provider preset name, e.g. ``groq``."""
        ...

    @property
    def model(self) -> str: ...

    async def complete(self, messages: list[ChatMessage]) -> ChatCompletion:
        """Return the model's reply.

        Transient failures are retried internally. Raises
        :class:`~logclf.core.exceptions.LLMTransientError` (retries exhausted),
        :class:`~logclf.core.exceptions.LLMRequestError` (permanent) or
        :class:`~logclf.core.exceptions.LLMResponseError` (empty/unusable reply).
        """
        ...

    async def aclose(self) -> None:
        """Release network resources."""
        ...


@runtime_checkable
class LLMClassifier(Protocol):
    """Classifies a single log with an LLM. The only LLM interface the pipeline uses."""

    @property
    def available(self) -> bool:
        """False when the stage is disabled or not usable (e.g. missing API key)."""
        ...

    @property
    def provider_name(self) -> str:
        """Short identifier for logs and results, e.g. ``groq`` or ``disabled``."""
        ...

    def lookup(self, record: LogRecord) -> LLMDecision | None:
        """Return a cached decision without any network call (None on miss)."""
        ...

    async def classify(self, record: LogRecord) -> LLMDecision:
        """Return a validated decision.

        Raises:
            LLMUnavailableError: the stage is not available.
            LLMTransientError / LLMRequestError: the call failed (after retries).
            LLMResponseError: the model's answer was not a valid allowed label.
        """
        ...

    def status(self) -> LLMStatus:
        """Snapshot for health reporting (cheap, no network)."""
        ...

    async def aclose(self) -> None:
        """Release resources (HTTP connections)."""
        ...
