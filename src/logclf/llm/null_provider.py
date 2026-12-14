"""The LLM stage when it cannot be used: disabled in config or missing credentials.

The pipeline checks ``available`` and goes straight to the fallback policy, so no
request is ever attempted and no error is logged per log line.
"""

from __future__ import annotations

from logclf.core.exceptions import LLMUnavailableError
from logclf.core.models import LLMDecision, LogRecord
from logclf.llm.base import LLMStatus


class DisabledLLMClassifier:
    """An :class:`~logclf.llm.base.LLMClassifier` that is never available."""

    def __init__(self, reason: str = "LLM stage disabled", *, provider: str | None = None) -> None:
        self.reason = reason
        self._configured_provider = provider

    @property
    def available(self) -> bool:
        return False

    @property
    def provider_name(self) -> str:
        return "disabled"

    def lookup(self, record: LogRecord) -> LLMDecision | None:
        return None

    async def classify(self, record: LogRecord) -> LLMDecision:
        raise LLMUnavailableError(self.reason)

    def status(self) -> LLMStatus:
        return LLMStatus(
            enabled=False, provider=self._configured_provider or "disabled", reason=self.reason
        )

    async def aclose(self) -> None:
        return None
