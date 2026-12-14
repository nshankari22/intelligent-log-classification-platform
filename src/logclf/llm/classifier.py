"""The production :class:`~logclf.llm.base.LLMClassifier`: prompt -> provider -> parser.

record ─► cache? ──hit──────────────────────────────────────────► LLMDecision(cached=True)
           │ miss (single-flight)
           ▼
         circuit breaker ──open──► LLMUnavailableError(kind="circuit_open")
           │ admitted
           ▼
         PromptBuilder.build ─► LLMProvider.complete ─► parse_response ─► cache.put
"""

from __future__ import annotations

from logclf.core.exceptions import LLMError, LLMTransientError
from logclf.core.logging import get_logger
from logclf.core.models import LLMDecision, LogRecord
from logclf.llm.base import ChatCompletion, LLMProvider, LLMStatus
from logclf.llm.cache import CacheStats, LLMDecisionCache
from logclf.llm.circuit_breaker import CircuitBreaker
from logclf.llm.parser import parse_response
from logclf.llm.prompt import PromptBuilder

logger = get_logger(__name__)


class PromptedLLMClassifier:
    def __init__(
        self,
        provider: LLMProvider,
        prompts: PromptBuilder,
        cache: LLMDecisionCache | None = None,
        *,
        breaker: CircuitBreaker | None = None,
        endpoint: str | None = None,
    ) -> None:
        self._provider = provider
        self._prompts = prompts
        self._cache = cache
        self._breaker = breaker
        self._endpoint = endpoint

    @property
    def available(self) -> bool:
        return True

    @property
    def provider_name(self) -> str:
        return self._provider.name

    @property
    def model(self) -> str:
        return self._provider.model

    @property
    def prompt_version(self) -> str:
        return self._prompts.version

    @property
    def cache(self) -> LLMDecisionCache | None:
        return self._cache

    @property
    def breaker(self) -> CircuitBreaker | None:
        return self._breaker

    def cache_stats(self) -> CacheStats | None:
        return self._cache.stats() if self._cache is not None else None

    def status(self) -> LLMStatus:
        return LLMStatus(
            enabled=True,
            provider=self._provider.name,
            model=self._provider.model,
            endpoint=self._endpoint,
            prompt_version=self._prompts.version,
            circuit=self._breaker.snapshot() if self._breaker else None,
            cache=self.cache_stats(),
        )

    def cache_key(self, record: LogRecord) -> str:
        return LLMDecisionCache.key(
            record,
            provider=self._provider.name,
            model=self._provider.model,
            prompt_version=self._prompts.version,
        )

    def lookup(self, record: LogRecord) -> LLMDecision | None:
        return self._cache.get(self.cache_key(record)) if self._cache is not None else None

    async def classify(self, record: LogRecord) -> LLMDecision:
        if self._cache is None:
            return await self._ask(record)
        return await self._cache.get_or_compute(self.cache_key(record), lambda: self._ask(record))

    async def _ask(self, record: LogRecord) -> LLMDecision:
        completion = await self._complete(record)
        answer = parse_response(completion.content)
        logger.debug(
            "llm.answer",
            provider=self._provider.name,
            model=completion.model,
            label=str(answer.label),
            latency_ms=completion.latency_ms,
            attempts=completion.attempts,
            tokens=completion.usage.get("total_tokens"),
        )
        return LLMDecision(
            label=answer.label,
            reason=answer.reason,
            provider=self._provider.name,
            model=completion.model,
        )

    async def _complete(self, record: LogRecord) -> ChatCompletion:
        """Provider call guarded by the circuit breaker."""
        messages = self._prompts.build(record)
        breaker = self._breaker
        if breaker is None:
            return await self._provider.complete(messages)

        trial = breaker.before_call()  # raises LLMUnavailableError when open
        try:
            completion = await self._provider.complete(messages)
        except LLMTransientError as exc:
            breaker.record_failure(exc.kind, trial)
            raise
        except LLMError:
            breaker.record_success(trial)  # the provider answered: it is reachable
            raise
        except BaseException:
            breaker.release(trial)  # cancelled, or a bug: no verdict on the provider
            raise
        breaker.record_success(trial)
        return completion

    async def aclose(self) -> None:
        await self._provider.aclose()
