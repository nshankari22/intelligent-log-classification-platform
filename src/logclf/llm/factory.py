"""Build the LLM stage from configuration and environment.

Resolution for the active provider preset in ``configs/llm.yaml``:

1. ``llm.enabled`` false                        -> DisabledLLMClassifier
2. ``base_url`` / ``model`` from the preset, overridden by ``base_url_env`` /
   ``model_env`` when those variables are set (e.g. Docker -> host.docker.internal)
3. API key from ``api_key_env``; if the preset requires a key and it is missing
   -> DisabledLLMClassifier (the platform still runs, using the fallback policy)
4. otherwise -> PromptedLLMClassifier(OpenAICompatibleProvider, PromptBuilder, cache,
   circuit breaker)

Never logs or returns the API key itself.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from logclf.config import PlatformConfig
from logclf.config.schemas import LLMConfig
from logclf.core.logging import get_logger
from logclf.llm.base import LLMClassifier
from logclf.llm.cache import LLMDecisionCache
from logclf.llm.circuit_breaker import CircuitBreaker
from logclf.llm.classifier import PromptedLLMClassifier
from logclf.llm.null_provider import DisabledLLMClassifier
from logclf.llm.openai_compatible import OpenAICompatibleProvider, Sleep
from logclf.llm.prompt import PromptBuilder

if TYPE_CHECKING:
    import httpx2

logger = get_logger(__name__)


@dataclass(frozen=True)
class ResolvedProvider:
    name: str
    base_url: str
    model: str
    api_key: str | None = field(repr=False)
    usable: bool
    reason: str | None = None  # why it is not usable


def resolve_provider(llm: LLMConfig, environ: Mapping[str, str]) -> ResolvedProvider:
    name = llm.active_provider
    preset = llm.provider

    def env(var: str | None) -> str | None:
        value = environ.get(var) if var else None
        return value.strip() if value and value.strip() else None

    base_url = env(preset.base_url_env) or preset.base_url
    model = env(preset.model_env) or preset.model
    api_key = env(preset.api_key_env)

    if not llm.enabled:
        return ResolvedProvider(name, base_url, model, None, False, "disabled in configuration")
    if preset.requires_api_key and api_key is None:
        return ResolvedProvider(
            name, base_url, model, None, False, f"{preset.api_key_env} is not set"
        )
    return ResolvedProvider(name, base_url, model, api_key, True)


def build_llm_cache(config: PlatformConfig) -> LLMDecisionCache | None:
    cache = config.llm.cache
    if not cache.enabled:
        return None
    return LLMDecisionCache(max_entries=cache.max_entries, ttl_seconds=cache.ttl_seconds)


def build_llm_classifier(
    config: PlatformConfig,
    *,
    environ: Mapping[str, str] | None = None,
    cache: LLMDecisionCache | None = None,
    use_cache: bool = True,
    http_client: httpx2.AsyncClient | None = None,
    sleep: Sleep | None = None,
) -> LLMClassifier:
    """Create the configured LLM stage (or a disabled stand-in)."""
    resolved = resolve_provider(config.llm, os.environ if environ is None else environ)
    if not resolved.usable:
        logger.warning(
            "llm.disabled",
            provider=resolved.name,
            reason=resolved.reason,
            effect="escalated logs use the fallback policy",
        )
        return DisabledLLMClassifier(f"{resolved.name}: {resolved.reason}", provider=resolved.name)

    provider = OpenAICompatibleProvider(
        name=resolved.name,
        base_url=resolved.base_url,
        model=resolved.model,
        api_key=resolved.api_key,
        request=config.llm.request,
        retry=config.llm.retry,
        http_client=http_client,
        sleep=sleep if sleep is not None else asyncio.sleep,
    )
    prompts = PromptBuilder(config.prompts, max_message_chars=config.llm.prompt.max_message_chars)
    if use_cache and cache is None:
        cache = build_llm_cache(config)
    breaker_cfg = config.llm.circuit_breaker
    breaker = CircuitBreaker(breaker_cfg, name=resolved.name) if breaker_cfg.enabled else None
    endpoint = urlsplit(resolved.base_url).netloc
    classifier = PromptedLLMClassifier(
        provider,
        prompts,
        cache if use_cache else None,
        breaker=breaker,
        endpoint=endpoint,
    )
    logger.info(
        "llm.configured",
        provider=resolved.name,
        model=resolved.model,
        endpoint=endpoint,
        prompt_version=prompts.version,
        cache=bool(use_cache and cache is not None),
        circuit_breaker=breaker is not None,
    )
    return classifier
