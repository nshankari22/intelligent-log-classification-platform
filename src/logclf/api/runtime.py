"""Service lifecycle: everything the API holds for the lifetime of the process.

Startup (FastAPI lifespan, before the first request is accepted)::

    1. inference executor   start fixed worker pool
    2. LLM stage            provider + cache + circuit breaker (or disabled stand-in)
    3. model                load embedder + verified bundle, in a background thread
    4. torch threads        pin intra-op threads (torch is imported by step 3)
    5. warm-up              one tiny prediction so the first request is not slow
    6. pipeline             regex + classifier + LLM, ready to serve

A model that fails to load does **not** crash the process: the service starts,
``/health`` reports ``unavailable`` with the error and returns 503 (so orchestrators
keep it out of rotation), and classification endpoints return 503. Configuration
errors, on the other hand, are raised before this point and do stop startup.

Shutdown (after the server stopped accepting and finished in-flight requests)::

    LLM HTTP client closed ─► executor drained (graceful, with timeout) ─► cache
    statistics logged and cleared
"""

from __future__ import annotations

import asyncio
import dataclasses
import time
from collections.abc import Callable
from enum import Enum
from typing import Any

from logclf import __version__
from logclf.config import PlatformConfig
from logclf.core.exceptions import ModelNotReadyError
from logclf.core.logging import get_logger
from logclf.inference.classifier import EmbeddingClassifier, MLClassifier
from logclf.inference.executor import InferenceExecutor
from logclf.inference.pipeline import ClassificationPipeline, LLMLimits
from logclf.inference.regex_engine import RegexEngine
from logclf.llm.base import LLMClassifier, LLMStatus
from logclf.llm.circuit_breaker import CircuitState
from logclf.llm.factory import build_llm_classifier

logger = get_logger(__name__)

ClassifierLoader = Callable[[PlatformConfig], MLClassifier]
LLMFactory = Callable[[PlatformConfig], LLMClassifier]

_WARMUP_MESSAGE = "service warm-up: connection pool initialised"
_SHUTDOWN_TIMEOUT_SECONDS = 30.0


def load_classifier(config: PlatformConfig) -> MLClassifier:
    return EmbeddingClassifier.load(config)


class ServiceRuntime:
    def __init__(
        self,
        config: PlatformConfig,
        *,
        classifier_loader: ClassifierLoader = load_classifier,
        llm_factory: LLMFactory = build_llm_classifier,
    ) -> None:
        self.config = config
        self._classifier_loader = classifier_loader
        self._llm_factory = llm_factory
        self.executor = InferenceExecutor(config.app.inference, name="embedding")
        self.llm: LLMClassifier | None = None
        self.pipeline: ClassificationPipeline | None = None
        self.load_error: str | None = None
        self.startup_seconds: dict[str, float] = {}
        self._started_at = time.monotonic()
        self.request_limits = LLMLimits.for_requests(config.llm)
        self.upload_limits = LLMLimits.for_uploads(config.llm)

    # -------------------------------------------------------------- lifecycle --
    async def start(self) -> None:
        t0 = time.perf_counter()
        self.executor.start()
        self.llm = self._llm_factory(self.config)

        t1 = time.perf_counter()
        classifier: MLClassifier | None = None
        try:
            # Loaded off the event loop but not on the executor, so its job statistics
            # describe request traffic only.
            classifier = await asyncio.to_thread(self._classifier_loader, self.config)
        except Exception as exc:
            self.load_error = f"{type(exc).__name__}: {exc}"
            logger.error("service.model_load_failed", error=self.load_error)
        self.startup_seconds["model_load"] = round(time.perf_counter() - t1, 3)
        self.executor.configure_torch()

        if classifier is not None:
            if self.config.app.inference.warmup:
                t2 = time.perf_counter()
                await self.executor.map_batched(classifier.predict, [_WARMUP_MESSAGE], admit=False)
                self.startup_seconds["warmup"] = round(time.perf_counter() - t2, 3)
            self.pipeline = ClassificationPipeline(
                self.config,
                regex=RegexEngine(self.config.regex),
                classifier=classifier,
                llm=self.llm,
                executor=self.executor,
            )
        self.startup_seconds["total"] = round(time.perf_counter() - t0, 3)
        self._started_at = time.monotonic()
        logger.info(
            "service.started",
            model_version=classifier.version if classifier else None,
            model_loaded=classifier is not None,
            llm_provider=self.llm.provider_name,
            llm_available=self.llm.available,
            startup_seconds=self.startup_seconds,
        )

    async def stop(self) -> None:
        if self.llm is not None:
            try:
                await self.llm.aclose()
            except Exception:  # pragma: no cover - best effort during shutdown
                logger.exception("service.llm_close_failed")
        drained = await self.executor.shutdown(timeout=_SHUTDOWN_TIMEOUT_SECONDS)
        cache = getattr(self.llm, "cache", None)
        if cache is not None:
            stats = cache.stats()
            logger.info(
                "service.llm_cache_final",
                size=stats.size,
                hits=stats.hits,
                computed=stats.computed,
                hit_rate=round(stats.hit_rate, 4),
            )
            cache.clear()
        self.pipeline = None
        logger.info("service.stopped", executor_drained=drained)

    def require_pipeline(self) -> ClassificationPipeline:
        if self.pipeline is None:
            raise ModelNotReadyError(
                "Model is not loaded" + (f": {self.load_error}" if self.load_error else "")
            )
        return self.pipeline

    # ----------------------------------------------------------------- health --
    def health(self) -> tuple[int, dict[str, Any]]:
        """HTTP status and body for ``/health``."""
        config = self.config
        pipeline = self.pipeline
        issues: list[str] = []

        classifier = pipeline.classifier if pipeline else None
        describe = getattr(classifier, "describe", None)
        details: dict[str, Any] = describe() if callable(describe) else {}
        if pipeline is None:
            issues.append("model not loaded" + (f": {self.load_error}" if self.load_error else ""))

        executor = self.executor.snapshot()
        if not executor.accepting:
            issues.append("inference executor is not accepting work")

        llm_status = self.llm.status() if self.llm else LLMStatus(False, "not started")
        if config.llm.enabled and not llm_status.enabled:
            issues.append(f"LLM stage unavailable: {llm_status.reason}")
        circuit = llm_status.circuit
        if circuit is not None and circuit.state is not CircuitState.CLOSED:
            issues.append(f"LLM circuit {circuit.state}")

        if pipeline is None:
            status = "unavailable"
        elif issues:
            status = "degraded"
        else:
            status = "ok"

        cache_cfg = config.llm.cache
        cache = llm_status.cache
        body: dict[str, Any] = {
            "status": status,
            "issues": issues,
            "app": config.app.app.name,
            "version": __version__,
            "environment": config.settings.environment.value,
            "uptime_seconds": round(time.monotonic() - self._started_at, 1),
            "startup_seconds": self.startup_seconds,
            "model": {
                "loaded": pipeline is not None,
                "version": pipeline.model_version if pipeline else None,
                "configured_version": config.model.artifacts.active_version,
                "load_error": self.load_error,
                "details": details,
            },
            "decision": {
                "threshold": pipeline.decision.threshold if pipeline else None,
                "source": pipeline.decision.source if pipeline else None,
                "configured": config.app.decision.confidence_threshold,
                "recommended_threshold": getattr(classifier, "recommended_threshold", None),
            },
            "embedder": {
                "name": config.model.embedder.name,
                "device": config.model.embedder.device,
                "loaded": pipeline is not None,
                "executor": {k: v for k, v in _asdict(executor).items() if k != "name"},
            },
            "llm": {
                "enabled": llm_status.enabled,
                "configured": config.llm.enabled,
                "provider": llm_status.provider,
                "model": llm_status.model,
                "endpoint": llm_status.endpoint,
                "prompt_version": llm_status.prompt_version,
                "reason": llm_status.reason,
                "circuit_breaker": _asdict(circuit) if circuit else None,
                "cache": (
                    {
                        **_asdict(cache),
                        "max_entries": cache_cfg.max_entries,
                        "ttl_seconds": cache_cfg.ttl_seconds,
                        "hit_rate": round(cache.hit_rate, 4),
                    }
                    if cache is not None
                    else None
                ),
                "limits": {
                    "max_parallel_requests": config.llm.concurrency.max_parallel_requests,
                    "max_calls_per_request": self.request_limits.max_calls,
                    "max_calls_per_upload": self.upload_limits.max_calls,
                    "request_deadline_seconds": self.request_limits.deadline_seconds,
                    "upload_deadline_seconds": self.upload_limits.deadline_seconds,
                },
            },
        }
        return (503 if status == "unavailable" else 200), body


def _asdict(obj: Any) -> dict[str, Any]:
    """Shallow dataclass-to-dict with enums as their values."""
    out: dict[str, Any] = {}
    for f in dataclasses.fields(obj):
        value = getattr(obj, f.name)
        out[f.name] = value.value if isinstance(value, Enum) else value
    return out
