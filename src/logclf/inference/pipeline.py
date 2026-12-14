"""The hybrid classification pipeline.

    LogRecord[] ─► ① regex ──match──────────────────────────────► route=regex
                       │ no match
                       ▼
                   ② ML (batched embed + predict on the inference executor)
                       │
                   ③ decision policy ──confident & known source──► route=ml
                       │ escalate (reasons)
                       ▼
                   ④ LLM (cache, budget, deadline, concurrency cap) ──ok──► route=llm
                       │ disabled / circuit open / error / invalid / over budget
                       │ / past deadline / "Unclassified"
                       ▼
                   ⑤ fallback policy ────────────────────────────► route=fallback

Batch-aware by design: the executor merges concurrent requests into shared embedding calls,
LLM calls run concurrently up to ``llm.concurrency.max_parallel_requests`` (shared by
all requests of the process), and identical (message, source) pairs in a batch share
one LLM call.

Each request runs under :class:`LLMLimits`: a cap on *new* LLM calls (cache hits are
free) and a wall-clock deadline for the LLM stage. JSON requests and CSV uploads get
separate limits from ``configs/llm.yaml``.

``latency_ms`` on each result is measured from the start of its batch to the moment
that log's label was final, so it reflects what the caller actually waited for.
"""

from __future__ import annotations

import asyncio
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from logclf.config import PlatformConfig
from logclf.config.schemas import LLMConfig
from logclf.core.exceptions import LLMError, LLMResponseError, LLMUnavailableError
from logclf.core.labels import Label
from logclf.core.logging import get_logger, truncate
from logclf.core.models import (
    ClassificationResult,
    EscalationReason,
    FallbackReason,
    LLMDecision,
    LogRecord,
    MLPrediction,
    Route,
)
from logclf.inference.classifier import EmbeddingClassifier, MLClassifier
from logclf.inference.decision import Decision, ResolvedDecision, decide, finalize, resolve_decision
from logclf.inference.embedder import Embedder
from logclf.inference.executor import InferenceExecutor
from logclf.inference.regex_engine import RegexEngine
from logclf.llm.base import LLMClassifier
from logclf.llm.factory import build_llm_classifier

logger = get_logger(__name__)

_CIRCUIT_OPEN_KIND = "circuit_open"


@dataclass(frozen=True, slots=True)
class LLMLimits:
    """Per-request limits on the LLM stage (None = unlimited)."""

    max_calls: int | None = None
    deadline_seconds: float | None = None

    @classmethod
    def for_requests(cls, llm: LLMConfig) -> LLMLimits:
        """Limits for JSON API requests (single and batch)."""
        return cls(llm.budget.max_calls_per_request, llm.request_deadline_seconds)

    @classmethod
    def for_uploads(cls, llm: LLMConfig) -> LLMLimits:
        """Limits for CSV uploads."""
        return cls(llm.budget.max_calls_per_upload, llm.upload_deadline_seconds)


@dataclass(slots=True)
class LLMUsage:
    """LLM activity of one batch (one API request)."""

    calls: int = 0  # LLM calls made (answered or failed)
    cache_hits: int = 0  # answered from the cross-request cache
    budget_skipped: int = 0  # left to the fallback by the call budget
    deadline_skipped: int = 0  # left to the fallback by the deadline
    circuit_rejected: int = 0  # short-circuited because the provider is failing


@dataclass(frozen=True, slots=True)
class BatchOutcome:
    """Results of one batch plus what it cost (exact per request, safe under concurrency)."""

    results: list[ClassificationResult]
    usage: LLMUsage = field(default_factory=LLMUsage)
    duration_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class _Escalation:
    index: int
    prediction: MLPrediction
    decision: Decision


@dataclass(frozen=True, slots=True)
class _LLMOutcome:
    decision: LLMDecision | None
    failure: FallbackReason | None
    finished_at: float


class ClassificationPipeline:
    """Regex -> ML -> decision -> LLM -> fallback, for single logs or batches."""

    def __init__(
        self,
        config: PlatformConfig,
        *,
        regex: RegexEngine,
        classifier: MLClassifier,
        llm: LLMClassifier,
        executor: InferenceExecutor | None = None,
    ) -> None:
        self._config = config
        self._regex = regex
        self._classifier = classifier
        self._llm = llm
        self._executor = executor
        self._llm_slots = asyncio.Semaphore(config.llm.concurrency.max_parallel_requests)
        self._default_limits = LLMLimits.for_requests(config.llm)
        self._decision = resolve_decision(
            config.app.decision, getattr(classifier, "recommended_threshold", None)
        )
        log = logger.warning if self._decision.source == "fallback" else logger.info
        log(
            "pipeline.threshold",
            confidence_threshold=self._decision.threshold,
            source=self._decision.source,
            model_version=classifier.version,
            per_label_overrides=len(config.app.decision.per_label_thresholds),
        )

    # ------------------------------------------------------------------ info --
    @property
    def model_version(self) -> str:
        return self._classifier.version

    @property
    def decision(self) -> ResolvedDecision:
        """The decision policy in effect (``auto`` resolved against the model)."""
        return self._decision

    @property
    def classifier(self) -> MLClassifier:
        return self._classifier

    @property
    def llm(self) -> LLMClassifier:
        return self._llm

    @property
    def regex(self) -> RegexEngine:
        return self._regex

    @property
    def executor(self) -> InferenceExecutor | None:
        return self._executor

    async def aclose(self) -> None:
        await self._llm.aclose()

    # ------------------------------------------------------------ public API --
    async def classify(
        self, record: LogRecord, *, limits: LLMLimits | None = None
    ) -> ClassificationResult:
        (result,) = (await self.run([record], limits=limits)).results
        return result

    async def classify_batch(
        self, records: Sequence[LogRecord], *, limits: LLMLimits | None = None
    ) -> list[ClassificationResult]:
        return (await self.run(records, limits=limits)).results

    async def run(
        self, records: Sequence[LogRecord], *, limits: LLMLimits | None = None
    ) -> BatchOutcome:
        """Classify a batch and report its LLM usage."""
        limits = limits or self._default_limits
        started = time.perf_counter()
        results: list[ClassificationResult | None] = [None] * len(records)
        pending: list[int] = []

        # ① regex (and empty messages)
        for index, record in enumerate(records):
            if not record.message.strip():
                results[index] = self._result(Label.UNCLASSIFIED, Route.SKIPPED, started)
                continue
            match = self._regex.match(record.message, record.source)
            if match is not None:
                results[index] = self._result(
                    match.label, Route.REGEX, started, confidence=1.0, rule_id=match.rule_id
                )
            else:
                pending.append(index)

        # ② ML, batched, on the inference executor (CPU-bound)
        escalations: list[_Escalation] = []
        if pending:
            predictions = await self._predict([records[i].message for i in pending])
            if len(predictions) != len(pending):
                raise RuntimeError("classifier returned a different number of predictions")

            # ③ decision policy
            for index, prediction in zip(pending, predictions, strict=True):
                decision = decide(
                    prediction,
                    records[index].source,
                    self._decision.config,
                    self._config.sources,
                )
                if decision.escalate:
                    escalations.append(_Escalation(index, prediction, decision))
                else:
                    outcome = finalize(prediction, decision, self._config.app.fallback)
                    results[index] = self._result(
                        outcome.label,
                        outcome.route,
                        started,
                        confidence=outcome.confidence,
                        prediction=prediction,
                    )

        # ④ LLM + ⑤ fallback
        usage = LLMUsage()
        if escalations:
            usage = await self._resolve_escalations(records, escalations, results, started, limits)

        final = [r for r in results if r is not None]
        if len(final) != len(records):  # pragma: no cover - defensive invariant
            raise RuntimeError("pipeline left a log without a result")
        duration_ms = round((time.perf_counter() - started) * 1000, 3)
        self._log_batch(records, final, usage, duration_ms)
        return BatchOutcome(final, usage, duration_ms)

    # -------------------------------------------------------------- internals --
    async def _predict(self, messages: list[str]) -> list[MLPrediction]:
        """ML predictions, submitted in chunks so one huge request cannot monopolise a
        worker. On the executor, chunks from concurrent requests are micro-batched
        together; admission control applies once, to the request's first chunk."""
        chunk_size = self._config.app.inference.ml_chunk_size
        predictions: list[MLPrediction] = []
        for start in range(0, len(messages), chunk_size):
            chunk = messages[start : start + chunk_size]
            if self._executor is not None:
                predictions.extend(
                    await self._executor.map_batched(
                        self._classifier.predict, chunk, admit=start == 0
                    )
                )
            else:
                predictions.extend(await asyncio.to_thread(self._classifier.predict, chunk))
        return predictions

    async def _resolve_escalations(
        self,
        records: Sequence[LogRecord],
        escalations: list[_Escalation],
        results: list[ClassificationResult | None],
        started: float,
        limits: LLMLimits,
    ) -> LLMUsage:
        usage = LLMUsage()
        answer_by_index: dict[int, _LLMOutcome]
        if self._llm.available:
            # De-duplicate within the batch: one LLM answer per (message, source).
            groups: dict[tuple[str, str], list[_Escalation]] = {}
            for esc in escalations:
                groups.setdefault(_dedup_key(records[esc.index]), []).append(esc)

            by_key: dict[tuple[str, str], _LLMOutcome] = {}
            misses: list[tuple[str, str]] = []
            for key, members in groups.items():
                cached = self._llm.lookup(records[members[0].index])
                if cached is not None:  # cache hits are free: no budget, no deadline
                    by_key[key] = _LLMOutcome(cached, None, time.perf_counter())
                    usage.cache_hits += 1
                else:
                    misses.append(key)

            # Spend the budget where the LLM adds most: "Other"/low-confidence first,
            # then lowest ML confidence; unknown-source-only escalations come last.
            misses.sort(key=lambda k: _priority(groups[k]))
            allowed = misses if limits.max_calls is None else misses[: limits.max_calls]
            skipped = misses[len(allowed) :]
            if skipped:
                over = _LLMOutcome(None, FallbackReason.LLM_BUDGET_EXCEEDED, time.perf_counter())
                by_key.update(dict.fromkeys(skipped, over))
                usage.budget_skipped = len(skipped)

            by_key.update(
                await self._call_with_deadline(
                    {k: records[groups[k][0].index] for k in allowed}, started, limits, usage
                )
            )
            answer_by_index = {
                esc.index: by_key[key] for key, members in groups.items() for esc in members
            }
        else:
            disabled = _LLMOutcome(None, FallbackReason.LLM_DISABLED, time.perf_counter())
            answer_by_index = {esc.index: disabled for esc in escalations}

        for esc in escalations:
            answer = answer_by_index[esc.index]
            outcome = finalize(
                esc.prediction,
                esc.decision,
                self._config.app.fallback,
                llm=answer.decision,
                llm_failure=answer.failure,
            )
            results[esc.index] = self._result(
                outcome.label,
                outcome.route,
                started,
                confidence=outcome.confidence,
                prediction=esc.prediction,
                decision=esc.decision,
                fallback_reason=outcome.fallback_reason,
                llm=answer.decision,
                finished_at=answer.finished_at,
            )
        return usage

    async def _call_with_deadline(
        self,
        todo: dict[tuple[str, str], LogRecord],
        started: float,
        limits: LLMLimits,
        usage: LLMUsage,
    ) -> dict[tuple[str, str], _LLMOutcome]:
        """Run the LLM calls concurrently; whatever misses the deadline falls back."""
        if not todo:
            return {}
        remaining = None
        if limits.deadline_seconds is not None:
            remaining = started + limits.deadline_seconds - time.perf_counter()
            if remaining <= 0:  # the ML stage alone used up the time
                expired = _LLMOutcome(
                    None, FallbackReason.LLM_DEADLINE_EXCEEDED, time.perf_counter()
                )
                usage.deadline_skipped = len(todo)
                return dict.fromkeys(todo, expired)

        tasks = {key: asyncio.ensure_future(self._call_llm(record)) for key, record in todo.items()}
        try:
            _, late = await asyncio.wait(tasks.values(), timeout=remaining)
        except BaseException:  # the request itself was cancelled: stop every call
            for task in tasks.values():
                task.cancel()
            await asyncio.gather(*tasks.values(), return_exceptions=True)
            raise
        if late:
            for task in late:
                task.cancel()
            # Let cancellations finish so the cache/circuit breaker see them now.
            await asyncio.gather(*late, return_exceptions=True)

        expired = _LLMOutcome(None, FallbackReason.LLM_DEADLINE_EXCEEDED, time.perf_counter())
        outcomes: dict[tuple[str, str], _LLMOutcome] = {}
        for key, task in tasks.items():
            if task in late:
                outcomes[key] = expired
                usage.deadline_skipped += 1
                continue
            outcome = task.result()
            outcomes[key] = outcome
            if outcome.failure is FallbackReason.LLM_CIRCUIT_OPEN:
                usage.circuit_rejected += 1
            else:
                usage.calls += 1
        return outcomes

    async def _call_llm(self, record: LogRecord) -> _LLMOutcome:
        failure: FallbackReason
        error: Exception
        async with self._llm_slots:
            try:
                decision = await self._llm.classify(record)
                return _LLMOutcome(decision, None, time.perf_counter())
            except LLMResponseError as exc:
                failure, error = FallbackReason.LLM_INVALID_RESPONSE, exc
            except LLMUnavailableError as exc:
                if exc.kind == _CIRCUIT_OPEN_KIND:
                    # Expected while the provider is down; reported once per batch.
                    return _LLMOutcome(None, FallbackReason.LLM_CIRCUIT_OPEN, time.perf_counter())
                failure, error = FallbackReason.LLM_DISABLED, exc
            except LLMError as exc:
                failure, error = FallbackReason.LLM_ERROR, exc
            except Exception as exc:  # a bug in the LLM layer must not fail the batch
                logger.exception("pipeline.llm.unexpected_error", provider=self._llm.provider_name)
                failure, error = FallbackReason.LLM_ERROR, exc
        logger.warning(
            "pipeline.llm.failed",
            provider=self._llm.provider_name,
            fallback_reason=str(failure),
            error=type(error).__name__,
            kind=getattr(error, "kind", None),
            detail=str(error)[:300],
        )
        return _LLMOutcome(None, failure, time.perf_counter())

    def _result(
        self,
        label: Label,
        route: Route,
        started: float,
        *,
        confidence: float | None = None,
        rule_id: str | None = None,
        prediction: MLPrediction | None = None,
        decision: Decision | None = None,
        fallback_reason: FallbackReason | None = None,
        llm: LLMDecision | None = None,
        finished_at: float | None = None,
    ) -> ClassificationResult:
        end = finished_at if finished_at is not None else time.perf_counter()
        return ClassificationResult(
            label=label,
            confidence=None if confidence is None else round(confidence, 4),
            route=route,
            escalation_reasons=decision.reasons if decision else (),
            fallback_reason=fallback_reason,
            rule_id=rule_id,
            ml_label=prediction.label if prediction else None,
            ml_confidence=round(prediction.confidence, 4) if prediction else None,
            llm_provider=self._llm.provider_name if decision else None,
            llm_reason=llm.reason if llm else None,
            llm_cached=llm.cached if llm else False,
            model_version=self._classifier.version,
            latency_ms=round((end - started) * 1000, 3),
        )

    def _log_batch(
        self,
        records: Sequence[LogRecord],
        results: list[ClassificationResult],
        usage: LLMUsage,
        duration_ms: float,
    ) -> None:
        summary = route_summary(results)
        logger.info(
            "pipeline.batch",
            size=len(results),
            routes=summary["routes"],
            escalated=summary["escalated"],
            llm_calls=usage.calls,
            llm_cache_hits=usage.cache_hits,
            llm_budget_skipped=usage.budget_skipped,
            llm_deadline_skipped=usage.deadline_skipped,
            llm_circuit_rejected=usage.circuit_rejected,
            duration_ms=duration_ms,
            model_version=self._classifier.version,
        )
        if usage.circuit_rejected:
            logger.warning(
                "pipeline.llm.circuit_open",
                provider=self._llm.provider_name,
                rejected=usage.circuit_rejected,
            )
        log_cfg = self._config.app.logging
        if log_cfg.include_log_text:
            for record, result in zip(records, results, strict=True):
                logger.debug(
                    "pipeline.result",
                    message=truncate(record.message, log_cfg.max_log_text_chars),
                    source=record.source,
                    label=str(result.label),
                    route=str(result.route),
                )


def _priority(group: list[_Escalation]) -> tuple[int, float]:
    """Sort key: needs-the-LLM-most first."""
    strong = any(
        reason is not EscalationReason.UNKNOWN_SOURCE
        for esc in group
        for reason in esc.decision.reasons
    )
    return (0 if strong else 1, min(esc.prediction.confidence for esc in group))


def _dedup_key(record: LogRecord) -> tuple[str, str]:
    return record.message.strip(), (record.source or "").strip().casefold()


def route_summary(results: Sequence[ClassificationResult]) -> dict[str, Any]:
    """Counts by route, escalation reason, fallback reason and label."""
    routes = Counter(str(r.route) for r in results)
    reasons = Counter(str(reason) for r in results for reason in r.escalation_reasons)
    fallbacks = Counter(str(r.fallback_reason) for r in results if r.fallback_reason)
    labels = Counter(str(r.label) for r in results)
    return {
        "total": len(results),
        "routes": {route.value: routes.get(route.value, 0) for route in Route},
        "escalated": sum(1 for r in results if r.escalated),
        "escalation_reasons": dict(sorted(reasons.items())),
        "fallback_reasons": dict(sorted(fallbacks.items())),
        "labels": dict(sorted(labels.items())),
    }


def build_pipeline(
    config: PlatformConfig,
    *,
    embedder: Embedder | None = None,
    classifier: MLClassifier | None = None,
    llm: LLMClassifier | None = None,
    executor: InferenceExecutor | None = None,
) -> ClassificationPipeline:
    """Assemble the pipeline from configuration (components can be injected)."""
    return ClassificationPipeline(
        config,
        regex=RegexEngine(config.regex),
        classifier=classifier or EmbeddingClassifier.load(config, embedder),
        llm=llm if llm is not None else build_llm_classifier(config),
        executor=executor,
    )
