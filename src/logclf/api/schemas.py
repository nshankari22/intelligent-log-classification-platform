"""HTTP request and response models (the public API contract, shown in Swagger).

Size limits that come from ``configs/app.yaml`` (message length, batch size, ...) are
checked in the routes, because they are configuration rather than schema.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from logclf.core.labels import OUTPUT_LABELS
from logclf.core.models import ClassificationResult
from logclf.inference.pipeline import BatchOutcome, LLMUsage


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


# =============================================================================
# Requests
# =============================================================================
class LogIn(_Model):
    message: str = Field(
        description="The raw log line.",
        examples=["Disk usage on /var/lib/postgresql reached 91% on db-node-3"],
    )
    source: str | None = Field(
        default=None,
        description="The system that produced the log. Unknown or missing sources "
        "are escalated to the LLM even when the ML model is confident.",
        examples=["inventory-db"],
    )


class BatchIn(_Model):
    logs: list[LogIn] = Field(
        min_length=1,
        description="Logs to classify in one call (limit: api.max_batch_size).",
        examples=[
            [
                {"message": "User alice logged in from 10.2.3.4", "source": "auth-service"},
                {"message": "Rolled out payments v2.14.0 to 12/12 pods", "source": "ci-runner"},
            ]
        ],
    )


# =============================================================================
# Responses
# =============================================================================
class ClassificationOut(_Model):
    label: str = Field(description=f"One of: {', '.join(str(x) for x in OUTPUT_LABELS)}.")
    confidence: float | None = Field(
        description="1.0 for regex; ML probability for ml/fallback; null when the LLM "
        "decided (LLMs give no calibrated probability) or nothing was classified."
    )
    route: Literal["regex", "ml", "llm", "fallback", "skipped"]
    escalation_reasons: list[str] = Field(
        description="Why the log went past the ML stage (empty if it did not)."
    )
    fallback_reason: str | None = Field(
        description="Why the LLM did not produce the label: llm_disabled, llm_error, "
        "llm_invalid_response, llm_unclassified, llm_budget_exceeded, "
        "llm_deadline_exceeded or llm_circuit_open."
    )
    rule_id: str | None
    ml_label: str | None
    ml_confidence: float | None
    llm_provider: str | None
    llm_reason: str | None
    llm_cached: bool
    model_version: str | None
    latency_ms: float

    @classmethod
    def of(cls, result: ClassificationResult) -> ClassificationOut:
        return cls(
            label=str(result.label),
            confidence=result.confidence,
            route=result.route.value,
            escalation_reasons=[str(r) for r in result.escalation_reasons],
            fallback_reason=str(result.fallback_reason) if result.fallback_reason else None,
            rule_id=result.rule_id,
            ml_label=str(result.ml_label) if result.ml_label else None,
            ml_confidence=result.ml_confidence,
            llm_provider=result.llm_provider,
            llm_reason=result.llm_reason,
            llm_cached=result.llm_cached,
            model_version=result.model_version,
            latency_ms=result.latency_ms,
        )


class LLMUsageOut(_Model):
    calls: int = Field(description="New LLM calls made for this request.")
    cache_hits: int = Field(description="Escalations answered from the LLM cache.")
    budget_skipped: int = Field(description="Escalations left to the fallback by the budget.")
    deadline_skipped: int = Field(description="Escalations that missed the deadline.")
    circuit_rejected: int = Field(description="Escalations rejected by an open circuit.")

    @classmethod
    def of(cls, usage: LLMUsage) -> LLMUsageOut:
        return cls(
            calls=usage.calls,
            cache_hits=usage.cache_hits,
            budget_skipped=usage.budget_skipped,
            deadline_skipped=usage.deadline_skipped,
            circuit_rejected=usage.circuit_rejected,
        )


class SummaryOut(_Model):
    total: int
    routes: dict[str, int]
    escalated: int
    escalation_reasons: dict[str, int]
    fallback_reasons: dict[str, int]
    labels: dict[str, int]


class BatchOut(_Model):
    model_version: str
    duration_ms: float
    summary: SummaryOut
    llm_usage: LLMUsageOut
    results: list[ClassificationOut]

    @classmethod
    def of(cls, outcome: BatchOutcome, model_version: str, summary: dict[str, Any]) -> BatchOut:
        return cls(
            model_version=model_version,
            duration_ms=outcome.duration_ms,
            summary=SummaryOut(**summary),
            llm_usage=LLMUsageOut.of(outcome.usage),
            results=[ClassificationOut.of(r) for r in outcome.results],
        )


# ----------------------------------------------------------------- health --
class ModelHealth(_Model):
    loaded: bool
    version: str | None
    configured_version: str
    load_error: str | None
    details: dict[str, Any] = Field(default_factory=dict)


class ExecutorHealth(_Model):
    """Inference executor: configuration, live queue, batching and utilisation."""

    accepting: bool
    workers: int
    torch_threads: int | None
    batching_enabled: bool
    batch_window_ms: float
    max_batch_size: int
    max_queue_wait_seconds: float
    active_jobs: int
    queued_requests: int
    queued_items: int = Field(description="Logs waiting for a worker.")
    peak_queued_items: int
    estimated_wait_seconds: float = Field(
        description="Predicted wait before new work would start (admission input)."
    )
    submitted_requests: int
    completed_jobs: int
    failed_jobs: int
    rejected_requests: int = Field(description="Rejected by admission control (HTTP 503).")
    cancelled_requests: int
    isolated_retries: int = Field(description="Merged batches re-run per request after a failure.")
    batches: int
    avg_batch_size: float | None = Field(description="Logs per embedding call.")
    avg_requests_per_batch: float | None
    embed_calls_saved_ratio: float | None = Field(
        description="Batching efficiency: share of embedding calls saved by merging requests."
    )
    avg_job_ms: float | None
    max_job_ms: float | None
    queue_wait_ms_avg: float | None
    queue_wait_ms_p50: float | None
    queue_wait_ms_p95: float | None
    queue_wait_ms_max: float | None
    cost_batch_overhead_ms: float = Field(description="Learned fixed cost per embedding call.")
    cost_per_log_ms: float = Field(description="Learned marginal cost per log.")
    utilization: float = Field(description="Busy share of worker time since start.")
    utilization_1m: float = Field(description="Busy share of worker time, last minute.")


class EmbedderHealth(_Model):
    name: str
    device: str
    loaded: bool
    executor: ExecutorHealth | None


class CircuitHealth(_Model):
    state: Literal["closed", "open", "half_open"]
    consecutive_failures: int
    failure_threshold: int
    cooldown_seconds: float
    retry_in_seconds: float | None
    times_opened: int
    rejected_calls: int
    last_failure_kind: str | None


class CacheHealth(_Model):
    size: int
    max_entries: int
    ttl_seconds: float
    hits: int
    computed: int
    joined: int
    evictions: int
    expirations: int
    hit_rate: float


class LLMHealth(_Model):
    enabled: bool
    configured: bool = Field(description="llm.enabled in configuration.")
    provider: str
    model: str | None
    endpoint: str | None
    prompt_version: str | None
    reason: str | None = Field(description="Why the LLM stage is disabled, if it is.")
    circuit_breaker: CircuitHealth | None
    cache: CacheHealth | None
    limits: dict[str, float | int | None]


class DecisionHealth(_Model):
    """The confidence threshold in force and where it came from."""

    threshold: float | None = Field(description="Escalation threshold (null until loaded).")
    source: Literal["config", "model", "fallback"] | None = Field(
        description="config: explicit number. model: 'auto' resolved to the model's "
        "recommendation. fallback: 'auto' but the model has none."
    )
    configured: float | Literal["auto"]
    recommended_threshold: float | None = Field(
        description="The loaded model's recommendation (metadata.json), if any."
    )


class HealthOut(_Model):
    status: Literal["ok", "degraded", "unavailable"] = Field(
        description="ok: fully functional. degraded: serving, but the LLM stage is "
        "impaired (missing key, circuit open) or the executor is not accepting work. "
        "unavailable: the model is not loaded (HTTP 503)."
    )
    issues: list[str]
    app: str
    version: str
    environment: str
    uptime_seconds: float
    startup_seconds: dict[str, float]
    model: ModelHealth
    decision: DecisionHealth
    embedder: EmbedderHealth
    llm: LLMHealth


class ErrorBody(_Model):
    code: str
    message: str
    request_id: str | None = None
    details: Any = None


class ErrorOut(_Model):
    error: ErrorBody
