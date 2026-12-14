"""Pydantic schemas for every YAML file in ``configs/``.

All models forbid unknown keys, so a typo such as ``confidense_threshold`` fails at
startup instead of being silently ignored, and they are frozen so configuration
cannot drift while the service is running.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    PrivateAttr,
    field_validator,
    model_validator,
)

from logclf.core.labels import TARGET_LABELS, Label

Probability = Annotated[float, Field(ge=0.0, le=1.0)]
Identifier = Annotated[str, Field(pattern=r"^[A-Za-z0-9][\w.-]*$", max_length=64)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# =============================================================================
# app.yaml
# =============================================================================
class AppSection(_Strict):
    name: str = "Hybrid Intelligent Log Classification Platform"
    api_prefix: str = Field(default="/api/v1", pattern=r"^(/[\w.-]+)+$")


class ApiLimits(_Strict):
    max_message_chars: PositiveInt = 4000
    max_source_chars: PositiveInt = 128
    max_batch_size: PositiveInt = 500
    max_csv_rows: PositiveInt = 10_000
    max_upload_mb: PositiveFloat = 10
    csv_source_column: str = Field(default="source", min_length=1)
    csv_message_column: str = Field(default="log_message", min_length=1)

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)


class EscalationTriggers(_Strict):
    low_confidence: bool = True
    unknown_source: bool = True
    other_label: bool = True


#: ``confidence_threshold: auto`` -> use the threshold recommended for the loaded model.
AUTO = "auto"


class DecisionConfig(_Strict):
    #: A number, or ``auto`` to use the model's recommended threshold (stored in its
    #: metadata.json by training / evaluation.threshold_sweep). A number always wins.
    confidence_threshold: Probability | Literal["auto"] = 0.65
    #: Used in ``auto`` mode when the loaded model has no recommendation.
    auto_fallback_threshold: Probability = 0.65
    per_label_thresholds: dict[Label, Probability] = Field(default_factory=dict)
    escalate_on: EscalationTriggers = EscalationTriggers()

    @field_validator("per_label_thresholds")
    @classmethod
    def _only_target_labels(cls, value: dict[Label, float]) -> dict[Label, float]:
        invalid = [str(label) for label in value if label not in TARGET_LABELS]
        if invalid:
            raise ValueError(f"per-label thresholds are only allowed for target labels: {invalid}")
        return value

    @property
    def is_auto(self) -> bool:
        return self.confidence_threshold == AUTO

    @property
    def numeric_threshold(self) -> float:
        """The global threshold; only valid once ``auto`` has been resolved."""
        if isinstance(self.confidence_threshold, str):
            raise RuntimeError(
                "confidence_threshold is 'auto' and has not been resolved against a model"
            )
        return self.confidence_threshold

    def with_threshold(self, threshold: float) -> DecisionConfig:
        return self.model_copy(update={"confidence_threshold": threshold})

    def threshold_for(self, label: Label) -> float:
        """Confidence threshold that applies to a prediction of ``label``."""
        return self.per_label_thresholds.get(label, self.numeric_threshold)


class FallbackConfig(_Strict):
    min_confidence: Probability = 0.40


class LoggingConfig(_Strict):
    include_log_text: bool = False
    max_log_text_chars: NonNegativeInt = 200


class BatchingConfig(_Strict):
    """Micro-batching: concurrent requests share one embedding call."""

    enabled: bool = True
    #: How long a lone request may wait for others to join its batch. Only applies
    #: when the queue is short; under load batches fill without waiting.
    window_ms: NonNegativeFloat = 5.0
    #: Upper bound on logs per merged batch. A single request larger than this
    #: runs as its own batch (it is already efficient).
    max_batch_size: PositiveInt = 64


class AdmissionConfig(_Strict):
    """Reject work early instead of queueing it beyond a latency budget."""

    #: Predicted time before a new request's work would start. Above this the
    #: request is rejected with HTTP 503 + Retry-After.
    max_queue_wait_seconds: PositiveFloat = 2.0
    #: Cost-model priors used until enough batches have been measured.
    initial_batch_overhead_ms: NonNegativeFloat = 40.0
    initial_per_log_ms: PositiveFloat = 10.0


class InferenceConfig(_Strict):
    """CPU-side serving controls for the embedding + classifier stage."""

    #: Threads that run embedding/classifier jobs. Each job already uses
    #: ``torch_threads`` cores, so 1-2 workers is usually best on CPU.
    embedding_workers: int = Field(default=1, ge=1, le=32)
    #: Intra-op threads per torch operation. 0 = auto: physical cores // workers.
    torch_threads: NonNegativeInt = 0
    #: One request's logs are submitted in chunks of this size, so a large upload
    #: cannot hold a worker for a long time while small requests wait.
    ml_chunk_size: int = Field(default=256, ge=1)
    #: Run one tiny prediction at startup so the first request is not slow.
    warmup: bool = True
    batching: BatchingConfig = BatchingConfig()
    admission: AdmissionConfig = AdmissionConfig()


class AppConfig(_Strict):
    app: AppSection = AppSection()
    api: ApiLimits = ApiLimits()
    inference: InferenceConfig = InferenceConfig()
    decision: DecisionConfig = DecisionConfig()
    fallback: FallbackConfig = FallbackConfig()
    logging: LoggingConfig = LoggingConfig()


# =============================================================================
# regex_rules.yaml
# =============================================================================
class RegexRule(_Strict):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$", max_length=64)
    label: Label
    pattern: str = Field(min_length=1)
    ignore_case: bool = True
    sources: tuple[str, ...] | None = None
    enabled: bool = True
    description: str | None = None
    examples: tuple[str, ...] = ()
    counter_examples: tuple[str, ...] = ()

    @field_validator("label")
    @classmethod
    def _target_label(cls, value: Label) -> Label:
        if value not in TARGET_LABELS:
            raise ValueError(f"regex rules must map to a target label, got {value.value!r}")
        return value

    @property
    def flags(self) -> int:
        return re.IGNORECASE if self.ignore_case else 0

    def compile(self) -> re.Pattern[str]:
        return re.compile(self.pattern, self.flags)

    @model_validator(mode="after")
    def _check_pattern_and_examples(self) -> RegexRule:
        try:
            compiled = self.compile()
        except re.error as exc:
            raise ValueError(f"rule {self.id!r}: invalid pattern: {exc}") from exc
        missed = [e for e in self.examples if not compiled.search(e)]
        if missed:
            raise ValueError(f"rule {self.id!r} does not match its examples: {missed}")
        wrong = [e for e in self.counter_examples if compiled.search(e)]
        if wrong:
            raise ValueError(f"rule {self.id!r} matches its counter_examples: {wrong}")
        return self


class RegexRulesConfig(_Strict):
    rules: tuple[RegexRule, ...] = ()

    @model_validator(mode="after")
    def _check_rule_set(self) -> RegexRulesConfig:
        counts = Counter(rule.id for rule in self.rules)
        duplicates = sorted(rule_id for rule_id, n in counts.items() if n > 1)
        if duplicates:
            raise ValueError(f"duplicate rule ids: {duplicates}")

        # First match wins, so an earlier rule with a *different* label must not
        # capture a later rule's example: that rule could never fire for it.
        active = [(rule, rule.compile()) for rule in self.rules if rule.enabled]
        for index, (rule, _) in enumerate(active):
            for example in rule.examples:
                for earlier, earlier_rx in active[:index]:
                    if earlier.label != rule.label and earlier_rx.search(example):
                        raise ValueError(
                            f"rule {earlier.id!r} ({earlier.label}) shadows example "
                            f"{example!r} of rule {rule.id!r} ({rule.label})"
                        )
        return self


# =============================================================================
# model.yaml
# =============================================================================
class EmbedderConfig(_Strict):
    name: str = "sentence-transformers/all-MiniLM-L6-v2"
    device: Literal["cpu", "cuda", "mps", "auto"] = "cpu"
    batch_size: PositiveInt = 64
    normalize_embeddings: bool = True


class PreprocessingConfig(_Strict):
    mask_variables: bool = True
    max_chars: PositiveInt = 1000


class ClassifierConfig(_Strict):
    type: Literal["logistic_regression", "xgboost"] = "logistic_regression"
    logistic_regression: dict[str, Any] = Field(default_factory=dict)
    xgboost: dict[str, Any] = Field(default_factory=dict)

    @property
    def params(self) -> dict[str, Any]:
        """Hyper-parameters of the selected classifier type."""
        return dict(getattr(self, self.type))


class ArtifactsConfig(_Strict):
    # Restricted charset: the version becomes a directory name (no path traversal).
    active_version: Identifier = "v1"


class TrainingConfig(_Strict):
    seed: int = 42
    samples_per_label: PositiveInt = 600
    other_samples: NonNegativeInt = 600
    unknown_source_ratio: float = Field(default=0.10, ge=0.0, lt=1.0)
    test_template_fraction: float = Field(default=0.25, gt=0.0, lt=1.0)
    raw_dataset_path: Path = Path("data/raw/synthetic_logs.csv")
    train_path: Path = Path("data/processed/train.csv")
    test_path: Path = Path("data/processed/test.csv")
    stats_path: Path = Path("data/processed/dataset_stats.json")
    weak_label_f1: Probability = 0.85


class ThresholdSelectionConfig(_Strict):
    """How the recommended confidence threshold of a model is chosen.

    Out-of-fold predictions on the *training* split (GroupKFold by template family,
    so every prediction is for unseen event types, like production) are swept over
    the grid; the recommendation is the lowest threshold whose ML-route accuracy
    reaches ``target_ml_accuracy`` - i.e. the fewest LLM calls that still meet the
    quality bar. The test split is only used to report how the choice holds up.
    """

    target_ml_accuracy: Probability = 0.90
    folds: int = Field(default=5, ge=2, le=20)
    grid_min: Probability = 0.20
    grid_max: Probability = 0.95
    grid_step: float = Field(default=0.01, gt=0.0, le=0.5)
    #: Ignore thresholds that leave fewer ML-routed samples than this (noisy accuracy).
    min_ml_samples: PositiveInt = 50

    @model_validator(mode="after")
    def _ordered_grid(self) -> ThresholdSelectionConfig:
        if self.grid_max <= self.grid_min:
            raise ValueError("grid_max must be greater than grid_min")
        return self

    def grid(self) -> list[float]:
        steps = round((self.grid_max - self.grid_min) / self.grid_step)
        return [round(self.grid_min + i * self.grid_step, 4) for i in range(steps + 1)]


class ModelConfig(_Strict):
    embedder: EmbedderConfig = EmbedderConfig()
    preprocessing: PreprocessingConfig = PreprocessingConfig()
    classifier: ClassifierConfig = ClassifierConfig()
    artifacts: ArtifactsConfig = ArtifactsConfig()
    training: TrainingConfig = TrainingConfig()
    threshold_selection: ThresholdSelectionConfig = ThresholdSelectionConfig()


# =============================================================================
# llm.yaml
# =============================================================================
class ProviderConfig(_Strict):
    base_url: str = Field(pattern=r"^https?://\S+$")
    base_url_env: str | None = None
    model: str = Field(min_length=1)
    model_env: str | None = None
    api_key_env: str | None = None
    requires_api_key: bool = True

    @model_validator(mode="after")
    def _key_env_when_required(self) -> ProviderConfig:
        if self.requires_api_key and not self.api_key_env:
            raise ValueError("requires_api_key is true but api_key_env is not set")
        return self


class LLMRequestConfig(_Strict):
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: PositiveInt = 150
    timeout_seconds: PositiveFloat = 20.0
    json_mode: bool = True


class RetryConfig(_Strict):
    max_attempts: int = Field(default=3, ge=1, le=10)
    initial_backoff_seconds: NonNegativeFloat = 0.5
    max_backoff_seconds: NonNegativeFloat = 8.0
    jitter_seconds: NonNegativeFloat = 0.5

    @model_validator(mode="after")
    def _ordered_backoff(self) -> RetryConfig:
        if self.max_backoff_seconds < self.initial_backoff_seconds:
            raise ValueError("max_backoff_seconds must be >= initial_backoff_seconds")
        return self


class ConcurrencyConfig(_Strict):
    max_parallel_requests: PositiveInt = 4


class BudgetConfig(_Strict):
    """New LLM calls one request may trigger (None = unlimited; cache hits are free)."""

    max_calls_per_request: NonNegativeInt | None = 100  # JSON endpoints
    max_calls_per_upload: NonNegativeInt | None = 1000  # CSV uploads


class CircuitBreakerConfig(_Strict):
    """Stop calling a provider that keeps failing, then probe it again later."""

    enabled: bool = True
    #: Consecutive transient failures (after retries) that open the circuit.
    failure_threshold: int = Field(default=5, ge=1)
    #: Seconds the circuit stays open before one trial request is let through.
    cooldown_seconds: PositiveFloat = 30.0


class CacheConfig(_Strict):
    enabled: bool = True
    max_entries: PositiveInt = 20_000
    ttl_seconds: PositiveFloat = 86_400


class PromptConfig(_Strict):
    system_prompt_file: Path = Path("prompts/system.txt")
    user_prompt_file: Path = Path("prompts/classify_log.txt")
    max_message_chars: PositiveInt = 2000


class LLMConfig(_Strict):
    enabled: bool = True
    active_provider: str = "groq"
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)
    request: LLMRequestConfig = LLMRequestConfig()
    retry: RetryConfig = RetryConfig()
    concurrency: ConcurrencyConfig = ConcurrencyConfig()
    budget: BudgetConfig = BudgetConfig()
    #: Wall-clock limit for the LLM stage of one request, measured from the start
    #: of the request's batch. Escalations still unanswered when it expires use the
    #: fallback policy (reason llm_deadline_exceeded). None = no limit.
    request_deadline_seconds: PositiveFloat | None = 30.0
    upload_deadline_seconds: PositiveFloat | None = 300.0  # CSV uploads
    circuit_breaker: CircuitBreakerConfig = CircuitBreakerConfig()
    cache: CacheConfig = CacheConfig()
    prompt: PromptConfig = PromptConfig()

    @model_validator(mode="after")
    def _active_provider_exists(self) -> LLMConfig:
        if self.active_provider not in self.providers:
            raise ValueError(
                f"active_provider {self.active_provider!r} is not defined; "
                f"available: {sorted(self.providers)}"
            )
        return self

    @property
    def provider(self) -> ProviderConfig:
        return self.providers[self.active_provider]


# =============================================================================
# sources.yaml
# =============================================================================
class SourcesConfig(_Strict):
    case_sensitive: bool = False
    known_sources: tuple[str, ...] = ()

    _normalised: frozenset[str] = PrivateAttr(default=frozenset())

    def model_post_init(self, __context: Any) -> None:
        self._normalised = frozenset(self._normalise(s) for s in self.known_sources)

    def _normalise(self, source: str) -> str:
        source = source.strip()
        return source if self.case_sensitive else source.casefold()

    def is_known(self, source: str | None) -> bool:
        """True if ``source`` is listed. Missing or blank sources count as unknown."""
        if source is None or not source.strip():
            return False
        return self._normalise(source) in self._normalised


# =============================================================================
# Prompt templates (loaded from the files named in llm.yaml)
# =============================================================================
class PromptTemplates(_Strict):
    system: str
    user: str
