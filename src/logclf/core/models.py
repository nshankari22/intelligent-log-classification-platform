"""Domain types passed between pipeline stages.

These are plain frozen dataclasses rather than Pydantic models: they are created
for every log on the hot path and are already validated at the API boundary
(``logclf.api.schemas``), so they stay cheap and framework-independent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from logclf.core.labels import Label


class Route(str, Enum):
    """Which stage produced the final label."""

    REGEX = "regex"
    ML = "ml"
    LLM = "llm"
    FALLBACK = "fallback"  # escalation was needed but the LLM could not answer
    SKIPPED = "skipped"  # empty message: nothing to classify

    def __str__(self) -> str:
        return self.value


class EscalationReason(str, Enum):
    """Why a log was sent past the ML stage."""

    LOW_CONFIDENCE = "low_confidence"
    UNKNOWN_SOURCE = "unknown_source"
    OTHER_LABEL = "other_label"

    def __str__(self) -> str:
        return self.value


class FallbackReason(str, Enum):
    """Why the LLM stage did not produce the final label."""

    LLM_DISABLED = "llm_disabled"
    LLM_ERROR = "llm_error"
    LLM_INVALID_RESPONSE = "llm_invalid_response"
    LLM_UNCLASSIFIED = "llm_unclassified"
    LLM_BUDGET_EXCEEDED = "llm_budget_exceeded"  # request's LLM call budget used up
    LLM_DEADLINE_EXCEEDED = "llm_deadline_exceeded"  # request's LLM time budget used up
    LLM_CIRCUIT_OPEN = "llm_circuit_open"  # provider failing: calls short-circuited

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True, slots=True)
class LogRecord:
    """One log entry to classify."""

    message: str
    source: str | None = None


@dataclass(frozen=True, slots=True)
class MLPrediction:
    """Output of the embedding + classifier stage."""

    label: Label
    confidence: float
    probabilities: dict[Label, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class LLMDecision:
    """A validated answer from the LLM stage."""

    label: Label
    reason: str | None
    provider: str
    model: str
    cached: bool = False


@dataclass(frozen=True, slots=True)
class ClassificationResult:
    """Final outcome for one log, including how it was reached."""

    label: Label
    confidence: float | None
    route: Route
    escalation_reasons: tuple[EscalationReason, ...] = ()
    fallback_reason: FallbackReason | None = None
    rule_id: str | None = None
    ml_label: Label | None = None
    ml_confidence: float | None = None
    llm_provider: str | None = None
    llm_reason: str | None = None
    llm_cached: bool = False
    model_version: str | None = None
    latency_ms: float = 0.0

    @property
    def escalated(self) -> bool:
        return bool(self.escalation_reasons)
