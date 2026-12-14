"""Stage 3: the decision policy (pure functions, no I/O).

Two questions are answered here:

1. **Escalate?** :func:`decide` checks an ML prediction against the enabled
   triggers and returns *every* reason that applies (in a fixed order), so the
   result explains itself.
2. **Final label?** :func:`finalize` combines the ML prediction with the outcome
   of the LLM stage (an answer, or why there is none) using the fallback policy.

Keeping this logic free of models and network calls makes it exhaustively
testable and easy to reason about when tuning thresholds.

Before use, ``confidence_threshold: auto`` is resolved once against the loaded
model with :func:`resolve_decision` (an explicit number always wins).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from logclf.config.schemas import DecisionConfig, FallbackConfig, SourcesConfig
from logclf.core.labels import Label
from logclf.core.models import EscalationReason, FallbackReason, LLMDecision, MLPrediction, Route

ThresholdSource = Literal["config", "model", "fallback"]


@dataclass(frozen=True, slots=True)
class ResolvedDecision:
    """The decision policy with a concrete threshold, and where that came from.

    * ``config``   a number in app.yaml / LOGCLF_CONFIDENCE_THRESHOLD
    * ``model``    ``auto``: the model's recommended threshold (metadata.json)
    * ``fallback`` ``auto``, but the model has no recommendation
    """

    config: DecisionConfig
    source: ThresholdSource

    @property
    def threshold(self) -> float:
        return self.config.numeric_threshold


def resolve_decision(decision: DecisionConfig, recommended: float | None) -> ResolvedDecision:
    """Turn ``auto`` into a number using the model's recommendation (if any)."""
    if not decision.is_auto:
        return ResolvedDecision(decision, "config")
    if recommended is not None:
        return ResolvedDecision(decision.with_threshold(recommended), "model")
    return ResolvedDecision(decision.with_threshold(decision.auto_fallback_threshold), "fallback")


@dataclass(frozen=True, slots=True)
class Decision:
    """Outcome of the confidence check for one log."""

    reasons: tuple[EscalationReason, ...]
    threshold: float

    @property
    def escalate(self) -> bool:
        return bool(self.reasons)


@dataclass(frozen=True, slots=True)
class Outcome:
    """Final label for an ML-classified (possibly escalated) log."""

    label: Label
    route: Route
    confidence: float | None
    fallback_reason: FallbackReason | None = None


def decide(
    prediction: MLPrediction,
    source: str | None,
    decision: DecisionConfig,
    sources: SourcesConfig,
) -> Decision:
    """Return the escalation reasons that apply (empty tuple = trust the ML label).

    Order is fixed: ``other_label``, ``low_confidence``, ``unknown_source``.
    A confidence exactly equal to the threshold is *not* low.
    """
    triggers = decision.escalate_on
    threshold = decision.threshold_for(prediction.label)
    reasons: list[EscalationReason] = []
    if triggers.other_label and prediction.label is Label.OTHER:
        reasons.append(EscalationReason.OTHER_LABEL)
    if triggers.low_confidence and prediction.confidence < threshold:
        reasons.append(EscalationReason.LOW_CONFIDENCE)
    if triggers.unknown_source and not sources.is_known(source):
        reasons.append(EscalationReason.UNKNOWN_SOURCE)
    return Decision(reasons=tuple(reasons), threshold=threshold)


def finalize(
    prediction: MLPrediction,
    decision: Decision,
    fallback: FallbackConfig,
    *,
    llm: LLMDecision | None = None,
    llm_failure: FallbackReason | None = None,
) -> Outcome:
    """Pick the final label.

    * not escalated                  -> ML label (route ``ml``)
    * escalated, LLM gave a label    -> LLM label (route ``llm``, no confidence)
    * escalated, no usable LLM label -> fallback (route ``fallback``):
        - ML predicted "Other"                  -> Unclassified
        - ML confidence < fallback.min_confidence -> Unclassified
        - otherwise                              -> keep the ML label
    """
    if not decision.escalate:
        if prediction.label is Label.OTHER:
            # Only reachable with the other_label trigger disabled: "Other" is
            # never a valid final label.
            return Outcome(Label.UNCLASSIFIED, Route.ML, prediction.confidence)
        return Outcome(prediction.label, Route.ML, prediction.confidence)

    if llm is not None and llm.label not in (Label.UNCLASSIFIED, Label.OTHER):
        return Outcome(llm.label, Route.LLM, None)

    if llm is not None:
        reason = FallbackReason.LLM_UNCLASSIFIED
    elif llm_failure is not None:
        reason = llm_failure
    else:
        raise ValueError("escalated outcome needs an LLM decision or a failure reason")

    usable = (
        prediction.label is not Label.OTHER and prediction.confidence >= fallback.min_confidence
    )
    label = prediction.label if usable else Label.UNCLASSIFIED
    return Outcome(label, Route.FALLBACK, prediction.confidence, fallback_reason=reason)
